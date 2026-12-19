# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""ModelOpt W4A16 NVFP4 DFlash2 draft loading.

Set ``ET_DFLASH_MODELOPT_DIR`` to a real checkpoint directory to also check
it; otherwise only synthetic checkpoints run.
"""

import json
import os
import types

import pytest
import torch
from executorch.examples.models.muse_glimmer.loaders.dflash_loader import (
    load_dflash_modelopt,
    read_dflash_modelopt_config,
)
from executorch.examples.models.muse_glimmer.tests.modelopt_dflash_fixture import (
    tiny_config,
    write_modelopt_checkpoint,
)
from safetensors import safe_open
from safetensors.torch import save_file

E2M1 = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    + [-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
)


def modelopt_dequant(packed, weight_scale, weight_scale_2):
    """The checkpoint packer's own ``dequant_nvfp4_to_bf16``."""
    n, half_k = packed.shape
    codes = torch.stack([packed & 0x0F, packed >> 4], dim=-1).view(n, 2 * half_k)
    values = E2M1[codes.long()].view(n, -1, 16)
    scale = (weight_scale.float() * weight_scale_2.float()).unsqueeze(-1)
    return (values * scale).view(n, 2 * half_k).to(torch.bfloat16)


@pytest.fixture
def tiny_checkpoint(tmp_path):
    return tmp_path, write_modelopt_checkpoint(str(tmp_path), tiny_config())


def check_loaded(model, path, names):
    params = dict(model.named_parameters())
    with safe_open(os.path.join(path, "model.safetensors"), "pt") as f:
        for name in names:
            weight = params[name]
            assert weight.dtype == torch.bfloat16
            assert weight.qdata.dtype == torch.uint32
            expected = modelopt_dequant(
                f.get_tensor(name),
                f.get_tensor(f"{name}_scale"),
                f.get_tensor(f"{name}_scale_2"),
            )
            actual = weight.dequantize()
            assert actual.dtype == torch.bfloat16
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_synthetic_checkpoint_loads_bit_exact(tiny_checkpoint):
    path, tensors = tiny_checkpoint
    model, config = load_dflash_modelopt(str(path), max_seq_len=256)
    assert config.target_layers == [1, 3]
    assert config.sliding_window_pattern == [True, False]
    # The checkpoint's context, as the GGUF draft config keeps it.
    assert config.max_seq_len == 4096
    # These DFlash2 drafters: no logit scale or softcap unless configured.
    assert (config.output_multiplier, config.final_logit_softcapping) == (1.0, None)
    assert (config.selector_top_k, config.conv_group_size) == (4, 16)
    quantized = [k for k in tensors if f"{k}_scale" in tensors]
    assert len(quantized) == 1 + 7 * 2
    check_loaded(model, path, quantized)
    params = dict(model.named_parameters())
    others = [k for k in tensors if not k.endswith(("_scale", "_scale_2"))]
    others = [k for k in others if k not in quantized]
    assert len(params) == len(quantized) + len(others)
    for name in others:
        fqn = f"{name}.weight" if name.endswith("codebook") else name
        assert params[fqn].dtype == torch.bfloat16
        assert torch.equal(params[fqn], tensors[name]), name


def test_scales_from_dflash_config_and_hf_quant_config_fallback(tmp_path):
    config = tiny_config(output_multiplier=0.5, final_logit_softcapping=30.0)
    quant = config.pop("quantization_config")
    write_modelopt_checkpoint(str(tmp_path), config)
    with open(tmp_path / "hf_quant_config.json", "w") as f:
        json.dump({"quantization": quant}, f)
    loaded = read_dflash_modelopt_config(str(tmp_path))
    assert (loaded.output_multiplier, loaded.final_logit_softcapping) == (0.5, 30.0)
    assert loaded.input_embedding_scale == 1.0


def test_sharded_checkpoint(tiny_checkpoint):
    path, tensors = tiny_checkpoint
    keys = sorted(tensors)
    shards = {"a.safetensors": keys[::2], "b.safetensors": keys[1::2]}
    for shard, names in shards.items():
        save_file({k: tensors[k] for k in names}, str(path / shard))
    index = {k: shard for shard, names in shards.items() for k in names}
    with open(path / "model.safetensors.index.json", "w") as f:
        json.dump({"weight_map": index}, f)
    os.rename(path / "model.safetensors", path / "unused.bin")
    model, _ = load_dflash_modelopt(str(path), max_seq_len=256)
    weight = dict(model.named_parameters())["layers.1.mlp.up_proj.weight"]
    expected = modelopt_dequant(
        tensors["layers.1.mlp.up_proj.weight"],
        tensors["layers.1.mlp.up_proj.weight_scale"],
        tensors["layers.1.mlp.up_proj.weight_scale_2"],
    )
    assert torch.equal(weight.dequantize(), expected)


def mutate(c, key, value):
    *parents, leaf = key.split(".")
    for parent in parents:
        c = c[parent]
    if value is KeyError:
        c.pop(leaf)
    else:
        c[leaf] = value


@pytest.mark.parametrize(
    "key,value",
    [
        ("is_causal", KeyError),
        ("is_causal", True),
        ("hidden_act", "gelu"),
        ("attention_bias", True),
        ("rope_scaling", {"rope_type": "yarn", "factor": 4.0}),
        ("rope_parameters.rope_type", "llama3"),
        ("rope_parameters.partial_rotary_factor", 0.5),
        ("rope_parameters.rope_theta", KeyError),
        ("layer_types", KeyError),
        ("layer_types", ["sliding_attention"]),
        ("layer_types", ["sliding_attention", "chunked_attention"]),
        ("use_sliding_window", KeyError),
        ("use_sliding_window", False),
        ("final_logit_softcapping", 30.0),
        ("logit_scale", 0.2),
        ("dflash_config.target_layer_ids", [-1, 0]),
        ("quantization_config.quant_algo", "NVFP4"),
        ("quantization_config.group_size", 32),
        ("quantization_config.kv_cache_quant_algo", "FP8"),
        ("quantization_config.quant_method", "awq"),
        ("quantization_config.exclude_modules", ["candidate_selector*"]),
        ("architectures", ["DFlashDraftModel"]),
    ],
)
def test_unsupported_config_is_refused(tiny_checkpoint, key, value):
    path, _ = tiny_checkpoint
    config = tiny_config()
    mutate(config, key, value)
    with open(path / "config.json", "w") as f:
        json.dump(config, f)
    with pytest.raises(ValueError):
        read_dflash_modelopt_config(str(path))


def drop(name):
    return lambda t: t.pop(name)


def add(name, value):
    return lambda t: t.__setitem__(name, value)


@pytest.mark.parametrize(
    "change,message",
    [
        (add("fc.input_scale", torch.tensor(0.1)), "W4A4"),
        (
            add("norm.weight_scale_2", torch.tensor(0.1)),
            "unexpected norm.weight_scale_2",
        ),
        (drop("layers.0.mlp.down_proj.weight_scale_2"), "missing"),
        (add("lm_head.weight", torch.zeros(300, 64).bfloat16()), "unexpected lm_head"),
        (add("embed_tokens.weight", torch.zeros(300, 64).bfloat16()), "unexpected"),
        (add("hidden_norm.weight", torch.zeros(64)), "expected ('BF16'"),
        (
            add("fc.weight_scale", torch.zeros(64, 4, dtype=torch.uint8)),
            "fc.weight_scale",
        ),
        (add("fc.weight", torch.zeros(64, 32, dtype=torch.uint8)), "fc.weight is"),
    ],
)
def test_unrecognized_or_incomplete_tensors_are_refused(
    tiny_checkpoint, change, message
):
    path, tensors = tiny_checkpoint
    change(tensors)
    save_file(tensors, str(path / "model.safetensors"))
    with pytest.raises(ValueError, match="Unrecognized or incomplete") as error:
        read_dflash_modelopt_config(str(path))
    assert message in str(error.value)


@pytest.mark.parametrize(
    "name,value",
    [
        ("layers.0.mlp.down_proj.weight_scale_2", torch.tensor(float("nan"))),
        ("fc.weight_scale_2", torch.tensor(0.0)),
        ("layers.1.self_attn.o_proj.weight_scale_2", torch.tensor(float("inf"))),
    ],
)
def test_non_finite_scales_are_refused(tiny_checkpoint, name, value):
    path, tensors = tiny_checkpoint
    tensors[name] = value
    save_file(tensors, str(path / "model.safetensors"))
    with pytest.raises(ValueError, match="non-finite or non-positive"):
        load_dflash_modelopt(str(path), max_seq_len=256)


def test_nan_block_scale_is_refused(tiny_checkpoint):
    path, tensors = tiny_checkpoint
    scale = tensors["fc.weight_scale"].view(torch.uint8).clone()
    scale[3, 1] = 0x7F
    tensors["fc.weight_scale"] = scale.view(torch.float8_e4m3fn)
    save_file(tensors, str(path / "model.safetensors"))
    with pytest.raises(ValueError, match="non-finite"):
        load_dflash_modelopt(str(path), max_seq_len=256)


def test_shared_scales(tiny_checkpoint):
    path, tensors = tiny_checkpoint
    # A (1,) scale equal to its group's () scale is the same scale.
    tensors["layers.0.self_attn.k_proj.weight_scale_2"] = (
        tensors["layers.0.self_attn.q_proj.weight_scale_2"].reshape(1).clone()
    )
    save_file(tensors, str(path / "model.safetensors"))
    load_dflash_modelopt(str(path), max_seq_len=256)
    tensors["layers.0.mlp.up_proj.weight_scale_2"] = torch.tensor(0.5)
    save_file(tensors, str(path / "model.safetensors"))
    with pytest.raises(ValueError, match="weight_scale_2 differs"):
        load_dflash_modelopt(str(path), max_seq_len=256)


def test_cuda_backend_only(tiny_checkpoint):
    path, _ = tiny_checkpoint
    with pytest.raises(ValueError, match="CUDA"):
        load_dflash_modelopt(str(path), backend="mlx")


def test_cuda_packing_keeps_bf16_activations(tiny_checkpoint):
    """The CUDA draft path packs every draft linear as a BF16-activation
    NVFP4 weight; marking the target's activation dtypes leaves them so."""
    from executorch.backends.cuda.nvfp4_tensor import CudaNVFP4Tensor
    from executorch.examples.models.gemma4_31b.cuda_packers import (
        convert_quantized_tensors_for_cuda,
    )
    from executorch.examples.models.muse_glimmer.source_transformations.nvfp4_attn_act import (
        mark_nvfp4_act_dtypes,
    )

    path, _ = tiny_checkpoint
    draft, _ = load_dflash_modelopt(str(path), max_seq_len=256)
    reference = {
        n: p.dequantize() for n, p in draft.named_parameters() if hasattr(p, "qdata")
    }
    convert_quantized_tensors_for_cuda(draft)
    attn, mlp = torch.nn.Module(), torch.nn.Module()
    attn.q_proj = torch.nn.Linear(64, 64, bias=False)
    attn.q_proj.weight = torch.nn.Parameter(
        CudaNVFP4Tensor(
            torch.zeros(64, 32, dtype=torch.uint8),
            torch.full((64, 4), 56, dtype=torch.uint8),
            torch.tensor([0.5]),
        ),
        requires_grad=False,
    )
    target = types.SimpleNamespace(
        layers=[types.SimpleNamespace(self_attn=attn, mlp=mlp)],
        lm_head=torch.nn.Linear(64, 8, bias=False),
    )
    mark_nvfp4_act_dtypes(target, "mxfp8_prefill")
    assert attn.q_proj.weight.act_dtype == "mxfp8_prefill"
    weights = {
        n: p for n, p in draft.named_parameters() if isinstance(p, CudaNVFP4Tensor)
    }
    assert weights.keys() == reference.keys()
    for name, weight in weights.items():
        assert weight.act_dtype == "bf16", name
        assert torch.equal(weight.dequantize(torch.bfloat16), reference[name]), name


REAL = os.environ.get("ET_DFLASH_MODELOPT_DIR")


@pytest.mark.skipif(not REAL, reason="ET_DFLASH_MODELOPT_DIR is not set")
def test_real_checkpoint():
    config = read_dflash_modelopt_config(REAL)
    assert config.output_multiplier == 1.0
    assert config.final_logit_softcapping is None
    assert config.target_layers == [2, 14, 26, 38, 50]
    assert (config.dim, config.n_layers, config.block_size) == (6656, 5, 16)
    assert (config.mask_token_id, config.sliding_window) == (201818, 2048)
    assert config.sliding_window_pattern == [True] * 5
    with safe_open(os.path.join(REAL, "model.safetensors"), "pt") as f:
        keys = set(f.keys())
    assert len(keys) == 153
    model, _ = load_dflash_modelopt(REAL)
    params = dict(model.named_parameters())
    weights = {k.removesuffix("_scale_2") for k in keys if k.endswith("_scale_2")}
    assert len(weights) == 36
    others = keys - weights - {f"{k}_scale" for k in weights}
    others -= {f"{k}_scale_2" for k in weights}
    assert len(params) == len(weights) + len(others) == 81
    check_loaded(
        model,
        REAL,
        [
            "fc.weight",
            "layers.0.self_attn.k_proj.weight",
            "layers.2.mlp.down_proj.weight",
            "layers.4.mlp.up_proj.weight",
        ],
    )
