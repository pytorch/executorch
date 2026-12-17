# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""ModelOpt W4A16 NVFP4 DFlash2 draft loading.

Set ``ET_DFLASH_MODELOPT_DIR`` to a real checkpoint directory to also check
it; otherwise only the synthetic checkpoint runs.
"""

import json
import os

import pytest
import torch
from executorch.examples.models.muse_glimmer.loaders.dflash_loader import (
    load_dflash_modelopt,
    read_dflash_modelopt_config,
)
from safetensors import safe_open
from safetensors.torch import save_file

E2M1 = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    + [-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
)
QUANTIZED = ("fc", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj")
QUANTIZED += ("down_proj",)


def modelopt_dequant(packed, weight_scale, weight_scale_2):
    """The checkpoint packer's own ``dequant_nvfp4_to_bf16``."""
    n, half_k = packed.shape
    codes = torch.stack([packed & 0x0F, packed >> 4], dim=-1).view(n, 2 * half_k)
    values = E2M1[codes.long()].view(n, -1, 16)
    scale = (weight_scale.float() * weight_scale_2.float()).unsqueeze(-1)
    return (values * scale).view(n, 2 * half_k).to(torch.bfloat16)


def tiny_config():
    return {
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": 64,
        "intermediate_size": 96,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "rms_norm_eps": 1e-5,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "vocab_size": 300,
        "max_position_embeddings": 4096,
        "is_causal": False,
        "dflash_config": {
            "block_size": 4,
            "mask_token_id": 299,
            "target_layer_ids": [0, 2],
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 8,
            "selector_top_k": 4,
        },
        "sliding_window": 32,
        "use_sliding_window": True,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "W4A16_NVFP4",
            "group_size": 16,
        },
    }


@pytest.fixture
def tiny_checkpoint(tmp_path):
    from executorch.examples.models.muse_glimmer.model.dflash_model import (
        DFlashDraftModel,
    )

    config = tiny_config()
    (tmp_path / "config.json").write_text(json.dumps(config))
    with torch.device("meta"):
        model = DFlashDraftModel(read_dflash_modelopt_config(str(tmp_path)))
    generator = torch.Generator().manual_seed(2026)
    tensors, shared = {}, {}
    for fqn, p in model.named_parameters():
        name = fqn.removesuffix(".weight") if "codebook" in fqn else fqn
        module = fqn.split(".")[-2]
        if module not in QUANTIZED:
            tensors[name] = torch.randn(p.shape, generator=generator).bfloat16()
            continue
        n, k = p.shape
        tensors[name] = torch.randint(
            0, 256, (n, k // 2), dtype=torch.uint8, generator=generator
        )
        # Random finite E4M3 bytes, zero and subnormal blocks included.
        tensors[f"{name}_scale"] = torch.randint(
            0, 0x7F, (n, k // 16), dtype=torch.uint8, generator=generator
        ).view(torch.float8_e4m3fn)
        group = fqn.split(".")[1] + {"k": "q", "v": "q", "u": "g"}.get(
            module[0], module[0]
        )
        tensors[f"{name}_scale_2"] = shared.setdefault(
            group, torch.rand((), generator=generator) / 2688
        ).clone()
    save_file(tensors, str(tmp_path / "model.safetensors"))
    return tmp_path, tensors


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
    assert config.sliding_window_pattern == [True, True]
    assert (config.selector_top_k, config.conv_group_size) == (4, 16)
    quantized = [k for k in tensors if f"{k}_scale" in tensors]
    assert len(quantized) == 1 + 7 * 2
    check_loaded(model, path, quantized)
    params = dict(model.named_parameters())
    codebook = "candidate_selector.successor_codebook"
    assert torch.equal(params[f"{codebook}.weight"], tensors[codebook])


def test_unshared_fused_scale_is_refused(tiny_checkpoint):
    path, tensors = tiny_checkpoint
    tensors["layers.0.mlp.up_proj.weight_scale_2"] = torch.tensor(0.5)
    save_file(tensors, str(path / "model.safetensors"))
    with pytest.raises(ValueError, match="weight_scale_2 differs"):
        load_dflash_modelopt(str(path), max_seq_len=256)


REAL = os.environ.get("ET_DFLASH_MODELOPT_DIR")


@pytest.mark.skipif(not REAL, reason="ET_DFLASH_MODELOPT_DIR is not set")
def test_real_checkpoint():
    config = read_dflash_modelopt_config(REAL)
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
