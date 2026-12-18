# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Load a GGUF, MLX-affine or ModelOpt NVFP4 DFlash draft checkpoint.

Token embeddings and the output head are shared with the target model at
export time.
"""

from __future__ import annotations

from typing import Optional, TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from executorch.examples.models.muse_glimmer.model.dflash_model import DFlashConfig

# GGUF pattern → model FQN pattern. ``{}`` is the layer index.
_KEY_MAP = {
    "fc.weight": "fc.weight",
    "selector_hidden.weight": "candidate_selector.hidden_projection.weight",
    "selector_predecessor.weight": "candidate_selector.predecessor_codebook.weight",
    "selector_successor.weight": "candidate_selector.successor_codebook.weight",
    "blk.{}.attn_conv_base": "layers.{}.attention_conv.base_kernel",
    "blk.{}.attn_conv_proj.weight": "layers.{}.attention_conv.kernel_projection.weight",
    "blk.{}.ffn_conv_base": "layers.{}.mlp_conv.base_kernel",
    "blk.{}.ffn_conv_proj.weight": "layers.{}.mlp_conv.kernel_projection.weight",
    "enc.output_norm.weight": "hidden_norm.weight",
    "output_norm.weight": "norm.weight",
    "blk.{}.attn_q.weight": "layers.{}.self_attn.q_proj.weight",
    "blk.{}.attn_k.weight": "layers.{}.self_attn.k_proj.weight",
    "blk.{}.attn_v.weight": "layers.{}.self_attn.v_proj.weight",
    "blk.{}.attn_output.weight": "layers.{}.self_attn.o_proj.weight",
    "blk.{}.attn_norm.weight": "layers.{}.input_layernorm.weight",
    "blk.{}.ffn_norm.weight": "layers.{}.post_attention_layernorm.weight",
    "blk.{}.attn_q_norm.weight": "layers.{}.self_attn.q_norm.weight",
    "blk.{}.attn_k_norm.weight": "layers.{}.self_attn.k_norm.weight",
    "blk.{}.ffn_gate.weight": "layers.{}.mlp.gate_proj.weight",
    "blk.{}.ffn_up.weight": "layers.{}.mlp.up_proj.weight",
    "blk.{}.ffn_down.weight": "layers.{}.mlp.down_proj.weight",
}

_IGNORED_KEYS = {
    "rope_freqs.weight",
}


def dflash_gguf_to_model_key(gguf_key: str) -> Optional[str]:
    """Map a DFlash GGUF tensor name to a model FQN, or ``None`` to skip."""
    if gguf_key in _IGNORED_KEYS:
        return None

    for gguf_pat, model_pat in _KEY_MAP.items():
        if "{}" not in gguf_pat:
            if gguf_key == gguf_pat:
                return model_pat
            continue
        prefix, suffix = gguf_pat.split("{}")
        if gguf_key.startswith(prefix) and gguf_key.endswith(suffix):
            layer_str = gguf_key[len(prefix) : len(gguf_key) - len(suffix)]
            if layer_str.isdigit():
                return model_pat.replace("{}", layer_str)

    return None


def _validate_no_meta(model: nn.Module) -> None:
    """Ensure all parameters have been loaded."""
    for fqn, p in model.named_parameters():
        if p.device.type == "meta":
            raise RuntimeError(
                f"Weight '{fqn}' not found in the DFlash checkpoint "
                f"(model/checkpoint version mismatch?)"
            )
    for p in model.parameters():
        p.requires_grad_(False)


def read_dflash_gguf_config(gguf_path: str) -> DFlashConfig:
    """Read and validate draft metadata without loading checkpoint weights."""
    from executorch.examples.models.muse_glimmer.model.dflash_model import DFlashConfig
    from gguf import GGUFReader

    reader = GGUFReader(gguf_path)
    metadata = {
        key: field.contents()
        for key, field in reader.fields.items()
        if key.startswith("dflash.") or key == "tokenizer.ggml.mask_token_id"
    }
    config = DFlashConfig.from_gguf_metadata(metadata)
    if config.selector_top_k:
        unknown = [
            tensor.name
            for tensor in reader.tensors
            if tensor.name not in _IGNORED_KEYS
            and dflash_gguf_to_model_key(tensor.name) is None
        ]
        if unknown:
            raise ValueError(f"Unrecognized DFlash2 GGUF tensors: {unknown}")

    return config


def load_dflash_gguf(
    gguf_path: str,
    backend: str = "mlx",
    max_seq_len: int = 131072,
    activation_dtype: torch.dtype = torch.bfloat16,
) -> tuple:
    """Load a DFlash draft GGUF, remap keys, and return (model, config).

    Streams weights through ``load_checkpoint`` with a DFlash key remap. The
    caller applies backend-specific packing after loading. ``max_seq_len`` sizes
    runtime buffers; the config retains the checkpoint's context capacity.

    Returns ``(model, config)`` where config is a ``DFlashConfig``.
    """
    from executorch.examples.models.muse_glimmer.model.dflash_model import (
        DFlashDraftModel,
    )
    from executorch.extension.llm.export.load import load_checkpoint
    from executorch.extension.llm.export.quant import to_default

    config = read_dflash_gguf_config(gguf_path)

    print(
        f"DFlash config: {config.n_layers} layers, dim={config.dim}, "
        f"block_size={config.block_size}, target_layers={config.target_layers}"
    )

    print("Building draft model on meta device...")
    with torch.device("meta"):
        model = DFlashDraftModel(config, max_context_length=max_seq_len)

    expected_shapes = {name: value.shape for name, value in model.named_parameters()}

    def convert_weight(name, value):
        if config.selector_top_k and value.shape != expected_shapes[name]:
            raise ValueError(
                f"DFlash2 tensor {name} has shape {value.shape}, expected {expected_shapes[name]}"
            )
        return to_default(name, value)

    print(f"Loading DFlash draft from {gguf_path}...")
    load_checkpoint(
        gguf_path,
        model,
        key_map=dflash_gguf_to_model_key,
        convert=convert_weight,
        dtype=activation_dtype,
    )
    _validate_no_meta(model)
    model.eval()

    print(f"Loaded DFlash draft: {config.n_layers} layers, dim={config.dim}")
    return model, config


def read_dflash_mlx_config(mlx_dir: str, max_seq_len: int = 131072) -> DFlashConfig:
    """Read and validate an MLX draft config without loading weights."""
    import json
    import os

    from executorch.examples.models.muse_glimmer.model.dflash_model import DFlashConfig

    with open(os.path.join(mlx_dir, "config.json"), "r") as f:
        c = json.load(f)
    if "DFlash2DraftModel" in (c.get("architectures") or []) or any(
        metadata.get(key)
        for metadata in (c, c.get("dflash_config") or {})
        for key in (
            "conv_kernel_size",
            "conv_group_size",
            "selector_rank",
            "selector_top_k",
        )
    ):
        raise ValueError(
            "DFlash2 requires --draft-gguf; --draft-mlx supports original DFlash"
        )
    layer_types = c.get("layer_types", [])
    return DFlashConfig(
        dim=c["hidden_size"],
        n_layers=c["num_hidden_layers"],
        n_heads=c["num_attention_heads"],
        n_kv_heads=c["num_key_value_heads"],
        head_dim=c["head_dim"],
        ffn_dim=c["intermediate_size"],
        vocab_size=c["vocab_size"],
        block_size=c["block_size"],
        target_layers=c["target_layer_ids"],
        rope_theta=c["rope_theta"],
        norm_eps=c["rms_norm_eps"],
        mask_token_id=c["mask_token_id"],
        max_seq_len=max_seq_len,
        sliding_window=c.get("sliding_window"),
        sliding_window_pattern=(
            [lt == "sliding_attention" for lt in layer_types] if layer_types else None
        ),
    )


def load_dflash_mlx(
    mlx_dir: str,
    backend: str = "mlx",
    max_seq_len: int = 131072,
    activation_dtype: torch.dtype = torch.bfloat16,
) -> tuple:
    """Load an MLX affine-quantized DFlash draft (e.g. dflash-3l_wind2048-mlx-q5).

    The MLX draft's tensor names already match the ``DFlashDraftModel`` FQNs
    (``fc``, ``hidden_norm``, ``norm``, per-layer ``self_attn`` / ``mlp`` /
    layernorms / ``q_norm`` / ``k_norm``), so no key remap is needed:
    ``iter_checkpoint`` auto-detects the MLX layout, ``_iter_mlx`` rebuilds each
    ``(weight, scales, biases)`` triplet as a torchao intx tensor, and the draft
    is already quantized. ``DFlashConfig`` is built
    from the checkpoint's HF-style ``config.json``. Returns ``(model, config)``.
    """
    from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import (
        _iter_mlx,
    )
    from executorch.examples.models.muse_glimmer.model.dflash_model import (
        DFlashDraftModel,
    )
    from executorch.extension.llm.export.load import load_checkpoint
    from executorch.extension.llm.export.quant import to_default

    config = read_dflash_mlx_config(mlx_dir, max_seq_len)

    print("Building DFlash draft model on meta device...")
    with torch.device("meta"):
        model = DFlashDraftModel(config)

    print(f"Loading MLX DFlash draft from {mlx_dir}...")
    load_checkpoint(
        mlx_dir, model, raw_iter=_iter_mlx, convert=to_default, dtype=activation_dtype
    )
    _validate_no_meta(model)
    model.eval()

    print(f"Loaded DFlash draft: {config.n_layers} layers, dim={config.dim}")
    return model, config


# ModelOpt names whose model FQN differs; every other name is the model FQN.
_MODELOPT_KEY_MAP = {
    "candidate_selector.predecessor_codebook": "candidate_selector.predecessor_codebook.weight",
    "candidate_selector.successor_codebook": "candidate_selector.successor_codebook.weight",
}
_MODELOPT_NAMES = {fqn: name for name, fqn in _MODELOPT_KEY_MAP.items()}
# Projections packed with one shared ``weight_scale_2``.
_MODELOPT_SHARED_SCALES = (
    ("self_attn", ("q_proj", "k_proj", "v_proj")),
    ("mlp", ("gate_proj", "up_proj")),
)
# DFlashConfig fields a ModelOpt ``dflash_config`` may set.
_MODELOPT_SCALES = (
    "input_embedding_scale",
    "output_multiplier",
    "final_logit_softcapping",
)
# Top-level HF config semantics the draft does not implement.
_MODELOPT_UNSUPPORTED = (
    "attn_logit_softcapping",
    "final_logit_softcapping",
    "logit_scale",
    "logits_scaling",
    "embedding_multiplier",
    "embedding_scale",
)


def _read_modelopt_json(modelopt_dir: str) -> tuple[dict, dict]:
    """``config.json`` and the quantization config: ``quantization_config``,
    else ``hf_quant_config.json``'s, which must agree when both exist."""
    import json
    import os

    with open(os.path.join(modelopt_dir, "config.json"), "r") as f:
        c = json.load(f)
    quant = c.get("quantization_config")
    if quant is not None and quant.get("quant_method") != "modelopt":
        raise ValueError(f"--draft-modelopt expects quant_method modelopt, got {quant}")
    hf_path = os.path.join(modelopt_dir, "hf_quant_config.json")
    if os.path.exists(hf_path):
        with open(hf_path, "r") as f:
            hf_quant = json.load(f)["quantization"]
        if quant is None:
            quant = hf_quant
        elif any(
            hf_quant.get(key) != quant.get(key)
            for key in ("quant_algo", "group_size", "kv_cache_quant_algo")
        ):
            raise ValueError(
                f"config.json quantization_config {quant} and hf_quant_config.json "
                f"{hf_quant} disagree"
            )
    quant = quant or {}
    if (quant.get("quant_algo"), quant.get("group_size")) != ("W4A16_NVFP4", 16) or (
        quant.get("kv_cache_quant_algo") is not None
    ):
        raise ValueError(
            "--draft-modelopt expects a ModelOpt W4A16_NVFP4 checkpoint with "
            f"group_size 16 and no KV cache quantization, got {quant}"
        )
    return c, quant


def _modelopt_attention(c: dict) -> dict:
    """``DFlashConfig`` RoPE and sliding-window fields of HF config ``c``,
    refusing what the draft does not implement."""
    if c.get("is_causal", True) is not False:
        raise ValueError("ModelOpt DFlash2 configs must set is_causal: false")
    if c.get("hidden_act", "silu") != "silu" or c.get("attention_bias", False):
        raise ValueError("DFlash2 drafts take SiLU MLPs and bias-free attention")
    rope = c.get("rope_parameters") or {}
    rope_theta = c.get("rope_theta", rope.get("rope_theta"))
    if (
        c.get("rope_scaling")
        or rope.get("rope_type", "default") != "default"
        or rope.get("partial_rotary_factor", c.get("partial_rotary_factor", 1.0)) != 1.0
        or rope_theta is None
    ):
        raise ValueError(
            f"DFlash2 drafts take default full RoPE with a rope_theta: {c}"
        )
    layer_types = c.get("layer_types")
    if (
        not isinstance(layer_types, list)
        or len(layer_types) != c["num_hidden_layers"]
        or set(layer_types) - {"sliding_attention", "full_attention"}
        or not isinstance(c.get("use_sliding_window"), bool)
        or c["use_sliding_window"] != ("sliding_attention" in layer_types)
        or (c["use_sliding_window"] and not c.get("sliding_window"))
    ):
        raise ValueError(
            "ModelOpt DFlash2 configs need layer_types (one sliding_attention or "
            "full_attention per layer) matching use_sliding_window and sliding_window"
        )
    return {
        "rope_theta": rope_theta,
        "sliding_window": c["sliding_window"] if c["use_sliding_window"] else None,
        "sliding_window_pattern": (
            [t == "sliding_attention" for t in layer_types]
            if c["use_sliding_window"]
            else None
        ),
    }


def read_dflash_modelopt_config(
    modelopt_dir: str, max_seq_len: int | None = None
) -> DFlashConfig:
    """Read and validate a ModelOpt DFlash2 draft's HF ``config.json`` and
    tensor names, shapes and dtypes without loading weights.

    The logit scale and softcap the selector scores with come from
    ``dflash_config`` (``output_multiplier``, ``final_logit_softcapping``)
    when given, else 1.0 and none: these DFlash2 drafters use neither,
    whatever the target's. ``max_seq_len`` defaults to the checkpoint's
    context, as the GGUF draft config keeps its own.

    HF ``target_layer_ids`` name the decoder layer whose *output* is tapped
    (``hidden_states[i + 1]``); ``DFlashConfig.target_layers`` name the layer
    whose *input* is tapped, as the GGUF ``dflash.target_layers`` do, so each
    ID shifts by one.
    """
    from executorch.examples.models.muse_glimmer.model.dflash_model import DFlashConfig

    c, quant = _read_modelopt_json(modelopt_dir)
    if "DFlash2DraftModel" not in (c.get("architectures") or []):
        raise ValueError("--draft-modelopt supports DFlash2 drafts only")
    unsupported = [key for key in _MODELOPT_UNSUPPORTED if c.get(key) is not None]
    if unsupported:
        raise ValueError(f"Unsupported ModelOpt DFlash2 config keys: {unsupported}")
    d = c["dflash_config"]
    target_layers = d["target_layer_ids"]
    if not all(type(i) is int and i >= 0 for i in target_layers):
        raise ValueError(f"target_layer_ids must be layer indices, got {target_layers}")
    config = DFlashConfig(
        dim=c["hidden_size"],
        n_layers=c["num_hidden_layers"],
        n_heads=c["num_attention_heads"],
        n_kv_heads=c["num_key_value_heads"],
        head_dim=c["head_dim"],
        ffn_dim=c["intermediate_size"],
        vocab_size=c["vocab_size"],
        block_size=d["block_size"],
        target_layers=[i + 1 for i in target_layers],
        norm_eps=c["rms_norm_eps"],
        mask_token_id=d["mask_token_id"],
        max_seq_len=max_seq_len or c["max_position_embeddings"],
        conv_kernel_size=d["conv_kernel_size"],
        conv_group_size=d["conv_group_size"],
        selector_rank=d["selector_rank"],
        selector_top_k=d["selector_top_k"],
        **_modelopt_attention(c),
        # Absent scales keep DFlashConfig's 1.0 / no softcap, never the target's.
        **{key: d[key] for key in _MODELOPT_SCALES if d.get(key) is not None},
    )
    _check_modelopt_tensors(modelopt_dir, config, quant.get("exclude_modules"))
    return config


def _check_modelopt_tensors(modelopt_dir, config, exclude_modules) -> None:
    """Refuse a checkpoint whose tensors are not exactly the draft's: each
    quantized linear's ``weight`` (uint8 ``[N, K / 2]``), ``weight_scale``
    (E4M3 ``[N, K / 16]``) and scalar FP32 ``weight_scale_2``, and every other
    parameter in BF16, with ``exclude_modules`` naming exactly the unquantized
    linears."""
    import fnmatch

    from executorch.examples.models.muse_glimmer.model.dflash_model import (
        DFlashDraftModel,
    )
    from executorch.extension.llm.export.load import _resolve_shard_paths
    from safetensors import safe_open

    with torch.device("meta"):
        model = DFlashDraftModel(config, max_context_length=1)
    linears = {n for n, m in model.named_modules() if isinstance(m, nn.Linear)}
    quantized = {
        n
        for n in linears
        if not n.startswith("candidate_selector.") and "_conv." not in n
    }
    expected = {}
    for fqn, p in model.named_parameters():
        module = fqn.rsplit(".", 1)[0]
        if module not in quantized:
            expected[_MODELOPT_NAMES.get(fqn, fqn)] = ("BF16", tuple(p.shape))
            continue
        n, k = p.shape
        if k % 16:
            raise ValueError(
                f"{module} has K={k}, not a multiple of the NVFP4 group 16"
            )
        expected[fqn] = ("U8", (n, k // 2))
        expected[f"{fqn}_scale"] = ("F8_E4M3", (n, k // 16))
        expected[f"{fqn}_scale_2"] = ("F32", ())
    found = {}
    for path in _resolve_shard_paths(modelopt_dir):
        with safe_open(path, framework="pt", device="cpu") as f:
            for key in f.keys():
                tensor = f.get_slice(key)
                shape = tuple(tensor.get_shape())
                found[key] = (tensor.get_dtype(), () if shape == (1,) else shape)
    problems = [
        f"W4A4 activation scale {k}" for k in found if k.endswith("input_scale")
    ]
    problems += [f"unexpected {k}" for k in sorted(found.keys() - expected.keys())]
    problems += [f"missing {k}" for k in sorted(expected.keys() - found.keys())]
    problems += [
        f"{k} is {found[k]}, expected {expected[k]}"
        for k in sorted(found.keys() & expected.keys())
        if found[k] != expected[k]
    ]
    if exclude_modules is not None:
        excluded = {
            n for n in linears if any(fnmatch.fnmatch(n, p) for p in exclude_modules)
        }
        if excluded != linears - quantized:
            problems.append(
                f"exclude_modules {exclude_modules} must match exactly the BF16 "
                f"linears {sorted(linears - quantized)}"
            )
    if problems:
        raise ValueError(
            f"Unrecognized or incomplete ModelOpt DFlash2 tensors: {problems}"
        )


def _iter_modelopt_nvfp4(modelopt_dir: str):
    """Yield ``(name, tensor)``: each ``weight`` / ``weight_scale`` /
    ``weight_scale_2`` triple as one ``ExportableNVFP4Tensor`` named
    ``weight``, and the other (BF16) tensors as stored. Names, shapes and
    dtypes are checked by ``read_dflash_modelopt_config``.

    ModelOpt packs the even column in the low nibble, as torchao's
    ``unpack_uint4`` reads it, and decodes ``e2m1 * (weight_scale *
    weight_scale_2)``, which is ``per_tensor_scale = weight_scale_2`` with no
    ``global_scale``.
    """
    import contextlib

    from executorch.extension.llm.export.load import _resolve_shard_paths
    from executorch.extension.llm.export.nvfp4 import ExportableNVFP4Tensor
    from safetensors import safe_open

    with contextlib.ExitStack() as stack:
        handles = {}
        for path in _resolve_shard_paths(modelopt_dir):
            f = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
            handles.update({key: f for key in f.keys()})
        shared = {}
        for key in sorted(handles):
            if key.endswith((".weight_scale", ".weight_scale_2")):
                continue
            if f"{key}_scale" not in handles:
                yield key, handles[key].get_tensor(key)
                continue
            scale = handles[f"{key}_scale"].get_tensor(f"{key}_scale").view(torch.uint8)
            scale_2 = handles[f"{key}_scale_2"].get_tensor(f"{key}_scale_2").reshape(())
            if ((scale & 0x7F) == 0x7F).any() or not (
                torch.isfinite(scale_2) and scale_2 > 0
            ):
                raise ValueError(f"{key} has a non-finite or non-positive NVFP4 scale")
            # Integrity check of the packer's fused global scales; the draft
            # does not fuse the projections.
            parts = key.split(".")
            for module, projections in _MODELOPT_SHARED_SCALES:
                if (
                    len(parts) == 5
                    and (parts[0], parts[2], parts[4]) == ("layers", module, "weight")
                    and parts[3] in projections
                ):
                    group = shared.setdefault((parts[1], module), scale_2)
                    if not torch.equal(group, scale_2):
                        raise ValueError(
                            f"{key}: weight_scale_2 differs within the fused "
                            f"layers.{parts[1]}.{module} projections"
                        )
            yield key, ExportableNVFP4Tensor(
                handles[key].get_tensor(key).view(torch.uint32),
                scale,
                scale_2,
                block_size=16,
                orig_dtype=torch.bfloat16,
            )


def load_dflash_modelopt(
    modelopt_dir: str,
    backend: str = "cuda",
    max_seq_len: int = 131072,
    activation_dtype: torch.dtype = torch.bfloat16,
) -> tuple:
    """Load a ModelOpt ``W4A16_NVFP4`` DFlash2 draft (HF ``config.json`` and
    safetensors) for the CUDA backend and return ``(model, config)``.

    ``max_seq_len`` sizes runtime buffers; the config keeps the checkpoint's
    context, as ``load_dflash_gguf``'s does.

    Its quantized linears become ``ExportableNVFP4Tensor`` weights with BF16
    activations (weight-only); the selector, convolutions and norms load as
    BF16. The checkpoint has no embedding or LM head: the draft uses the
    target's.
    """
    from executorch.examples.models.muse_glimmer.model.dflash_model import (
        DFlashDraftModel,
    )
    from executorch.extension.llm.export.load import load_checkpoint
    from executorch.extension.llm.export.quant.convert import identity

    if backend != "cuda":
        raise ValueError("ModelOpt NVFP4 DFlash2 drafts export for the CUDA backend")
    config = read_dflash_modelopt_config(modelopt_dir)
    print(
        f"DFlash config: {config.n_layers} layers, dim={config.dim}, "
        f"block_size={config.block_size}, target_layers={config.target_layers}"
    )
    with torch.device("meta"):
        model = DFlashDraftModel(config, max_context_length=max_seq_len)
    print(f"Loading ModelOpt NVFP4 DFlash draft from {modelopt_dir}...")
    load_checkpoint(
        modelopt_dir,
        model,
        key_map=lambda name: _MODELOPT_KEY_MAP.get(name, name),
        convert=identity,
        dtype=activation_dtype,
        raw_iter=_iter_modelopt_nvfp4,
    )
    _validate_no_meta(model)
    model.eval()
    print(f"Loaded DFlash draft: {config.n_layers} layers, dim={config.dim}")
    return model, config
