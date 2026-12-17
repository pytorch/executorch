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
                f"Weight '{fqn}' not found in DFlash GGUF file "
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
# Projections packed with one shared ``weight_scale_2``.
_MODELOPT_SHARED_SCALES = (
    ("self_attn", ("q_proj", "k_proj", "v_proj")),
    ("mlp", ("gate_proj", "up_proj")),
)


def _read_modelopt_json(modelopt_dir: str) -> dict:
    import json
    import os

    with open(os.path.join(modelopt_dir, "config.json"), "r") as f:
        c = json.load(f)
    quant = c.get("quantization_config") or {}
    if quant.get("quant_method") != "modelopt" or (
        quant.get("quant_algo"),
        quant.get("group_size"),
    ) != ("W4A16_NVFP4", 16):
        raise ValueError(
            "--draft-modelopt expects a ModelOpt W4A16_NVFP4 checkpoint with "
            f"group_size 16, got quantization_config {quant}"
        )
    return c


def read_dflash_modelopt_config(
    modelopt_dir: str, max_seq_len: int | None = None
) -> DFlashConfig:
    """Read a ModelOpt DFlash2 draft's HF ``config.json`` without loading weights.

    HF ``target_layer_ids`` name the decoder layer whose *output* is tapped
    (``hidden_states[i + 1]``); ``DFlashConfig.target_layers`` name the layer
    whose *input* is tapped, as the GGUF ``dflash.target_layers`` do, so each
    ID shifts by one.
    """
    from executorch.examples.models.muse_glimmer.model.dflash_model import DFlashConfig

    c = _read_modelopt_json(modelopt_dir)
    if "DFlash2DraftModel" not in (c.get("architectures") or []):
        raise ValueError("--draft-modelopt supports DFlash2 drafts only")
    if c.get("is_causal", False):
        raise ValueError("Causal DFlash attention is unsupported")
    d = c["dflash_config"]
    layer_types = c.get("layer_types") or []
    if any(t not in ("sliding_attention", "full_attention") for t in layer_types):
        raise ValueError(f"Unsupported DFlash2 layer types: {layer_types}")
    rope = c.get("rope_parameters") or {}
    if rope.get("rope_type", "default") != "default":
        raise ValueError(f"Unsupported DFlash2 RoPE: {rope}")
    return DFlashConfig(
        dim=c["hidden_size"],
        n_layers=c["num_hidden_layers"],
        n_heads=c["num_attention_heads"],
        n_kv_heads=c["num_key_value_heads"],
        head_dim=c["head_dim"],
        ffn_dim=c["intermediate_size"],
        vocab_size=c["vocab_size"],
        block_size=d["block_size"],
        target_layers=[i + 1 for i in d["target_layer_ids"]],
        rope_theta=c.get("rope_theta", rope.get("rope_theta")),
        norm_eps=c["rms_norm_eps"],
        mask_token_id=d["mask_token_id"],
        max_seq_len=max_seq_len or c["max_position_embeddings"],
        sliding_window=c.get("sliding_window") if c.get("use_sliding_window") else None,
        sliding_window_pattern=(
            [t == "sliding_attention" for t in layer_types]
            if layer_types and c.get("use_sliding_window")
            else None
        ),
        conv_kernel_size=d["conv_kernel_size"],
        conv_group_size=d["conv_group_size"],
        selector_rank=d["selector_rank"],
        selector_top_k=d["selector_top_k"],
    )


def _iter_modelopt_nvfp4(modelopt_dir: str):
    """Yield ``(name, tensor)``: each ``weight`` / ``weight_scale`` /
    ``weight_scale_2`` triple as one ``ExportableNVFP4Tensor`` named
    ``weight``, and the other (BF16) tensors as stored.

    ModelOpt packs the even column in the low nibble, as torchao's
    ``unpack_uint4`` reads it, and decodes ``e2m1 * (weight_scale *
    weight_scale_2)``, which is ``per_tensor_scale = weight_scale_2`` with no
    ``global_scale``.
    """
    import os

    from executorch.extension.llm.export.nvfp4 import ExportableNVFP4Tensor
    from safetensors import safe_open

    with safe_open(
        os.path.join(modelopt_dir, "model.safetensors"), framework="pt", device="cpu"
    ) as f:
        keys = set(f.keys())
        shared = {}
        for key in sorted(keys):
            if key.endswith((".weight_scale", ".weight_scale_2")):
                continue
            if f"{key}_scale" not in keys:
                yield key, f.get_tensor(key)
                continue
            qdata = f.get_tensor(key)
            scale = f.get_tensor(f"{key}_scale")
            scale_2 = f.get_tensor(f"{key}_scale_2")
            if (
                qdata.dtype != torch.uint8
                or scale.dtype != torch.float8_e4m3fn
                or scale_2.dtype != torch.float32
                or scale_2.numel() != 1
                or scale.shape != (qdata.shape[0], qdata.shape[1] // 8)
            ):
                raise ValueError(f"{key} is not a ModelOpt NVFP4 (group 16) weight")
            parts = key.split(".")
            for module, projections in _MODELOPT_SHARED_SCALES:
                if len(parts) == 5 and parts[2] == module and parts[3] in projections:
                    group = shared.setdefault((parts[1], module), scale_2)
                    if not torch.equal(group, scale_2):
                        raise ValueError(
                            f"{key}: weight_scale_2 differs within the fused "
                            f"layers.{parts[1]}.{module} projections"
                        )
            yield key, ExportableNVFP4Tensor(
                qdata.view(torch.uint32),
                scale.view(torch.uint8),
                scale_2.reshape(()),
                block_size=16,
                orig_dtype=torch.bfloat16,
            )


def load_dflash_modelopt(
    modelopt_dir: str,
    backend: str = "cuda",
    max_seq_len: int = 131072,
    activation_dtype: torch.dtype = torch.bfloat16,
) -> tuple:
    """Load a ModelOpt ``W4A16_NVFP4`` DFlash2 draft (HF ``config.json`` +
    ``model.safetensors``) and return ``(model, config)``.

    Its quantized linears become ``ExportableNVFP4Tensor`` weights with BF16
    activations (weight-only); the selector, convolutions and norms load as
    BF16. The checkpoint has no embedding or LM head: the draft uses the
    target's.
    """
    from executorch.examples.models.muse_glimmer.model.dflash_model import (
        DFlashDraftModel,
    )

    config = read_dflash_modelopt_config(modelopt_dir)
    print(
        f"DFlash config: {config.n_layers} layers, dim={config.dim}, "
        f"block_size={config.block_size}, target_layers={config.target_layers}"
    )
    with torch.device("meta"):
        model = DFlashDraftModel(config, max_context_length=max_seq_len)
    expected_shapes = {name: value.shape for name, value in model.named_parameters()}

    def convert_weight(name, value):
        if value.shape != expected_shapes[name]:
            raise ValueError(
                f"DFlash2 tensor {name} has shape {value.shape}, expected {expected_shapes[name]}"
            )
        return value

    from executorch.extension.llm.export.load import load_checkpoint

    print(f"Loading ModelOpt NVFP4 DFlash draft from {modelopt_dir}...")
    load_checkpoint(
        modelopt_dir,
        model,
        key_map=lambda name: _MODELOPT_KEY_MAP.get(name, name),
        convert=convert_weight,
        dtype=activation_dtype,
        raw_iter=_iter_modelopt_nvfp4,
    )
    _validate_no_meta(model)
    model.eval()
    print(f"Loaded DFlash draft: {config.n_layers} layers, dim={config.dim}")
    return model, config
