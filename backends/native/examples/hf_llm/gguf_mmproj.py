# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Load an mmproj GGUF into a Transformers image encoder.

The converter writes a multimodal model's vision encoder and projector to a
separate ``clip`` GGUF, the mmproj. ``load_mmproj`` maps its tensors onto the
encoder's parameters through a table here for the model's type, checks the
file against the model's config, and undoes the converter's weight changes.
Packed linear rows stay ``ExportableGGUFTensor`` so the PTN carries the GGUF
blocks; float tensors load as float32, as the text loader loads them.
"""

import math
import re
from collections.abc import Callable
from dataclasses import dataclass

import gguf
import torch
import torch.nn as nn
import torch.nn.functional as F
from executorch.backends.native.examples.hf_llm.gguf_hf import _restore_rows
from executorch.extension.llm.export.gguf import ExportableGGUFTensor, iter_gguf
from executorch.extension.llm.export.load import assert_all_materialized, assign_one
from transformers import PretrainedConfig


def _value(reader: gguf.GGUFReader, key: str):
    field = reader.get_field(key)
    if field is None:
        raise ValueError(f"mmproj missing metadata {key!r}")
    return field.contents()


def _check_muse_glimmer_vision_metadata(
    reader: gguf.GGUFReader, config: PretrainedConfig
) -> None:
    vc = config.vision_config
    if vc.num_attention_heads <= 0 or vc.merge_size <= 0:
        raise ValueError("HF vision config needs a positive head count and merge size")
    sizes = {
        "embedding_length": vc.hidden_size,
        "feed_forward_length": vc.intermediate_size,
        "block_count": vc.num_hidden_layers,
        "attention.head_count": vc.num_attention_heads,
        "patch_size": vc.patch_size,
    }
    for suffix, expected in sizes.items():
        if _value(reader, f"clip.vision.{suffix}") != expected:
            raise ValueError(f"mmproj clip.vision.{suffix} disagrees with HF config")
    eps = _value(reader, "clip.vision.attention.layer_norm_epsilon")
    if not math.isclose(eps, vc.layer_norm_eps, rel_tol=1e-6):
        raise ValueError("mmproj layer norm epsilon disagrees with HF config")
    merge = reader.get_field("clip.vision.spatial_merge_size")
    if (merge.contents() if merge else 2) != vc.merge_size:
        raise ValueError("mmproj spatial merge size disagrees with HF config")
    optional = {
        "head_dim": vc.hidden_size // vc.num_attention_heads,
        "head_count_kv": vc.num_attention_heads,
    }
    for suffix, expected in optional.items():
        field = reader.get_field(f"clip.vision.attention.{suffix}")
        if field is not None and field.contents() != expected:
            raise ValueError(f"mmproj clip.vision.attention.{suffix} is unsupported")


_MUSE_GLIMMER_VISION_TOP = {
    "v.patch_embd.weight": "vision_tower.patch_embedder.patch_embedding.weight",
    "v.position_embd.weight": "vision_tower.patch_embedder.position_embedding_table.weight",
    "v.pre_ln.weight": "vision_tower.ln_pre.weight",
    "v.pre_ln.bias": "vision_tower.ln_pre.bias",
    "v.post_ln.weight": "vision_tower.ln_post.weight",
    "v.post_ln.bias": "vision_tower.ln_post.bias",
    "mm.0.weight": "vision_adapter.fc1.weight",
    "mm.adapter_fc.weight": "vision_adapter.fc1.weight",
    "mm.1.weight": "vision_adapter.fc2.weight",
    "mm.adapter_proj.weight": "vision_adapter.fc2.weight",
    "mm.2.weight": "vision_projection.weight",
    "mm.vision_proj.weight": "vision_projection.weight",
}
_MUSE_GLIMMER_VISION_BLOCK = {
    "attn_q": "attn.q_proj",
    "attn_k": "attn.k_proj",
    "attn_v": "attn.v_proj",
    "attn_out": "attn.proj",
    "ffn_up": "mlp.fc1",
    "ffn_down": "mlp.fc2",
    "ln1": "norm1",
    "ln2": "norm2",
}
_BLOCK_KEY = re.compile(r"^v\.blk\.(\d+)\.([a-z0-9_]+)\.(weight|bias)$")
# Kept as float, as the converter keeps them.
_UNPACKED = ("v.patch_embd.weight", "v.position_embd.weight")


def _muse_glimmer_vision_parameter(name: str) -> str | None:
    if name in _MUSE_GLIMMER_VISION_TOP:
        return _MUSE_GLIMMER_VISION_TOP[name]
    match = _BLOCK_KEY.fullmatch(name)
    if match and match[2] in _MUSE_GLIMMER_VISION_BLOCK:
        block = _MUSE_GLIMMER_VISION_BLOCK[match[2]]
        return f"vision_tower.layers.{int(match[1])}.{block}.{match[3]}"
    return None


def _muse_glimmer_vision_convert(
    name: str, value: torch.Tensor, config: PretrainedConfig
) -> torch.Tensor:
    vc = config.vision_config
    if name == "v.patch_embd.weight" and value.ndim == 4:
        if vc.patch_temporal != 2:
            raise ValueError(
                "a folded mmproj patch kernel needs patch_temporal 2 in the config"
            )
        if tuple(value.shape) != (vc.hidden_size, 3, vc.patch_size, vc.patch_size):
            raise ValueError(
                "mmproj folded patch kernel shape disagrees with HF config"
            )
        folded = value.flatten(1)
        # Image patches repeat both temporal slots; [W0+W1, 0] keeps their sum.
        return F.pad(folded, (0, folded.shape[1]))
    match = _BLOCK_KEY.fullmatch(name)
    if match and match[2] in ("attn_q", "attn_k"):
        heads = vc.num_attention_heads
        if value.shape[0] % (2 * heads):
            raise ValueError(f"mmproj tensor {name!r} shape disagrees with HF config")
        if isinstance(value, ExportableGGUFTensor):
            return ExportableGGUFTensor.from_raw(
                _restore_rows(value.raw, heads), value.ggml_type, torch.float32
            )
        return _restore_rows(value, heads).contiguous()
    return value


@dataclass(frozen=True)
class _MmprojFormat:
    """A model type's mmproj: the projector type the file must name (in
    clip.projector_type, or clip.vision.projector_type), each GGUF name's
    parameter (None for an unsupported tensor), the weight changes the
    converter made, and the check of the file's metadata against the model's
    config."""

    projector: str
    parameter: Callable[[str], str | None]
    convert: Callable[[str, torch.Tensor, PretrainedConfig], torch.Tensor]
    check: Callable[[gguf.GGUFReader, PretrainedConfig], None]


# By Hugging Face model type, as IMAGE_ENCODERS.
_MMPROJ_FORMATS = {
    "muse_glimmer": _MmprojFormat(
        "muse-glimmer",
        _muse_glimmer_vision_parameter,
        _muse_glimmer_vision_convert,
        _check_muse_glimmer_vision_metadata,
    ),
}


def _mmproj_format(reader: gguf.GGUFReader, config: PretrainedConfig) -> _MmprojFormat:
    entry = _MMPROJ_FORMATS.get(config.model_type)
    if entry is None:
        raise NotImplementedError(f"no mmproj table for {config.model_type!r}")
    if _value(reader, "general.architecture") != "clip":
        raise ValueError("mmproj must have general.architecture='clip'")
    if _value(reader, "clip.has_vision_encoder") is not True:
        raise ValueError("mmproj must have clip.has_vision_encoder=true")
    field = reader.get_field("clip.projector_type") or reader.get_field(
        "clip.vision.projector_type"
    )
    kind = field.contents() if field is not None else None
    if kind != entry.projector:
        raise ValueError(
            f"mmproj projector {kind!r} is not {config.model_type}'s "
            f"{entry.projector!r}"
        )
    entry.check(reader, config)
    return entry


def _weight(name: str, value: torch.Tensor) -> torch.Tensor:
    if isinstance(value, ExportableGGUFTensor):
        if value.ndim != 2 or name in _UNPACKED:
            raise ValueError(f"unsupported packed mmproj layout for {name!r}")
        return ExportableGGUFTensor.from_raw(value.raw, value.ggml_type, torch.float32)
    return value.float()


def load_mmproj(encoder: nn.Module, path: str) -> None:
    """Assign every parameter of ``encoder``, an image encoder (see
    ``executorch.extension.llm.export.image_encoder``), from the mmproj at
    ``path``."""
    config = encoder.config
    entry = _mmproj_format(gguf.GGUFReader(path), config)
    expected = dict(encoder.named_parameters())
    loaded: set[str] = set()
    for name, value in iter_gguf(path):
        fqn = entry.parameter(name)
        if fqn is None:
            raise ValueError(f"unsupported mmproj tensor {name!r}")
        if fqn not in expected:
            raise ValueError(f"mmproj tensor {name!r} names no HF parameter")
        if fqn in loaded:
            raise ValueError(f"multiple mmproj tensors name {fqn!r}")
        value = entry.convert(name, _weight(name, value), config)
        if tuple(value.shape) != tuple(expected[fqn].shape):
            raise ValueError(f"mmproj tensor {name!r} shape disagrees with {fqn!r}")
        assign_one(encoder, fqn, value)
        loaded.add(fqn)
    missing = set(expected) - loaded
    if missing:
        raise ValueError(f"mmproj missing HF parameters: {sorted(missing)}")
    assert_all_materialized(encoder)
