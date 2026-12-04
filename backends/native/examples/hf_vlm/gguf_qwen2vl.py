# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Load a Qwen2-VL decoder and its companion llama.cpp image encoder GGUF."""

from __future__ import annotations

from collections.abc import Iterable
from math import isclose
from typing import TYPE_CHECKING

import gguf
import torch
from executorch.extension.llm.export.gguf import (
    _VALIDATED_QUANT_TYPES,
    ExportableGGUFTensor,
    iter_gguf,
)
from executorch.extension.llm.export.load import assign_one, iter_checkpoint

if TYPE_CHECKING:
    from transformers import (
        Qwen2VLForConditionalGeneration,
        Qwen2VLImageProcessor,
        Qwen2VLImageProcessorPil,
    )


_MetadataValue = bool | int | float | list[int] | list[float] | frozenset[int] | None

_TEXT_PREFIX: str = "model.language_model."
_VISION_PREFIX: str = "model.visual."
_EMBEDDING: str = f"{_TEXT_PREFIX}embed_tokens.weight"
_HEAD: str = "lm_head.weight"
_PATCH: str = f"{_VISION_PREFIX}patch_embed.proj.weight"
_DUMMY_POSITION: str = "v.position_embd.weight"


def _source_names(
    fqns: Iterable[str],
    old_prefix: str,
    new_prefix: str,
    tensor_map: gguf.TensorNameMap,
    *,
    legacy_ffn: bool = False,
) -> dict[str, tuple[str, ...]]:
    sources = {}
    for fqn in fqns:
        name = fqn.replace(old_prefix, new_prefix, 1)
        names = (name,)
        if ".attn.qkv." in name:
            names = tuple(name.replace(".attn.qkv.", f".attn.{p}.") for p in "qkv")
        mapped = tuple(tensor_map.get_name(n, (".weight", ".bias")) for n in names)
        if any(n is None for n in mapped):
            raise ValueError(f"No Qwen2-VL GGUF mapping for model parameter {fqn!r}")
        result = tuple(n for n in mapped if n is not None)
        if fqn == _PATCH:
            result = (*result, f"{result[0]}.1")
        if legacy_ffn and ".mlp.fc1." in fqn:
            result = (result[0].replace(".ffn_up.", ".ffn_down."),)
        elif legacy_ffn and ".mlp.fc2." in fqn:
            result = (result[0].replace(".ffn_down.", ".ffn_up."),)
        sources[fqn] = result
    return sources


def _legacy_ffn(reader: gguf.GGUFReader, embed_dim: int) -> bool:
    """Whether the mmproj calls its blocks' FFN input projection "down", as the
    legacy Qwen2-VL writer did; current converters follow gguf-py. As mtmd
    does, tell them apart by the width the "down" weight reads."""
    for tensor in reader.tensors:
        if tensor.name == "v.blk.0.ffn_down.weight":
            return int(tensor.shape[0]) == embed_dim
    return False


def _expected_parts(
    sources: dict[str, tuple[str, ...]], shapes: dict[str, torch.Size]
) -> dict[str, tuple[str, tuple[int, ...]]]:
    targets = {}
    for fqn, names in sources.items():
        shape = tuple(shapes[fqn])
        if fqn == _PATCH:
            if len(shape) != 5 or shape[2] != len(names):
                raise ValueError(
                    f"{fqn}: expected a two-slice Conv3d kernel, got {shape}"
                )
            shape = (*shape[:2], *shape[3:])
        elif len(names) > 1:
            shape = (shape[0] // len(names), *shape[1:])
        for name in names:
            if name in targets:
                raise ValueError(f"Duplicate Qwen2-VL GGUF mapping for {name!r}")
            targets[name] = (fqn, shape)
    return targets


def _check_sources(
    reader: gguf.GGUFReader,
    path: str,
    targets: dict[str, tuple[str, tuple[int, ...]]],
    *,
    vision: bool,
) -> dict[str, str]:
    q = gguf.GGMLQuantizationType
    types = {q.F16, q.F32}
    if not vision:
        types |= {q.BF16, *(q[t.upper()] for t in _VALIDATED_QUANT_TYPES)}
    seen = set()
    for tensor in reader.tensors:
        name = tensor.name
        if vision and name == _DUMMY_POSITION:
            # Older Qwen2-VL files store a placeholder, not learned positions.
            if (
                tensor.tensor_type != gguf.GGMLQuantizationType.F32
                or tensor.data.shape != (10, 10)
                or tensor.data.any()
            ):
                raise ValueError(
                    f"{path}: {name!r} must be a 10x10 F32 zero placeholder"
                )
            continue
        if name not in targets:
            raise ValueError(f"{path}: unknown GGUF tensor {name!r}")
        fqn, expected = targets[name]
        actual = tuple(reversed(tensor.shape.tolist()))
        if actual != expected:
            raise ValueError(
                f"{path}: {name!r} ({fqn}) has shape {actual}, expected {expected}"
            )
        if tensor.tensor_type not in types:
            raise ValueError(
                f"{path}: {name!r} has unsupported type {tensor.tensor_type.name}"
            )
        seen.add(name)
    if missing := targets.keys() - seen:
        raise ValueError(f"{path}: GGUF is missing tensors {sorted(missing)}")
    return {name: fqn for name, (fqn, _) in targets.items()}


def _check_field(reader: gguf.GGUFReader, path: str, name: str, expected: str) -> None:
    field = reader.get_field(name)
    actual = None if field is None else field.contents()
    if actual != expected:
        raise ValueError(f"{path}: {name} must be {expected!r}, got {actual!r}")


def _metadata_value(reader: gguf.GGUFReader, name: str) -> object | None:
    field = reader.get_field(name)
    return None if field is None else field.contents()


def _metadata_matches(actual: object, expected: _MetadataValue) -> bool:
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(_metadata_matches(a, b) for a, b in zip(actual, expected))
        )
    if isinstance(expected, frozenset):
        return type(actual) is int and actual in expected
    if isinstance(expected, float):
        return (
            isinstance(actual, (int, float))
            and not isinstance(actual, bool)
            and isclose(actual, expected, rel_tol=1e-7)
        )
    return type(actual) is type(expected) and actual == expected


def _check_config_fields(
    reader: gguf.GGUFReader, path: str, expected: dict[str, _MetadataValue]
) -> None:
    for name, value in expected.items():
        actual = _metadata_value(reader, name)
        if (
            value is not None
            and actual is not None
            and not _metadata_matches(actual, value)
        ):
            raise ValueError(
                f"{path}: {name} is {actual!r}, expected {value!r} from Hugging Face"
            )


def _check_decoder_metadata(
    model: Qwen2VLForConditionalGeneration, reader: gguf.GGUFReader, path: str
) -> None:
    config = model.config.text_config
    head_dim = config.hidden_size // config.num_attention_heads
    sections = list(model.model.language_model.rotary_emb.mrope_section)
    gguf_sections = _metadata_value(reader, "qwen2vl.rope.dimension_sections")
    # Older writers pad the three M-RoPE sections to four slots.
    if (
        isinstance(gguf_sections, list)
        and len(gguf_sections) == 4
        and len(sections) == 3
    ):
        sections.append(0)
    eos = config.eos_token_id
    _check_config_fields(
        reader,
        path,
        {
            "qwen2vl.block_count": config.num_hidden_layers,
            "qwen2vl.context_length": config.max_position_embeddings,
            "qwen2vl.embedding_length": config.hidden_size,
            "qwen2vl.feed_forward_length": config.intermediate_size,
            "qwen2vl.vocab_size": config.vocab_size,
            "qwen2vl.attention.head_count": config.num_attention_heads,
            "qwen2vl.attention.head_count_kv": config.num_key_value_heads,
            "qwen2vl.attention.key_length": head_dim,
            "qwen2vl.attention.value_length": head_dim,
            "qwen2vl.attention.layer_norm_rms_epsilon": config.rms_norm_eps,
            "qwen2vl.rope.dimension_count": head_dim,
            "qwen2vl.rope.dimension_sections": sections,
            "qwen2vl.rope.freq_base": float(config.rope_parameters["rope_theta"]),
            "tokenizer.ggml.bos_token_id": config.bos_token_id,
            "tokenizer.ggml.eos_token_id": (
                frozenset(eos) if isinstance(eos, list) else eos
            ),
            "tokenizer.ggml.padding_token_id": config.pad_token_id,
        },
    )


def _check_vision_metadata(
    model: Qwen2VLForConditionalGeneration,
    reader: gguf.GGUFReader,
    path: str,
    image_processor: Qwen2VLImageProcessor | Qwen2VLImageProcessorPil | None,
) -> None:
    config = model.config.vision_config
    expected: dict[str, _MetadataValue] = {
        "clip.has_text_encoder": False,
        "clip.has_vision_encoder": True,
        "clip.has_qwen2vl_merger": True,
        "clip.vision.attention.head_count": config.num_heads,
        "clip.vision.attention.layer_norm_epsilon": model.model.visual.merger.ln_q.eps,
        "clip.vision.block_count": config.depth,
        "clip.vision.embedding_length": config.embed_dim,
        "clip.vision.projection_dim": config.hidden_size,
        "clip.vision.patch_size": config.patch_size,
    }
    ffn = "clip.vision.feed_forward_length"
    # The legacy Qwen2-VL writer stored zero when the width was left implicit.
    if _metadata_value(reader, ffn) != 0:
        expected[ffn] = config.embed_dim * config.mlp_ratio
    if config.hidden_act == "quick_gelu":
        # The legacy CLIP graph selects quick GELU when both flags are off.
        expected.update({"clip.use_gelu": False, "clip.use_silu": False})
    if image_processor is not None:
        expected.update(
            {
                "clip.vision.image_mean": list(image_processor.image_mean),
                "clip.vision.image_std": list(image_processor.image_std),
            }
        )
    _check_config_fields(reader, path, expected)


def _load_vision(
    model: Qwen2VLForConditionalGeneration,
    path: str,
    sources: dict[str, tuple[str, ...]],
    targets: dict[str, str],
) -> None:
    parts: dict[str, dict[str, torch.Tensor]] = {}
    for name, value in iter_checkpoint(path, dtype=torch.float32, raw_iter=iter_gguf):
        if name == _DUMMY_POSITION:
            continue
        fqn = targets[name]
        names = sources[fqn]
        if len(names) > 1:
            pending = parts.setdefault(fqn, {})
            pending[name] = value
            if len(pending) < len(names):
                continue
            ordered = [pending[n] for n in names]
            value = torch.stack(ordered, dim=2) if fqn == _PATCH else torch.cat(ordered)
            del parts[fqn]
        assign_one(model, fqn, value)


def load_qwen2vl_gguf(
    model: Qwen2VLForConditionalGeneration,
    decoder_path: str,
    mmproj_path: str,
    *,
    dequantize: bool = False,
    image_processor: Qwen2VLImageProcessor | Qwen2VLImageProcessorPil | None = None,
) -> None:
    """Replace all HF Qwen2-VL parameters with weights from the paired GGUFs.

    The decoder keeps its quantized blocks for export unless ``dequantize`` is
    set for an eager reference. The mmproj, from the legacy Qwen2-VL writer or a
    current converter, holds F16/F32 weights; these and the decoder's
    floating-point weights are loaded as F32. When
    ``image_processor`` is given, check the mmproj normalization statistics
    against the processor used for inference. Runtime buffers (e.g. rotary
    frequencies) are initialized by the caller if needed.
    """
    decoder = gguf.GGUFReader(decoder_path)
    mmproj = gguf.GGUFReader(mmproj_path)
    _check_field(decoder, decoder_path, "general.architecture", "qwen2vl")
    _check_field(mmproj, mmproj_path, "general.architecture", "clip")
    _check_field(mmproj, mmproj_path, "clip.projector_type", "qwen2vl_merger")
    _check_decoder_metadata(model, decoder, decoder_path)
    _check_vision_metadata(model, mmproj, mmproj_path, image_processor)

    shapes = {n: p.shape for n, p in model.named_parameters(remove_duplicate=False)}
    vision_fqns = {n for n in shapes if n.startswith(_VISION_PREFIX)}
    decoder_fqns = shapes.keys() - vision_fqns
    decoder_map = gguf.get_tensor_name_map(
        gguf.MODEL_ARCH.QWEN2VL, model.config.text_config.num_hidden_layers
    )
    decoder_sources = _source_names(decoder_fqns, _TEXT_PREFIX, "model.", decoder_map)
    tie_head = model.config.tie_word_embeddings and not any(
        t.name == decoder_sources[_HEAD][0] for t in decoder.tensors
    )
    if tie_head:
        del decoder_sources[_HEAD]
    # gguf-py indices also name merger MLP slots 0 and 2.
    vision_map = gguf.get_tensor_name_map(
        gguf.MODEL_ARCH.MMPROJ, max(model.config.vision_config.depth, 3)
    )
    vision_sources = _source_names(
        vision_fqns,
        _VISION_PREFIX,
        "visual.",
        vision_map,
        legacy_ffn=_legacy_ffn(mmproj, model.config.vision_config.embed_dim),
    )
    text_keys = _check_sources(
        decoder, decoder_path, _expected_parts(decoder_sources, shapes), vision=False
    )
    vision_keys = _check_sources(
        mmproj, mmproj_path, _expected_parts(vision_sources, shapes), vision=True
    )

    for fqn, value in iter_checkpoint(
        decoder_path,
        key_map=text_keys.__getitem__,
        dtype=torch.float32,
        raw_iter=iter_gguf,
    ):
        if dequantize and isinstance(value, ExportableGGUFTensor):
            value = value.dequantize(torch.float32)
            if fqn == _EMBEDDING:
                model.model.language_model.embed_tokens.padding_idx = None
        assign_one(model, fqn, value)
    if tie_head:
        model.lm_head.weight = model.model.language_model.embed_tokens.weight
    _load_vision(model, mmproj_path, vision_sources, vision_keys)
