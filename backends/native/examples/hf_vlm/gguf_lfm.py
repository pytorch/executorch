# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Strict llama.cpp LFM2/LFM2-MoE and paired LFM2-VL GGUF loading."""

from __future__ import annotations

from math import isqrt
from typing import TYPE_CHECKING

import gguf
import torch
from executorch.backends.native.examples.hf_vlm.gguf_metadata import (
    check_config_fields,
    check_field,
    metadata_value,
)
from executorch.extension.llm.export.gguf import ExportableGGUFTensor, iter_gguf
from executorch.extension.llm.export.load import assign_one, iter_checkpoint

if TYPE_CHECKING:
    from transformers import (
        Lfm2Config,
        Lfm2ForCausalLM,
        Lfm2MoeConfig,
        Lfm2MoeForCausalLM,
        Lfm2VlForConditionalGeneration,
        Lfm2VlImageProcessor,
    )

_TEXT_ATTENTION: dict[str, str] = {
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.out_proj",
    "attn_q_norm": "self_attn.q_layernorm",
    "attn_k_norm": "self_attn.k_layernorm",
}
_VISION_BLOCK: dict[str, str] = {
    "ln1": "layer_norm1",
    "ln2": "layer_norm2",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_out": "self_attn.out_proj",
    "ffn_up": "mlp.fc1",
    "ffn_down": "mlp.fc2",
}
_VISION: str = "model.vision_tower"
_PROJECTOR: str = "model.multi_modal_projector"
_PATCH: str = f"{_VISION}.embeddings.patch_embedding.weight"
_HEAD: str = "lm_head.weight"


def _text_sources(
    config: Lfm2Config | Lfm2MoeConfig, prefix: str, tied: bool
) -> dict[str, tuple[str, ...]]:
    sources = {
        f"{prefix}.embed_tokens.weight": ("token_embd.weight",),
        f"{prefix}.embedding_norm.weight": ("token_embd_norm.weight",),
    }
    if not tied:
        sources[_HEAD] = ("output.weight",)
    for i, layer_type in enumerate(config.layer_types):
        target, source = f"{prefix}.layers.{i}", f"blk.{i}"
        modules = {"attn_norm": "operator_norm", "ffn_norm": "ffn_norm"}
        if layer_type == "full_attention":
            modules.update(_TEXT_ATTENTION)
        else:
            modules.update(
                {
                    "shortconv.conv": "conv.conv",
                    "shortconv.in_proj": "conv.in_proj",
                    "shortconv.out_proj": "conv.out_proj",
                }
            )
            if config.conv_bias:
                for name in ("conv", "in_proj", "out_proj"):
                    sources[f"{target}.conv.{name}.bias"] = (
                        f"{source}.shortconv.{name}.bias",
                    )
        if config.model_type == "lfm2_moe" and i >= config.num_dense_layers:
            modules["ffn_gate_inp"] = "feed_forward.gate"
            sources[f"{target}.feed_forward.experts.gate_up_proj"] = (
                f"{source}.ffn_gate_exps.weight",
                f"{source}.ffn_up_exps.weight",
            )
            sources[f"{target}.feed_forward.experts.down_proj"] = (
                f"{source}.ffn_down_exps.weight",
            )
            if config.use_expert_bias:
                sources[f"{target}.feed_forward.expert_bias"] = (
                    f"{source}.exp_probs_b.bias",
                )
        else:
            modules.update(
                {
                    "ffn_gate": "feed_forward.w1",
                    "ffn_up": "feed_forward.w3",
                    "ffn_down": "feed_forward.w2",
                }
            )
        sources.update(
            {
                f"{target}.{t}.weight": (f"{source}.{s}.weight",)
                for s, t in modules.items()
            }
        )
    return sources


def _vision_sources(depth: int) -> dict[str, tuple[str, ...]]:
    modules = {
        f"v.blk.{i}.{s}": f"{_VISION}.encoder.layers.{i}.{t}"
        for i in range(depth)
        for s, t in _VISION_BLOCK.items()
    }
    modules.update(
        {
            "v.patch_embd": f"{_VISION}.embeddings.patch_embedding",
            "v.post_ln": f"{_VISION}.post_layernorm",
            "mm.input_norm": f"{_PROJECTOR}.layer_norm",
            "mm.1": f"{_PROJECTOR}.linear_1",
            "mm.2": f"{_PROJECTOR}.linear_2",
        }
    )
    return {
        f"{target}.{suffix}": (f"{name}.{suffix}",)
        for name, target in modules.items()
        for suffix in ("weight", "bias")
    } | {f"{_VISION}.embeddings.position_embedding.weight": ("v.position_embd.weight",)}


def _check_text_config(
    config: Lfm2Config | Lfm2MoeConfig, text: torch.nn.Module
) -> None:
    if (
        len(config.layer_types) != config.num_hidden_layers
        or set(config.layer_types) - {"conv", "full_attention"}
        or config.num_attention_heads <= 0
        or config.hidden_size % config.num_attention_heads
        or config.num_key_value_heads <= 0
        or config.num_attention_heads % config.num_key_value_heads
        or (config.hidden_size // config.num_attention_heads) % 2
        or config.conv_L_cache < 1
        or config.rope_parameters["rope_type"] != "default"
    ):
        raise ValueError(
            "LFM GGUF requires valid layer types, grouped heads, convolution and default RoPE"
        )
    for i, layer in enumerate(text.layers):
        if layer.is_attention_layer != (config.layer_types[i] == "full_attention"):
            raise ValueError(f"LFM layer {i} disagrees with config.layer_types")
        norms = [layer.operator_norm, layer.ffn_norm]
        if layer.is_attention_layer:
            norms.extend((layer.self_attn.q_layernorm, layer.self_attn.k_layernorm))
        else:
            conv = layer.conv.conv
            if (
                conv.in_channels != config.hidden_size
                or conv.out_channels != config.hidden_size
                or conv.groups != config.hidden_size
                or conv.kernel_size != (config.conv_L_cache,)
                or conv.stride != (1,)
                or conv.dilation != (1,)
                or conv.padding != (config.conv_L_cache - 1,)
                or (conv.bias is not None) != config.conv_bias
            ):
                raise ValueError(f"LFM layer {i} has incompatible convolution geometry")
        if any(n.variance_epsilon != config.norm_eps for n in norms):
            raise ValueError(
                f"LFM layer {i} normalization epsilon disagrees with config"
            )
    if text.embedding_norm.variance_epsilon != config.norm_eps:
        raise ValueError("LFM final normalization epsilon disagrees with config")
    if config.model_type == "lfm2_moe":
        _check_router_config(config, text)


def _check_router_config(config: Lfm2MoeConfig, text: torch.nn.Module) -> None:
    if not (
        0 <= config.num_dense_layers < config.num_hidden_layers
        and 0 < config.num_experts_per_tok <= config.num_experts
    ):
        raise ValueError("LFM2-MoE requires valid dense prefix and expert counts")
    for layer in text.layers[config.num_dense_layers :]:
        gate = layer.feed_forward.gate
        if (
            gate.num_experts != config.num_experts
            or gate.top_k != config.num_experts_per_tok
            or gate.norm_topk_prob != config.norm_topk_prob
            or gate.routed_scaling_factor != config.routed_scaling_factor
            or gate.use_expert_bias != config.use_expert_bias
        ):
            raise ValueError("LFM2-MoE router disagrees with config")


def _check_text_metadata(
    reader: gguf.GGUFReader,
    path: str,
    config: Lfm2Config | Lfm2MoeConfig,
    text: torch.nn.Module,
) -> None:
    arch = "lfm2moe" if config.model_type == "lfm2_moe" else "lfm2"
    check_field(reader, path, "general.architecture", arch)
    if reader.get_field("general.type") is not None:
        check_field(reader, path, "general.type", "model")
    head_dim = config.hidden_size // config.num_attention_heads
    heads_kv = config.num_key_value_heads
    if isinstance(metadata_value(reader, f"{arch}.attention.head_count_kv"), list):
        heads_kv = [
            heads_kv if t == "full_attention" else 0 for t in config.layer_types
        ]
    dense_width = (
        text.layers[0].feed_forward.w1.out_features
        if config.model_type == "lfm2" or config.num_dense_layers > 0
        else config.intermediate_size
    )
    expected = {
        f"{arch}.block_count": config.num_hidden_layers,
        f"{arch}.context_length": config.max_position_embeddings,
        f"{arch}.embedding_length": config.hidden_size,
        f"{arch}.feed_forward_length": dense_width,
        f"{arch}.vocab_size": config.vocab_size,
        f"{arch}.attention.head_count": config.num_attention_heads,
        f"{arch}.attention.head_count_kv": heads_kv,
        f"{arch}.attention.key_length": head_dim,
        f"{arch}.attention.value_length": head_dim,
        f"{arch}.attention.layer_norm_rms_epsilon": float(config.norm_eps),
        f"{arch}.attention.causal": True,
        f"{arch}.rope.dimension_count": head_dim,
        f"{arch}.rope.freq_base": float(config.rope_parameters["rope_theta"]),
        f"{arch}.shortconv.l_cache": config.conv_L_cache,
        "tokenizer.ggml.bos_token_id": config.bos_token_id,
        "tokenizer.ggml.eos_token_id": (
            frozenset(config.eos_token_id)
            if isinstance(config.eos_token_id, list)
            else config.eos_token_id
        ),
        "tokenizer.ggml.padding_token_id": config.pad_token_id,
    }
    if config.model_type == "lfm2_moe":
        expected.update(
            {
                f"{arch}.expert_feed_forward_length": config.moe_intermediate_size,
                f"{arch}.leading_dense_block_count": config.num_dense_layers,
                f"{arch}.expert_count": config.num_experts,
                f"{arch}.expert_used_count": config.num_experts_per_tok,
                f"{arch}.expert_gating_func": 2,  # gguf ExpertGatingFuncType.SIGMOID
                f"{arch}.expert_weights_norm": config.norm_topk_prob,
                f"{arch}.expert_weights_scale": float(config.routed_scaling_factor),
            }
        )
    check_config_fields(reader, path, expected)
    tokens = reader.get_field("tokenizer.ggml.tokens")
    if tokens is not None and (
        tokens.types != [gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.STRING]
        or len(tokens.data) != config.vocab_size
    ):
        raise ValueError(
            f"{path}: tokenizer.ggml.tokens must hold {config.vocab_size} strings"
        )


def _check_vision_metadata(
    model: Lfm2VlForConditionalGeneration,
    reader: gguf.GGUFReader,
    path: str,
    image_processor: Lfm2VlImageProcessor | None,
) -> None:
    config, vision = model.config, model.config.vision_config
    if (
        vision.model_type != "siglip2_vision_model"
        or vision.patch_size != 16
        or vision.num_channels != 3
        or vision.hidden_act != "gelu_pytorch_tanh"
        or model.model.vision_tower.use_head
        or config.projector_hidden_act != "gelu"
        or not config.projector_use_layernorm
        or not config.projector_bias
        or config.downsample_factor < 1
    ):
        raise ValueError(
            "LFM2-VL GGUF requires SigLIP2 RGB 16x16 patches and a GELU/layernorm projector"
        )
    side = isqrt(vision.num_patches)
    if side * side != vision.num_patches:
        raise ValueError("LFM2-VL learned position grid must be square")
    for layer in model.model.vision_tower.encoder.layers:
        if (
            layer.layer_norm1.eps != vision.layer_norm_eps
            or layer.layer_norm2.eps != vision.layer_norm_eps
        ):
            raise ValueError(
                "LFM2-VL vision normalization epsilon disagrees with config"
            )
    if model.model.vision_tower.post_layernorm.eps != vision.layer_norm_eps:
        raise ValueError(
            "LFM2-VL vision final normalization epsilon disagrees with config"
        )
    if model.model.multi_modal_projector.layer_norm.eps != 1e-5:
        raise ValueError("LFM2-VL projector requires layernorm epsilon 1e-5")
    check_field(reader, path, "general.architecture", "clip")
    check_field(reader, path, "clip.projector_type", "lfm2")
    if reader.get_field("general.type") is not None:
        check_field(reader, path, "general.type", "mmproj")
    expected = {
        "clip.has_text_encoder": False,
        "clip.has_vision_encoder": True,
        "clip.has_audio_encoder": False,
        "clip.use_gelu": True,
        "clip.use_silu": False,
        "clip.use_gelu_quick": False,
        "clip.vision.projection_dim": config.text_config.hidden_size,
        "clip.vision.image_size": side * vision.patch_size,
        "clip.vision.patch_size": vision.patch_size,
        "clip.vision.embedding_length": vision.hidden_size,
        "clip.vision.feed_forward_length": vision.intermediate_size,
        "clip.vision.block_count": vision.num_hidden_layers,
        "clip.vision.attention.head_count": vision.num_attention_heads,
        "clip.vision.attention.layer_norm_epsilon": float(vision.layer_norm_eps),
        "clip.vision.projector.scale_factor": config.downsample_factor,
    }
    if image_processor is not None:
        expected.update(
            {
                "clip.vision.image_mean": [
                    float(v) for v in image_processor.image_mean
                ],
                "clip.vision.image_std": [float(v) for v in image_processor.image_std],
                "clip.vision.preproc_min_tiles": (
                    image_processor.min_tiles
                    if image_processor.do_image_splitting
                    else 1
                ),
                "clip.vision.preproc_max_tiles": (
                    image_processor.max_tiles
                    if image_processor.do_image_splitting
                    else 1
                ),
                "clip.vision.preproc_tile_size": image_processor.tile_size,
                "clip.vision.preproc_max_pixels_tolerance": float(
                    image_processor.max_pixels_tolerance
                ),
            }
        )
    check_config_fields(reader, path, expected)


def _expected_tensors(
    sources: dict[str, tuple[str, ...]], shapes: dict[str, torch.Size]
) -> dict[str, tuple[str, tuple[int, ...]]]:
    targets = {}
    for fqn, names in sources.items():
        shape = tuple(shapes[fqn])
        if fqn == _PATCH:
            if len(shape) != 2 or shape[1] != 3 * 16 * 16:
                raise ValueError(
                    f"{fqn}: expected an RGB 16x16 linear patch projection"
                )
            shape = (shape[0], 3, 16, 16)
        elif fqn.endswith(".conv.conv.weight"):
            if len(shape) != 3 or shape[1] != 1:
                raise ValueError(f"{fqn}: expected a depthwise Conv1d weight")
            shape = (shape[0], shape[2])
        elif len(names) == 2:
            if len(shape) != 3 or shape[1] % 2:
                raise ValueError(f"{fqn}: expected stacked gate/up expert matrices")
            shape = (shape[0], shape[1] // 2, shape[2])
        for name in names:
            if name in targets:
                raise ValueError(f"Duplicate LFM GGUF mapping for {name!r}")
            targets[name] = (fqn, shape)
    return targets


def _check_tensors(
    reader: gguf.GGUFReader,
    path: str,
    sources: dict[str, tuple[str, ...]],
    shapes: dict[str, torch.Size],
    *,
    vision: bool,
) -> dict[str, str]:
    if reader.endianess != gguf.GGUFEndian.LITTLE:
        raise ValueError(f"{path}: expected a little-endian GGUF")
    targets = _expected_tensors(sources, shapes)
    quant = gguf.GGMLQuantizationType
    seen = set()
    for tensor in reader.tensors:
        name = tensor.name
        seen.add(name)
        if name not in targets:
            raise ValueError(f"{path}: unknown GGUF tensor {name!r}")
        fqn, shape = targets[name]
        actual = tuple(reversed(tensor.shape.tolist()))
        if actual != shape:
            raise ValueError(
                f"{path}: {name!r} ({fqn}) has shape {actual}, expected {shape}"
            )
        allowed = (quant.F16, quant.F32)
        if (
            not vision
            and len(shape) in (2, 3)
            and not fqn.endswith((".conv.conv.weight", ".feed_forward.gate.weight"))
        ):
            allowed += (quant.Q8_0,)
        if tensor.tensor_type not in allowed:
            raise ValueError(
                f"{path}: {name!r} ({fqn}) has unsupported type {tensor.tensor_type.name}"
            )
        if tensor.tensor_type == quant.Q8_0 and shape[-1] % 32:
            raise ValueError(f"{path}: {name!r} requires complete Q8_0 rows")
    if missing := targets.keys() - seen:
        raise ValueError(f"{path}: GGUF is missing tensors {sorted(missing)}")
    return {name: fqn for name, (fqn, _) in targets.items()}


def _join_experts(values: list[torch.Tensor]) -> torch.Tensor:
    if (
        all(isinstance(v, ExportableGGUFTensor) for v in values)
        and len({v.ggml_type for v in values}) == 1
    ):
        return ExportableGGUFTensor.from_raw(
            torch.cat([v.raw for v in values], dim=1),
            values[0].ggml_type,
            torch.float32,
        )
    return torch.cat(
        [
            v.dequantize(torch.float32) if isinstance(v, ExportableGGUFTensor) else v
            for v in values
        ],
        dim=1,
    )


def _load_weights(
    model: torch.nn.Module,
    path: str,
    sources: dict[str, tuple[str, ...]],
    targets: dict[str, str],
    dequantize: bool,
) -> None:
    pending = {}
    for name, value in iter_checkpoint(path, dtype=torch.float32, raw_iter=iter_gguf):
        fqn = targets[name]
        if dequantize and isinstance(value, ExportableGGUFTensor):
            value = value.dequantize(torch.float32)
            if fqn.endswith(".embed_tokens.weight"):
                # The packed embedding drops padding_idx, which only affects
                # gradients; clearing it exports the same aten.embedding.
                model.get_submodule(fqn.removesuffix(".weight")).padding_idx = None
        if len(sources[fqn]) > 1:
            parts = pending.setdefault(fqn, {})
            parts[name] = value
            if len(parts) != len(sources[fqn]):
                continue
            value = _join_experts([parts[n] for n in sources[fqn]])
            del pending[fqn]
        elif fqn == _PATCH:
            # The converter changes HF's patch columns HWC -> CHW.
            value = value.permute(0, 2, 3, 1).reshape(value.shape[0], -1).contiguous()
        elif fqn.endswith(".conv.conv.weight"):
            value = value.unsqueeze(1)
        assign_one(model, fqn, value)


def load_lfm_gguf(
    model: Lfm2VlForConditionalGeneration | Lfm2ForCausalLM | Lfm2MoeForCausalLM,
    decoder_path: str,
    mmproj_path: str | None = None,
    *,
    dequantize: bool = False,
    image_processor: Lfm2VlImageProcessor | None = None,
) -> None:
    """Replace a complete HF Liquid model's weights, after validating both files.

    Only F32/F16 and Q8_0 decoder matrices are admitted; routers/convolutions
    and the vision encoder stay floating point. Equal-type gate/up experts join
    along their rows without changing packed bytes; mixed types dequantize.
    Floating weights and quantized logical dtypes are F32. Nonpersistent rotary
    buffers remain the caller's responsibility. Unknown tensors, including MTP
    or audio tensors, are errors. Older writers omit some config metadata:
    every comparable field present is checked, and weight coverage is mandatory.
    """
    kind = model.config.model_type
    if kind not in ("lfm2", "lfm2_moe", "lfm2_vl"):
        raise ValueError(f"Expected an LFM2/LFM2-MoE/LFM2-VL model, got {kind!r}")
    vl = kind == "lfm2_vl"
    if vl != (mmproj_path is not None) or (not vl and image_processor is not None):
        raise ValueError(
            "LFM2-VL requires mmproj; text-only LFM models do not accept mmproj/image_processor"
        )
    prefix = "model.language_model" if vl else "model"
    config = model.config.text_config if vl else model.config
    if config.model_type != ("lfm2" if vl else kind):
        raise ValueError("LFM decoder model_type disagrees with its parent")
    text = model.get_submodule(prefix)
    _check_text_config(config, text)
    decoder = gguf.GGUFReader(decoder_path)
    _check_text_metadata(decoder, decoder_path, config, text)
    tied = model.config.tie_word_embeddings
    text_sources = _text_sources(config, prefix, tied)
    vision_sources = (
        _vision_sources(model.config.vision_config.num_hidden_layers) if vl else {}
    )
    shapes = {name: p.shape for name, p in model.state_dict().items()}
    covered = text_sources.keys() | vision_sources.keys() | ({_HEAD} if tied else set())
    if covered != shapes.keys():
        raise ValueError(
            f"LFM GGUF model state mismatch: unmapped {sorted(shapes.keys() - covered)}, absent {sorted(covered - shapes.keys())}"
        )
    runtime = {
        f"{prefix}.{rope}.{name}"
        for rope in ("rotary_emb", "pos_emb")
        for name in ("inv_freq", "original_inv_freq")
    }
    if (
        unknown := {name for name, _ in model.named_buffers(remove_duplicate=False)}
        - shapes.keys()
        - runtime
    ):
        raise ValueError(f"LFM GGUF has unknown runtime buffers {sorted(unknown)}")
    if tied and shapes[_HEAD] != shapes[f"{prefix}.embed_tokens.weight"]:
        raise ValueError(
            "LFM tied lm_head and token embedding must have identical shapes"
        )
    text_targets = _check_tensors(
        decoder, decoder_path, text_sources, shapes, vision=False
    )
    if vl:
        mmproj = gguf.GGUFReader(mmproj_path)
        _check_vision_metadata(model, mmproj, mmproj_path, image_processor)
        vision_targets = _check_tensors(
            mmproj, mmproj_path, vision_sources, shapes, vision=True
        )
    _load_weights(model, decoder_path, text_sources, text_targets, dequantize)
    if tied:
        model.lm_head.weight = text.embed_tokens.weight
    if vl:
        _load_weights(model, mmproj_path, vision_sources, vision_targets, False)
