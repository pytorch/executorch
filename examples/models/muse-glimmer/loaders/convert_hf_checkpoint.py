# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

r"""Convert the official Muse Glimmer 1.5 INT4 or NVFP4 checkpoint for the exporters.

    hf download meta-models/Muse-Glimmer-1.5-30B-INT4 \
        --local-dir assets/Muse-Glimmer-1.5-30B-INT4
    python -m executorch.examples.models.muse_glimmer.loaders.convert_hf_checkpoint \
        --checkpoint-dir assets/Muse-Glimmer-1.5-30B-INT4 --output-dir assets/glimmer-1.5-8da4w

The INT4 checkpoint holds every text linear and embedding as packed
``fractional_q4`` weights in groups of 256 (``packed_quant_config.json``:
``weight_packed`` uint8 codes, low nibble first, and FP16 ``weight_scale`` and
``weight_offset``, dequantized as ``(q + offset) * scale``). They become 8da4w
``Int4WeightInt8ActTensor`` with the decoder's projections fused.

The NVFP4 checkpoint (``meta-models/Muse-Glimmer-1.5-30B-NVFP4``) is a ModelOpt
``MIXED_PRECISION`` package: E2M1 ``weight`` codes, low nibble first, E4M3
``weight_scale`` per block of 16 and FP32 ``weight_scale_2 = amax / 2688``,
shared by each set of projections that ``_quantize_ptq.py`` gives one global
scale. The MLP is ``NVFP4`` with a calibrated static FP32 ``input_scale`` (the
training recipe scaled its activations per token); the attention projections,
embedding and LM head are weight-only ``W4A16_NVFP4``. They become the unfused
``ExportableNVFP4Tensor`` weights of ``_quantize_ptq.py --scheme nvfp4``, with
``gs = 2688 / amax`` recomputed from the BF16 ``amax`` that ``weight_scale_2``
holds and ``input_scale`` as the static activation scale. Zeros lose their
sign: the checkpoint stores ``-0`` as code 0. Converting it takes about 17 GB
of memory.

The output directory holds ``model.pt``, in the native decoder layout, and
``params.json``, which ``export_solo.py --torchao`` and ``export_dflash.py
--target-torchao`` read. Nothing is quantized: codes, INT4 scales and
offsets and NVFP4 block scales are copied unchanged, with the Q and K rows
reordered for the native rotary layout. Norm gains are the BF16 sums
``bf16(w + 1)`` (``w`` for the output norm), held in FP32. The checkpoint's
required ``qat_quantization_spec.json`` gives params.json the 1.5 runtime
numerics: FP32 norm gains, an FP32 SwiGLU and, for the INT4 recipe, the trained
4-bit K/V round trip of the global layers. The NVFP4 recipe's NVFP4 K/V cache
of the global layers, with a unit global scale, is a cache format rather than a
round trip: params.json records none, and the CUDA export selects it with
``--kv-cache-dtype nvfp4`` (without it those layers keep a BF16 cache). The
vision tensors are not read; the vision encoder exports from the release's
mmproj GGUF.

``_quantize_ptq.py`` quantizes an unquantized (BF16) checkpoint instead.
"""

import argparse
import contextlib
import functools
import json
import math
import os
import tempfile
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import torch

GROUP_SIZES = (32, 64, 128, 256)
FUSED_PROJECTIONS = (
    ("self_attn", ("q", "k", "v", "og"), "qkv"),
    ("mlp", ("gate", "up"), "gate_up"),
)
ROTARY_PROJECTIONS = (".self_attn.q_proj.weight", ".self_attn.k_proj.weight")
# FP4 E2M1 max (6) times FP8 E4M3 max (448).
NVFP4_GLOBAL_SCALE_NUMERATOR = 2688.0
_PACKED_FIELDS = {
    "codes": "weight_packed",
    "scale": "weight_scale",
    "offset": "weight_offset",
}
_QAT_SPEC_VERSION = "muse_glimmer_1_5_qat_spec_v1"
# The vision encoder exports from the release's mmproj GGUF instead.
_VISION_PREFIXES = (
    "model.vision_tower.",
    "model.vision_adapter.",
    "model.vision_projection.",
)


def native_params(text, qat_spec=None):
    """Translate the HF text config into the example's params.json format.

    A Muse Glimmer 1.5 ``qat_spec`` adds the runtime numerics that the 1.5
    training params select in ``MuseGlimmerConfig.from_json``: FP32 norm
    gains, an FP32 SwiGLU and, for a 4-bit fractional K/V recipe, the K/V
    round trip of the global layers.
    """
    from executorch.examples.models.muse_glimmer.model.model import MuseGlimmerConfig

    window = text["sliding_window"]
    config = MuseGlimmerConfig(
        dim=text["hidden_size"],
        n_layers=text["num_hidden_layers"],
        n_heads=text["num_attention_heads"],
        n_kv_heads=text["num_key_value_heads"],
        head_dim=text["head_dim"],
        vocab_size=text["vocab_size"],
        ffn_dim_multiplier=text["intermediate_size"] / text["hidden_size"],
        max_seq_len=text["max_position_embeddings"],
        norm_eps=text["rms_norm_eps"],
        post_norm_eps=text["post_norm_eps"],
        rope_theta=text["rope_parameters"]["rope_theta"],
        output_multiplier=text["output_multiplier"],
        output_soft_cap_temp=text["final_logit_softcapping"],
        global_attn_cfg=f"[{window},{window},{window},0]",
    )
    for i, kind, theta in zip(
        range(config.n_layers),
        text["layer_types"],
        text["layer_rope_theta"],
        strict=True,
    ):
        if (kind, theta) != (
            "sliding_attention" if config.layer_window_size(i) else "full_attention",
            config.rope_theta if config.layer_use_rope(i) else 0,
        ):
            raise ValueError(f"Unsupported attention schedule at layer {i}")
    if qat_spec is not None:
        _check_15_text_config(text, config)
        config.fp32_norm_gains = config.swiglu_fp32 = True
        config.kv_fq4_group_size = _kv_group_size(qat_spec, config)
    return asdict(config)


def _check_15_text_config(text, config):
    """Refuse 1.5 settings the native decoder does not implement."""
    # MuseGlimmerAttention scales the query by 43.7840518911 / sqrt(head_dim).
    query_scale = 43.7840518911 / math.sqrt(config.head_dim)
    qk_scale = text.get("qk_scale_factor")
    expected = {
        "qk_scale_factor": type(qk_scale) is float
        and math.isclose(qk_scale, query_scale, rel_tol=1e-9),
        "hidden_activation": text.get("hidden_activation") == "silu",
        "attention_bias": not text.get("attention_bias"),
        "tie_word_embeddings": not text.get("tie_word_embeddings"),
        "rope_parameters": text["rope_parameters"].get("rope_type", "default")
        == "default",
    }
    unsupported = {key: text.get(key) for key, ok in expected.items() if not ok}
    if unsupported:
        raise ValueError(f"Unsupported Muse Glimmer 1.5 text config: {unsupported}")


def _kv_group_size(spec, config):
    """The K/V group size of a Muse Glimmer 1.5 QAT spec that ``_check_qat_spec``
    accepted, whose K/V recipe must be the one the native decoder runs for its
    weights, on exactly the global layers: 4-bit fractional K/V for INT4
    weights, or for NVFP4 weights an NVFP4 K/V cache with a unit global scale,
    which the cache stores rather than round-trips (0)."""
    global_layers = [
        i for i in range(config.n_layers) if not config.layer_window_size(i)
    ]
    sliding_layers = sorted(set(range(config.n_layers)) - set(global_layers))
    kv = spec.get("kv_cache")
    if not isinstance(kv, dict):
        raise ValueError(f"Unsupported QAT K/V quantization: {kv}")
    layers = {
        "global_nope_layer_indices": (
            spec.get("global_nope_layer_indices"),
            global_layers,
        ),
        "kv_cache.layer_indices": (
            kv.get("layer_indices", global_layers),
            global_layers,
        ),
        "sliding_window_layer_indices": (
            spec.get("sliding_window_layer_indices", sliding_layers),
            sliding_layers,
        ),
    }
    for key, (value, expected) in layers.items():
        if value != expected:
            raise ValueError(
                f"QAT spec {key} {value} does not match the decoder's layers "
                f"{expected}"
            )
    if (spec.get("weights") or {}).get("format") == "nvfp4":
        if (
            kv.get("format"),
            kv.get("bits"),
            kv.get("block_size"),
            kv.get("block_scale_format"),
            str(kv.get("global_scale")).split(" ", 1)[0],
        ) != ("nvfp4", 4, 16, "fp8_e4m3fn", "unit"):
            raise ValueError(f"Unsupported QAT K/V quantization: {kv}")
        return 0
    group_size = kv.get("group_size")
    if (
        kv.get("format") != "fractional_q4"
        or kv.get("bits") != 4
        or type(group_size) is not int
        or group_size <= 0
        or config.head_dim % group_size
    ):
        raise ValueError(f"Unsupported QAT K/V quantization: {kv}")
    return group_size


def _check_qat_spec(spec, group_size):
    """Refuse a QAT spec that is not a Muse Glimmer 1.5 one for these weights:
    packed INT4 in groups of ``group_size`` with INT8 symmetric per-token
    dynamic activations, or NVFP4 (``group_size`` None) with NVFP4 MLP
    activations and BF16 attention and LM head activations."""
    if not isinstance(spec, dict) or spec.get("schema_version") != _QAT_SPEC_VERSION:
        found = (
            f"schema_version {spec.get('schema_version')!r}"
            if isinstance(spec, dict)
            else repr(spec)
        )
        raise ValueError(
            f"Unsupported QAT spec ({found}), expected a JSON object with "
            f"schema_version {_QAT_SPEC_VERSION!r}"
        )
    weights = spec.get("weights")
    weights = weights if isinstance(weights, dict) else {}
    activations = spec.get("activations")
    activations = activations if isinstance(activations, dict) else {}
    if group_size is None:
        mlp = activations.get("mlp")
        mlp = mlp if isinstance(mlp, dict) else {}
        expected = "NVFP4 weights in blocks of 16"
        weights_ok = (
            weights.get("format"),
            weights.get("bits"),
            weights.get("block_size"),
            weights.get("block_scale_format"),
        ) == ("nvfp4", 4, 16, "fp8_e4m3fn")
        activations_ok = (
            mlp.get("format"),
            mlp.get("block_size"),
            mlp.get("block_scale_format"),
            str(activations.get("attention_and_lm_head")).split(" ", 1)[0],
        ) == ("nvfp4", 16, "fp8_e4m3fn", "bfloat16")
    else:
        expected = f"packed 4-bit fractional weights in groups of {group_size}"
        weights_ok = (
            weights.get("format"),
            weights.get("bits"),
            weights.get("group_size"),
        ) == ("fractional_q4", 4, group_size)
        activations_ok = (
            activations.get("format"),
            activations.get("granularity"),
            activations.get("symmetry"),
        ) == ("int8", "dynamic_per_token", "symmetric")
    if not weights_ok:
        raise ValueError(
            f"QAT weight quantization {spec.get('weights')} does not match the "
            f"{expected}"
        )
    if not activations_ok:
        raise ValueError(
            f"Unsupported QAT activation quantization: {spec.get('activations')}"
        )


def decoder_weights(config):
    """Map HF names to native decoder names and expected shapes."""
    d, f, h = config["hidden_size"], config["intermediate_size"], config["head_dim"]
    q, kv = h * config["num_attention_heads"], h * config["num_key_value_heads"]
    embedding = (config["vocab_size"], d)
    names = {
        "model.language_model.embed_tokens.weight": ("embed_tokens.weight", embedding),
        "model.language_model.norm.weight": ("output_norm.weight", (d,)),
        "lm_head.weight": ("lm_head.weight", embedding),
    }
    for i in range(config["num_hidden_layers"]):
        layer = f"layers.{i}."
        for hf, native, shape in (
            ("input_layernorm", "self_attn.qkv_proj_norm", (d,)),
            ("post_attention_layernorm", "post_attn_norm", (d,)),
            ("pre_feedforward_layernorm", "mlp.norm", (d,)),
            ("post_feedforward_layernorm", "post_ffn_norm", (d,)),
            ("self_attn.q_proj", "self_attn.q_proj", (q, d)),
            ("self_attn.k_proj", "self_attn.k_proj", (kv, d)),
            ("self_attn.v_proj", "self_attn.v_proj", (kv, d)),
            ("self_attn.gate_proj", "self_attn.og_proj", (q, d)),
            ("self_attn.o_proj", "self_attn.o_proj", (d, q)),
            ("mlp.gate_proj", "mlp.gate_proj", (f, d)),
            ("mlp.up_proj", "mlp.up_proj", (f, d)),
            ("mlp.down_proj", "mlp.down_proj", (d, f)),
        ):
            names[f"model.language_model.{layer}{hf}.weight"] = (
                f"{layer}{native}.weight",
                shape,
            )
    return names


def interleave_rotary_rows(rows, head_dim):
    """HF stores rotary pairs in separate halves; the native decoder interleaves them."""
    return rows.unflatten(0, (-1, 2, head_dim // 2)).transpose(1, 2).reshape_as(rows)


def norm_gain(key, weight):
    """The FP32-held BF16 gain ``bf16(w + 1)`` (``w`` for ``output_norm``)."""
    # The reference adds the gain center to the BF16 weight in BF16.
    center = 0.0 if key == "output_norm.weight" else 1.0
    gain = (weight + center).float()
    if not torch.isfinite(gain).all():
        raise ValueError(f"Nonfinite norm: {key}")
    return gain


def fuse_projections(weights, n_layers):
    """Concatenate each fused projection's parts, field by field, in place."""
    for i in range(n_layers):
        for module, projections, fused in FUSED_PROJECTIONS:
            prefix = f"layers.{i}.{module}."
            parts = [weights.pop(f"{prefix}{name}_proj.weight") for name in projections]
            weights[f"{prefix}{fused}_proj.weight"] = {
                field: torch.cat([part[field] for part in parts]) for field in parts[0]
            }
    return weights


def nvfp4_global_scale(amax):
    """The per-tensor global scale ``2688 / amax``, as ``reciprocal(amax) * 2688``."""
    return (
        torch.reciprocal(amax.float().clamp(min=1e-12)) * NVFP4_GLOBAL_SCALE_NUMERATOR
    )


def nvfp4_group(key):
    """``(group, size)``: the fused projection whose global scale ``key`` shares."""
    parts = key.split(".")
    if len(parts) == 5:
        _, layer, module, name, _ = parts
        for parent, projections, fused in FUSED_PROJECTIONS:
            if module == parent and name.removesuffix("_proj") in projections:
                return f"layers.{layer}.{module}.{fused}", len(projections)
    return key, 1


def _packed_group_size(src, quant):
    """The group size of a packed ``fractional_q4`` checkpoint."""
    layout_path = src / "packed_quant_config.json"
    layout = json.loads(layout_path.read_text()) if layout_path.is_file() else {}
    if isinstance(layout, dict):
        layout = layout.get("language_model", layout)
    group_size = quant.get("group_size")
    if (
        type(layout) is not dict
        or quant.get("quant_method") != "fractional_q4"
        or quant.get("format") != "packed"
        or quant.get("bits") != 4
        or type(group_size) is not int
        or group_size not in GROUP_SIZES
        or layout.get("group_size") != group_size
        or layout.get("packing_order") != "low_nibble_even_col"
        or layout.get("code_range") != [0, 15]
        or layout.get("quant_axis") != -1
    ):
        raise ValueError(
            f"Unsupported quantized checkpoint {quant}: expected packed "
            "fractional_q4 weights described by packed_quant_config.json or "
            "ModelOpt MIXED_PRECISION NVFP4 weights"
        )
    return group_size


def _read_int4(read, prefix, key, shape, group_size):
    n, k = shape
    fields = {field: read(f"{prefix}.{name}") for field, name in _PACKED_FIELDS.items()}
    if (
        k % group_size
        or fields["codes"].dtype != torch.uint8
        or tuple(fields["codes"].shape) != (n, k // 2)
        or any(
            fields[field].dtype != torch.float16
            or tuple(fields[field].shape) != (n, k // group_size)
            for field in ("scale", "offset")
        )
    ):
        raise ValueError(
            f"Expected packed INT4 {shape} in groups of {group_size} for {key}"
        )
    if not all(torch.isfinite(fields[f]).all() for f in ("scale", "offset")):
        raise ValueError(f"Nonfinite INT4 scale or offset for {key}")
    return fields


def _read_nvfp4(read, prefix, key, shape, layers):
    n, k = shape
    # ModelOpt quantizes the MLP activations, with static input scales, and
    # only the weights of the other text matrices.
    algo = "NVFP4" if ".mlp." in key else "W4A16_NVFP4"
    if layers.get(prefix) != {"quant_algo": algo, "group_size": 16}:
        raise ValueError(
            f"Expected {algo} in blocks of 16 for {prefix}, got {layers.get(prefix)}"
        )
    fields = {
        "qdata": read(f"{prefix}.weight"),
        "scale": read(f"{prefix}.weight_scale"),
        "weight_scale_2": read(f"{prefix}.weight_scale_2"),
    }
    if algo == "NVFP4":
        fields["input_scale"] = read(f"{prefix}.input_scale")
    if (
        k % 16
        or fields["qdata"].dtype != torch.uint8
        or tuple(fields["qdata"].shape) != (n, k // 2)
        or fields["scale"].dtype != torch.float8_e4m3fn
        or tuple(fields["scale"].shape) != (n, k // 16)
    ):
        raise ValueError(
            f"Expected uint8 codes and E4M3 block scales of {algo} {shape} for {key}"
        )
    fields["scale"] = fields["scale"].view(torch.uint8)
    # E4M3 bytes above 0x7E are negative or NaN.
    if (fields["scale"] > 0x7E).any():
        raise ValueError(f"Negative or NaN block scales for {key}")
    for field in ("weight_scale_2", "input_scale"):
        value = fields.get(field)
        if value is not None and (
            value.dtype != torch.float32
            or value.ndim > 1
            or value.numel() != 1
            or not (math.isfinite(value.item()) and value.item() > 0)
        ):
            raise ValueError(
                f"Expected a positive finite FP32 scalar {field} for {key}"
            )
    return fields


def _nvfp4_amax(ws2, group):
    """The BF16 amax that ModelOpt stored as ``weight_scale_2 = amax / 2688``.

    ModelOpt's FP32 ``weight_scale_2`` can be a few ulps off ``amax / 2688``,
    so ``gs`` is recomputed from the BF16 amax rather than from it; the
    weights the two decode differ.
    """
    amax = (ws2.reshape(()) * NVFP4_GLOBAL_SCALE_NUMERATOR).bfloat16()
    # nvfp4_global_scale clamps a smaller amax, which would change the decode.
    if amax.float() < 1e-12:
        raise ValueError(
            f"weight_scale_2 {ws2.item()!r} of {group} is below 1e-12 / 2688"
        )
    restored = amax.float() / NVFP4_GLOBAL_SCALE_NUMERATOR
    ulps = restored.view(torch.int32).long() - ws2.reshape(()).view(torch.int32).long()
    if ulps.abs() > 8:
        raise ValueError(
            f"weight_scale_2 {ws2.item()!r} of {group} is not a BF16 amax / 2688"
        )
    return amax


def _nvfp4_tensors(weights):
    """``ExportableNVFP4Tensor`` weights from the ModelOpt fields, group by group."""
    from executorch.extension.llm.export.nvfp4 import ExportableNVFP4Tensor

    state, pending = {}, defaultdict(dict)
    for key, value in weights:
        if not isinstance(value, dict):
            state[key] = value
            continue
        group, size = nvfp4_group(key)
        pending[group][key] = value
        if len(pending[group]) < size:
            continue
        parts = pending.pop(group)
        for field in ("weight_scale_2", "input_scale"):
            values = {part[field].item() for part in parts.values() if field in part}
            if len(values) > 1:
                raise ValueError(f"Unequal {field} in {group}: {sorted(values)}")
        amax = _nvfp4_amax(next(iter(parts.values()))["weight_scale_2"], group)
        for name, part in parts.items():
            state[name] = ExportableNVFP4Tensor(
                part["qdata"].view(torch.uint32),
                part["scale"],
                amax.float() / NVFP4_GLOBAL_SCALE_NUMERATOR,
                block_size=16,
                orig_dtype=torch.bfloat16,
                act_per_tensor_scale=part.get("input_scale"),
                global_scale=nvfp4_global_scale(amax).item(),
            )
    if pending:
        raise ValueError(f"Incomplete fused projections: {sorted(pending)}")
    return state


def _iter_packed_weights(src, config, read_matrix):
    """Yield native names with norm gains and ``read_matrix``'s fields of each matrix."""
    from safetensors import safe_open

    index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    unread = {name for name in index if not name.startswith(_VISION_PREFIXES)}
    with contextlib.ExitStack() as stack:
        shards = {}

        def read(name):
            unread.discard(name)
            file = index.get(name)
            if file is None:
                raise ValueError(f"Missing tensor: {name}")
            if Path(file).name != file or not file.endswith(".safetensors"):
                raise ValueError(f"Invalid shard filename: {file}")
            if file not in shards:
                shards[file] = stack.enter_context(
                    safe_open(src / file, framework="pt", device="cpu")
                )
            return shards[file].get_tensor(name)

        for hf_name, (key, shape) in decoder_weights(config).items():
            if len(shape) == 1:
                weight = read(hf_name)
                if weight.dtype != torch.bfloat16 or tuple(weight.shape) != shape:
                    raise ValueError(f"Expected BF16 {shape} for {key}")
                yield key, norm_gain(key, weight)
                continue
            fields = read_matrix(read, hf_name.removesuffix(".weight"), key, shape)
            if key.endswith(ROTARY_PROJECTIONS):
                fields = {
                    field: (
                        interleave_rotary_rows(rows, config["head_dim"])
                        if rows.ndim == 2
                        else rows
                    )
                    for field, rows in fields.items()
                }
            yield key, fields
    if unread:
        raise ValueError(f"Unexpected text tensors: {sorted(unread)}")


@torch.no_grad()
def convert_checkpoint(checkpoint_dir, output_dir):
    """Write ``model.pt`` and ``params.json`` from a packed INT4 or ModelOpt
    NVFP4 HF checkpoint."""
    from executorch.examples.models.muse_glimmer.model.torchao_8da4w_reference import (
        Int4WeightInt8ActTensor,
    )

    src, out = Path(checkpoint_dir), Path(output_dir)
    if os.path.lexists(out):
        raise FileExistsError(out)
    hf = json.loads((src / "config.json").read_text())
    quant = hf.get("quantization_config")
    if hf.get("model_type") != "muse_glimmer" or hf.get("quantization"):
        raise ValueError("Expected a Muse Glimmer Hugging Face checkpoint")
    if not quant:
        raise ValueError(
            "Expected a packed INT4 or NVFP4 checkpoint; quantize an unquantized "
            "one with _quantize_ptq.py"
        )
    nvfp4 = quant.get("quant_method") == "modelopt"
    if nvfp4 and quant.get("quant_algo") != "MIXED_PRECISION":
        raise ValueError(
            f"Unsupported ModelOpt quant_algo {quant.get('quant_algo')!r}, "
            "expected MIXED_PRECISION"
        )
    group_size = None if nvfp4 else _packed_group_size(src, quant)
    spec_path = src / "qat_quantization_spec.json"
    if not spec_path.is_file():
        raise ValueError(
            f"Missing {spec_path}: the Muse Glimmer 1.5 QAT spec sets the "
            "runtime numerics"
        )
    qat_spec = json.loads(spec_path.read_text())
    _check_qat_spec(qat_spec, group_size)
    config = hf["text_config"]
    params = native_params(config, qat_spec)
    if nvfp4:
        read = functools.partial(
            _read_nvfp4, layers=quant.get("quantized_layers") or {}
        )
        state = _nvfp4_tensors(_iter_packed_weights(src, config, read))
        params.update(fuse_qkv=False, fuse_gate_up=False)
    else:
        read = functools.partial(_read_int4, group_size=group_size)
        weights = fuse_projections(
            dict(_iter_packed_weights(src, config, read)),
            config["num_hidden_layers"],
        )
        state = {
            key: (
                Int4WeightInt8ActTensor(**value, group_size=group_size)
                if isinstance(value, dict)
                else value
            )
            for key, value in weights.items()
        }
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as tmp:
        stage = Path(tmp)
        torch.save(state, stage / "model.pt")
        (stage / "params.json").write_text(json.dumps(params, indent=2) + "\n")
        if os.path.lexists(out):
            raise FileExistsError(out)
        stage.rename(out)


def _main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    convert_checkpoint(args.checkpoint_dir, args.output_dir)


if __name__ == "__main__":
    _main()
