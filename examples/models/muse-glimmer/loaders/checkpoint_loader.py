# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Load Muse Glimmer checkpoints and pack weights for CUDA or MLX.

Input projections remain unfused until loading so mixed-precision GGUF,
prequantized safetensors, MLX-affine, and consolidated BF16 inputs share the
same backend-packing path; only fused CUDA NVFP4 groups are packed during
fusion.
"""

from __future__ import annotations

import json
import os
import re
import warnings

import torch

# GGUF tensor names to atomic Muse Glimmer FQNs.

_GGUF_KEY_MAP: dict[str, str] = {
    "token_embd.weight": "embed_tokens.weight",
    "output.weight": "lm_head.weight",
    "output_norm.weight": "output_norm.weight",
    "blk.{}.attn_q.weight": "layers.{}.self_attn.q_proj.weight",
    "blk.{}.attn_k.weight": "layers.{}.self_attn.k_proj.weight",
    "blk.{}.attn_v.weight": "layers.{}.self_attn.v_proj.weight",
    "blk.{}.attn_output.weight": "layers.{}.self_attn.o_proj.weight",
    "blk.{}.attn_output_gate.weight": "layers.{}.self_attn.og_proj.weight",
    # The 30B GGUFs renamed the output gate; older checkpoints still ship the
    # attn_output_gate spelling, so both names have to resolve.
    "blk.{}.attn_gate.weight": "layers.{}.self_attn.og_proj.weight",
    "blk.{}.attn_norm.weight": "layers.{}.self_attn.qkv_proj_norm.weight",
    "blk.{}.ffn_norm.weight": "layers.{}.mlp.norm.weight",
    "blk.{}.post_attention_norm.weight": "layers.{}.post_attn_norm.weight",
    "blk.{}.post_ffw_norm.weight": "layers.{}.post_ffn_norm.weight",
    "blk.{}.ffn_gate.weight": "layers.{}.mlp.gate_proj.weight",
    "blk.{}.ffn_up.weight": "layers.{}.mlp.up_proj.weight",
    "blk.{}.ffn_down.weight": "layers.{}.mlp.down_proj.weight",
}

_GGUF_IGNORED_KEYS = {"rope_freqs.weight"}
# Scaleless QK-norm weights (all-ones); model uses RMSNormNoWeight (no param).
_GGUF_QK_NORM_SUBSTRS = ("attn_q_norm", "attn_k_norm")


def _match_key_map(name: str, key_map: dict[str, str]) -> str | None:
    """Resolve a checkpoint tensor name through a ``{}``-templated key map."""
    for pat, target in key_map.items():
        if "{}" not in pat:
            if name == pat:
                return target
            continue
        prefix, suffix = pat.split("{}")
        if name.startswith(prefix) and name.endswith(suffix):
            layer = name[len(prefix) : len(name) - len(suffix)]
            if layer.isdigit():
                return target.replace("{}", layer)
    return None


def gguf_to_model_key(gguf_key: str) -> str | None:
    """Map a GGUF tensor name to an atomic (unfused) Muse Glimmer FQN, or ``None``."""
    if gguf_key in _GGUF_IGNORED_KEYS:
        return None
    if any(s in gguf_key for s in _GGUF_QK_NORM_SUBSTRS):
        return None
    return _match_key_map(gguf_key, _GGUF_KEY_MAP)


# MLX Hugging Face tensor names to atomic Muse Glimmer FQNs.
# Norm roles follow the checkpoint decoder; scaleless norms have no weights.
_MLX_HF_KEY_MAP: dict[str, str] = {
    "language_model.model.embed_tokens.weight": "embed_tokens.weight",
    "language_model.lm_head.weight": "lm_head.weight",
    "language_model.model.norm.weight": "output_norm.weight",
    "language_model.model.layers.{}.input_layernorm.weight": "layers.{}.self_attn.qkv_proj_norm.weight",
    "language_model.model.layers.{}.post_attention_layernorm.weight": "layers.{}.mlp.norm.weight",
    "language_model.model.layers.{}.post_attn_norm.weight": "layers.{}.post_attn_norm.weight",
    "language_model.model.layers.{}.post_ffn_norm.weight": "layers.{}.post_ffn_norm.weight",
    "language_model.model.layers.{}.self_attn.q_proj.weight": "layers.{}.self_attn.q_proj.weight",
    "language_model.model.layers.{}.self_attn.k_proj.weight": "layers.{}.self_attn.k_proj.weight",
    "language_model.model.layers.{}.self_attn.v_proj.weight": "layers.{}.self_attn.v_proj.weight",
    "language_model.model.layers.{}.self_attn.o_proj.weight": "layers.{}.self_attn.o_proj.weight",
    "language_model.model.layers.{}.self_attn.output_gate_proj.weight": "layers.{}.self_attn.og_proj.weight",
    "language_model.model.layers.{}.mlp.gate_proj.weight": "layers.{}.mlp.gate_proj.weight",
    "language_model.model.layers.{}.mlp.up_proj.weight": "layers.{}.mlp.up_proj.weight",
    "language_model.model.layers.{}.mlp.down_proj.weight": "layers.{}.mlp.down_proj.weight",
}


def mlx_hf_to_model_key(hf_key: str) -> str | None:
    """Map an MLX (HF ``MuseGlimmerForCausalLM``) tensor name to an atomic MuseGlimmer FQN."""
    return _match_key_map(hf_key, _MLX_HF_KEY_MAP)


# MLX affine-quantized safetensors reader (injected into iter_checkpoint via
# its ``raw_iter`` hook, so the shared loader stays MLX-agnostic).


def _mlx_shard_paths(path: str) -> list[str]:
    """Resolve the safetensors shard file(s) for an MLX checkpoint dir."""
    import json

    if not os.path.isdir(path):
        return [path]
    index = os.path.join(path, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index, "r") as f:
            weight_map = json.load(f)["weight_map"]
        return [os.path.join(path, s) for s in sorted(set(weight_map.values()))]
    single = os.path.join(path, "model.safetensors")
    if os.path.exists(single):
        return [single]
    raise FileNotFoundError(f"No safetensors checkpoint in {path}")


def _mlx_affine_intx(packed, scales, biases, bits, group_size):
    """Rebuild an MLX affine-quantized weight as a torchao ``IntxUnpackedToInt8Tensor``.

    ``packed`` is uint32 (``bits`` codes/word, little-endian bit-contiguous);
    ``scales`` + optional ``biases`` are per group. Codes are centered to signed
    and the affine bias folded into a float zero-point so ``scale * (qdata -
    zero_point)`` reproduces MLX exactly (same rewrite as gguf.py for Q4_K/Q5_K).

    NOTE: assumes MLX's little-endian bit-contiguous packing (``group_size *
    bits`` is a multiple of 32, so groups stay word-aligned).
    """
    import numpy as np
    from torchao.quantization import IntxUnpackedToInt8Tensor

    offset = 1 << (bits - 1)
    # 6-bit uses an int8 container (like gguf.py's Q6_K); 4/5/8 map directly.
    target_dtype = {4: torch.int4, 5: torch.int5, 6: torch.int8, 8: torch.int8}[bits]

    n = int(packed.shape[0])
    k = int(scales.shape[1]) * group_size

    # int32 view avoids torch's limited uint32->numpy support; bit pattern is
    # identical.
    words = packed.contiguous().cpu()
    if words.dtype == torch.uint32:
        words = words.view(torch.int32)
    byte_view = torch.from_numpy(words.numpy().view(np.uint8))  # [N, 4W]

    # Extract each code by ``bits`` vectorized bit-plane gathers (byte index +
    # intra-byte shift precomputed per code) in torch int8.
    pos = torch.arange(k, dtype=torch.int64) * bits
    pos = pos.unsqueeze(0) + torch.arange(bits, dtype=torch.int64).unsqueeze(1)
    byte_idx = pos >> 3  # [bits, k]
    byte_sh = (pos & 7).to(torch.uint8)  # [bits, k]
    qdata = torch.empty((n, k), dtype=torch.int8)
    for i in range(0, n, 65536):
        blk = byte_view[i : i + 65536]
        codes = torch.zeros((blk.shape[0], k), dtype=torch.int8)
        for t in range(bits):
            codes += (((blk[:, byte_idx[t]] >> byte_sh[t]) & 1) << t).to(torch.int8)
        qdata[i : i + 65536] = codes - int(offset)

    scales_f = scales.to(torch.float32)
    if biases is not None:
        zero = torch.where(
            scales_f != 0,
            -biases.to(torch.float32) / scales_f,
            torch.zeros_like(scales_f),
        )
    else:
        zero = torch.full_like(scales_f, float(offset))

    return IntxUnpackedToInt8Tensor(
        qdata=qdata,
        scale=scales,
        zero_point=(zero - offset).to(scales.dtype),
        target_dtype=target_dtype,
        block_size=(1, group_size),
        dtype=scales.dtype,
        activation_quantization=None,
    )


def _iter_mlx(path: str):
    """Yield raw ``(name, tensor)`` pairs from an MLX quantized dir (any format).

    One reader for every mlx_lm quant format. Each weight's *type* is resolved
    per-tensor from ``config.json["quantization"]``: a default ``mode`` (absent
    => ``affine``) / ``bits`` / ``group_size`` plus per-module override dicts
    keyed by the HF module name (no ``.weight`` suffix), e.g.
    ``"language_model.model.layers.0.self_attn.v_proj": {"mode": "mxfp8", ...}``.
    The safetensors carry no per-tensor metadata, so these config entries are the
    per-tensor type source.

    Each quantized weight is a ``X.weight`` (uint32 bit-packed codes) + a
    ``X.scales`` pair, plus ``X.biases`` for affine. Dispatch by mode:

      * ``affine`` -> torchao ``IntxUnpackedToInt8Tensor`` (bit-unpacked; affine
        bias folded into a float zero-point).
      * ``nvfp4``  -> ``ExportableNVFP4Tensor`` (per-tensor scale 1.0 -- these
        checkpoints carry no global scale).
      * ``mxfp8``  -> ``ExportableMXTensor``.

    nvfp4/mxfp8 keep the MLX-native packed uint32/uint8 verbatim (the MLX kernel
    consumes them directly); only affine is bit-unpacked. Unquantized tensors
    (norms) pass through. Mixed-format checkpoints are handled per weight.
    """
    import contextlib
    import json

    from executorch.extension.llm.export.mx import ExportableMXTensor
    from executorch.extension.llm.export.nvfp4 import ExportableNVFP4Tensor
    from safetensors import safe_open

    with open(os.path.join(path, "config.json"), "r") as f:
        quant = json.load(f)["quantization"]
    default_mode = quant.get("mode", "affine")
    # Per-weight overrides are the dict-valued entries, keyed by HF module name.
    overrides = {k: v for k, v in quant.items() if isinstance(v, dict)}

    def _params_for(base: str):
        cfg = overrides.get(base, {})
        return (
            cfg.get("mode", default_mode),
            int(cfg.get("bits", quant["bits"])),
            int(cfg.get("group_size", quant["group_size"])),
        )

    with contextlib.ExitStack() as stack:
        handles = [
            stack.enter_context(safe_open(p, framework="pt", device="cpu"))
            for p in _mlx_shard_paths(path)
        ]
        key_to_handle: dict = {}
        for handle in handles:
            for key in handle.keys():
                key_to_handle[key] = handle

        n_weights = sum(1 for key in key_to_handle if key.endswith(".weight"))
        n_done = 0
        for key, handle in key_to_handle.items():
            if key.endswith(".scales") or key.endswith(".biases"):
                continue  # consumed alongside the paired ``.weight``
            if not key.endswith(".weight"):
                yield key, handle.get_tensor(key)
                continue
            n_done += 1
            if n_done % 25 == 0 or n_done == n_weights:
                print(f"  MLX unpack: {n_done}/{n_weights} weights...", flush=True)

            base = key[: -len(".weight")]
            scales_key = f"{base}.scales"
            if scales_key not in key_to_handle:
                yield key, handle.get_tensor(key)  # unquantized (e.g. a norm)
                continue

            qdata = handle.get_tensor(key)  # uint32 [N, K*bits/32]
            scales = key_to_handle[scales_key].get_tensor(scales_key)  # [N, groups]
            mode, bits, group_size = _params_for(base)

            if mode == "nvfp4":
                pts = torch.tensor(1.0, dtype=torch.float32)
                yield (
                    key,
                    ExportableNVFP4Tensor(
                        qdata,
                        scales,
                        pts,
                        block_size=group_size,
                        orig_dtype=torch.bfloat16,
                    ),
                )
            elif mode == "mxfp8":
                # On disk MLX packs 4 E4M3 codes per uint32 and stores E8M0
                # scales as uint8; reinterpret to the backend-agnostic native
                # dtypes ExportableMXTensor holds (the MLX handler repacks).
                qdata_fp8 = qdata.view(torch.uint8).view(torch.float8_e4m3fn)
                scale_e8m0 = scales.view(torch.uint8).view(torch.float8_e8m0fnu)
                yield (
                    key,
                    ExportableMXTensor(
                        qdata_fp8,
                        scale_e8m0,
                        elem_dtype=torch.float8_e4m3fn,
                        block_size=group_size,
                        orig_dtype=torch.bfloat16,
                    ),
                )
            elif mode == "affine":
                biases_key = f"{base}.biases"
                biases = (
                    key_to_handle[biases_key].get_tensor(biases_key)
                    if biases_key in key_to_handle
                    else None
                )
                yield key, _mlx_affine_intx(qdata, scales, biases, bits, group_size)
            else:
                raise ValueError(
                    f"Unsupported MLX quantization mode {mode!r} for {key!r}"
                )


# Backend fusion groups: fused FQN -> ordered atomic shard FQNs.
# Slice order matches the fused forward in model.py (qko = [Q, K, OG];
# gate_up = [gate, up]). v_proj stays standalone on CUDA for its own bit-width.

_FUSION_GROUPS: dict[str, dict[str, list[str]]] = {
    "cuda": {
        "layers.{}.self_attn.qko_proj.weight": [
            "layers.{}.self_attn.q_proj.weight",
            "layers.{}.self_attn.k_proj.weight",
            "layers.{}.self_attn.og_proj.weight",
        ],
        "layers.{}.mlp.gate_up_proj.weight": [
            "layers.{}.mlp.gate_proj.weight",
            "layers.{}.mlp.up_proj.weight",
        ],
    },
    "mlx": {
        "layers.{}.mlp.gate_up_proj.weight": [
            "layers.{}.mlp.gate_proj.weight",
            "layers.{}.mlp.up_proj.weight",
        ],
    },
}


def _fuse_cuda_nvfp4(shards: list):
    """Fuse NVFP4 shards as a ``CudaNVFP4Tensor`` (per-row global scales where
    the shards differ); None when no shard is NVFP4."""
    from executorch.backends.cuda.nvfp4_tensor import CudaNVFP4Tensor
    from executorch.extension.llm.export.nvfp4 import ExportableNVFP4Tensor

    nvfp4 = [isinstance(w, ExportableNVFP4Tensor) for w in shards]
    if not any(nvfp4):
        return None
    if not all(nvfp4):
        raise ValueError("CUDA NVFP4 fusion requires every shard to be NVFP4")
    return CudaNVFP4Tensor.fuse_along_output(
        [CudaNVFP4Tensor.from_exportable(w) for w in shards]
    )


def _fuse_state_dict(
    atomic_sd: dict, backend: str, n_layers: int
) -> tuple[dict, set[str]]:
    """Fuse the atomic shards into the backend's fused projections.

    Returns a state dict keyed by the fused model's FQNs, plus the group templates
    that fused successfully. Fused entries use ``fuse_along_output``
    (subclass-aware output-channel concat), except CUDA NVFP4 shards, which
    are packed here (``_fuse_cuda_nvfp4``). A group stays atomic across
    every layer if any layer contains incompatible quantization types.
    """
    from executorch.extension.llm.export.quant import fuse_along_output

    groups = _FUSION_GROUPS[backend]
    consumed: set[str] = set()
    fused_sd: dict[str, torch.Tensor] = {}
    fused_groups: set[str] = set()
    for fused_tmpl, shard_tmpls in groups.items():
        group_sd = {}
        group_consumed = set()
        try:
            for layer in range(n_layers):
                fused_fqn = fused_tmpl.format(layer)
                if (
                    backend == "cuda"
                    and fused_tmpl == "layers.{}.self_attn.qko_proj.weight"
                    and f"layers.{layer}.self_attn.qkv_proj.weight" in atomic_sd
                ):
                    # This layer already fused Q/K/V/OG because all shards use
                    # the same quantization type. Other layers may still need
                    # qko_proj + v_proj for mixed Q4/Q6 weights.
                    continue
                shard_fqns = [t.format(layer) for t in shard_tmpls]
                if fused_fqn in atomic_sd:
                    group_sd[fused_fqn] = atomic_sd[fused_fqn]
                    group_consumed.add(fused_fqn)
                    continue
                shards = [atomic_sd[f] for f in shard_fqns]
                fused = _fuse_cuda_nvfp4(shards) if backend == "cuda" else None
                group_sd[fused_fqn] = (
                    fuse_along_output(shards) if fused is None else fused
                )
                group_consumed.update(shard_fqns)
        except ValueError as exc:
            print(f"Keeping {fused_tmpl} projections separate: {exc}")
            continue
        fused_sd.update(group_sd)
        consumed.update(group_consumed)
        if group_sd:
            fused_groups.add(fused_tmpl)
    for fqn, value in atomic_sd.items():
        if fqn not in consumed:
            fused_sd[fqn] = value
    return fused_sd, fused_groups


def _fuse_compatible_qkv(atomic_sd: dict, config) -> set[int]:
    """Fuse Q/K/V/OG per layer when their portable quantization matches.

    Muse Glimmer GGUFs may store V as Q4_K on some layers and Q6_K on others.
    A global QKV decision therefore leaves avoidable projection launches on
    compatible layers. Fuse those layers exactly; mixed layers retain the
    backend's existing unfused layout.
    """
    from executorch.extension.llm.export.quant import fuse_along_output

    fused_layers: set[int] = set()
    for layer in range(config.n_layers):
        prefix = f"layers.{layer}.self_attn."
        qkv_fqn = f"{prefix}qkv_proj.weight"
        if qkv_fqn in atomic_sd:
            fused_layers.add(layer)
            continue

        shard_fqns = [
            f"{prefix}q_proj.weight",
            f"{prefix}k_proj.weight",
            f"{prefix}v_proj.weight",
        ]
        if config.use_attn_o_gate:
            shard_fqns.append(f"{prefix}og_proj.weight")
        if not all(fqn in atomic_sd for fqn in shard_fqns):
            continue
        try:
            fused = fuse_along_output([atomic_sd[fqn] for fqn in shard_fqns])
        except (TypeError, ValueError):
            continue
        for fqn in shard_fqns:
            del atomic_sd[fqn]
        atomic_sd[qkv_fqn] = fused
        fused_layers.add(layer)
    return fused_layers


# Source heads: produce an atomic (unfused) quantized state dict.


def _convert_rounding_norm_gains(fqn: str, w: torch.Tensor) -> torch.Tensor:
    """``to_default``, rounding each absolute norm gain as the reference forms it.

    GGUF and safetensors norm gains are stored as ``w + center`` (center 0 for
    ``output_norm``); the reference applies ``bf16(bf16(w) + center)``. This
    runs before any cast, on the stored precision, and returns the BF16 gain
    for the loader to cast to its storage dtype.
    """
    from executorch.examples.models.muse_glimmer.model.model import bf16_norm_gain
    from executorch.extension.llm.export.quant import to_default

    w = to_default(fqn, w)
    if fqn.endswith("norm.weight"):
        w = bf16_norm_gain(w, 0.0 if fqn == "output_norm.weight" else 1.0)
    return w


def cast_keeping_fp32_norms(pairs, dtype: torch.dtype, keep_norms: bool):
    """Cast each weight to ``dtype``; with ``keep_norms``, norm gains to FP32.

    A checkpoint with FP32 norm gains holds them, BF16 values, in FP32 so that
    its norms, whose input is BF16, normalize in FP32. Norm gains beyond
    ``dtype``'s finite range (the BF16 gain 65536 in FP16) saturate to it
    instead of becoming infinite.
    """
    from executorch.extension.llm.export.quant.convert import maybe_cast

    for fqn, value in pairs:
        if not fqn.endswith("norm.weight"):
            yield fqn, maybe_cast(value, dtype)
        elif keep_norms:
            yield fqn, value.float()
        else:
            limit = torch.finfo(dtype).max
            yield fqn, value.float().clamp(-limit, limit).to(dtype)


def _atomic_sd_from_gguf(
    gguf_path: str, activation_dtype: torch.dtype, keep_norms: bool
) -> dict:
    from executorch.extension.llm.export.load import iter_checkpoint

    return dict(
        cast_keeping_fp32_norms(
            iter_checkpoint(
                gguf_path,
                key_map=gguf_to_model_key,
                convert=_convert_rounding_norm_gains,
            ),
            activation_dtype,
            keep_norms,
        )
    )


def _atomic_sd_from_safetensors(
    safetensors_path: str, activation_dtype: torch.dtype, keep_norms: bool
) -> dict:
    from executorch.extension.llm.export.load import iter_checkpoint

    return dict(
        cast_keeping_fp32_norms(
            iter_checkpoint(safetensors_path, convert=_convert_rounding_norm_gains),
            activation_dtype,
            keep_norms,
        )
    )


def _atomic_sd_from_bf16(
    checkpoint_dir: str, recipe, max_seq_len: int | None, activation_dtype: torch.dtype
) -> tuple[dict, object]:
    from executorch.examples.models.muse_glimmer.model.model import (
        load_unfused_bf16_state_dict,
    )
    from executorch.extension.llm.export.quant import quantize_stream, to_default

    bf16_sd, config = load_unfused_bf16_state_dict(checkpoint_dir, max_seq_len)
    # Quantize on the fly, then normalize to the portable form (Int4Tensor ->
    # ExportableInt4Tensor) so the downstream fuse/backend pass matches the
    # safetensors/GGUF paths exactly.
    quantized = quantize_stream(bf16_sd.items(), recipe, dtype=None)
    atomic_sd = {
        fqn: to_default(fqn, value)
        for fqn, value in cast_keeping_fp32_norms(
            quantized, activation_dtype, config.fp32_norm_gains
        )
    }
    return atomic_sd, config


# Shared tail: fuse -> build fused model -> assign -> backend pass.


def _finalize(
    atomic_sd: dict,
    backend: str,
    config,
    activation_dtype: torch.dtype,
    *,
    defer_runtime_buffers: bool = False,
):
    from executorch.examples.models.muse_glimmer.model.model import (
        materialize_runtime_buffers,
        MuseGlimmerModel,
    )
    from executorch.extension.llm.export.load import assign_state_dict
    from executorch.extension.llm.export.quant import identity

    fused_qkv_layers = _fuse_compatible_qkv(atomic_sd, config)
    fused_sd, fused_groups = _fuse_state_dict(atomic_sd, backend, config.n_layers)

    # Fused runtime layout for the target backend.
    config.fuse_qkv = False
    config.fuse_qkv_layers = tuple(sorted(fused_qkv_layers))
    config.fuse_qko = "layers.{}.self_attn.qko_proj.weight" in fused_groups
    config.fuse_gate_up = "layers.{}.mlp.gate_up_proj.weight" in fused_groups
    print("Building fused model on meta device...")
    with torch.device("meta"):
        model = MuseGlimmerModel(config)

    # Weights are already in portable form, or CUDA NVFP4 tensors for fused
    # groups; assign directly (convert=identity).
    assign_state_dict(model, fused_sd, convert=identity)

    if backend == "cuda":
        from executorch.examples.models.gemma4_31b.cuda_packers import (
            convert_quantized_tensors_for_cuda,
        )

        print("Converting quantized tensors for CUDA...")
        # NVFP4 activations, as the fused groups' from_exportable gives them.
        convert_quantized_tensors_for_cuda(model, nvfp4_act_dtype="nvfp4")

    # The off-graph MLX export replaces attention before materialization, so
    # the original meta KV buffers must not allocate their full context here.
    if not defer_runtime_buffers:
        materialize_runtime_buffers(model, dtype=activation_dtype)
    model.eval()
    print(f"Model: {config.n_layers} layers, dim={config.dim}")
    return model


def _validate_backend(backend: str) -> None:
    if backend not in ("cuda", "mlx"):
        raise ValueError(f"Unsupported backend: {backend!r}. Supported: 'cuda', 'mlx'.")


# mmproj (vision encoder) loading.

_VISION_LAYER_MAP: dict[str, str] = {
    "attn_q": "blocks.{}.attn.q_proj",
    "attn_k": "blocks.{}.attn.k_proj",
    "attn_v": "blocks.{}.attn.v_proj",
    "attn_out": "blocks.{}.attn.o_proj",
    "ffn_up": "blocks.{}.mlp.c_fc",
    "ffn_down": "blocks.{}.mlp.c_proj",
    "ln1": "blocks.{}.ln_1",
    "ln2": "blocks.{}.ln_2",
}

_VISION_TOP_MAP: dict[str, str] = {
    "v.patch_embd.weight": "conv1_linear.weight",
    "v.pre_ln.weight": "ln_pre.weight",
    "v.pre_ln.bias": "ln_pre.bias",
    "v.post_ln.weight": "ln_post.weight",
    "v.post_ln.bias": "ln_post.bias",
    "mm.adapter_fc.weight": "adapter_fc.weight",
    "mm.adapter_proj.weight": "adapter_proj.weight",
    "mm.vision_proj.weight": "vision_proj.weight",
    # The 30B mmproj uses numeric projector layer names.
    "mm.0.weight": "adapter_fc.weight",
    "mm.1.weight": "adapter_proj.weight",
    "mm.2.weight": "vision_proj.weight",
}

_VISION_POS_EMBD_KEY = "v.position_embd.weight"
_VISION_LAYER_RE = re.compile(r"^v\.blk\.(\d+)\.(.+)\.(weight|bias)$")
# llama.cpp's dual-conv patch embedding: the second temporal plane.
_VISION_PATCH_PLANE_1_KEY = "v.patch_embd.weight.1"


def _patch_embedding(planes, config):
    """The ``[latent, patch_dim]`` kernel over a ``(t, c, h, w)`` flattened patch
    from a flat kernel, two temporal planes, or one folded plane ``W0 + W1``,
    which loads as ``[W0 + W1, 0]``: image patches fill both temporal slots."""
    if 0 not in planes:
        raise RuntimeError(
            "mmproj has a second patch embedding plane but no float first plane"
        )
    weight = planes[0]
    if 1 in planes:
        if (
            weight.ndim != 4
            or type(planes[1]) is not type(weight)
            or planes[1].shape != weight.shape
        ):
            raise RuntimeError(
                f"mmproj patch embedding planes {tuple(weight.shape)} and "
                f"{tuple(planes[1].shape)} must be equal [latent, 3, ps, ps] kernels"
            )
        weight = torch.cat([weight.flatten(1), planes[1].flatten(1)], dim=1)
    elif weight.ndim == 4:
        if config.enable_video:
            raise ValueError("Video requires unfolded temporal patch weights")
        folded = weight.flatten(1)
        temporal_padding = config.patch_dim - folded.shape[1]
        if temporal_padding < 0:
            raise RuntimeError(
                f"mmproj patch embedding has {folded.shape[1]} input "
                f"features, expected at most {config.patch_dim}"
            )
        weight = torch.nn.functional.pad(folded, (0, temporal_padding))
    if tuple(weight.shape) != (config.latent_dim, config.patch_dim):
        raise RuntimeError(
            f"mmproj patch embedding shape {tuple(weight.shape)} does not "
            f"match ({config.latent_dim}, {config.patch_dim})"
        )
    return weight.contiguous()


def load_mmproj_vision_model(  # noqa: C901
    mmproj_path: str,
    config=None,
    backend: str = "cuda",
    activation_dtype: torch.dtype = torch.bfloat16,
) -> tuple:
    """Load an mmproj GGUF into a backend-ready ``MuseGlimmerVisionEncoder``.

    Quantized tensors remain in their native GGUF representation for MLX. CUDA
    applies its shared terminal layout conversion, preserving source bit widths
    on both backends.
    """
    from executorch.examples.models.muse_glimmer.model.vision_tower import (
        MuseGlimmerVisionEncoder,
    )
    from executorch.examples.models.muse_glimmer.vision.precompute import (
        MuseGlimmerVisionConfig,
    )
    from executorch.extension.llm.export.gguf import ExportableGGUFTensor, iter_gguf
    from executorch.extension.llm.export.load import assign_state_dict
    from executorch.extension.llm.export.quant import identity

    _validate_backend(backend)
    if config is None:
        config = MuseGlimmerVisionConfig()

    print("Building vision encoder on meta device...")
    with torch.device("meta"):
        model = MuseGlimmerVisionEncoder(config)

    def to_weight_dtype(fqn, value):
        weight_dtype = activation_dtype
        if (
            config.enable_video
            and activation_dtype == torch.float16
            and fqn == f"blocks.{config.n_layers - 1}.mlp.c_proj.weight"
        ):
            weight_dtype = torch.float32
        if isinstance(value, ExportableGGUFTensor):
            if backend == "mlx" and value.orig_dtype != weight_dtype:
                value = ExportableGGUFTensor(value.raw, value.ggml_type, weight_dtype)
        elif value.dtype.is_floating_point:
            value = value.to(activation_dtype).to(weight_dtype)
        return value

    pos_embed_table = None
    state_dict = {}
    patch_planes = {}
    print(f"Streaming mmproj GGUF from {mmproj_path}...")
    for name, value in iter_gguf(mmproj_path):
        if name == _VISION_POS_EMBD_KEY:
            table = (
                value.dequantize(torch.bfloat16)
                if isinstance(value, ExportableGGUFTensor)
                else value.to(torch.bfloat16)
            )
            pos_embed_table = table.contiguous()
            continue

        match = _VISION_LAYER_RE.match(name)
        if match is not None:
            layer, leaf, kind = int(match.group(1)), match.group(2), match.group(3)
            fqn_base = _VISION_LAYER_MAP.get(leaf)
            if fqn_base is None:
                continue
            fqn = f"{fqn_base.format(layer)}.{kind}"
        elif name == _VISION_PATCH_PLANE_1_KEY:
            patch_planes[1] = value
            continue
        else:
            fqn = _VISION_TOP_MAP.get(name)
            if fqn is None:
                continue

        if name == "v.patch_embd.weight" and not isinstance(
            value, ExportableGGUFTensor
        ):
            patch_planes[0] = value
            continue

        state_dict[fqn] = to_weight_dtype(fqn, value)

    if pos_embed_table is None:
        raise RuntimeError(f"mmproj {mmproj_path} missing {_VISION_POS_EMBD_KEY!r}")
    if patch_planes:
        fqn = "conv1_linear.weight"
        state_dict[fqn] = to_weight_dtype(fqn, _patch_embedding(patch_planes, config))

    assign_state_dict(model, state_dict, convert=identity)
    if backend == "cuda":
        from executorch.examples.models.gemma4_31b.cuda_packers import (
            convert_quantized_tensors_for_cuda,
        )

        convert_quantized_tensors_for_cuda(model)
    model.eval()

    print(f"Vision encoder: {config.n_layers} blocks, latent={config.latent_dim}")
    return model, pos_embed_table, config


def _gguf_native_context(gguf_path: str) -> int:
    """Read the context field qualified by the GGUF's declared architecture."""
    from gguf import GGUFReader, GGUFValueType

    reader = GGUFReader(gguf_path)

    def read_scalar(key):
        field = reader.get_field(key)
        if field is None or field.types[0] == GGUFValueType.ARRAY:
            return None
        data = field.parts[field.data[0]]
        if field.types[0] == GGUFValueType.STRING:
            return data.tobytes().decode("utf-8")
        return data.item()

    architecture = read_scalar("general.architecture")
    if not isinstance(architecture, str) or not architecture.strip():
        raise ValueError(
            f"Native context requires a nonempty 'general.architecture' in {gguf_path}"
        )
    key = f"{architecture}.context_length"
    value = read_scalar(key)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(
            f"Native context requires a positive non-boolean integer "
            f"{key!r} in {gguf_path}; got {value!r}"
        )
    return value


def _mlx_native_context(mlx_dir: str) -> int:
    """Read HF text context, preferring the nested text configuration."""
    import json

    path = os.path.join(mlx_dir, "config.json")
    with open(path) as f:
        config = json.load(f)
    if not isinstance(config, dict):
        raise ValueError(f"Native context requires a JSON object in {path}")
    text_config = config.get("text_config", {})
    if not isinstance(text_config, dict):
        raise ValueError(
            f"Native context requires 'text_config' to be an object in {path}"
        )
    value = text_config.get(
        "max_position_embeddings", config.get("max_position_embeddings")
    )
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(
            f"Native context requires a positive non-boolean integer "
            f"'max_position_embeddings' in {path}; got {value!r}"
        )
    return value


def _warn_context_override(
    max_seq_len: int, declared, source: str, stacklevel: int
) -> None:
    if declared is not None and declared != max_seq_len:
        warnings.warn(
            f"using max_seq_len={max_seq_len} instead of the context {declared} "
            f"that {source} declares",
            stacklevel=stacklevel + 1,
        )


# Public entry points: max_seq_len=None requires checkpoint-native context.


def load_gguf_model(
    gguf_path: str,
    backend: str = "cuda",
    max_seq_len: int | None = 131072,
    config=None,
    activation_dtype: torch.dtype = torch.bfloat16,
    *,
    defer_runtime_buffers: bool = False,
) -> tuple:
    """Load a GGUF checkpoint into a Muse Glimmer model packed for ``backend``."""
    _validate_backend(backend)
    from executorch.examples.models.muse_glimmer.model.model import MuseGlimmerConfig

    if config is None and max_seq_len is not None:
        try:
            declared = _gguf_native_context(gguf_path)
        except ValueError:
            declared = None
        _warn_context_override(max_seq_len, declared, gguf_path, stacklevel=2)
    if config is None:
        config = MuseGlimmerConfig(
            max_seq_len=(
                _gguf_native_context(gguf_path) if max_seq_len is None else max_seq_len
            )
        )
    print(f"Loading GGUF from {gguf_path}...")
    atomic_sd = _atomic_sd_from_gguf(
        gguf_path, activation_dtype, config.fp32_norm_gains
    )
    return (
        _finalize(
            atomic_sd,
            backend,
            config,
            activation_dtype,
            defer_runtime_buffers=defer_runtime_buffers,
        ),
        config,
    )


def _prequantized_config(directory, max_seq_len):
    from executorch.examples.models.muse_glimmer.model.model import MuseGlimmerConfig

    params = os.path.join(directory, "params.json")
    config = MuseGlimmerConfig.from_json(
        params, require_native_context=max_seq_len is None
    )
    if max_seq_len is not None:
        with open(params) as f:
            declared = json.load(f).get("max_seq_len")
        # Points at the caller of the public loader.
        _warn_context_override(max_seq_len, declared, params, stacklevel=3)
        config.max_seq_len = max_seq_len
    return config


def load_prequantized_model(
    prequantized_dir: str,
    max_seq_len: int | None = 16384,
    backend: str = "cuda",
    activation_dtype: torch.dtype = torch.bfloat16,
    *,
    defer_runtime_buffers: bool = False,
) -> tuple:
    """Load an atomic quantized safetensors checkpoint, packed for ``backend``."""
    _validate_backend(backend)
    config = _prequantized_config(prequantized_dir, max_seq_len)
    safetensors_path = os.path.join(prequantized_dir, "model.safetensors")
    if not os.path.isfile(safetensors_path) and os.path.isfile(
        os.path.join(prequantized_dir, "model.pt")
    ):
        raise FileNotFoundError(
            "--prequantized expects model.safetensors; use --torchao for model.pt"
        )
    print(f"Loading quantized checkpoint from {safetensors_path}...")
    atomic_sd = _atomic_sd_from_safetensors(
        safetensors_path, activation_dtype, config.fp32_norm_gains
    )
    return (
        _finalize(
            atomic_sd,
            backend,
            config,
            activation_dtype,
            defer_runtime_buffers=defer_runtime_buffers,
        ),
        config,
    )


def load_torchao_model(
    checkpoint_dir: str,
    max_seq_len: int | None = None,
    activation_dtype: torch.dtype = torch.bfloat16,
    *,
    backend: str | None = None,
    defer_runtime_buffers: bool = False,
) -> tuple:
    """Load model.pt and params.json produced by the Muse Glimmer PTQ converter.

    8da4w checkpoints load as written, except that ``round_norm_gains_to_bf16``
    rounds their norm gains (gains already holding the BF16 sums stay
    unchanged; FP32 sums are rounded). NVFP4 checkpoints require
    ``backend="cuda"`` and take the quantized-checkpoint tail: the CUDA
    projection groups are fused and every weight is packed for the backend.
    """
    if activation_dtype != torch.bfloat16:
        raise ValueError("PTQ checkpoints require BF16 activations")
    from executorch.examples.models.muse_glimmer.model.model import (
        materialize_runtime_buffers,
        MuseGlimmerModel,
        round_norm_gains_to_bf16,
    )
    from executorch.examples.models.muse_glimmer.model.torchao_8da4w_reference import (
        Int4WeightInt8ActTensor,
    )
    from executorch.extension.llm.export.nvfp4 import ExportableNVFP4Tensor

    config = _prequantized_config(checkpoint_dir, max_seq_len)
    pt_path = os.path.join(checkpoint_dir, "model.pt")
    # Already in the decoder's native layout; never re-quantize these weights.
    with torch.serialization.safe_globals(
        [Int4WeightInt8ActTensor, ExportableNVFP4Tensor]
    ):
        state = torch.load(pt_path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(state, dict):
        raise ValueError("Expected a tensor-subclass state dict in model.pt")
    with torch.device("meta"):
        model = MuseGlimmerModel(config)
    keys = [
        f"{name}.weight"
        for name, module in model.named_modules()
        if isinstance(module, (torch.nn.Linear, torch.nn.Embedding))
    ]
    weight_type = type(state.get(keys[0]))
    for key in keys:
        if type(state.get(key)) is not weight_type or weight_type not in (
            Int4WeightInt8ActTensor,
            ExportableNVFP4Tensor,
        ):
            raise ValueError(
                f"Expected an 8da4w or NVFP4 tensor-subclass weight for {key}, "
                "the same for every linear and embedding"
            )
    if weight_type is ExportableNVFP4Tensor:
        if backend != "cuda":
            raise ValueError("NVFP4 PTQ checkpoints require the CUDA backend")
        return (
            _finalize(
                state,
                backend,
                config,
                activation_dtype,
                defer_runtime_buffers=defer_runtime_buffers,
            ),
            config,
        )
    model.load_state_dict(state, strict=True, assign=True)
    round_norm_gains_to_bf16(model)
    if not defer_runtime_buffers:
        materialize_runtime_buffers(model, dtype=activation_dtype)
    return model.eval(), config


def load_and_quantize(
    checkpoint_dir: str,
    recipe,
    max_seq_len: int | None = 16384,
    backend: str = "cuda",
    activation_dtype: torch.dtype = torch.bfloat16,
    *,
    defer_runtime_buffers: bool = False,
) -> tuple:
    """Load a bf16 consolidated checkpoint, quantize, and pack for ``backend``."""
    _validate_backend(backend)
    print(f"Loading + quantizing checkpoint from {checkpoint_dir}...")
    atomic_sd, config = _atomic_sd_from_bf16(
        checkpoint_dir, recipe, max_seq_len, activation_dtype
    )
    return (
        _finalize(
            atomic_sd,
            backend,
            config,
            activation_dtype,
            defer_runtime_buffers=defer_runtime_buffers,
        ),
        config,
    )


# Muse Glimmer ET ``RMSNorm`` applies its weight as an absolute gain, but the HF
# ``MuseGlimmerRMSNorm`` stores these norms as a delta from 1.0 (``rms_norm(x) * (1 +
# weight)``). Fold the delta by adding 1.0 on load -- same suffixes/offset as the
# consolidated ``.pt`` loader. ``output_norm`` is a direct-gain norm (center 0).
_MLX_DELTA_NORM_SUFFIXES = (
    ".qkv_proj_norm.weight",
    ".mlp.norm.weight",
    ".post_attn_norm.weight",
    ".post_ffn_norm.weight",
)


def _mlx_target_convert(fqn: str, w: torch.Tensor) -> torch.Tensor:
    """Weight convert for the MLX *target* load.

    Applies the standard portable conversion, then folds the HF ``MuseGlimmerRMSNorm``
    delta convention into muse_glimmer's ET ``RMSNorm``: the HF model stores those norm
    weights as ``gain - 1`` (forward does ``rms_norm(x) * (1 + weight)``) while ET
    applies the weight as an absolute gain, so add 1.0 -- the same suffixes and
    offset the consolidated ``.pt`` loader uses (``model._load_and_remap_checkpoint``).
    The final ``output_norm`` is a direct-gain norm (center 0). Like the reference,
    each gain is the BF16 weight plus its center in BF16, ``bf16(bf16(w) + center)``,
    formed from the stored weight before any cast and returned in BF16.
    """
    from executorch.extension.llm.export.quant import to_default

    w = to_default(fqn, w)
    if fqn.endswith("norm.weight"):
        w = w.bfloat16() + (1.0 if fqn.endswith(_MLX_DELTA_NORM_SUFFIXES) else 0.0)
    return w


def load_mlx_model(
    mlx_dir: str,
    backend: str = "mlx",
    max_seq_len: int | None = 131072,
    config=None,
    activation_dtype: torch.dtype = torch.bfloat16,
    *,
    defer_runtime_buffers: bool = False,
) -> tuple:
    """Load an MLX-quantized safetensors checkpoint (e.g. mlx_lm output).

    The directory carries HF ``MuseGlimmerForCausalLM`` tensor names and a ``config.json``
    ``quantization`` block. ``_iter_mlx`` reads that block per weight (default +
    per-module overrides) and builds the right representation for each tensor's
    ``mode``: ``affine`` -> torchao intx, ``nvfp4`` -> ``ExportableNVFP4Tensor``,
    ``mxfp8`` -> ``ExportableMXTensor`` (mixed-format checkpoints are handled
    per weight). ``mlx_hf_to_model_key`` remaps the HF names to atomic Muse Glimmer FQNs
    and ``_mlx_target_convert`` folds the HF RMSNorm delta into an absolute gain;
    the standard fuse (gate/up) + backend pass then finalizes the model.
    """
    _validate_backend(backend)
    from executorch.examples.models.muse_glimmer.model.model import MuseGlimmerConfig
    from executorch.extension.llm.export.load import iter_checkpoint

    if config is None:
        config = MuseGlimmerConfig(
            max_seq_len=(
                _mlx_native_context(mlx_dir) if max_seq_len is None else max_seq_len
            )
        )
    print(f"Loading MLX checkpoint from {mlx_dir}...")
    atomic_sd = dict(
        cast_keeping_fp32_norms(
            iter_checkpoint(
                mlx_dir,
                raw_iter=_iter_mlx,
                key_map=mlx_hf_to_model_key,
                convert=_mlx_target_convert,
            ),
            activation_dtype,
            config.fp32_norm_gains,
        )
    )
    return (
        _finalize(
            atomic_sd,
            backend,
            config,
            activation_dtype,
            defer_runtime_buffers=defer_runtime_buffers,
        ),
        config,
    )
