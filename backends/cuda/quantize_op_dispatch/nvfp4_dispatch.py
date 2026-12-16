# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""NVFP4 linear/embedding dispatch captured at eager and torch.export time.

Every linear computes with its weight's ``act_dtype`` exactly
(``CudaNVFP4Tensor``): ``nvfp4`` quantizes the activations to NVFP4,
``mxfp8`` to MXFP8, ``bf16`` keeps them in the model's 16-bit dtype.
The op is chosen per linear at trace time from M's static value or upper bound, never by timing one
activation dtype against another; split-K and tile configurations stay tuned
at AOTI compile time, and each op picks native or emulated kernels by GPU
capability (see the kernels' docstrings):

* decode (M statically <= 4 that no small-M bucket serves):
  ``triton::nvfp4_<act>_decode``;
* small M: ``triton::nvfp4_<act>_small_m_m{B}`` (``ET_CUDA_NVFP4_SMALL_M``);
* prefill: ``triton::nvfp4_<act>_gemm``, or whole-weight dequant + matmul on
  activations from ``triton::nvfp4_act_qdq`` (``ET_CUDA_NVFP4_PREFILL_IMPL``).

``<act>`` is the weight's activation dtype, ``nvfp4`` or ``bf16``.
``mxfp8`` weights take ``triton::nvfp4_mxfp8`` for every M
instead (no bucket, decode or dequant route), so prefill and decode compute
the same products. NVFP4 ops always receive the weight's static activation
scale. On CUDA, FP32 activations are rounded to BF16 (``bf16``; ``nvfp4``
before quantizing onto the NVFP4 grid) or quantized onto the MXFP8 grid
directly, so ``nvfp4`` and ``mxfp8``
weights never run unquantized activations; FP16 activations raise for
``mxfp8`` weights. Real CPU tensors take a dense fallback that applies
the torch reference quantizers first.

``mxfp8_prefill`` weights pick one of two existing paths per linear: an M
statically <= ``MXFP8_PREFILL_BF16_MAX_ROWS`` (64: a static M, or a dynamic M
with that upper bound, i.e. decode and small-M steps) takes exactly the
``bf16`` routes, any other M (a dynamic M with a larger or no bound, as in
prefill methods, or a static M above 64) exactly ``nvfp4_mxfp8``.
A method's M class decides, not the rows a call holds: a dynamic-M method
that also serves decode rows runs all of them on MXFP8. Eager calls route by
their concrete M.

The environment fixes the rest of the policy when the model is traced
(``nvfp4_policy``):

* ``ET_CUDA_NVFP4_PREFILL_OUTPUT``: ``input`` (default) keeps the activation
  dtype; ``fp32`` returns FP32 from prefill linears (M not statically <= 4).
* ``ET_CUDA_NVFP4_PREFILL_IMPL``: for M not statically <= 128 (64 for a
  dynamic M), ``auto`` (default) uses the fused kernels with native FP4
  (SM120+) and whole-weight dequant + matmul otherwise (including ROCm);
  ``kernel`` / ``dequant`` force one for any M not statically <= 4. The FP32
  prefill output policy, FP32-output requests (the gated projections, whose
  SiLU-gating rounds once) and FP16 activations of ``nvfp4`` weights always
  take the fused kernels. Both implementations compute with the weight's
  activation dtype (``nvfp4``: the dequant route dequantizes the activations
  with the global scale folded into each block's factor, as a fake-quantized
  reference does, and the matmul rounds once), so this is a choice between
  same-precision implementations. It is made per linear at export, from that linear's M
  bound (so one method can mix both: a dynamic method's LM head over at most
  64 selected rows stays fused), and ``auto`` assumes a dynamic-M method is
  exported with its largest M as the example, as the Muse Glimmer and Gemma 4
  prefill methods are: the fused kernels are tuned at the example M, so short
  prompts run a large-M tile (dequant + matmul is faster there on A100 and
  about 13% slower per layer on H100, against 1.5-2x faster for long
  prompts). The DFlash packed draft is traced with 2 context rows, so its
  dynamic linears dequantize without that measurement. The variable applies
  to every method traced in the process; set ``kernel`` to keep the fused
  kernels for all of them.
* ``ET_CUDA_NVFP4_SMALL_M``: ``1`` (default) routes linears whose M is in
  2..64 (static, or dynamic with an upper bound <= 64) to the small-M bucket
  ops of their activation dtype (``triton::nvfp4_<act>_small_m_m{B}``, which
  time same-precision kernels and split-K); with native FP4, ``nvfp4``
  weights above 16 rows keep the native NVFP4 GEMM and BF16 gated gate/up
  projections of ``nvfp4`` weights above 4 rows the fused
  ``triton::nvfp4_nvfp4_gate_up``, and the FP32 prefill output policy and an
  explicit ``ET_CUDA_NVFP4_PREFILL_IMPL=dequant`` keep M 5..64 off them. ``0``
  keeps the decode and prefill ops.
"""

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F

from executorch.backends.cuda.nvfp4_tensor import (
    CudaNVFP4Tensor,
    mxfp8_qdq_reference,
    nvfp4_folded_activation_reference,
)
from executorch.backends.cuda.quantize_op_dispatch._gemm_family_dispatch import (
    can_launch_triton,
    chunked_dequant_linear,
    select_bucket,
)
from executorch.backends.cuda.triton.kernels.nvfp4_output import (
    NVFP4_DECODE_MAX_ROWS,
    NVFP4_FUSED_PREFILL_MAX_DYNAMIC_ROWS,
    NVFP4_FUSED_PREFILL_MAX_ROWS,
    nvfp4_prefill_fp32_enabled,
    nvfp4_prefill_impl,
    nvfp4_prefill_output_dtype,
    nvfp4_small_m_enabled,
)
from executorch.backends.cuda.triton.kernels.nvfp4_quantized_gemm import (
    _has_native_fp4_conversion as _has_native_fp4,
)
from torch.fx.experimental.symbolic_shapes import statically_known_true


class NVFP4Policy(NamedTuple):
    """The environment's NVFP4 policy, resolved once per traced linear."""

    fp32_prefill_output: bool
    prefill_impl: str
    small_m: bool


def nvfp4_policy():
    return NVFP4Policy(
        nvfp4_prefill_fp32_enabled(), nvfp4_prefill_impl(), nvfp4_small_m_enabled()
    )


@torch.library.custom_op("triton::nvfp4_gated_linear", mutates_args={})
def nvfp4_gated_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    fp32_prefill_output: bool,
    prefill_impl: str,
    small_m: bool,
) -> torch.Tensor:
    """Gated projection ``silu(x @ gate.T) * (x @ up.T)`` of a CudaNVFP4Tensor.

    ``weight`` rows are ``[gate; up]`` as produced by
    ``CudaNVFP4Tensor.fuse_along_output([gate, up])`` (per-row global scales
    in the same order), so N must be even. The arguments after ``weight`` are
    the trace-time ``NVFP4Policy`` (callers pass ``*nvfp4_policy()``), so a
    saved program decomposes the same under any environment. ``nvfp4``
    weights with native FP4, M not statically <= ``NVFP4_DECODE_MAX_ROWS``
    and BF16 (or FP32 under the FP32 prefill policy) activations run the fused
    NVFP4 gate/up kernels under every ``prefill_impl`` (dequant + matmul
    never serves FP32 projections); everything else runs the linear dispatch
    with the weight's activation dtype and FP32 output, followed by
    ``triton::nvfp4_silu_mul``. Every route computes ``silu(gate) * up`` in
    FP32 from the FP32 projections and rounds once to the output dtype.

    The weight stays an op argument until subclass decomposition: accessing a
    parametrized NVFP4 weight's fields in a model forward makes Dynamo capture
    anonymous constants, which cannot share GPU storage with the decode
    method's named parameters.
    """
    raise TypeError("NVFP4 gated linear requires a CudaNVFP4Tensor weight")


@nvfp4_gated_linear.register_fake
def _fake_gated_linear(x, weight, *policy):
    raise TypeError("NVFP4 gated linear requires a CudaNVFP4Tensor weight")


def _fused_gate_up(flat, weight, output_dtype):
    """Whether the fused native NVFP4 gate/up kernels serve this projection."""
    return (
        weight.act_dtype == "nvfp4"
        and _has_native_fp4()
        and not statically_known_true(flat.shape[0] <= NVFP4_DECODE_MAX_ROWS)
        and (
            flat.dtype == torch.bfloat16
            or (flat.dtype == torch.float32 and output_dtype == torch.float32)
        )
    )


@CudaNVFP4Tensor.implements([torch.ops.triton.nvfp4_gated_linear.default])
def _gated_linear(func, types, args, kwargs):
    x, weight, *fields = args
    policy = NVFP4Policy(*fields)
    if weight.shape[0] % 2 or x.shape[-1] != weight.shape[1]:
        raise ValueError("NVFP4 gated linear requires even N and matching K")
    weight = _mxfp8_prefill_route(x, weight)
    if weight.act_dtype == "mxfp8" and x.dtype == torch.float16:
        raise TypeError("NVFP4 weights with MXFP8 activations take BF16 or FP32 inputs")
    flat = x.reshape(-1, x.shape[-1]).contiguous()
    output_dtype = nvfp4_prefill_output_dtype(flat, policy.fp32_prefill_output)
    shape = (*x.shape[:-1], weight.shape[0] // 2)
    if not can_launch_triton(flat):
        projected = _reference_linear(flat, weight, torch.float32)
        half = projected.shape[-1] // 2
        gate, up = projected[:, :half], projected[:, half:]
        out = gate / (1 + torch.exp(-gate)) * up
        return out.to(output_dtype or x.dtype).reshape(shape)
    elif _fused_gate_up(flat, weight, output_dtype):
        from executorch.backends.cuda.triton.kernels.nvfp4_gated_gemm import (
            nvfp4_nvfp4_gate_up,
        )

        out = nvfp4_nvfp4_gate_up(
            flat,
            weight.qdata,
            weight.scale,
            weight.per_tensor_scale,
            weight.act_per_tensor_scale,
            output_dtype=output_dtype,
        )
        return out.reshape(shape)
    from executorch.backends.cuda.triton.kernels.nvfp4_gated_gemm import nvfp4_silu_mul

    projected = _nvfp4_linear(flat, weight, policy, fp32_output=True)
    return nvfp4_silu_mul(projected, output_dtype or x.dtype).reshape(shape)


def _weight_rows(w, rows):
    """Rows ``rows`` (a slice or index tensor) of ``w`` as a CudaNVFP4Tensor."""
    pts, gs = w.per_tensor_scale, w.global_scale
    return CudaNVFP4Tensor(
        w.qdata[rows],
        w.scale[rows],
        pts if pts.numel() == 1 else pts[rows],
        orig_dtype=w.orig_dtype,
        global_scale=gs if gs is None or gs.numel() == 1 else gs[rows],
    )


def _dequant_prefill(flat, w, output_dtype, impl):
    """Whether an NVFP4 linear takes whole-weight dequant + matmul.

    FP16 activations of ``nvfp4`` weights never do (a policy choice: the
    route is measured and tested with BF16 activations). Nor do FP32-output
    requests, i.e. the gated projections: AOTI's Triton-only GEMM backend
    cannot lower an FP32-output matmul, so they keep the fused kernels on
    every GPU (on H100 the emulated fused gate/up is about 1.3x / 1.9x slower
    at 512 / 2048 rows than dequant + an FP32-output matmul +
    ``nvfp4_silu_mul`` measured eagerly).

    auto (default): only without native FP4 (SM120+) and for M not statically
    <= 128 (a dynamic M: not bounded by 64; the 65..128 static bound was
    measured on A100 at static M only), where the dense matmul beats
    in-register dequant (A100, Muse Glimmer's linears: the fused kernel is
    about 1.2x faster at a static M of 128, dequant + matmul 1.3-2x faster at
    256 and 512); smaller M keep the fused kernels, which read the packed
    weight once. Decided per linear at export, from its M's upper bound.
    """
    rows = flat.shape[0]
    fp16_nvfp4 = w.act_dtype == "nvfp4" and flat.dtype == torch.float16
    if (
        output_dtype is not None
        or fp16_nvfp4
        or statically_known_true(rows <= NVFP4_DECODE_MAX_ROWS)
    ):
        return False
    if impl == "auto":
        bound = (
            NVFP4_FUSED_PREFILL_MAX_ROWS
            if isinstance(rows, int)
            else NVFP4_FUSED_PREFILL_MAX_DYNAMIC_ROWS
        )
        return not _has_native_fp4() and not statically_known_true(rows <= bound)
    return impl == "dequant"


def _dequant_linear(flat, w, output_dtype=None):
    """Whole-weight dequant + matmul, chunked along N for huge weights. NVFP4
    activations are dequantized as a fake-quantized reference does, ``e2m1 *
    fl(block scale / gs)`` rounded once to the activation dtype
    (``nvfp4_act_qdq`` with ``fold_global_scale``), so the matmul's single
    output rounding is the only other one. FP16 activations of ``nvfp4``
    weights and FP32 output requests never come here (``_dequant_prefill``)."""
    from executorch.backends.cuda.triton.kernels.nvfp4_dequant import nvfp4_dequant
    from executorch.backends.cuda.triton.kernels.nvfp4_quantized_gemm import (
        nvfp4_act_qdq,
    )

    act = flat
    if w.act_dtype == "nvfp4":
        act, _ = nvfp4_act_qdq(flat, w.act_per_tensor_scale, fold_global_scale=True)

    def rows(i, j):
        part = _weight_rows(w, slice(i, j))
        dense = nvfp4_dequant(
            part.qdata,
            part.scale,
            part.per_tensor_scale,
            output_dtype=act.dtype,
            global_scale=part.global_scale,
        )
        return F.linear(act, dense)

    out = chunked_dequant_linear(act, w.shape[0], rows)
    return out.to(output_dtype or flat.dtype)


def _reference_linear(flat, w, dtype):
    """Dense fallback for real CPU tensors with the CUDA routes' operands:
    NVFP4 activations as a fake-quantized reference computes them, the row
    global scale folded in before the 16-bit rounding
    (``nvfp4_folded_activation_reference``), MXFP8 activations from the torch
    reference quantizer, or for ``bf16`` the 16-bit activations (FP32 rounded
    to BF16), times ``dequantize()``'s weights in that 16-bit dtype,
    accumulated in FP32 and rounded once."""
    act16 = torch.bfloat16 if flat.dtype == torch.float32 else flat.dtype
    if w.act_dtype == "bf16":
        act = flat.to(act16).float()
    elif w.act_dtype == "nvfp4":
        act = nvfp4_folded_activation_reference(flat, w.act_per_tensor_scale)
        act = act.float()
    elif w.act_dtype == "mxfp8":
        from executorch.backends.cuda.nvfp4_tensor import (
            nvfp4_to_mxfp8_weight_reference,
        )

        weight = nvfp4_to_mxfp8_weight_reference(w.qdata, w.scale, w.global_scale)
        out = F.linear(mxfp8_qdq_reference(flat), weight)
        if w.global_scale is None:
            out = out * w.per_tensor_scale.reshape(1, -1)
        return out.to(dtype)
    out = chunked_dequant_linear(
        act,
        w.shape[0],
        lambda i, j: F.linear(
            act, _weight_rows(w, slice(i, j)).dequantize(act16).float()
        ),
    )
    return out.to(dtype)


_NATIVE_SMALL_M_MAX_ROWS = 16


def _small_m_op(act, w, output_dtype, policy, result_dtype=None):
    """The small-M bucket op of ``w``'s activation dtype and its arguments for
    this linear, or None.

    Takes M in 2..64 (static or bounded) when ``ET_CUDA_NVFP4_SMALL_M`` is on;
    the FP32 prefill output policy and an explicit dequant prefill keep M
    5..64 off them. With native FP4, ``nvfp4`` weights above 16 rows keep the
    native NVFP4 GEMM: about 1.8x faster than the 64-row bucket at the Muse
    Glimmer shapes on an RTX 5090, and within a few percent of the 32-row
    bucket. Elsewhere the buckets replace the FP32-decode tile (A100, Muse
    Glimmer linears at M = 32 / 64: 1.5x; RTX 5090 weight-only at M = 17 / 32
    / 64: 1.25-1.28x).
    """
    rows = act.shape[0]
    native_nvfp4_prefill = (
        w.act_dtype == "nvfp4"
        and _has_native_fp4()
        and not statically_known_true(rows <= _NATIVE_SMALL_M_MAX_ROWS)
    )
    if (
        not policy.small_m
        or output_dtype is not None
        or native_nvfp4_prefill
        or statically_known_true(rows <= 1)
        or _dequant_prefill(act, w, output_dtype, policy.prefill_impl)
    ):
        return None
    from executorch.backends.cuda.triton.kernels.nvfp4_small_m_gemm import (
        NVFP4_BF16_SMALL_M,
        NVFP4_NVFP4_SMALL_M,
    )

    weight = (act, w.qdata, w.scale, w.per_tensor_scale)
    decode = (w.unit_scale, w.global_scale, result_dtype)
    if w.act_dtype == "nvfp4":
        family, op_args = NVFP4_NVFP4_SMALL_M, (
            *weight,
            w.act_per_tensor_scale,
            *decode,
        )
    else:
        family, op_args = NVFP4_BF16_SMALL_M, (*weight, *decode)
    bucket = select_bucket(family, *op_args)
    return None if bucket is None else (family.op(bucket), op_args)


def _decode_linear(act, w, output_dtype=None):
    from executorch.backends.cuda.triton.kernels.nvfp4_quantized_gemm import (
        nvfp4_bf16_decode,
        nvfp4_nvfp4_decode,
    )

    weight = (w.qdata, w.scale, w.per_tensor_scale)
    decode = {
        "unit_scale": w.unit_scale,
        "global_scale": w.global_scale,
        "output_dtype": output_dtype,
    }
    if w.act_dtype == "nvfp4":
        return nvfp4_nvfp4_decode(act, *weight, w.act_per_tensor_scale, **decode)
    return nvfp4_bf16_decode(act, *weight, **decode)


def _prefill_linear(act, w, output_dtype):
    from executorch.backends.cuda.triton.kernels.nvfp4_quantized_gemm import (
        nvfp4_bf16_gemm,
        nvfp4_nvfp4_gemm,
    )

    weight = (w.qdata, w.scale, w.per_tensor_scale)
    decode = {"output_dtype": output_dtype, "global_scale": w.global_scale}
    if w.act_dtype == "nvfp4":
        return nvfp4_nvfp4_gemm(act, *weight, w.act_per_tensor_scale, **decode)
    return nvfp4_bf16_gemm(act, *weight, **decode)


def _mxfp8_linear(flat, w, output_dtype):
    """``flat @ w.T`` of an ``mxfp8`` weight: one op for every M, the
    CPU reference of the same grid on real CPU tensors."""
    if not can_launch_triton(flat):
        return _reference_linear(flat, w, output_dtype)
    from executorch.backends.cuda.triton.kernels.nvfp4_mxfp8 import nvfp4_mxfp8

    return nvfp4_mxfp8(
        flat,
        w.qdata,
        w.scale,
        w.per_tensor_scale,
        w.global_scale,
        output_dtype=output_dtype,
    )


MXFP8_PREFILL_BF16_MAX_ROWS = 64


def _mxfp8_prefill_route(x, w):
    """``w`` itself, or for an ``mxfp8_prefill`` weight the same weight as
    ``bf16`` (M of ``x`` statically <= ``MXFP8_PREFILL_BF16_MAX_ROWS``) or as
    ``mxfp8`` (any other M)."""
    if w.act_dtype != "mxfp8_prefill":
        return w
    rows = math.prod(x.shape[:-1])
    small = statically_known_true(rows <= MXFP8_PREFILL_BF16_MAX_ROWS)
    return w.routed_as("bf16" if small else "mxfp8")


def _nvfp4_linear(flat, w, policy, fp32_output=False):
    """``flat @ w.T`` with ``w``'s activation dtype on CUDA or fake tensors.
    ``fp32_output`` returns the FP32 result unrounded (gated linears round
    once, after SiLU-gating); routes are chosen as without it."""
    output_dtype = nvfp4_prefill_output_dtype(flat, policy.fp32_prefill_output)
    result_dtype = torch.float32 if fp32_output else output_dtype
    if w.act_dtype == "mxfp8":
        return _mxfp8_linear(flat, w, result_dtype or flat.dtype)
    bf16_input = w.act_dtype == "bf16" and flat.dtype == torch.float32
    act = flat.to(torch.bfloat16) if bf16_input else flat
    if bf16_input and result_dtype is None:
        # The result dtype follows the FP32 input, not the BF16 operands: the
        # kernels store FP32, since widening a BF16 store cannot restore it.
        result_dtype = torch.float32
    small_m = _small_m_op(act, w, output_dtype, policy, result_dtype)
    if small_m is not None:
        op, op_args = small_m
        out = op(*op_args)
    elif statically_known_true(flat.shape[0] <= NVFP4_DECODE_MAX_ROWS):
        out = _decode_linear(act, w, result_dtype)
    elif _dequant_prefill(flat, w, result_dtype, policy.prefill_impl):
        out = _dequant_linear(act, w, result_dtype)
    else:
        out = _prefill_linear(act, w, result_dtype)
    return out.to(result_dtype or flat.dtype)


@CudaNVFP4Tensor.implements([torch.ops.aten.linear.default])
@CudaNVFP4Tensor.implements_torch_function([F.linear])
def _linear(func, types, args, kwargs):
    x, w = args[:2]
    bias = args[2] if len(args) > 2 else kwargs.get("bias")
    policy = nvfp4_policy()
    if x.shape[-1] != w.shape[-1]:
        raise RuntimeError("NVFP4 linear input and weight K dimensions must match")
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError(
            f"NVFP4 linear activations must be BF16, FP16 or FP32, got {x.dtype}"
        )
    w = _mxfp8_prefill_route(x, w)
    if w.act_dtype == "mxfp8" and x.dtype == torch.float16:
        raise TypeError("NVFP4 weights with MXFP8 activations take BF16 or FP32 inputs")
    flat = x.reshape(-1, x.shape[-1]).contiguous()
    if can_launch_triton(flat):
        out = _nvfp4_linear(flat, w, policy)
    else:
        dtype = nvfp4_prefill_output_dtype(flat, policy.fp32_prefill_output)
        out = _reference_linear(flat, w, dtype or x.dtype)
    out = out.reshape(*x.shape[:-1], w.shape[0])
    return out if bias is None else out + bias


@CudaNVFP4Tensor.implements([torch.ops.aten.embedding.default])
@CudaNVFP4Tensor.implements_torch_function([F.embedding])
def _embedding(func, types, args, kwargs):
    if func is F.embedding:
        indices, w = args[:2]
        # F.embedding passes everything after weight by keyword.
        if kwargs.get("max_norm") is not None:
            raise ValueError("NVFP4 embedding does not support in-place max_norm")
    else:
        w, indices = args[:2]
    if not can_launch_triton(indices):
        flat = indices.reshape(-1)
        if flat.numel() and bool(((flat < 0) | (flat >= w.shape[0])).any()):
            raise IndexError(
                f"NVFP4 embedding index out of range for {w.shape[0]} rows"
            )
        return _weight_rows(w, flat).dequantize().reshape(*indices.shape, w.shape[1])
    from executorch.backends.cuda.triton.kernels.nvfp4_quantized_gemm import (
        nvfp4_embedding,
    )

    return nvfp4_embedding(
        indices.contiguous(),
        w.qdata,
        w.scale,
        w.per_tensor_scale,
        w.orig_dtype,
        w.global_scale,
    )


@CudaNVFP4Tensor.implements(
    [torch.ops.aten.detach.default, torch.ops.aten.alias.default]
)
def _identity(func, types, args, kwargs):
    return args[0]


@CudaNVFP4Tensor.implements([torch.ops.aten.t.default])
def _transpose(func, types, args, kwargs):
    # A dense transpose would let ``x @ w.t()`` skip the activation dtype.
    w = args[0]
    if w.act_dtype != "bf16":
        raise RuntimeError(
            f"NVFP4 weights with act_dtype={w.act_dtype!r} run through F.linear; "
            "transposing them would drop the activation quantization"
        )
    return w.dequantize().t()


@CudaNVFP4Tensor.implements([torch.ops.aten._to_copy.default])
def _copy(func, types, args, kwargs):
    return args[0].to(**kwargs)
