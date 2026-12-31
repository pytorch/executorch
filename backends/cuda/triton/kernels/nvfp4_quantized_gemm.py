# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""NVFP4 K16/E4M3 CUDA kernels, captured into AOTI through triton_op.

Packed weights use low nibble first. Scales remain N-major; dot_scaled's
lowering owns the architecture-specific scale operand layout.
"""

import os

import torch
import triton
import triton.language as tl

from executorch.backends.cuda.autotune.launch_params import (
    _size_hint,
    autotune_launch_param,
    InvalidLaunchParam,
)
from executorch.backends.cuda.triton.kernels.nvfp4_tuning import (
    is_sm100,
    launch_nvfp4_kernel,
    prune_nvfp4_stages,
    sm100_scaled_gemm,
)
from executorch.backends.cuda.triton.kernels.quantized_gemm_family import (
    _compile_every_candidate_at_once,
    _QUEUING_ONLY,
)
from executorch.backends.cuda.triton.kernels.quantized_gemm_utils import (
    autotune_do_bench,
)
from torch._subclasses.fake_tensor import is_fake
from torch.library import triton_op, wrap_triton
from torch.utils._sympy.numbers import int_oo
from triton.language.extra import libdevice

SPLIT_K_CANDIDATES = (1, 2, 4, 8, 16, 32)


@torch._dynamo.assume_constant_result
def _split_workspace_limit():
    return (
        torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory // 2
    )


def _max_rows(m):
    """M, or the upper bound of a dynamic M (None when unbounded)."""
    if m is None or isinstance(m, int):
        return m
    upper = m.node.shape_env.bound_sympy(m.node.expr).upper
    return None if upper == int_oo else int(upper)


def _check_split_workspace(split_k, max_rows, n):
    # The (split_k, M, N) workspace is allocated at the runtime M, so a split
    # must fit M's upper bound. The ops compute the bound from the traced M and
    # pass it to the autotuned launch, so timing (which sees hinted sizes) and
    # the traced call reject the same splits; None means unbounded.
    if split_k > 1:
        rows = _max_rows(max_rows)
        if rows is None:
            raise InvalidLaunchParam(f"NVFP4 split-K={split_k} needs a bounded M")
        workspace = split_k * rows * _size_hint(n) * 4
        if workspace > _split_workspace_limit():
            raise InvalidLaunchParam(
                f"NVFP4 split-K={split_k} needs {workspace} workspace bytes; "
                "the autotune limit is half the device memory"
            )


def _check_split(k, split_k, *, m=None, n=None):
    """``m`` is M or its upper bound (None: unbounded); the workspace is only
    checked when ``n`` is given."""
    if split_k not in SPLIT_K_CANDIDATES or split_k > triton.cdiv(k, 128):
        raise InvalidLaunchParam(f"Illegal NVFP4 split-K={split_k} for K={k}")
    if n is not None:
        _check_split_workspace(split_k, m, n)


def _check_weight(qdata, scale, per_tensor_scale):
    n, half_k = qdata.shape
    if half_k % 8 or scale.shape != (n, half_k // 8):
        raise ValueError(
            f"NVFP4 scale {tuple(scale.shape)} must be (N, K/16) for qdata "
            f"{tuple(qdata.shape)}"
        )
    if per_tensor_scale.numel() not in (1, n):
        raise ValueError("NVFP4 per_tensor_scale must have 1 or N values")
    if (qdata.dtype, scale.dtype, per_tensor_scale.dtype) != (
        torch.uint8,
        torch.uint8,
        torch.float32,
    ):
        raise ValueError("NVFP4 qdata/scale must be uint8, per_tensor_scale float32")
    if not all(t.is_contiguous() for t in (qdata, scale, per_tensor_scale)):
        raise ValueError("NVFP4 weight tensors must be contiguous")
    if scale.device != qdata.device or per_tensor_scale.device != qdata.device:
        raise ValueError("NVFP4 weight tensors must be on one device")


def _check_static_scale(static_scale, x):
    if static_scale is None:
        return
    if (
        static_scale.numel() != 1
        or static_scale.dtype != torch.float32
        or static_scale.device != x.device
    ):
        raise ValueError(
            "NVFP4 static activation scale must be a one-element float32 tensor "
            "on the activation's device"
        )
    # Only eager calls have values to check: fake tensors carry none, and a
    # CUDA graph capture cannot synchronize.
    if (
        not is_fake(static_scale)
        and static_scale.device.type != "meta"
        and not (static_scale.is_cuda and torch.cuda.is_current_stream_capturing())
        and not bool((torch.isfinite(static_scale) & (static_scale > 0)).all())
    ):
        raise ValueError("NVFP4 static activation scale must be finite and positive")


def _check_operands(x, qdata, scale, per_tensor_scale):
    _check_weight(qdata, scale, per_tensor_scale)
    if x.dim() != 2:
        raise ValueError("NVFP4 activation must be 2-D")
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"NVFP4 activation must be BF16, FP16 or FP32, got {x.dtype}")
    k = x.shape[-1]
    if qdata.shape[-1] * 2 != k:
        raise ValueError(
            f"NVFP4 weight K ({qdata.shape[-1] * 2}) must match activation K ({k})"
        )
    if not x.is_contiguous():
        raise ValueError("NVFP4 activation must be contiguous")
    if x.device != qdata.device:
        raise ValueError("NVFP4 activation and weight must be on one device")


def _check_options(qdata, global_scale, output_dtype, split_k=-1):
    """The ops' optional arguments: ``split_k`` -1 autotunes, an explicit
    ``output_dtype`` is floating point, and ``global_scale`` holds 1 or N
    float32 values, contiguous on the weight's device."""
    if split_k < -1:
        raise InvalidLaunchParam(f"Illegal NVFP4 split-K={split_k}")
    if output_dtype is not None and not output_dtype.is_floating_point:
        raise ValueError(
            f"NVFP4 output dtype must be floating point, got {output_dtype}"
        )
    if global_scale is not None and (
        global_scale.dtype != torch.float32
        or global_scale.numel() not in (1, qdata.shape[0])
        or not global_scale.is_contiguous()
        or global_scale.device != qdata.device
    ):
        raise ValueError(
            "NVFP4 global_scale must be contiguous float32 with 1 or N values on "
            "the weight's device"
        )


@triton.jit
def _fp4(code):
    mag = code & 7
    val = tl.where(
        mag < 2,
        mag.to(tl.float32) * 0.5,
        (((mag >> 1).to(tl.int32) + 126) << 23).to(tl.float32, bitcast=True)
        * (1.0 + (mag & 1).to(tl.float32) * 0.5),
    )
    # OR the sign bit in: float negation of +0 does not yield -0 here.
    sign = (code & 8).to(tl.uint32) << 28
    return (val.to(tl.uint32, bitcast=True) | sign).to(tl.float32, bitcast=True)


# float32(1 / 6) (exactly this FP32 value): block scales multiply by it.
_SIXTH = tl.constexpr(0.1666666716337204)
# Smallest E4M3 block scale (the subnormal 2**-9): the training convention's
# lower clamp.
_MIN_BLOCK_SCALE = tl.constexpr(0.001953125)


@torch._dynamo.assume_constant_result
def nvfp4_training_scale_convention():
    """``ET_CUDA_NVFP4_SCALE_CONVENTION``, read once when a model is traced:
    ``qat`` (default) or ``training`` (diagnostic), see ``_nvfp4_block_scale``."""
    value = os.environ.get("ET_CUDA_NVFP4_SCALE_CONVENTION", "qat")
    if value not in ("qat", "training"):
        raise ValueError("ET_CUDA_NVFP4_SCALE_CONVENTION must be qat or training")
    return value == "training"


@triton.jit
def _nvfp4_block_scale(
    amax, gs, NATIVE_E4M3: tl.constexpr, TRAINING: tl.constexpr = False
):
    """NVFP4 K16 block scale of a block with absolute maximum ``amax`` under
    the global scale ``gs``, for every NVFP4 quantizer (activations, KV
    cache), as ``(E4M3 byte, its FP32 value)``, round to nearest even:

    - default: ``e4m3(clamp((amax * float32(1/6)) * gs, 0, 448))``, the
      fake-quant reference as it runs on CUDA (its division by the Python
      scalar 6.0 is a multiply by the FP32 reciprocal there). A block whose
      scale rounds to 0 quantizes to +0 codes.
    - ``TRAINING`` (``ET_CUDA_NVFP4_SCALE_CONVENTION=training``, diagnostic):
      ``e4m3(clamp((amax * gs) * float32(1/6), 2**-9, 448))``. The orders
      differ at E4M3 ties: amax 3.125 at gs 768 gives 416 by default, 384 here.

    The torch twin is ``nvfp4_tensor.nvfp4_block_scale_reference``."""
    if TRAINING:
        raw = tl.maximum((amax * gs) * _SIXTH, _MIN_BLOCK_SCALE)
    else:
        raw = tl.maximum((amax * _SIXTH) * gs, 0.0)
    scale = _e4m3_encode_nonneg(tl.minimum(raw, 448.0), NATIVE_E4M3)
    return scale, _e4m3_to_f32(scale, NATIVE_E4M3)


@triton.jit
def _block_scale_values(
    x, block_max, gs, NATIVE_E4M3: tl.constexpr, TRAINING: tl.constexpr = False
):
    """K16 E4M3 block scale bytes ``bs`` of ``x`` for the global scale ``gs``
    (``_nvfp4_block_scale``) and the values to round to E2M1, ``x * (gs /
    bs)`` with ``gs / bs`` an IEEE division, +0 where ``bs`` is 0, as the
    reference."""
    scale, sf = _nvfp4_block_scale(block_max, gs, NATIVE_E4M3, TRAINING)
    safe = tl.where(sf != 0, sf, 1.0)
    return scale, tl.where(sf[:, None] != 0, x * tl.div_rn(gs, safe)[:, None], 0.0)


@triton.jit
def _e2m1_round(v, NATIVE_FP4: tl.constexpr):
    """E2M1 codes (sign from the sign bit, so -0 is code 8; NaN -> 0) of
    ``v``, round to nearest even with saturation at 6, packed two per byte
    along the last axis, low nibble first."""
    lo, hi = tl.split(tl.reshape(v, (v.shape[0], v.shape[1] // 2, 2)))
    if NATIVE_FP4:
        lo = tl.where(lo == lo, lo, 0.0)
        hi = tl.where(hi == hi, hi, 0.0)
        return tl.inline_asm_elementwise(
            "{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; mov.b32 $0, {tmp,0,0,0}; }",
            constraints="=r,f,f",
            args=[lo, hi],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        ).to(tl.uint8)
    else:
        a = tl.abs(v)
        c = tl.where(a > 0.25, 1, 0)
        c = tl.where(a >= 0.75, 2, c)
        c = tl.where(a > 1.25, 3, c)
        c = tl.where(a >= 1.75, 4, c)
        c = tl.where(a > 2.5, 5, c)
        c = tl.where(a >= 3.5, 6, c)
        c = tl.where(a > 5.0, 7, c)
        sign = ((v.to(tl.uint32, bitcast=True) >> 28) & 8).to(tl.int32)
        c = tl.where(v == v, c | sign, 0).to(tl.uint8)
        lo, hi = tl.split(tl.reshape(c, (v.shape[0], v.shape[1] // 2, 2)))
        return lo | (hi << 4)


@torch._dynamo.assume_constant_result
def _has_native_e4m3():
    return (
        torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability() >= (8, 9)
    )


@triton.jit
def _e4m3_to_f32(b, NATIVE_E4M3: tl.constexpr):
    """E4M3 bytes to FP32: native on SM89+, else built bit-exactly in integer
    math (no FP32 denormal arithmetic); 0x7F/0xFF decode to NaN either way."""
    if NATIVE_E4M3:
        return b.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    else:
        u = b.to(tl.int32)
        e = (u >> 3) & 15
        normal = (((u & 0x7F) << 20) + (120 << 23)).to(tl.float32, bitcast=True)
        mag = tl.where(e == 0, (u & 7).to(tl.float32) * 0.001953125, normal)
        nan = tl.full(mag.shape, 0x7FC00000, tl.int32).to(tl.float32, bitcast=True)
        mag = tl.where((u & 0x7F) == 0x7F, nan, mag)
        # OR the sign bit in: float negation of +0 does not yield -0 here.
        sign = (u & 0x80) << 24
        return (mag.to(tl.int32, bitcast=True) | sign).to(tl.float32, bitcast=True)


@triton.jit
def _e4m3_encode_nonneg(x, NATIVE_E4M3: tl.constexpr):
    """Non-negative FP32 -> E4M3 byte as ``cvt.rn.satfinite``: round to nearest
    even (subnormals included), saturating at 448, NaN -> 0x7F. Software below
    SM89, bit-exact with the native conversion."""
    if NATIVE_E4M3:
        return x.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    else:
        u = x.to(tl.uint32, bitcast=True)
        normal = ((u + 0x7FFFF + ((u >> 20) & 1)) >> 20).to(tl.int32) - (120 << 3)
        sub = libdevice.rint(x * 512.0).to(tl.int32)
        code = tl.minimum(tl.where(x < 0.015625, sub, normal), 0x7E)
        return tl.where(x == x, code, 0x7F).to(tl.uint8)


@triton.jit
def _fp4_pair_f16(q):
    """Byte of two E2M1 codes -> (low, high) FP32 values times 2**-14, exact."""
    u = q.to(tl.uint32)
    lo = (((u & 8) << 12) | ((u & 7) << 9)).to(tl.uint16)
    hi = (((u & 0x80) << 8) | ((u & 0x70) << 5)).to(tl.uint16)
    return (
        lo.to(tl.float16, bitcast=True).to(tl.float32),
        hi.to(tl.float16, bitcast=True).to(tl.float32),
    )


@triton.jit
def _e4m3_f16(b):
    """Finite E4M3 byte -> FP32 value times 2**-8, exact (FP16 holds every
    finite E4M3 value). Callers pass finite scales (``from_exportable``
    rejects NaN bytes at packing), so no NaN select runs in the hot loops; a
    NaN byte decodes to a finite +-480 here."""
    u = b.to(tl.uint32)
    bits = (((u & 0x80) << 8) | ((u & 0x7F) << 7)).to(tl.uint16)
    return bits.to(tl.float16, bitcast=True).to(tl.float32)


# 2**14 (E2M1 FP16 placement) * 2**8 (E4M3 FP16 placement).
_SOFT_FP4_RESCALE = tl.constexpr(4194304.0)


@triton.jit
def _block_factor(s, pts, DIV_PTS: tl.constexpr):
    """A block's FP32 decode factor from its E4M3 scale value ``s``: ``s *
    pts`` (``pts`` the decode multiplier ``per_tensor_scale``), or with
    ``DIV_PTS`` ``s / pts`` as an IEEE division (``pts`` then holds the
    quantizer's global scale ``gs``, ``CudaNVFP4Tensor.global_scale``)."""
    if DIV_PTS:
        # s / gs from the correctly rounded reciprocal and one FMA correction
        # (Markstein): equal to the IEEE quotient for every E4M3 value and
        # every float32 gs in [2**-119, 2**126) (checked exhaustively), at a
        # fraction of the cost of a division per block in the ALU-bound
        # decode loops. The tensors accept gs in [2**-104, 2**125], which also
        # covers the soft decode's 2**14-prescaled scales ([2**-105, 2**126)).
        r = tl.div_rn(1.0, pts)
        q = s * r
        return tl.fma(tl.fma(-q, pts, s), r, q)
    else:
        return s * pts


@triton.jit
def _decode_pair(q, s, pts, NATIVE: tl.constexpr, DIV_PTS: tl.constexpr = False):
    """Byte of two E2M1 codes, its E4M3 scale byte and the global scale ->
    FP32 (low, high) x (scale x pts), or with ``DIV_PTS`` x (scale / gs) for
    ``pts`` = gs (``_block_factor``): native conversion on SM100, SM103 and
    SM120+, FP16 bit placement elsewhere. The two scales combine in FP32
    before the E2M1 value, as ``CudaNVFP4Tensor.dequantize()`` and the
    vLLM/SGLang decoders do; at ``pts = 1`` the products are exact."""
    if NATIVE:
        packed = tl.inline_asm_elementwise(
            "{ .reg .b8 tmp,z1,z2,z3; mov.b32 {tmp,z1,z2,z3}, $1; cvt.rn.f16x2.e2m1x2 $0, tmp; }",
            constraints="=r,r",
            args=[q.to(tl.uint32)],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )
        lo = (packed & 65535).to(tl.uint16).to(tl.float16, bitcast=True)
        hi = (packed >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
        sf = _block_factor(
            s.to(tl.float8e4nv, bitcast=True).to(tl.float32), pts, DIV_PTS
        )
        return lo.to(tl.float32) * sf, hi.to(tl.float32) * sf
    else:
        lo, hi = _fp4_pair_f16(q)
        # The exact power-of-two rescale first: one rounding in each product
        # (2**14 * fl(s / gs) == fl(2**14 * s / gs) for the accepted gs, which
        # keeps the Markstein quotient exact: see _block_factor).
        sf = _block_factor(_e4m3_f16(s) * _SOFT_FP4_RESCALE, pts, DIV_PTS)
        return lo * sf, hi * sf


def _decode_scale(pts, global_scale):
    """The PTS operand and DIV_PTS flag of weight-decoding kernels: the
    weight's ``global_scale`` (gs) with division when it has one, else its
    ``per_tensor_scale`` with multiplication (``_block_factor``)."""
    if global_scale is None:
        return pts, False
    return global_scale, True


@torch._dynamo.assume_constant_result
def _has_native_fp4_conversion():
    return (
        torch.cuda.is_available()
        and torch.version.hip is None
        and (is_sm100() or torch.cuda.get_device_capability()[0] >= 12)
    )


@triton.jit
def _static_nvfp4_blocks(
    x, gs, NATIVE_FP4: tl.constexpr, NATIVE_E4M3: tl.constexpr, TRAINING: tl.constexpr
):
    """``_fused_activation``'s packed codes [B, 8] and scale bytes [B] of K16
    blocks ``x`` [B, 16] (BF16 values in FP32) for a global scale ``gs``."""
    x = tl.where(x == x, x, 0.0)
    sf, v = _block_scale_values(x, tl.max(tl.abs(x), 1), gs, NATIVE_E4M3, TRAINING)
    return _e2m1_round(v, NATIVE_FP4), sf


@triton.autotune(
    configs=[triton.Config({}, num_warps=w) for w in (4, 8, 16)],
    key=["M", "K", "HAS_STATIC", "QDQ", "NATIVE_FP4", "NATIVE_E4M3"],
    do_bench=autotune_do_bench,
)
@triton.jit
def _fused_activation(
    X,
    Q,
    S,
    G,
    STATIC,
    M,
    K: tl.constexpr,
    HAS_STATIC: tl.constexpr,
    BK: tl.constexpr,
    QDQ: tl.constexpr = False,
    NATIVE_FP4: tl.constexpr = False,
    NATIVE_E4M3: tl.constexpr = False,
    TRAINING: tl.constexpr = False,
    FOLD_GS: tl.constexpr = False,
):
    """One row per program: the global scale and the K16 scales from one
    load. The global scale ``gs`` is ``1 / STATIC`` (IEEE) with a static
    scale, else ``(1 / max(row_amax, 1e-12)) * 2688`` per row, as the
    reference's per-token quantizer. Stores packed codes (Q) and scale bytes
    (S), or with ``QDQ`` the dequantized values ``e2m1 * block scale`` to Q
    (exact in BF16/FP16; the global scale is not folded in). G gets the
    decode multiplier ``1 / gs`` (IEEE) either way."""
    row = tl.program_id(0).to(tl.int64)
    group = tl.arange(0, BK // 16)
    idx = group[:, None] * 16 + tl.arange(0, 16)[None, :]
    x = tl.load(X + row * K + idx, idx < K, 0).to(tl.float32)
    x = tl.where(x == x, x, 0.0)
    block_max = tl.max(tl.abs(x), 1)
    if HAS_STATIC:
        gs = tl.div_rn(1.0, tl.load(STATIC))
    else:
        # The reference's nan_to_num maps an Inf row amax to FLT_MAX.
        amax = tl.minimum(tl.max(block_max, 0), 3.4028234663852886e38)
        gs = tl.div_rn(1.0, tl.maximum(amax, 1e-12)) * 2688.0
    sf, v = _block_scale_values(x, block_max, gs, NATIVE_E4M3, TRAINING)
    packed = _e2m1_round(v, NATIVE_FP4)
    if QDQ:
        scale = _e4m3_to_f32(sf, NATIVE_E4M3)
        if FOLD_GS:
            # The reference's dequantized value e2m1 * fl(bs / gs), rounded
            # once to the output dtype.
            scale = tl.div_rn(scale, gs)
        scale = scale[:, None]
        y = tl.join(_fp4(packed & 15) * scale, _fp4(packed >> 4) * scale)
        y = tl.reshape(y, (BK // 16, 16))
        tl.store(Q + row * K + idx, y.to(Q.dtype.element_ty), idx < K)
    else:
        tl.store(
            Q + row * (K // 2) + group[:, None] * 8 + tl.arange(0, 8)[None, :],
            packed,
            group[:, None] < K // 16,
        )
        tl.store(S + row * (K // 16) + group, sf, group < K // 16)
    tl.store(G + row, tl.div_rn(1.0, gs))


@triton_op("triton::nvfp4_quantize_activation", mutates_args={})
def nvfp4_quantize_activation(
    x: torch.Tensor, static_scale: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``static_scale``: an optional one-element float32 activation global
    scale, read by the kernels at run time (``None``: per-row dynamic)."""
    _check_activation(x, static_scale)
    return _quantize_activation(x, static_scale)


def _check_activation(x, static_scale):
    if x.dim() != 2:
        raise ValueError("NVFP4 activation must be 2-D")
    if x.shape[1] % 16:
        raise ValueError("NVFP4 activation K must be divisible by 16")
    if not x.is_contiguous():
        raise ValueError("NVFP4 activation must be contiguous")
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        why = ""
        if x.dtype.is_floating_point and x.dtype.itemsize == 1:
            why = ": NVFP4 values reach 6 x 448 = 2688, which FP8 cannot represent"
        raise ValueError(
            f"NVFP4 activation must be BF16, FP16 or FP32, got {x.dtype}{why}"
        )
    _check_static_scale(static_scale, x)


def _launch_activation(x, static_scale, q, s, fold_global_scale=False):
    # FP16 and FP32 activations quantize as their BF16 casts, as the
    # fake-quant reference does; BF16 launches are unchanged.
    if x.dtype != torch.bfloat16:
        x = x.to(torch.bfloat16)
    m, k = x.shape
    g = torch.empty((m,), device=x.device, dtype=torch.float32)
    has_static = static_scale is not None
    launch_nvfp4_kernel(
        _fused_activation,
        (m,),
        (
            x,
            q,
            s,
            g,
            static_scale if has_static else g,
            m,
            k,
            has_static,
            triton.next_power_of_2(k),
        ),
        5,
        QDQ=q.dtype != torch.uint8,
        NATIVE_FP4=_has_native_fp4_conversion(),
        NATIVE_E4M3=_has_native_e4m3(),
        TRAINING=nvfp4_training_scale_convention(),
        FOLD_GS=fold_global_scale,
    )
    return g


def _quantize_activation(x, static_scale):
    """NVFP4 activations ``(codes [M, K/2], E4M3 scales [M, K/16], g [M])``.
    Unchecked: the public ops validate once at entry, and launch timing calls
    this on random stand-ins whose values mean nothing."""
    m, k = x.shape
    q = torch.empty((m, k // 2), device=x.device, dtype=torch.uint8)
    s = torch.empty((m, k // 16), device=x.device, dtype=torch.uint8)
    return q, s, _launch_activation(x, static_scale, q, s)


def _qdq_activation(x, static_scale, fold_global_scale=False):
    """The same NVFP4 activations as ``_quantize_activation``, dequantized
    without the row global scale: ``(y [M, K], g [M])`` with ``y`` in x's
    dtype (BF16 for FP32 inputs), every value ``e2m1 * block scale`` exactly
    (FP16 and FP32 inputs quantize as their BF16 casts).
    With ``fold_global_scale``, ``y`` is the reference's dequantized
    activation ``e2m1 * fl(block scale / gs)`` rounded once to that dtype
    (``g`` is still returned, for information). Unchecked, like
    ``_quantize_activation``."""
    dtype = torch.bfloat16 if x.dtype == torch.float32 else x.dtype
    y = torch.empty(x.shape, device=x.device, dtype=dtype)
    return y, _launch_activation(x, static_scale, y, y, fold_global_scale)


@triton_op("triton::nvfp4_act_qdq", mutates_args={})
def nvfp4_act_qdq(
    x: torch.Tensor,
    static_scale: torch.Tensor | None = None,
    fold_global_scale: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """NVFP4-quantized activations as ``(y, g)``: ``y * g[:, None]`` are the
    NVFP4 activation values, ``y`` exact in its 16-bit dtype; with
    ``fold_global_scale`` ``y`` is ``e2m1 * fl(bs / gs)`` rounded to that
    dtype, the dequantized activation a fake-quantized reference computes."""
    _check_activation(x, static_scale)
    return _qdq_activation(x, static_scale, fold_global_scale)


_SMALL_M_CONFIGS = [
    triton.Config(
        {"BM": 16, "BN": 32, "BK": 512, "GROUP_M": 1}, num_warps=2, num_stages=3
    ),
    triton.Config(
        {"BM": 16, "BN": 32, "BK": 512, "GROUP_M": 1}, num_warps=4, num_stages=3
    ),
    triton.Config(
        {"BM": 16, "BN": 64, "BK": 512, "GROUP_M": 1}, num_warps=4, num_stages=3
    ),
    triton.Config(
        {"BM": 16, "BN": 32, "BK": 256, "GROUP_M": 1}, num_warps=2, num_stages=3
    ),
    triton.Config(
        {"BM": 16, "BN": 32, "BK": 256, "GROUP_M": 1}, num_warps=2, num_stages=2
    ),
    triton.Config(
        {"BM": 16, "BN": 32, "BK": 512, "GROUP_M": 1}, num_warps=2, num_stages=2
    ),
    triton.Config(
        {"BM": 16, "BN": 32, "BK": 512, "GROUP_M": 1}, num_warps=4, num_stages=2
    ),
    triton.Config(
        {"BM": 16, "BN": 64, "BK": 512, "GROUP_M": 1}, num_warps=4, num_stages=2
    ),
    triton.Config(
        {"BM": 16, "BN": 64, "BK": 256, "GROUP_M": 1}, num_warps=2, num_stages=2
    ),
    triton.Config(
        {"BM": 16, "BN": 64, "BK": 512, "GROUP_M": 1}, num_warps=8, num_stages=2
    ),
    triton.Config(
        {"BM": 32, "BN": 32, "BK": 512, "GROUP_M": 1}, num_warps=2, num_stages=2
    ),
    triton.Config(
        {"BM": 16, "BN": 128, "BK": 256, "GROUP_M": 1}, num_warps=2, num_stages=2
    ),
    triton.Config(
        {"BM": 16, "BN": 128, "BK": 256, "GROUP_M": 1}, num_warps=4, num_stages=2
    ),
    triton.Config(
        {"BM": 16, "BN": 64, "BK": 512, "GROUP_M": 1}, num_warps=2, num_stages=3
    ),
    triton.Config(
        {"BM": 16, "BN": 64, "BK": 512, "GROUP_M": 1}, num_warps=2, num_stages=2
    ),
]
_SMALL_M_CONFIGS += [
    triton.Config(
        {"BM": 16, "BN": 128, "BK": 256, "GROUP_M": 1}, num_warps=2, num_stages=1
    ),
    triton.Config(
        {"BM": 16, "BN": 128, "BK": 256, "GROUP_M": 1}, num_warps=4, num_stages=1
    ),
    triton.Config(
        {"BM": 16, "BN": 32, "BK": 256, "GROUP_M": 1}, num_warps=2, num_stages=1
    ),
    triton.Config(
        {"BM": 16, "BN": 64, "BK": 256, "GROUP_M": 1}, num_warps=2, num_stages=1
    ),
    triton.Config(
        {"BM": 16, "BN": 32, "BK": 512, "GROUP_M": 1}, num_warps=2, num_stages=1
    ),
    triton.Config(
        {"BM": 16, "BN": 32, "BK": 512, "GROUP_M": 1}, num_warps=4, num_stages=1
    ),
    triton.Config(
        {"BM": 16, "BN": 64, "BK": 512, "GROUP_M": 1}, num_warps=2, num_stages=1
    ),
    triton.Config(
        {"BM": 16, "BN": 64, "BK": 512, "GROUP_M": 1}, num_warps=4, num_stages=1
    ),
    triton.Config(
        {"BM": 16, "BN": 64, "BK": 512, "GROUP_M": 1}, num_warps=8, num_stages=1
    ),
    triton.Config(
        {"BM": 32, "BN": 32, "BK": 512, "GROUP_M": 1}, num_warps=2, num_stages=1
    ),
]


def _prune_w4a4(configs, named_args, **kwargs):
    values = {**named_args, **kwargs}
    eligible = (
        configs
        if _size_hint(values["M"]) <= 4
        else [c for c in configs if c not in _SMALL_M_CONFIGS]
    )
    return prune_nvfp4_stages(eligible, named_args, **kwargs)


@triton.autotune(
    configs=[
        triton.Config(
            {"BM": bm, "BN": bn, "BK": bk, "GROUP_M": gm}, num_warps=w, num_stages=st
        )
        for bm, bn, bk, gm, w, st in [
            (32, 32, 128, 1, 4, 2),
            (32, 64, 128, 1, 4, 2),
            (64, 64, 128, 1, 4, 3),
            (64, 128, 128, 1, 4, 3),
            (128, 64, 128, 1, 4, 3),
            (64, 128, 256, 1, 8, 2),
            (64, 128, 128, 8, 4, 3),
            (128, 64, 128, 8, 4, 3),
            # M=4096 search leaders: Q/O and the large FFN projections
            # need larger M tiles; KV benefits from a wider K tile.
            (128, 128, 128, 1, 8, 3),
            (128, 128, 128, 8, 8, 3),
            (256, 128, 128, 1, 8, 2),
            (256, 128, 128, 4, 8, 2),
            (256, 128, 128, 8, 8, 2),
            (256, 128, 128, 16, 8, 2),
            (128, 64, 256, 1, 4, 3),
            (128, 64, 256, 4, 4, 3),
            (128, 64, 256, 8, 4, 3),
            (128, 64, 256, 16, 4, 3),
            (128, 64, 256, 1, 8, 3),
            (128, 64, 256, 8, 8, 3),
            (256, 128, 128, 128, 8, 2),
            (256, 128, 128, 64, 8, 2),
            (128, 128, 128, 64, 4, 4),
            (128, 128, 128, 32, 4, 4),
            (128, 128, 128, 1, 4, 4),
            (128, 256, 128, 16, 8, 3),
            (128, 256, 128, 32, 8, 3),
            (32, 32, 128, 1, 4, 1),
            (32, 64, 128, 1, 4, 1),
        ]
    ]
    + _SMALL_M_CONFIGS,
    key=["M", "N", "K", "SPLIT_K", "ROW_PTS"],
    prune_configs_by={"early_config_prune": _prune_w4a4},
    do_bench=autotune_do_bench,
)
@triton.jit
def _w4a4(
    A,
    AS,
    AG,
    B,
    BS,
    PTS,
    C,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    ROW_PTS: tl.constexpr = False,
    WEIGHT_MAJOR: tl.constexpr = False,
):
    pid = tl.program_id(0)
    split = tl.program_id(1)
    nm = tl.cdiv(M, BM)
    nn = tl.cdiv(N, BN)
    first = (pid // (GROUP_M * nn)) * GROUP_M
    gm = tl.minimum(nm - first, GROUP_M)
    m = ((first + pid % gm) * BM + tl.arange(0, BM)).to(tl.int64)
    n = (((pid % (GROUP_M * nn)) // gm) * BN + tl.arange(0, BN)).to(tl.int64)
    kp = tl.arange(0, BK // 2)
    sp = tl.arange(0, BK // 16)
    if WEIGHT_MAJOR:
        # As in _gate_up: 128 weight rows on tcgen05's fixed M dimension.
        acc = tl.zeros((BN, BM), tl.float32)
        # Split K where the K128 tiles do, so that no partial, and no output,
        # rounds differently. Reads start on the 128-byte line below.
        span: tl.constexpr = tl.cdiv(K, 128 * SPLIT_K) * 128
        first = split * span
        stop = tl.minimum(first + span, K)
        start = first // 256 * 256
        chunk: tl.constexpr = tl.cdiv(span + span % 256, BK)
    else:
        acc = tl.zeros((BM, BN), tl.float32)
        chunk: tl.constexpr = tl.cdiv(K, BK * SPLIT_K)
    for off in range(chunk):
        if WEIGHT_MAJOR:
            k = start // 2 + off * (BK // 2) + kp
            s = start // 16 + off * (BK // 16) + sp
            k_mask = (k >= first // 2) & (k < stop // 2)
            s_mask = (s >= first // 16) & (s < stop // 16)
        else:
            block = split * chunk + off
            k = block * (BK // 2) + kp
            s = block * (BK // 16) + sp
            k_mask = k < K // 2
            s_mask = s < K // 16
        a = tl.load(
            A + m[:, None] * (K // 2) + k[None, :],
            (m[:, None] < M) & k_mask[None, :],
            0,
        )
        b = tl.load(
            B + n[None, :] * (K // 2) + k[:, None],
            (n[None, :] < N) & k_mask[:, None],
            0,
        )
        sa = tl.load(
            AS + m[:, None] * (K // 16) + s[None, :],
            (m[:, None] < M) & s_mask[None, :],
            0,
        ).to(tl.float8e4nv, bitcast=True)
        sb = tl.load(
            BS + n[:, None] * (K // 16) + s[None, :],
            (n[:, None] < N) & s_mask[None, :],
            0,
        ).to(tl.float8e4nv, bitcast=True)
        if WEIGHT_MAJOR:
            acc = tl.dot_scaled(tl.trans(b), sb, "e2m1", tl.trans(a), sa, "e2m1", acc)
        else:
            acc = tl.dot_scaled(a, sa, "e2m1", b, sb, "e2m1", acc)
    if WEIGHT_MAJOR:
        acc = tl.trans(acc)
    g = tl.load(AG + m, m < M, 0)
    if ROW_PTS:
        pts = tl.load(PTS + n, n < N, 0)[None, :]
    else:
        pts = tl.load(PTS)
    value = acc if SPLIT_K > 1 else _global_scale(acc, g[:, None], pts)
    offsets, _ = _partial_offsets(split, m[:, None] * N + n[None, :], M, N)
    tl.store(C + offsets, value, (m[:, None] < M) & (n[None, :] < N))


_w4a4_sm100 = sm100_scaled_gemm(_w4a4, prefill=True)
_w4a4_sm100_small = sm100_scaled_gemm(_w4a4, weight_major=(512, 3))


def _launch_w4a4_kernel(kernel, max_rows, *args, **constexprs):
    """Launches ``_w4a4`` with ``kernel``'s tiles, or SM100's: by the bound
    on M, since a tuned pick is looked up by the example M alone."""
    if not is_sm100():
        # PyTorch analyzes a kernel only with every argument passed.
        constexprs["WEIGHT_MAJOR"] = False
    elif max_rows is not None and max_rows <= 16:
        kernel = _w4a4_sm100_small
    else:
        kernel = _w4a4_sm100
    launch_nvfp4_kernel(kernel, *args, **constexprs)


@triton.jit
def _global_scale(acc, g, pts):
    """acc * (g * pts): the activation and weight global scales combined in
    FP32 first, as vLLM's NVFP4 GEMM alpha. Unsplit epilogues and split-K
    reducers both scale here, so the split count cannot change the result.
    Only where g * pts itself leaves FP32's normal range do the two scales
    apply one at a time."""
    s = g * pts
    normal = (tl.abs(s) >= 1.1754943508222875e-38) & (
        tl.abs(s) <= 3.4028234663852886e38
    )
    return tl.where(normal, acc * s, acc * g * pts)


@triton.jit
def _partial_offsets(split, index, M, N: tl.constexpr):
    plane = tl.cast(M, tl.int64) * N
    return tl.cast(split, tl.int64) * plane + tl.cast(index, tl.int64), plane


@triton.jit
def _reduce_partials(
    P,
    G,
    PTS,
    Y,
    M,
    N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
    ROW_PTS: tl.constexpr = False,
):
    """Sums split-K partials, then scales once: ``SCALE`` 0 keeps the sum, 1
    multiplies by the row activation scale ``G`` (weights already carry
    ``PTS``), 2 applies ``_global_scale`` with ``G`` and ``PTS``."""
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    splits = tl.arange(0, SPLIT_K)
    offsets, plane = _partial_offsets(splits[:, None], index[None, :], M, N)
    partial = tl.load(P + offsets, index[None, :] < plane, 0)
    value = tl.sum(partial, 0)
    if SCALE == 1:
        value = value * tl.load(G + index // N, index < plane, 0)
    if SCALE == 2:
        if ROW_PTS:
            pts = tl.load(PTS + index % N, index < plane, 0)
        else:
            pts = tl.load(PTS)
        value = _global_scale(value, tl.load(G + index // N, index < plane, 0), pts)
    tl.store(Y + index, value, index < plane)


def _launch_w4a4_impl(
    x, qdata, scale, pts, static_scale, max_rows, *, split_k, output_dtype=None
):
    m, k = x.shape
    n = qdata.shape[0]
    _check_split(k, split_k, m=max_rows, n=n)
    a, sa, g = _quantize_activation(x, static_scale)
    out = torch.empty((m, n), device=x.device, dtype=output_dtype or x.dtype)
    partial = (
        torch.empty((split_k, m, n), device=x.device, dtype=torch.float32)
        if split_k > 1
        else out
    )

    def grid(meta):
        return (triton.cdiv(m, meta["BM"]) * triton.cdiv(n, meta["BN"]), split_k)

    _launch_w4a4_kernel(
        _w4a4,
        max_rows,
        grid,
        (a, sa, g, qdata, scale, pts, partial, m, n, k, split_k),
        7,
        ROW_PTS=pts.numel() != 1,
    )
    if split_k > 1 and not _QUEUING_ONLY.get():
        wrap_triton(_reduce_partials)[(triton.cdiv(m * n, 256),)](
            partial,
            g,
            pts,
            out,
            m,
            n,
            split_k,
            2,
            256,
            ROW_PTS=pts.numel() != 1,
        )
    return out


_launch_w4a4 = autotune_launch_param(
    "split_k",
    SPLIT_K_CANDIDATES,
    candidate_prepass=_compile_every_candidate_at_once,
)(_launch_w4a4_impl)


@triton_op("triton::nvfp4_nvfp4_gemm", mutates_args={})
def nvfp4_nvfp4_gemm(
    x: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    per_tensor_scale: torch.Tensor,
    static_scale: torch.Tensor | None = None,
    split_k: int = -1,
    output_dtype: torch.dtype | None = None,
    global_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """NVFP4 activations x NVFP4 weights; the output is ``output_dtype`` or
    ``x.dtype``. Native FP4 tensor cores on SM100, SM103 and SM120+
    (``e2m1 * e4m3`` products exact, ``per_tensor_scale`` in the FP32 epilogue);
    elsewhere the same quantizer's dequantized activations with the row global
    scale folded in, ``e2m1 * fl(block scale / gs)`` rounded once to 16 bits
    as a fake-quantized reference computes them (``nvfp4_act_qdq(...,
    fold_global_scale=True)``), run the BF16-activation tile with
    ``dequantize()``'s weights (``global_scale``: decoded as ``e2m1 * (s /
    gs)``) and no further row scaling. ``global_scale`` is validated on both
    routes but only changes the emulated weight decode."""
    _check_operands(x, qdata, scale, per_tensor_scale)
    _check_static_scale(static_scale, x)
    _check_options(qdata, global_scale, output_dtype, split_k)
    kwargs = {} if split_k < 0 else {"split_k": split_k}
    max_rows = _max_rows(x.shape[0])
    if not _has_native_fp4_conversion():
        y, _ = _qdq_activation(x, static_scale, fold_global_scale=True)
        launch = _launch_w4a16 if split_k < 0 else _launch_w4a16_impl
        return launch(
            y,
            qdata,
            scale,
            per_tensor_scale,
            max_rows,
            output_dtype=output_dtype or x.dtype,
            global_scale=global_scale,
            **kwargs,
        )
    launch = _launch_w4a4 if split_k < 0 else _launch_w4a4_impl
    if output_dtype is not None:
        kwargs["output_dtype"] = output_dtype
    return launch(x, qdata, scale, per_tensor_scale, static_scale, max_rows, **kwargs)


@triton.jit
def _scaled_pair(q, sf, HALF2: tl.constexpr):
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 tmp,z1,z2,z3; mov.b32 {tmp,z1,z2,z3}, $1; cvt.rn.f16x2.e2m1x2 $0, tmp; }",
        constraints="=r,r",
        args=[q.to(tl.uint32)],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    if HALF2:
        # E2M1*E4M3 needs <=6 significant bits. The nonzero magnitude
        # range [2**-10, 2688] is normal FP16, so packed multiply is exact.
        sf_bits = sf.to(tl.float16).to(tl.uint16, bitcast=True).to(tl.uint32)
        sf_pair = sf_bits | (sf_bits << 16)
        packed = tl.inline_asm_elementwise(
            "mul.rn.f16x2 $0, $1, $2;",
            constraints="=r,r,r",
            args=[packed, sf_pair],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )
    lo = (packed & 65535).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    hi = (packed >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    if not HALF2:
        lo = lo * sf
        hi = hi * sf
    return lo, hi


@triton.jit
def _gemv_half2(
    X,
    Q,
    S,
    PTS,
    AG,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    SPLIT: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    ROW_PTS: tl.constexpr = False,
    UNIT_SCALE: tl.constexpr = False,
    ACT_SCALE: tl.constexpr = False,
    DIV_PTS: tl.constexpr = False,
):
    n = (tl.program_id(0) * BN + tl.arange(0, BN)).to(tl.int64)
    m = tl.program_id(1).to(tl.int64)
    split = tl.program_id(2)
    chunk: tl.constexpr = tl.cdiv(K, BK * SPLIT) * BK
    pair = split * (chunk // 2) + tl.arange(0, BK // 2)
    acc = tl.zeros((BN, BK // 2), tl.float32)
    if UNIT_SCALE:
        pts = 1.0
    elif ROW_PTS:
        pts = tl.load(PTS + n, n < N, 0)[:, None]
    else:
        pts = tl.load(PTS)
    for off in range(tl.cdiv(chunk, BK)):
        kk = pair + off * (BK // 2)
        mask = (n[:, None] < N) & (kk[None, :] < K // 2)
        q = tl.load(Q + n[:, None] * (K // 2) + kk[None, :], mask, 0)
        # One scale load per K16 group, broadcast to its eight byte pairs.
        group = split * (chunk // 16) + off * (BK // 16) + tl.arange(0, BK // 16)
        sf = tl.load(
            S + n[:, None] * (K // 16) + group[None, :],
            (n[:, None] < N) & (group[None, :] < K // 16),
            0,
        ).to(tl.float8e4nv, bitcast=True)
        # The packed half2 multiply by the block scale is the reference
        # product only at global scale 1; otherwise the two scales combine
        # in FP32 before the E2M1 value.
        if UNIT_SCALE:
            sf = sf.to(tl.float16)
        else:
            sf = _block_factor(sf.to(tl.float32), pts, DIV_PTS)
        sf = tl.broadcast_to(sf[:, :, None], (BN, BK // 16, 8)).reshape((BN, BK // 2))
        lo, hi = _scaled_pair(q, sf, UNIT_SCALE)
        if UNIT_SCALE and X.dtype.element_ty == tl.bfloat16:
            w0, w1 = lo, hi
        elif X.dtype.element_ty == tl.bfloat16:
            packed_bf16 = tl.inline_asm_elementwise(
                "cvt.rn.bf16x2.f32 $0, $2, $1;",
                constraints="=r,f,f",
                args=[lo, hi],
                dtype=tl.uint32,
                is_pure=True,
                pack=1,
            )
            w0 = (packed_bf16 << 16).to(tl.float32, bitcast=True)
            w1 = (packed_bf16 & 0xFFFF0000).to(tl.float32, bitcast=True)
        else:
            w0 = lo.to(X.dtype.element_ty).to(tl.float32)
            w1 = hi.to(X.dtype.element_ty).to(tl.float32)
        x0 = tl.load(X + m * K + kk * 2, kk < K // 2, 0).to(tl.float32)
        x1 = tl.load(X + m * K + kk * 2 + 1, kk < K // 2, 0).to(tl.float32)
        acc = tl.fma(w0, x0[None, :], acc)
        acc = tl.fma(w1, x1[None, :], acc)
    val = tl.sum(acc, 1)
    if ACT_SCALE and SPLIT == 1:
        val = val * tl.load(AG + m)
    offsets, _ = _partial_offsets(split, m.to(tl.int64) * N + n, M, N)
    tl.store(Y + offsets, val, n < N)


@triton.jit
def _gemv_original(
    X,
    Q,
    S,
    PTS,
    AG,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    SPLIT: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    NATIVE: tl.constexpr,
    ROW_PTS: tl.constexpr = False,
    UNIT_SCALE: tl.constexpr = False,
    ACT_SCALE: tl.constexpr = False,
    DIV_PTS: tl.constexpr = False,
):
    n = (tl.program_id(0) * BN + tl.arange(0, BN)).to(tl.int64)
    m = tl.program_id(1).to(tl.int64)
    split = tl.program_id(2)
    chunk: tl.constexpr = tl.cdiv(K, BK * SPLIT) * BK
    pair = split * (chunk // 2) + tl.arange(0, BK // 2)
    acc = tl.zeros((BN, BK // 2), tl.float32)
    if UNIT_SCALE:
        pts = 1.0
    elif ROW_PTS:
        pts = tl.load(PTS + n, n < N, 0)[:, None]
    else:
        pts = tl.load(PTS)
    for off in range(tl.cdiv(chunk, BK)):
        kk = pair + off * (BK // 2)
        mask = (n[:, None] < N) & (kk[None, :] < K // 2)
        q = tl.load(Q + n[:, None] * (K // 2) + kk[None, :], mask, 0)
        sb = tl.load(S + n[:, None] * (K // 16) + kk[None, :] // 8, mask, 0)
        lo, hi = _decode_pair(q, sb, pts, NATIVE, DIV_PTS)
        # Unit-scale E2M1*E4M3 products have <=6 significant bits: exact in BF16.
        if UNIT_SCALE and X.dtype.element_ty == tl.bfloat16:
            w0, w1 = lo, hi
        else:
            w0 = lo.to(X.dtype.element_ty).to(tl.float32)
            w1 = hi.to(X.dtype.element_ty).to(tl.float32)
        x0 = tl.load(X + m * K + kk * 2, kk < K // 2, 0).to(tl.float32)
        x1 = tl.load(X + m * K + kk * 2 + 1, kk < K // 2, 0).to(tl.float32)
        acc += w0 * x0[None, :] + w1 * x1[None, :]
    val = tl.sum(acc, 1)
    if ACT_SCALE and SPLIT == 1:
        val = val * tl.load(AG + m)
    offsets, _ = _partial_offsets(split, m.to(tl.int64) * N + n, M, N)
    tl.store(Y + offsets, val, n < N)


@triton.autotune(
    configs=[
        triton.Config({"BN": bn, "BK": bk, "HALF2": half}, num_warps=w, num_stages=st)
        for bn, bk, w in [
            (4, 256, 8),
            (4, 512, 4),
            (8, 256, 4),
            (8, 512, 4),
            (8, 1024, 8),
            (16, 256, 4),
            (16, 512, 4),
            (16, 512, 8),
            (16, 1024, 8),
            (32, 256, 4),
        ]
        for half in (False, True)
        for st in (1, 2, 3)
    ],
    key=["M", "N", "K", "SPLIT", "NATIVE", "ROW_PTS", "UNIT_SCALE", "ACT_SCALE"],
    prune_configs_by={"early_config_prune": prune_nvfp4_stages},
    do_bench=autotune_do_bench,
)
@triton.jit
def _gemv(
    X,
    Q,
    S,
    PTS,
    AG,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    SPLIT: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    NATIVE: tl.constexpr,
    HALF2: tl.constexpr = False,
    ROW_PTS: tl.constexpr = False,
    UNIT_SCALE: tl.constexpr = False,
    ACT_SCALE: tl.constexpr = False,
    DIV_PTS: tl.constexpr = False,
):
    if NATIVE and HALF2:
        _gemv_half2(
            X,
            Q,
            S,
            PTS,
            AG,
            Y,
            M,
            N,
            K,
            SPLIT,
            BN,
            BK,
            ROW_PTS,
            UNIT_SCALE,
            ACT_SCALE,
            DIV_PTS,
        )
    else:
        _gemv_original(
            X,
            Q,
            S,
            PTS,
            AG,
            Y,
            M,
            N,
            K,
            SPLIT,
            BN,
            BK,
            NATIVE,
            ROW_PTS,
            UNIT_SCALE,
            ACT_SCALE,
            DIV_PTS,
        )


def _launch_gemv_impl(
    x,
    qdata,
    scale,
    pts,
    max_rows,
    unit_scale=False,
    act_scale_rows=None,
    *,
    split_k,
    output_dtype=None,
    global_scale=None,
):
    """``act_scale_rows``: FP32 per-row scales applied once in the FP32
    epilogue (the global scales of quantize-dequantized activations).
    ``global_scale``: the weight's ``gs``; decode with ``s / gs`` instead of
    ``s * pts`` (``CudaNVFP4Tensor.global_scale``)."""
    pts, div_pts = _decode_scale(pts, global_scale)
    m, k = x.shape
    n = qdata.shape[0]
    if split_k not in SPLIT_K_CANDIDATES:
        raise InvalidLaunchParam(f"Illegal NVFP4 GEMV split-K={split_k}")
    _check_split_workspace(split_k, max_rows, n)
    act_scale = act_scale_rows is not None
    out = torch.empty((m, n), device=x.device, dtype=output_dtype or x.dtype)
    partial = (
        torch.empty((split_k, m, n), device=x.device, dtype=torch.float32)
        if split_k > 1
        else out
    )

    def grid(meta):
        return (triton.cdiv(n, meta["BN"]), m, split_k)

    launch_nvfp4_kernel(
        _gemv,
        grid,
        (
            x,
            qdata,
            scale,
            pts,
            act_scale_rows if act_scale else pts,
            partial,
            m,
            n,
            k,
            split_k,
        ),
        6,
        NATIVE=_has_native_fp4_conversion(),
        ROW_PTS=pts.numel() != 1,
        UNIT_SCALE=unit_scale,
        ACT_SCALE=act_scale,
        DIV_PTS=div_pts,
    )
    if split_k > 1 and not _QUEUING_ONLY.get():
        wrap_triton(_reduce_partials)[(triton.cdiv(m * n, 256),)](
            partial,
            act_scale_rows if act_scale else pts,
            pts,
            out,
            m,
            n,
            split_k,
            int(act_scale),
            256,
            # SCALE 0/1 never reads PTS: the decoded weights carry it.
            ROW_PTS=False,
        )
    return out


_launch_gemv = autotune_launch_param(
    "split_k",
    SPLIT_K_CANDIDATES,
    candidate_prepass=_compile_every_candidate_at_once,
)(_launch_gemv_impl)


@triton_op("triton::nvfp4_bf16_decode", mutates_args={})
def nvfp4_bf16_decode(
    x: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    per_tensor_scale: torch.Tensor,
    split_k: int = -1,
    unit_scale: bool = False,
    global_scale: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """NVFP4 GEMV for small M; the output is ``output_dtype`` or ``x.dtype``.
    With ``global_scale`` (gs) the weights decode as ``e2m1 * (s / gs)``.

    Scale bytes must be finite E4M3 (no 0x7F/0xFF), as
    ``CudaNVFP4Tensor.from_exportable`` checks; it is not checked here.
    ``unit_scale=True`` skips the global scale and requires the
    ``CudaNVFP4Tensor.unit_scale`` contract (global scale 1). M is grid axis 1,
    so at most 65535.
    """
    _check_operands(x, qdata, scale, per_tensor_scale)
    _check_options(qdata, global_scale, output_dtype, split_k)
    max_rows = _max_rows(x.shape[0])
    if max_rows is None or max_rows > 65535:
        raise ValueError("NVFP4 GEMV supports at most 65535 rows")
    args = (x, qdata, scale, per_tensor_scale, max_rows, unit_scale)
    kwargs = {"global_scale": global_scale, "output_dtype": output_dtype}
    if split_k < 0:
        return _launch_gemv(*args, **kwargs)
    return _launch_gemv_impl(*args, split_k=split_k, **kwargs)


@triton.autotune(
    configs=[
        triton.Config(
            {"BM": bm, "BN": bn, "BK": bk, "GROUP_M": gm}, num_warps=w, num_stages=st
        )
        for bm, bn, bk, gm, w in [
            (16, 64, 64, 1, 4),
            (32, 64, 64, 1, 4),
            (64, 64, 64, 1, 4),
            (64, 128, 64, 1, 8),
            (32, 64, 128, 1, 4),
            (64, 64, 128, 1, 4),
            (64, 128, 64, 8, 8),
            (128, 64, 64, 1, 4),
            (128, 64, 64, 8, 4),
            (128, 64, 64, 8, 8),
            (128, 64, 128, 8, 8),
            (128, 64, 128, 1, 8),
        ]
        for st in (1, 2, 3)
    ],
    key=["M", "N", "K", "SPLIT_K", "NATIVE", "ROW_PTS", "ACT_SCALE"],
    prune_configs_by={"early_config_prune": prune_nvfp4_stages},
    do_bench=autotune_do_bench,
)
@triton.jit
def _w4a16(
    X,
    Q,
    S,
    PTS,
    AG,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    NATIVE: tl.constexpr = False,
    ROW_PTS: tl.constexpr = False,
    ACT_SCALE: tl.constexpr = False,
    DIV_PTS: tl.constexpr = False,
):
    pid = tl.program_id(0)
    split = tl.program_id(1)
    nm, nn = tl.cdiv(M, BM), tl.cdiv(N, BN)
    first = (pid // (GROUP_M * nn)) * GROUP_M
    gm = tl.minimum(nm - first, GROUP_M)
    m = ((first + pid % gm) * BM + tl.arange(0, BM)).to(tl.int64)
    n = (((pid % (GROUP_M * nn)) // gm) * BN + tl.arange(0, BN)).to(tl.int64)
    ki = tl.arange(0, BK)
    pi = tl.arange(0, BK // 2)
    acc = tl.zeros((BM, BN), tl.float32)
    if ROW_PTS:
        pts = tl.load(PTS + n, n < N, 0)[:, None]
    else:
        pts = tl.load(PTS)
    chunk: tl.constexpr = tl.cdiv(K, BK * SPLIT_K)
    for off in range(chunk):
        block = split * chunk + off
        kk = ki + block * BK
        pair = pi + block * (BK // 2)
        a = tl.load(
            X + m[:, None] * K + kk[None, :], (m[:, None] < M) & (kk[None, :] < K), 0
        )
        mask = (n[:, None] < N) & (pair[None, :] < K // 2)
        q = tl.load(Q + n[:, None] * (K // 2) + pair[None, :], mask, 0)
        sb = tl.load(S + n[:, None] * (K // 16) + pair[None, :] // 8, mask, 0)
        lo, hi = _decode_pair(q, sb, pts, NATIVE, DIV_PTS)
        w0 = lo.to(X.dtype.element_ty)
        w1 = hi.to(X.dtype.element_ty)
        b = tl.trans(tl.join(w0, w1).reshape((BN, BK)))
        acc = tl.dot(a, b, acc)
    if ACT_SCALE and SPLIT_K == 1:
        acc = acc * tl.load(AG + m, m < M, 0)[:, None]
    tl.store(
        Y + split.to(tl.int64) * M * N + m[:, None] * N + n[None, :],
        acc,
        (m[:, None] < M) & (n[None, :] < N),
    )


def _launch_w4a16_impl(
    x,
    qdata,
    scale,
    pts,
    max_rows,
    act_scale_rows=None,
    *,
    split_k,
    output_dtype=None,
    global_scale=None,
):
    """``act_scale_rows`` and ``global_scale`` as in ``_launch_gemv_impl``."""
    pts, div_pts = _decode_scale(pts, global_scale)
    m, k = x.shape
    n = qdata.shape[0]
    _check_split(k, split_k, m=max_rows, n=n)
    act_scale = act_scale_rows is not None
    output_dtype = output_dtype or x.dtype
    if x.dtype == torch.float32:
        x = x.to(torch.bfloat16)
    out = torch.empty((m, n), device=x.device, dtype=output_dtype)
    partial = (
        torch.empty((split_k, m, n), device=x.device, dtype=torch.float32)
        if split_k > 1
        else out
    )

    def grid(meta):
        return (triton.cdiv(m, meta["BM"]) * triton.cdiv(n, meta["BN"]), split_k)

    launch_nvfp4_kernel(
        _w4a16,
        grid,
        (
            x,
            qdata,
            scale,
            pts,
            act_scale_rows if act_scale else pts,
            partial,
            m,
            n,
            k,
            split_k,
        ),
        6,
        NATIVE=_has_native_fp4_conversion(),
        ROW_PTS=pts.numel() != 1,
        ACT_SCALE=act_scale,
        DIV_PTS=div_pts,
    )
    if split_k > 1 and not _QUEUING_ONLY.get():
        wrap_triton(_reduce_partials)[(triton.cdiv(m * n, 256),)](
            partial,
            act_scale_rows if act_scale else pts,
            pts,
            out,
            m,
            n,
            split_k,
            int(act_scale),
            256,
            # SCALE 0/1 never reads PTS: the decoded weights carry it.
            ROW_PTS=False,
        )
    return out


_launch_w4a16 = autotune_launch_param(
    "split_k",
    SPLIT_K_CANDIDATES,
    candidate_prepass=_compile_every_candidate_at_once,
)(_launch_w4a16_impl)


@triton_op("triton::nvfp4_bf16_gemm", mutates_args={})
def nvfp4_bf16_gemm(
    x: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    per_tensor_scale: torch.Tensor,
    split_k: int = -1,
    output_dtype: torch.dtype | None = None,
    global_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """NVFP4 weight-only GEMM; FP32 activations are rounded to BF16 (the GEMV
    keeps FP32 math), and the output is ``output_dtype`` or ``x.dtype``. With
    ``global_scale`` (gs) the weights decode as ``e2m1 * (s / gs)``. Scale
    bytes must be finite E4M3 (no 0x7F/0xFF), as
    ``CudaNVFP4Tensor.from_exportable`` checks; it is not checked here."""
    _check_operands(x, qdata, scale, per_tensor_scale)
    _check_options(qdata, global_scale, output_dtype, split_k)
    launch = _launch_w4a16 if split_k < 0 else _launch_w4a16_impl
    kwargs = {} if split_k < 0 else {"split_k": split_k}
    if output_dtype is not None:
        kwargs["output_dtype"] = output_dtype
    return launch(
        x,
        qdata,
        scale,
        per_tensor_scale,
        _max_rows(x.shape[0]),
        global_scale=global_scale,
        **kwargs,
    )


@triton_op("triton::nvfp4_nvfp4_decode", mutates_args={})
def nvfp4_nvfp4_decode(
    x: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    per_tensor_scale: torch.Tensor,
    static_scale: torch.Tensor | None = None,
    unit_scale: bool = False,
    split_k: int = -1,
    global_scale: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """NVFP4 activations x NVFP4 weights for decode-size M (at most 65535
    rows); the output is ``output_dtype`` or ``x.dtype``. ``global_scale``
    only changes the route that decodes weights to 16 bits (the QDQ GEMV:
    ``e2m1 * (s / gs)``); the native route keeps ``e2m1 * e4m3`` exact and
    applies ``per_tensor_scale`` in the FP32 epilogue. Native FP4 runs the
    NVFP4 GEMM's small-M tiles; elsewhere the quantizer's dequantized
    activations with the row global scale folded in, as in
    ``nvfp4_nvfp4_gemm``, run the GEMV."""
    _check_operands(x, qdata, scale, per_tensor_scale)
    _check_static_scale(static_scale, x)
    _check_options(qdata, global_scale, output_dtype, split_k)
    max_rows = _max_rows(x.shape[0])
    if max_rows is None or max_rows > 65535:
        raise ValueError("NVFP4 decode supports at most 65535 rows")
    kwargs = {} if split_k < 0 else {"split_k": split_k}
    kwargs["output_dtype"] = output_dtype or x.dtype
    if _has_native_fp4_conversion():
        launch = _launch_w4a4 if split_k < 0 else _launch_w4a4_impl
        return launch(
            x, qdata, scale, per_tensor_scale, static_scale, max_rows, **kwargs
        )
    y, _ = _qdq_activation(x, static_scale, fold_global_scale=True)
    launch = _launch_gemv if split_k < 0 else _launch_gemv_impl
    return launch(
        y,
        qdata,
        scale,
        per_tensor_scale,
        max_rows,
        unit_scale,
        global_scale=global_scale,
        **kwargs,
    )


@triton.jit
def _embedding(
    I,
    Q,
    S,
    PTS,
    Y,
    V,
    K: tl.constexpr,
    BK: tl.constexpr,
    ROW_PTS: tl.constexpr = False,
    NATIVE_E4M3: tl.constexpr = False,
    DIV_PTS: tl.constexpr = False,
):
    t = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1) * BK + tl.arange(0, BK)
    n = tl.load(I + t).to(tl.int64)
    # Out-of-range ids are rejected on the host in eager mode; never read
    # outside the table for them.
    valid = (n >= 0) & (n < V)
    n = tl.where(valid, n, 0)
    mask = (k < K) & valid
    q = tl.load(Q + n * (K // 2) + k // 2, mask, 0)
    c = (q >> ((k & 1) * 4)) & 15
    s = _e4m3_to_f32(tl.load(S + n * (K // 16) + k // 16, mask, 0), NATIVE_E4M3)
    pts = tl.load(PTS + n) if ROW_PTS else tl.load(PTS)
    val = _fp4(c) * _block_factor(s, pts, DIV_PTS)
    tl.store(Y + t * K + k, val, k < K)


@triton_op("triton::nvfp4_embedding", mutates_args={})
def nvfp4_embedding(
    indices: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    per_tensor_scale: torch.Tensor,
    output_dtype: torch.dtype,
    global_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gathers rows decoded as ``e2m1 * (s * per_tensor_scale)``, or ``e2m1 *
    (s / global_scale)`` with ``global_scale``, rounded once to
    ``output_dtype``. Eager calls outside CUDA-graph capture reject
    out-of-range ids; compiled graphs and captured calls do not validate them
    and return zero rows."""
    _check_weight(qdata, scale, per_tensor_scale)
    _check_options(qdata, global_scale, output_dtype)
    if indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("NVFP4 embedding ids must be int32 or int64")
    if indices.device != qdata.device:
        raise ValueError("NVFP4 embedding ids and weight must be on one device")
    v, k = qdata.shape[0], qdata.shape[1] * 2
    if (
        not is_fake(indices)
        and indices.device.type != "meta"
        and indices.numel()
        and not (indices.is_cuda and torch.cuda.is_current_stream_capturing())
        and bool(((indices < 0) | (indices >= v)).any())
    ):
        raise IndexError(f"NVFP4 embedding index out of range for {v} rows")
    indices = indices.contiguous()
    pts, div_pts = _decode_scale(per_tensor_scale, global_scale)
    out = torch.empty((*indices.shape, k), device=qdata.device, dtype=output_dtype)
    wrap_triton(_embedding)[(indices.numel(), triton.cdiv(k, 256))](
        indices,
        qdata,
        scale,
        pts,
        out,
        v,
        k,
        256,
        ROW_PTS=pts.numel() != 1,
        NATIVE_E4M3=_has_native_e4m3(),
        DIV_PTS=div_pts,
    )
    return out
