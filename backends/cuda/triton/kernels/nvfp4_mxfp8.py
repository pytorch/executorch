# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""MXFP8 activations for NVFP4 weights (``act_dtype="mxfp8"``), on
every GPU.

Activations are quantized to MXFP8: E4M3 elements with one UE8M0 scale per 32
elements along K. The scale exponent is ``e = ceil(log2(block_amax / 448))``,
clamped to [-126, 127] (the NVIDIA/TransformerEngine ``cvt.rp`` convention,
torchao ``ScaleCalculationMode.RCEIL``), so a block maximum never saturates;
each element is ``E4M3_rne_satfinite(x * 2**-e)``. NaN counts as 0 for the
amax and stays NaN; Inf becomes +-448 * 2**e; an all-zero block uses the
clamped minimum exponent. Activations must be BF16 or FP32 (FP32 is quantized
directly); FP16 would need its own exactness rules for no user.

``triton::nvfp4_mxfp8`` (every M) runs these activations, as E4M3
codes and UE8M0 scales (``_mxfp8_quantize``), on the block-scaled FP8 tensor
cores: each NVFP4 weight tile is converted to MXFP8 in registers and
``tl.dot_scaled`` multiplies e4m3 x e4m3 with ue8m0 scales, accumulating in
FP32. Per K32 group (two K16
blocks), with block factors ``c = s16`` (no ``global_scale``) or ``c =
div_rn(s16, gs)``:

- ``e = ceil(log2(div_rn(6 * max|c pair|, 448)))`` clamped to [-126, 127],
  the UE8M0 exponent, so the group's largest possible weight stays at or
  below 448 * 2**e;
- the source value of each weight is ``e2m1 * c``, exact without
  ``global_scale``, and with it ``bf16(e2m1 * c)``, the weight
  ``dequantize()`` decodes;
- the MXFP8 weight is ``E4M3_rne_satfinite(value * 2**-e) * 2**e``.

Without ``global_scale`` the FP32 epilogue multiplies by ``per_tensor_scale``;
with it the weights already carry it and nothing scales the accumulator. The
output is rounded once, to ``output_dtype``. The conversion moves weights by
up to half an E4M3 ulp: E4M3 holds 4 significant bits, and products such as
1.5 x a K16 scale with an odd mantissa need 5-6. Its torch reference is
``nvfp4_tensor.nvfp4_to_mxfp8_weight_reference``.

Without native FP4 conversion and block-scaled MMA (native on SM100, SM103
and SM120+) the op emulates the same grid exactly: the activations
quantize-dequantized (the same quantizer, as FP32 values), the weights
dequantized onto the MXFP8 grid as FP32 by ``nvfp4_dequant_mxfp8`` (the same
conversion), and an FP32 matmul,
whose products are exact (MXFP8 values have at most 4 significant bits, so
TF32 keeps them too), scaled in FP32 and rounded once. Only the accumulation
order differs from the native kernel. The FP32 operands cost twice the
memory traffic of BF16 ones; AOTI's Triton GEMM templates have no BF16 x BF16
-> FP32 matmul.
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from executorch.backends.cuda.autotune.launch_params import (
    _size_hint,
    autotune_launch_param,
)
from executorch.backends.cuda.triton.kernels.nvfp4_quantized_gemm import (
    _block_factor,
    _check_operands,
    _check_split,
    _e4m3_encode_nonneg,
    _e4m3_to_f32,
    _fp4,
    _has_native_e4m3,
    _has_native_fp4_conversion,
    _max_rows,
    SPLIT_K_CANDIDATES,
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
from torch.library import triton_op, wrap_triton


@triton.jit
def _ceil_log2(r):
    # ceil(log2(r)) for r >= 0, clamped to [-126, 127] (r zero or an FP32
    # subnormal -> -126) so the stored exponent matches the _pow2 multiplier.
    bits = r.to(tl.int32, bitcast=True)
    ex = (bits >> 23) & 255
    e = ex - 127 + ((bits & 8388607) != 0).to(tl.int32)
    e = tl.where(ex == 0, -126, e)
    return tl.minimum(tl.maximum(e, -126), 127)


@triton.jit
def _pow2(e):
    # 2**e for e in [-126, 127] as an exact FP32.
    return ((tl.minimum(tl.maximum(e, -126), 127) + 127) << 23).to(
        tl.float32, bitcast=True
    )


@triton.jit
def _e4m3_round(v, NATIVE_E4M3: tl.constexpr):
    """RNE(v) on the E4M3 grid, satfinite (+-448), as FP32; NaN stays NaN."""
    mag = _e4m3_to_f32(
        _e4m3_encode_nonneg(tl.minimum(tl.abs(v), 448.0), NATIVE_E4M3), NATIVE_E4M3
    )
    sign = v.to(tl.uint32, bitcast=True) & 0x80000000
    value = (mag.to(tl.uint32, bitcast=True) | sign).to(tl.float32, bitcast=True)
    return tl.where(v == v, value, v)


@triton.jit
def _mxfp8_quantize(x, NATIVE_E4M3: tl.constexpr):
    """MXFP8 quantization of FP32 blocks ``x`` [G, 32]: the E4M3 elements as
    FP32 values [G, 32] and the UE8M0 exponents ``e`` [G]."""
    amax = tl.max(tl.where(x == x, tl.abs(x), 0.0), 1)
    e = _ceil_log2(tl.div_rn(amax, 448.0))
    # 2**-e in two factors: an Inf block has e = 127, below _pow2's range.
    return _e4m3_round(x * _pow2(1 - e)[:, None] * 0.5, NATIVE_E4M3), e


@triton.jit
def _mxfp8_qdq_kernel(
    X, Y, K: tl.constexpr, BK: tl.constexpr, NATIVE_E4M3: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    group = tl.arange(0, BK // 32)
    idx = group[:, None] * 32 + tl.arange(0, 32)[None, :]
    x = tl.load(X + row * K + idx, idx < K, 0).to(tl.float32)
    q, e = _mxfp8_quantize(x, NATIVE_E4M3)
    tl.store(Y + row * K + idx, (q * _pow2(e)[:, None]).to(Y.dtype.element_ty), idx < K)


def _check_mxfp8_activation(x):
    if x.dim() != 2 or not x.is_contiguous() or x.shape[1] % 32:
        raise ValueError("MXFP8 activations must be contiguous [M, K], K % 32 == 0")
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"MXFP8 activations must be BF16 or FP32, got {x.dtype}")


# MXFP8 x MXFP8 block-scaled GEMM (``act_dtype="mxfp8"``).


def _check_global_scale(global_scale, qdata):
    if global_scale is None:
        return
    if (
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
def _mxfp8_codes_kernel(
    X, Q, S, K: tl.constexpr, BK: tl.constexpr, NATIVE_E4M3: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    group = tl.arange(0, BK // 32)
    idx = group[:, None] * 32 + tl.arange(0, 32)[None, :]
    x = tl.load(X + row * K + idx, idx < K, 0).to(tl.float32)
    q, e = _mxfp8_quantize(x, NATIVE_E4M3)
    sign = ((q.to(tl.uint32, bitcast=True) >> 24) & 0x80).to(tl.uint8)
    code = _e4m3_encode_nonneg(tl.abs(q), NATIVE_E4M3) | sign
    tl.store(Q + row * K + idx, code, idx < K)
    tl.store(S + row * (K // 32) + group, (e + 127).to(tl.uint8), group < K // 32)


def mxfp8_quantize_activation(x):
    """BF16/FP32 [M, K] -> (E4M3 codes [M, K] uint8, UE8M0 scales [M, K/32]
    uint8)."""
    m, k = x.shape
    q = torch.empty((m, k), device=x.device, dtype=torch.uint8)
    s = torch.empty((m, k // 32), device=x.device, dtype=torch.uint8)
    wrap_triton(_mxfp8_codes_kernel)[(m,)](
        x, q, s, k, triton.next_power_of_2(k), _has_native_e4m3(), num_warps=8
    )
    return q, s


@triton.jit
def _block_factors(s, gs, BN: tl.constexpr, BK: tl.constexpr, GS: tl.constexpr):
    """Block factors ``c`` [BN, BK // 16] of FP32 K16 scales ``s`` (``s`` or
    ``div_rn(s, gs)``), and the multipliers ``2**(1 - e)`` [BN, BK // 16] of
    their K32 groups' UE8M0 exponents ``e`` [BN, BK // 32]."""
    if GS:
        c = _block_factor(s, gs, True)
    else:
        c = s
    cmax = tl.max(tl.abs(c.reshape((BN, BK // 32, 2))), 2)
    e = _ceil_log2(tl.div_rn(cmax * 6.0, 448.0))
    p = tl.broadcast_to(_pow2(1 - e)[:, :, None], (BN, BK // 32, 2))
    return c, p.reshape((BN, BK // 16)), e


@triton.jit
def _nvfp4_to_mxfp8(
    lo, hi, s, gs, BN: tl.constexpr, BK: tl.constexpr, GS: tl.constexpr
):
    """NVFP4 -> MXFP8 conversion of a [BN, BK] weight tile, shared by the
    native GEMM and the emulation's dequant. ``lo`` / ``hi``: FP32 E2M1 values
    of the low / high nibbles, [BN, BK // 16, 8]; ``s``: FP32 K16 block scales
    [BN, BK // 16]; ``gs``: global scale (``GS``). Returns the values to round
    to E4M3, ``w * 2**-e``, as FP32 [BN, BK], and the UE8M0 exponents ``e``
    [BN, BK // 32]."""
    c, p, e = _block_factors(s, gs, BN, BK, GS)
    lo = lo * c[:, :, None]
    hi = hi * c[:, :, None]
    if GS:
        lo = lo.to(tl.bfloat16).to(tl.float32)
        hi = hi.to(tl.bfloat16).to(tl.float32)
    # 2**-e in two factors, as for the activations.
    lo = lo * p[:, :, None] * 0.5
    hi = hi * p[:, :, None] * 0.5
    return tl.join(lo, hi).reshape((BN, BK)), e


@triton.jit
def _load_weight_tile(
    Q, S, n, block, N, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    """Packed bytes [BN, BK // 2] and FP32 K16 scales [BN, BK // 16] of
    weight K block ``block`` (zero outside the weight)."""
    pi = block * (BK // 2) + tl.arange(0, BK // 2)
    q = tl.load(
        Q + n[:, None] * (K // 2) + pi[None, :],
        (n[:, None] < N) & (pi[None, :] < K // 2),
        0,
    )
    si = block * (BK // 16) + tl.arange(0, BK // 16)
    s = tl.load(
        S + n[:, None] * (K // 16) + si[None, :],
        (n[:, None] < N) & (si[None, :] < K // 16),
        0,
    )
    return q, s.to(tl.float8e4nv, bitcast=True).to(tl.float32)


@triton.jit
def _load_global_scale(GS, n, N, GS_ON: tl.constexpr, ROW_GS: tl.constexpr):
    if GS_ON and ROW_GS:
        return tl.load(GS + n, n < N, 1.0)[:, None]
    elif GS_ON:
        return tl.load(GS)
    else:
        return 1.0


def _native_config(bm, bn, bk, gm, w, st):
    return triton.Config(
        {"BM": bm, "BN": bn, "BK": bk, "GROUP_M": gm}, num_warps=w, num_stages=st
    )


# M <= 64 (static or bounded): short M tiles, narrow N tiles and deep K tiles.
_NATIVE_SMALL_M_CONFIGS = [
    _native_config(*c)
    for c in [
        (16, 32, 128, 1, 4, 3),
        (16, 32, 256, 1, 4, 3),
        (16, 64, 128, 1, 4, 3),
        (16, 64, 128, 1, 4, 4),
        (16, 64, 256, 1, 4, 3),
        (16, 128, 128, 1, 4, 3),
        (16, 128, 256, 1, 8, 2),
        (32, 64, 128, 1, 4, 3),
        (32, 64, 256, 1, 4, 3),
        (32, 128, 128, 1, 4, 3),
        (64, 64, 128, 1, 4, 3),
        (64, 128, 128, 1, 4, 3),
    ]
]
_NATIVE_CONFIGS = [
    _native_config(*c)
    for c in [
        (64, 64, 128, 1, 4, 3),
        (64, 128, 128, 8, 4, 3),
        (128, 64, 128, 8, 4, 3),
        (128, 128, 64, 8, 4, 3),
        (128, 128, 64, 8, 8, 3),
        (128, 128, 128, 8, 4, 3),
        (128, 128, 128, 8, 8, 3),
        (128, 128, 128, 8, 8, 2),
        (256, 128, 64, 8, 8, 3),
        (256, 128, 128, 8, 8, 2),
        (128, 256, 64, 8, 8, 3),
        (128, 256, 128, 8, 8, 2),
        (256, 64, 128, 8, 8, 3),
    ]
]
_NATIVE_SMALL_M_MAX_ROWS = 64


def _prune_native(configs, named_args, **kwargs):
    """The small-M set for M <= 64 rows (the tuned M), the large tiles above."""
    small = _size_hint(named_args["M"]) <= _NATIVE_SMALL_M_MAX_ROWS
    pool = _NATIVE_SMALL_M_CONFIGS if small else _NATIVE_CONFIGS
    return prune_nvfp4_stages([c for c in configs if c in pool], named_args, **kwargs)


@triton.jit
def _native_tile(
    M, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, GROUP_M: tl.constexpr
):
    pid = tl.program_id(0)
    nm = tl.cdiv(M, BM)
    nn = tl.cdiv(N, BN)
    first = (pid // (GROUP_M * nn)) * GROUP_M
    gm = tl.minimum(nm - first, GROUP_M)
    m = (first + pid % gm) * BM + tl.arange(0, BM)
    n = ((pid % (GROUP_M * nn)) // gm) * BN + tl.arange(0, BN)
    return m, n


@triton.autotune(
    configs=_NATIVE_SMALL_M_CONFIGS + _NATIVE_CONFIGS,
    key=["M", "N", "K", "SPLIT_K", "ROW_PTS", "GS", "ROW_GS"],
    prune_configs_by={"early_config_prune": _prune_native},
    do_bench=autotune_do_bench,
)
@triton.jit
def _mxfp8_gemm(
    A,
    AS,
    B,
    BS,
    PTS,
    GSP,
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
    GS: tl.constexpr = False,
    ROW_GS: tl.constexpr = False,
):
    m, n = _native_tile(M, N, BM, BN, GROUP_M)
    m64 = m.to(tl.int64)
    n = n.to(tl.int64)
    split = tl.program_id(1)
    ki = tl.arange(0, BK)
    si = tl.arange(0, BK // 32)
    gs = _load_global_scale(GSP, n, N, GS, ROW_GS)
    acc = tl.zeros((BM, BN), tl.float32)
    chunk: tl.constexpr = tl.cdiv(K, BK * SPLIT_K)
    for off in range(chunk):
        block = split * chunk + off
        kk = block * BK + ki
        ss = block * (BK // 32) + si
        a = tl.load(
            A + m64[:, None] * K + kk[None, :],
            (m[:, None] < M) & (kk[None, :] < K),
            0,
        ).to(tl.float8e4nv, bitcast=True)
        sa = tl.load(
            AS + m64[:, None] * (K // 32) + ss[None, :],
            (m[:, None] < M) & (ss[None, :] < K // 32),
            0,
        )
        q, s = _load_weight_tile(B, BS, n, block, N, K, BN, BK)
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
        values, e = _nvfp4_to_mxfp8(
            lo.to(tl.float32).reshape((BN, BK // 16, 8)),
            hi.to(tl.float32).reshape((BN, BK // 16, 8)),
            s,
            gs,
            BN,
            BK,
            GS,
        )
        w8 = values.to(tl.float8e4nv)
        acc = tl.dot_scaled(
            a,
            sa,
            "e4m3",
            tl.trans(w8),
            (e + 127).to(tl.uint8),
            "e4m3",
            acc,
        )
    if SPLIT_K == 1 and not GS:
        if ROW_PTS:
            acc = acc * tl.load(PTS + n, n < N, 0)[None, :]
        else:
            acc = acc * tl.load(PTS)
    tl.store(
        C + split.to(tl.int64) * M * N + m64[:, None] * N + n[None, :],
        acc,
        (m[:, None] < M) & (n[None, :] < N),
    )


_mxfp8_gemm_sm100 = sm100_scaled_gemm(_mxfp8_gemm)
# A dynamic M runs the tile tuned at its example size, the widest step. Up to
# this many rows that tile leaves SMs idle, and one with half the columns is
# faster on every Muse Glimmer projection.
_SM100_SHORT_ROWS = 256
_mxfp8_gemm_sm100_short = triton.autotune(
    configs=[_native_config(128, 64, 128, 1, 4, 3)], key=[]
)(_mxfp8_gemm.fn)


@triton.jit
def _reduce_native_partials(
    P,
    PTS,
    Y,
    M,
    N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK: tl.constexpr,
    SCALE: tl.constexpr,
    ROW_PTS: tl.constexpr,
):
    """Sums the split-K partials in split order, then applies the per-tensor
    scale once (``SCALE``), as the unsplit epilogue."""
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    plane = tl.cast(M, tl.int64) * N
    splits = tl.arange(0, SPLIT_K).to(tl.int64)
    partial = tl.load(
        P + splits[:, None] * plane + index[None, :], index[None, :] < plane, 0
    )
    value = tl.sum(partial, 0)
    if SCALE:
        if ROW_PTS:
            value = value * tl.load(PTS + index % N, index < plane, 0)
        else:
            value = value * tl.load(PTS)
    tl.store(Y + index, value, index < plane)


def _launch_native_impl(
    x, qdata, scale, pts, global_scale, max_rows, *, split_k, output_dtype
):
    m, k = x.shape
    n = qdata.shape[0]
    _check_split(k, split_k, m=max_rows, n=n)
    a, sa = mxfp8_quantize_activation(x)
    out = torch.empty((m, n), device=x.device, dtype=output_dtype)
    partial = (
        torch.empty((split_k, m, n), device=x.device, dtype=torch.float32)
        if split_k > 1
        else out
    )
    gs = global_scale is not None
    args = (a, sa, qdata, scale, pts, global_scale if gs else pts, partial)
    args += (m, n, k, split_k)
    flags = {
        "ROW_PTS": pts.numel() != 1,
        "GS": gs,
        "ROW_GS": gs and global_scale.numel() != 1,
    }

    def grid(enabled):
        return lambda meta: (
            enabled * triton.cdiv(m, meta["BM"]) * triton.cdiv(n, meta["BN"]),
            split_k,
        )

    short = 0
    if is_sm100() and isinstance(m, torch.SymInt):
        # 1 up to _SM100_SHORT_ROWS, else 0: an empty grid launches nothing.
        short = torch.sym_min(1, _SM100_SHORT_ROWS // m)
        wrap_triton(_mxfp8_gemm_sm100_short)[grid(short)](*args, **flags)
    launch_nvfp4_kernel(
        _mxfp8_gemm_sm100 if is_sm100() else _mxfp8_gemm,
        grid(1 - short),
        args,
        7,
        **flags,
    )
    if split_k > 1 and not _QUEUING_ONLY.get():
        wrap_triton(_reduce_native_partials)[(triton.cdiv(m * n, 256),)](
            partial, pts, out, m, n, split_k, 256, not gs, pts.numel() != 1
        )
    return out


_launch_native = autotune_launch_param(
    "split_k",
    SPLIT_K_CANDIDATES,
    candidate_prepass=_compile_every_candidate_at_once,
)(_launch_native_impl)


@triton.jit
def _load_dequant_tile(
    Q,
    S,
    n,
    block,
    N,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    NATIVE_E4M3: tl.constexpr,
):
    """``_load_weight_tile`` with the scales decoded per ``NATIVE_E4M3``: its
    float8e4nv decode (the SM120 GEMM's) does not exist below SM89."""
    pi = block * (BK // 2) + tl.arange(0, BK // 2)
    q = tl.load(
        Q + n[:, None] * (K // 2) + pi[None, :],
        (n[:, None] < N) & (pi[None, :] < K // 2),
        0,
    )
    si = block * (BK // 16) + tl.arange(0, BK // 16)
    s = tl.load(
        S + n[:, None] * (K // 16) + si[None, :],
        (n[:, None] < N) & (si[None, :] < K // 16),
        0,
    )
    return q, _e4m3_to_f32(s, NATIVE_E4M3)


@triton.jit
def _dequant_mxfp8_kernel(
    Q,
    S,
    GSP,
    Y,
    N,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    NATIVE_E4M3: tl.constexpr,
    GS: tl.constexpr,
    ROW_GS: tl.constexpr,
):
    n = (tl.program_id(0) * BN + tl.arange(0, BN)).to(tl.int64)
    block = tl.program_id(1)
    q, s = _load_dequant_tile(Q, S, n, block, N, K, BN, BK, NATIVE_E4M3)
    values, e = _nvfp4_to_mxfp8(
        _fp4(q & 15).reshape((BN, BK // 16, 8)),
        _fp4(q >> 4).reshape((BN, BK // 16, 8)),
        s,
        _load_global_scale(GSP, n, N, GS, ROW_GS),
        BN,
        BK,
        GS,
    )
    w8 = _e4m3_round(values, NATIVE_E4M3).reshape((BN, BK // 32, 32))
    w = (w8 * _pow2(e)[:, :, None]).reshape((BN, BK))
    k = block * BK + tl.arange(0, BK)
    tl.store(
        Y + n[:, None] * K + k[None, :],
        w.to(Y.dtype.element_ty),
        (n[:, None] < N) & (k[None, :] < K),
    )


def nvfp4_dequant_mxfp8(qdata, scale, global_scale=None):
    """Packed NVFP4 [N, K/2] + E4M3 [N, K/16] -> FP32 [N, K] on the MXFP8 grid
    of ``nvfp4_mxfp8``'s weights, bit-identical to its in-register
    conversion (``per_tensor_scale`` excluded; ``global_scale`` included)."""
    n, half_k = qdata.shape
    k = half_k * 2
    out = torch.empty((n, k), device=qdata.device, dtype=torch.float32)
    bn, bk = 32, 128
    gs = global_scale is not None
    wrap_triton(_dequant_mxfp8_kernel)[(triton.cdiv(n, bn), triton.cdiv(k, bk))](
        qdata,
        scale,
        global_scale if gs else scale,
        out,
        n,
        k,
        bn,
        bk,
        _has_native_e4m3(),
        gs,
        gs and global_scale.numel() != 1,
        num_warps=4,
    )
    return out


def _emulated_native(x, qdata, scale, pts, global_scale, output_dtype):
    from executorch.backends.cuda.quantize_op_dispatch._gemm_family_dispatch import (
        chunked_dequant_linear,
    )

    m, k = x.shape
    xq = torch.empty((m, k), device=x.device, dtype=torch.float32)
    wrap_triton(_mxfp8_qdq_kernel)[(m,)](
        x, xq, k, triton.next_power_of_2(k), _has_native_e4m3(), num_warps=8
    )

    def rows(i, j):
        gs = global_scale
        if gs is not None and gs.numel() != 1:
            gs = gs[i:j]
        return F.linear(xq, nvfp4_dequant_mxfp8(qdata[i:j], scale[i:j], gs))

    out = chunked_dequant_linear(xq, qdata.shape[0], rows)
    if global_scale is None:
        out = out * pts.reshape(1, -1)
    return out.to(output_dtype)


@triton_op("triton::nvfp4_mxfp8", mutates_args={})
def nvfp4_mxfp8(
    x: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    per_tensor_scale: torch.Tensor,
    global_scale: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
    split_k: int = -1,
) -> torch.Tensor:
    """MXFP8 activations x NVFP4 weights converted to MXFP8, for every M; the
    output is ``output_dtype`` or ``x.dtype``. See the module docstring."""
    _check_operands(x, qdata, scale, per_tensor_scale)
    _check_mxfp8_activation(x)
    _check_global_scale(global_scale, qdata)
    output_dtype = output_dtype or x.dtype
    if not _has_native_fp4_conversion():
        return _emulated_native(
            x, qdata, scale, per_tensor_scale, global_scale, output_dtype
        )
    launch = _launch_native if split_k < 0 else _launch_native_impl
    kwargs = {} if split_k < 0 else {"split_k": split_k}
    return launch(
        x,
        qdata,
        scale,
        per_tensor_scale,
        global_scale,
        _max_rows(x.shape[0]),
        output_dtype=output_dtype,
        **kwargs,
    )
