# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""NVFP4 linears for small M (2..64, static or bounded): one op per M bucket
and activation dtype.

Packed decode steps (several sessions, or a speculative verify block) run the
same weights for a handful of rows. Reading the weights once per row, as the
M=1 GEMV does, or tiling M like prefill, both waste bandwidth here. Two
families of bucket ops, one per activation dtype, time their candidates and
split-K at AOTI compile time and keep the fastest; every candidate of a family
computes with the same activations:

- ``triton::nvfp4_bf16_small_m_m{M}`` (BF16/FP16 activations).
- ``triton::nvfp4_nvfp4_small_m_m{M}`` (NVFP4 activations, quantized per row
  with K16 E4M3 scales and a row global scale, or the weight's static scale):
  with native FP4 the FP4 tensor-core GEMM (``dot_scaled``) on a 16-row tile,
  on SM100 and SM103 also a 128-row one;
  elsewhere the activations are quantize-dequantized once with the row global
  scale folded in, ``e2m1 * fl(block scale / gs)`` rounded to the activation
  dtype as a fake-quantized reference computes them, and run the
  BF16-activation candidates below.

The BF16-activation candidates:

- ``rows``: CUDA-core GEMV that decodes each weight tile once and applies it to
  all M rows. Buckets 2 and 4 only, and only without native FP4: its
  ``[M, BN, BK/2]`` product spills registers above 4 rows (4-8x slower than
  ``w4a16`` at every Muse Glimmer shape on A100 and RTX 5090), and with native
  FP4 it never beat ``w4a16`` by more than the near-tie margin at a Muse
  Glimmer shape, so it is not timed there.
- ``w4a16``: BF16/FP16 tensor-core GEMM with the weights decoded in registers
  by byte permutes: each E2M1 code's 16-bit pattern comes from a PRMT lookup
  and one packed FMA applies its scale. At global scale 1 that is the block
  scale and the products are exact. Otherwise each weight must be
  ``dequantize()``'s E2M1 x (block scale x global scale), rounded once: the
  lookup gives each code's power of two (1.5 -> 1, 3 -> 2, 6 -> 4) and the FMA
  multiplies it by the block's combined scale rounded once from FP32 to BF16,
  or by that scale x 1.5 for the codes 1.5, 3 and 6, both exact products.
  With no FP32 math per weight it runs 1.6-1.8x faster than an FP32-decode
  tile at the Muse Glimmer shapes on A100 at global scale 1 (1.3-1.4x on an
  RTX 5090), and 1.2-1.5x on A100 with a global scale, which pays for the
  per-lane scale select. ROCm, which has no PTX, and FP16 activations with a
  global scale (a tiny combined scale could round twice in FP16's range)
  decode in FP32 and round each weight once to that dtype.

Outside AOTI timing (eager, or when timing runs out of device memory) each op
runs its first candidate without split-K (``w4a16``, or the native NVFP4
GEMM), which is legal and fast for every input.
"""

import torch
import triton
import triton.language as tl

from executorch.backends.cuda.autotune.launch_params import (
    _size_hint,
    autotune_launch_param,
    InvalidLaunchParam,
)
from executorch.backends.cuda.triton.kernels.nvfp4_quantized_gemm import (
    _block_factor,
    _check_operands,
    _check_options,
    _check_split,
    _check_static_scale,
    _decode_pair,
    _decode_scale,
    _e4m3_f16,
    _has_native_fp4_conversion,
    _launch_w4a4_kernel,
    _partial_offsets,
    _qdq_activation,
    _quantize_activation,
    _reduce_partials,
    _SMALL_M_CONFIGS,
    _w4a4,
    SPLIT_K_CANDIDATES,
)
from executorch.backends.cuda.triton.kernels.nvfp4_tuning import (
    is_sm100,
    launch_nvfp4_kernel,
    prune_nvfp4_stages,
)
from executorch.backends.cuda.triton.kernels.quantized_gemm_family import (
    _compile_every_candidate_at_once,
    _QUEUING_ONLY,
    QuantizedGemmFamily,
)
from executorch.backends.cuda.triton.kernels.quantized_gemm_utils import (
    autotune_do_bench,
)
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.library import wrap_triton

SMALL_M_BUCKETS = (2, 4, 8, 16, 32, 64)
_MODE_STRIDE = 64
_MODE_IDS = {"w4a16": 0, "rows": 1}
_ROWS_MAX_BUCKET = 4


@triton.autotune(
    configs=[
        triton.Config({"BN": bn, "BK": bk}, num_warps=w, num_stages=st)
        for bn, bk, w in [
            (4, 512, 4),
            (8, 256, 4),
            (8, 512, 4),
            (16, 256, 4),
            (16, 512, 8),
            (32, 256, 8),
        ]
        for st in (1, 2)
    ],
    key=["M", "N", "K", "SPLIT", "MB", "ROW_PTS", "UNIT_SCALE", "ACT_SCALE"],
    prune_configs_by={"early_config_prune": prune_nvfp4_stages},
    do_bench=autotune_do_bench,
)
@triton.jit
def _gemv_rows(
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
    MB: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    ROW_PTS: tl.constexpr = False,
    UNIT_SCALE: tl.constexpr = False,
    ACT_SCALE: tl.constexpr = False,
    DIV_PTS: tl.constexpr = False,
):
    n = (tl.program_id(0) * BN + tl.arange(0, BN)).to(tl.int64)
    split = tl.program_id(1)
    rows = tl.arange(0, MB).to(tl.int64)
    chunk: tl.constexpr = tl.cdiv(K, BK * SPLIT) * BK
    pair = split * (chunk // 2) + tl.arange(0, BK // 2)
    acc = tl.zeros((MB, BN), tl.float32)
    if UNIT_SCALE:
        pts = 1.0
    elif ROW_PTS:
        pts = tl.load(PTS + n, n < N, 0)[:, None]
    else:
        pts = tl.load(PTS)
    for off in range(tl.cdiv(chunk, BK)):
        kk = pair + off * (BK // 2)
        kmask = kk < K // 2
        mask = (n[:, None] < N) & kmask[None, :]
        q = tl.load(Q + n[:, None] * (K // 2) + kk[None, :], mask, 0)
        b = tl.load(S + n[:, None] * (K // 16) + kk[None, :] // 8, mask, 0)
        lo, hi = _decode_pair(q, b, pts, False, DIV_PTS)
        if UNIT_SCALE:
            w0, w1 = lo, hi
        else:
            w0 = lo.to(X.dtype.element_ty).to(tl.float32)
            w1 = hi.to(X.dtype.element_ty).to(tl.float32)
        xmask = (rows[:, None] < M) & kmask[None, :]
        x0 = tl.load(X + rows[:, None] * K + kk[None, :] * 2, xmask, 0).to(tl.float32)
        x1 = tl.load(X + rows[:, None] * K + kk[None, :] * 2 + 1, xmask, 0).to(
            tl.float32
        )
        acc += tl.sum(
            w0[None, :, :] * x0[:, None, :] + w1[None, :, :] * x1[:, None, :], 2
        )
    if ACT_SCALE and SPLIT == 1:
        acc = acc * tl.load(AG + rows, rows < M, 0)[:, None]
    offsets, _ = _partial_offsets(split, rows[:, None] * N + n[None, :], M, N)
    tl.store(Y + offsets, acc, (rows[:, None] < M) & (n[None, :] < N))


def _e2m1_permute_asm(high_bytes, low_bytes, fma, select=False, packed=False):
    """PTX turning four bytes of E2M1 code pairs into their 16-bit values
    times a 16-bit scale ($5, $6: the scales of bytes 0-1 and 2-3).
    PRMT looks up each code's high and low byte (sign bit cleared), a third
    PRMT replicates the sign bits, and two more interleave the bytes into
    the (low code, high code) outputs; the FMA adds -0. With ``select`` the
    codes 3, 5 and 7 take their scale from $7, $8 instead: a PRMT lookup
    builds a 16-bit lane mask per output word and LOP3 picks the scale. With
    ``packed`` each output holds the (low code, high code) values of one byte
    instead, and PRMT picks each value's scale from $5-$8."""
    if packed:
        # Produce the low and high nibble of each byte together. PRMT
        # selectors 0x10 and 0x54 take the first BF16 from scale or scale15.
        # For the next byte, 0x32 and 0x76 take the second BF16 instead.
        scales = """
        mov.b32 t0, 0x54101010;
        mov.b32 t1, 0x54105410;
        prmt.b32 k, t0, t1, m;
        prmt.b32 kh, t0, t1, mh;
        prmt.b32 s0, $5, $7, k;
        prmt.b32 s2, $6, $8, kh;
        shr.u32 k, k, 16;
        shr.u32 kh, kh, 16;
        or.b32 k, k, 0x2222;
        or.b32 kh, kh, 0x2222;
        prmt.b32 s1, $5, $7, k;
        prmt.b32 s3, $6, $8, kh;"""
    elif select:
        scales = """
        mov.b32 t0, 0xFF000000;
        mov.b32 t1, 0xFF00FF00;
        prmt.b32 k, t0, t1, m;
        prmt.b32 kh, t0, t1, mh;
        prmt.b32 k0, k, k, 0x2200;
        prmt.b32 k1, kh, kh, 0x2200;
        prmt.b32 k2, k, k, 0x3311;
        prmt.b32 k3, kh, kh, 0x3311;
        lop3.b32 s0, $5, $7, k0, 0xD8;
        lop3.b32 s1, $6, $8, k1, 0xD8;
        lop3.b32 s2, $5, $7, k2, 0xD8;
        lop3.b32 s3, $6, $8, k3, 0xD8;"""
    else:
        scales = """
        mov.b32 s0, $5;
        mov.b32 s1, $6;
        mov.b32 s2, $5;
        mov.b32 s3, $6;"""
    if packed:
        pairs = """        prmt.b32 $0, lw, hw, 0x5140;
        prmt.b32 $1, lw, hw, 0x7362;
        prmt.b32 $2, lw2, hw2, 0x5140;
        prmt.b32 $3, lw2, hw2, 0x7362;"""
    else:
        pairs = """        prmt.b32 $0, lw, hw, 0x6240;
        prmt.b32 $1, lw2, hw2, 0x6240;
        prmt.b32 $2, lw, hw, 0x7351;
        prmt.b32 $3, lw2, hw2, 0x7351;"""
    return tl.constexpr(
        f"""{{
        .reg .b32 m, mh, a, hw, lw, hw2, lw2, sg, sg2, h0, h1, l0, l1, z;
        .reg .b32 t0, t1, k, kh, k0, k1, k2, k3, s0, s1, s2, s3;
        mov.b32 h0, {high_bytes[0]:#010x};
        mov.b32 h1, {high_bytes[1]:#010x};
        mov.b32 l0, {low_bytes[0]:#010x};
        mov.b32 l1, {low_bytes[1]:#010x};
        mov.b32 z, 0x80008000;
        and.b32 m, $4, 0x77777777;
        shr.b32 mh, m, 16;
        prmt.b32 hw, h0, h1, m;
        prmt.b32 lw, l0, l1, m;
        prmt.b32 hw2, h0, h1, mh;
        prmt.b32 lw2, l0, l1, mh;
        shl.b32 a, $4, 4;
        prmt.b32 sg, a, $4, 0xD9C8;
        prmt.b32 sg2, a, $4, 0xFBEA;
        lop3.b32 hw, hw, sg, 0x80808080, 0xF8;
        lop3.b32 hw2, hw2, sg2, 0x80808080, 0xF8;
{pairs}{scales}
        fma.rn.{fma} $0, $0, s0, z;
        fma.rn.{fma} $1, $1, s1, z;
        fma.rn.{fma} $2, $2, s2, z;
        fma.rn.{fma} $3, $3, s3, z;
        }}"""
    )


# E2M1 magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6 as BF16 / FP16 bytes.
_E2M1_BF16 = _e2m1_permute_asm(
    (0x3F3F3F00, 0x40404040), (0xC0800000, 0xC0804000), "bf16x2"
)
_E2M1_F16 = _e2m1_permute_asm((0x3E3C3800, 0x46444240), (0, 0), "f16x2")
# Their powers of two 0, 0.5, 1, 1, 2, 2, 4, 4 as BF16 bytes.
_E2M1_POW2_BF16 = _e2m1_permute_asm(
    (0x3F3F3F00, 0x40404040), (0x80800000, 0x80800000), "bf16x2", select=True
)
_E2M1_PACKED_BF16 = _e2m1_permute_asm(
    (0x3F3F3F00, 0x40404040), (0x80800000, 0x80800000), "bf16x2", packed=True
)


@triton.jit
def _decode_permute(q, scale):
    """Bytes of two E2M1 codes and their block scale in the activation dtype
    -> the exact (low, high) products in that dtype."""
    if scale.dtype == tl.bfloat16:
        return tl.inline_asm_elementwise(
            _E2M1_BF16,
            "=r,=r,=r,=r,r,r,r",
            [q, scale],
            dtype=(tl.bfloat16, tl.bfloat16),
            is_pure=True,
            pack=4,
        )
    else:
        return tl.inline_asm_elementwise(
            _E2M1_F16,
            "=r,=r,=r,=r,r,r,r",
            [q, scale],
            dtype=(tl.float16, tl.float16),
            is_pure=True,
            pack=4,
        )


@triton.jit
def _decode_permute_scaled(q, scale, scale15, PACKED: tl.constexpr):
    """Bytes of two E2M1 codes, their block's (block scale x global scale)
    rounded once to BF16 and that scale x 1.5 rounded once -> the (low, high)
    BF16 weights, each E2M1 x (block scale x global scale) rounded once: a
    power of two times ``scale15`` for the codes 1.5, 3 and 6, times
    ``scale`` for the others (exact products in BF16's normal range)."""
    if PACKED:
        pair = tl.inline_asm_elementwise(
            _E2M1_PACKED_BF16,
            "=r,=r,=r,=r,r,r,r,r,r",
            [q, scale, scale15],
            dtype=tl.uint32,
            is_pure=True,
            pack=4,
        )
        lo = pair.to(tl.uint16).to(tl.bfloat16, bitcast=True)
        hi = (pair >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        return lo, hi
    return tl.inline_asm_elementwise(
        _E2M1_POW2_BF16,
        "=r,=r,=r,=r,r,r,r,r,r",
        [q, scale, scale15],
        dtype=(tl.bfloat16, tl.bfloat16),
        is_pure=True,
        pack=4,
    )


def _prune_w4a16(configs, named_args, **kwargs):
    rows = max(16, triton.next_power_of_2(_size_hint({**named_args, **kwargs}["M"])))
    fit = [c for c in configs if c.kwargs["BM"] <= rows]
    return prune_nvfp4_stages(fit, named_args, **kwargs)


@triton.autotune(
    configs=[
        triton.Config({"BM": bm, "BN": bn, "BK": bk}, num_warps=w, num_stages=st)
        for bm in (16, 32, 64)
        for bn, bk, w in [
            (32, 256, 4),
            (64, 128, 4),
            (64, 256, 4),
            (64, 256, 8),
            (128, 128, 4),
            (128, 128, 8),
        ]
        for st in (2, 3)
    ],
    key=["M", "N", "K", "SPLIT_K", "ROW_PTS", "UNIT_SCALE", "ACT_SCALE", "PACKED"],
    prune_configs_by={"early_config_prune": _prune_w4a16},
    do_bench=autotune_do_bench,
)
@triton.jit
def _w4a16_permute(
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
    PERMUTE: tl.constexpr,
    ROW_PTS: tl.constexpr = False,
    UNIT_SCALE: tl.constexpr = False,
    ACT_SCALE: tl.constexpr = False,
    DIV_PTS: tl.constexpr = False,
    PACKED: tl.constexpr = False,
):
    pid = tl.program_id(0)
    split = tl.program_id(1)
    nn = tl.cdiv(N, BN)
    m = ((pid // nn) * BM + tl.arange(0, BM)).to(tl.int64)
    n = ((pid % nn) * BN + tl.arange(0, BN)).to(tl.int64)
    G: tl.constexpr = BK // 16
    acc = tl.zeros((BM, BN), tl.float32)
    if UNIT_SCALE:
        pts = 1.0
    elif ROW_PTS:
        pts = tl.load(PTS + n, n < N, 0)[:, None]
    else:
        pts = tl.load(PTS)
    chunk: tl.constexpr = tl.cdiv(K, BK * SPLIT_K)
    for off in range(chunk):
        block = split * chunk + off
        kk = block * BK + tl.arange(0, BK)
        a = tl.load(
            X + m[:, None] * K + kk[None, :], (m[:, None] < M) & (kk[None, :] < K), 0
        )
        pair = block * (BK // 2) + tl.arange(0, BK // 2)
        q = tl.load(
            Q + n[:, None] * (K // 2) + pair[None, :],
            (n[:, None] < N) & (pair[None, :] < K // 2),
            0,
        )
        g = block * G + tl.arange(0, G)
        b = tl.load(
            S + n[:, None] * (K // 16) + g[None, :],
            (n[:, None] < N) & (g[None, :] < K // 16),
            0,
        )
        if PERMUTE and UNIT_SCALE:
            sf = (_e4m3_f16(b) * 256.0).to(X.dtype.element_ty)
            sf = tl.reshape(tl.broadcast_to(sf[:, :, None], (BN, G, 8)), (BN, BK // 2))
            lo, hi = _decode_permute(q, sf)
        elif PERMUTE:
            # Block scale x global scale in FP32, one rounding to BF16 for
            # each power-of-two class of codes.
            if PACKED:
                block_scale = b.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            else:
                block_scale = _e4m3_f16(b) * 256.0
            sf = _block_factor(block_scale, pts, DIV_PTS)
            s1 = tl.broadcast_to(sf.to(tl.bfloat16)[:, :, None], (BN, G, 8))
            s15 = tl.broadcast_to((sf * 1.5).to(tl.bfloat16)[:, :, None], (BN, G, 8))
            lo, hi = _decode_permute_scaled(
                q, tl.reshape(s1, (BN, BK // 2)), tl.reshape(s15, (BN, BK // 2)), PACKED
            )
        else:
            sb = tl.reshape(tl.broadcast_to(b[:, :, None], (BN, G, 8)), (BN, BK // 2))
            lo, hi = _decode_pair(q, sb, pts, False, DIV_PTS)
            lo = lo.to(X.dtype.element_ty)
            hi = hi.to(X.dtype.element_ty)
        acc = tl.dot(a, tl.trans(tl.join(lo, hi).reshape((BN, BK))), acc)
    if ACT_SCALE and SPLIT_K == 1:
        acc = acc * tl.load(AG + m, m < M, 0)[:, None]
    tl.store(
        Y + split.to(tl.int64) * M * N + m[:, None] * N + n[None, :],
        acc,
        (m[:, None] < M) & (n[None, :] < N),
    )


_W4A4_SMALL = triton.autotune(
    configs=[c for c in _SMALL_M_CONFIGS if c.kwargs["BM"] == 16],
    key=["M", "N", "K", "SPLIT_K", "ROW_PTS"],
    prune_configs_by={"early_config_prune": prune_nvfp4_stages},
    do_bench=autotune_do_bench,
)(_w4a4.fn)


def _workspace(x, m, n, split, dtype):
    out = torch.empty((m, n), device=x.device, dtype=dtype)
    partial = (
        torch.empty((split, m, n), device=x.device, dtype=torch.float32)
        if split > 1
        else out
    )
    return out, partial


def _reduce(partial, g, pts, out, m, n, split, scale_mode):
    """``scale_mode`` as ``_reduce_partials``' ``SCALE``."""
    if split > 1 and not _QUEUING_ONLY.get():
        wrap_triton(_reduce_partials)[(triton.cdiv(m * n, 256),)](
            partial,
            g,
            pts,
            out,
            m,
            n,
            split,
            scale_mode,
            256,
            # Only the native NVFP4 reduce applies the weight global scale.
            ROW_PTS=scale_mode == 2 and pts.numel() != 1,
        )


def launch_rows(
    bucket,
    x,
    qdata,
    scale,
    pts,
    unit_scale,
    split,
    act_scale_rows=None,
    global_scale=None,
    output_dtype=None,
):
    """``act_scale_rows``: FP32 per-row scales of quantize-dequantized
    activations, applied once in the FP32 epilogue or reducer;
    ``global_scale``: decode weights as ``e2m1 * (s / gs)``
    (``_launch_gemv_impl``); the output is ``output_dtype`` or ``x.dtype``."""
    if bucket > _ROWS_MAX_BUCKET:
        raise InvalidLaunchParam(f"rows spills registers above {_ROWS_MAX_BUCKET} rows")
    if _has_native_fp4_conversion():
        raise InvalidLaunchParam("rows serves GPUs without native FP4")
    m, k = x.shape
    n = qdata.shape[0]
    # The workspace must fit the bucket, the traced M's bound, not the
    # concrete M that timing runs.
    _check_split(k, split, m=bucket, n=n)
    out, partial = _workspace(x, m, n, split, output_dtype or x.dtype)
    act_scale = act_scale_rows is not None
    g = act_scale_rows if act_scale else pts
    w, div_pts = _decode_scale(pts, global_scale)
    launch_nvfp4_kernel(
        _gemv_rows,
        lambda meta: (triton.cdiv(n, meta["BN"]), split),
        (x, qdata, scale, w, g, partial, m, n, k, split, bucket),
        6,
        ROW_PTS=w.numel() != 1,
        UNIT_SCALE=unit_scale,
        ACT_SCALE=act_scale,
        DIV_PTS=div_pts,
    )
    _reduce(partial, g, pts, out, m, n, split, int(act_scale))
    return out


def launch_w4a16(
    bucket,
    x,
    qdata,
    scale,
    pts,
    unit_scale,
    split,
    act_scale_rows=None,
    global_scale=None,
    output_dtype=None,
):
    """``act_scale_rows`` as in ``launch_rows``."""
    m, k = x.shape
    n = qdata.shape[0]
    _check_split(k, split, m=bucket, n=n)
    out, partial = _workspace(x, m, n, split, output_dtype or x.dtype)
    act_scale = act_scale_rows is not None
    g = act_scale_rows if act_scale else pts
    w, div_pts = _decode_scale(pts, global_scale)
    launch_nvfp4_kernel(
        _w4a16_permute,
        lambda meta: (triton.cdiv(m, meta["BM"]) * triton.cdiv(n, meta["BN"]), split),
        (x, qdata, scale, w, g, partial, m, n, k, split),
        6,
        PACKED=is_sm100(),
        PERMUTE=torch.version.hip is None and (unit_scale or x.dtype == torch.bfloat16),
        ROW_PTS=w.numel() != 1,
        UNIT_SCALE=unit_scale,
        ACT_SCALE=act_scale,
        DIV_PTS=div_pts,
    )
    _reduce(partial, g, pts, out, m, n, split, int(act_scale))
    return out


def launch_w4a4(bucket, x, qdata, scale, pts, act_scale, split, output_dtype=None):
    if not _has_native_fp4_conversion():
        raise InvalidLaunchParam("NVFP4 W4A4 needs native FP4 (SM100, SM103 or SM120+)")
    # Reject the split before the quantization launches.
    _check_split(x.shape[1], split, m=bucket, n=qdata.shape[0])
    activation = _quantize_activation(x, act_scale)
    return _launch_w4a4_codes_impl(
        bucket, *activation, qdata, scale, pts, output_dtype or x.dtype, split=split
    )


def _launch_w4a4_codes_impl(
    bucket, a, sa, g, qdata, scale, pts, output_dtype, *, split
):
    """W4A4 on activations already quantized to ``(a, sa, g)``."""
    m, k = a.shape[0], qdata.shape[1] * 2
    n = qdata.shape[0]
    _check_split(k, split, m=bucket, n=n)
    out, partial = _workspace(a, m, n, split, output_dtype)
    _launch_w4a4_kernel(
        _W4A4_SMALL,
        bucket,
        lambda meta: (triton.cdiv(m, meta["BM"]) * triton.cdiv(n, meta["BN"]), split),
        (a, sa, g, qdata, scale, pts, partial, m, n, k, split),
        7,
        ROW_PTS=pts.numel() != 1,
    )
    _reduce(partial, g, pts, out, m, n, split, 2)
    return out


# Split-K 32 never wins at these shapes; dropping it keeps AOTI compile time sane.
SMALL_M_SPLITS = tuple(s for s in SPLIT_K_CANDIDATES if s <= 16)
# "w4a16" split 1 first: the untimed default, legal for every input.
_CANDIDATES = tuple(
    mode * _MODE_STRIDE + split
    for mode in sorted(_MODE_IDS.values())
    for split in SMALL_M_SPLITS
)


launch_w4a4_codes = autotune_launch_param(
    "split",
    SMALL_M_SPLITS,
    candidate_prepass=_compile_every_candidate_at_once,
)(_launch_w4a4_codes_impl)


def _launch_impl(
    bucket, x, qdata, scale, pts, unit_scale, act_scale_rows, *decode, mode_split
):
    """``decode``: the optional ``(global_scale, output_dtype)`` of
    ``launch_rows``."""
    mode, split = divmod(mode_split, _MODE_STRIDE)
    extra = (act_scale_rows, *decode)
    if mode == _MODE_IDS["rows"]:
        return launch_rows(bucket, x, qdata, scale, pts, unit_scale, split, *extra)
    return launch_w4a16(bucket, x, qdata, scale, pts, unit_scale, split, *extra)


_launch = autotune_launch_param(
    "mode_split",
    _CANDIDATES,
    candidate_prepass=_compile_every_candidate_at_once,
)(_launch_impl)


def _launch_native_impl(
    bucket, x, qdata, scale, pts, act_scale, output_dtype=None, *, split
):
    return launch_w4a4(bucket, x, qdata, scale, pts, act_scale, split, output_dtype)


_launch_native = autotune_launch_param(
    "split",
    SMALL_M_SPLITS,
    candidate_prepass=_compile_every_candidate_at_once,
)(_launch_native_impl)


def _bf16_prototype(
    x: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    per_tensor_scale: torch.Tensor,
    unit_scale: bool,
    global_scale: torch.Tensor | None,
    output_dtype: torch.dtype | None,
) -> torch.Tensor: ...


def _nvfp4_prototype(
    x: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    per_tensor_scale: torch.Tensor,
    act_scale: torch.Tensor | None,
    unit_scale: bool,
    global_scale: torch.Tensor | None,
    output_dtype: torch.dtype | None,
) -> torch.Tensor: ...


# ``global_scale`` (gs): weights decode as ``e2m1 * (s / gs)``
# (``CudaNVFP4Tensor.global_scale``); ``output_dtype``: None keeps x.dtype.
def _bf16_launch(bucket, x, qdata, scale, pts, unit_scale, gs, output_dtype):
    # Checked once here: timing runs the candidates on random stand-ins.
    x = x.contiguous()
    _check_operands(x, qdata, scale, pts)
    _check_options(qdata, gs, output_dtype)
    return _launch(bucket, x, qdata, scale, pts, unit_scale, None, gs, output_dtype)


def _nvfp4_launch(
    bucket, x, qdata, scale, pts, act_scale, unit_scale, gs, output_dtype
):
    x = x.contiguous()
    _check_operands(x, qdata, scale, pts)
    _check_options(qdata, gs, output_dtype)
    _check_static_scale(act_scale, x)
    if _has_native_fp4_conversion():
        # e2m1 * e4m3 products stay exact; per_tensor_scale in the epilogue.
        return _launch_native(bucket, x, qdata, scale, pts, act_scale, output_dtype)
    # One quantize-dequantize outside the timed candidates, the row global
    # scale folded in as a fake-quantized reference does; all of them
    # consume the same activations, with no row scale after the dot.
    y, _ = _qdq_activation(x, act_scale, fold_global_scale=True)
    return _launch(bucket, y, qdata, scale, pts, unit_scale, None, gs, output_dtype)


def _fake(bucket, x, qdata, *args):
    return x.new_empty((x.shape[0], qdata.shape[0]), dtype=args[-1] or x.dtype)


def _unsupported_reason(bucket, x, qdata, *args):
    if x.dim() != 2 or qdata.dim() != 2:
        return "expects a 2-D activation and packed weight"
    if x.dtype not in (torch.bfloat16, torch.float16):
        return f"activation dtype {x.dtype} is not BF16/FP16"
    if x.shape[1] != qdata.shape[1] * 2 or x.shape[1] % 16:
        return "K must match the weight and be a multiple of 16"
    if not statically_known_true(x.shape[0] <= bucket):
        return f"M is not statically <= {bucket}"
    return None


NVFP4_BF16_SMALL_M = QuantizedGemmFamily(
    "nvfp4_bf16_small_m",
    SMALL_M_BUCKETS,
    _bf16_prototype,
    _bf16_launch,
    _fake,
    _unsupported_reason,
)
NVFP4_NVFP4_SMALL_M = QuantizedGemmFamily(
    "nvfp4_nvfp4_small_m",
    SMALL_M_BUCKETS,
    _nvfp4_prototype,
    _nvfp4_launch,
    _fake,
    _unsupported_reason,
)
