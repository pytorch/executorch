# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""NVFP4 linears for small M (2..64, static or bounded): one op per M bucket.

Packed decode steps (several sessions, or a speculative verify block) run the
same weights for a handful of rows. Reading the weights once per row, as the
M=1 GEMV does, or tiling M like prefill, both waste bandwidth here. Each bucket
op (``triton::nvfp4_small_m_gemm_m{M}``) times three kernels and split-K at AOTI
compile time and keeps the fastest:

- ``rows``: CUDA-core GEMV that decodes each weight tile once and applies it to
  all M rows (activations stay BF16/FP16). Buckets 2 and 4 only: its
  ``[M, BN, BK/2]`` product spills registers above that, which made it 4-8x
  slower than ``w4a16`` at every Muse Glimmer shape on A100 and RTX 5090.
  Not with native FP4, where it never beat ``w4a16`` by more than the
  near-tie margin at a Muse Glimmer shape, yet Muse Glimmer exports picked it
  for the qko projection at 2 and 4 rows (twice the ``w4a16`` time).
- ``w4a4``: native FP4 tensor-core GEMM (``dot_scaled``) on a 16-row tile; the
  activation is quantized to NVFP4 per row (K16 E4M3 + a row global scale, or
  the static activation scale when the weight has one).
- ``w4a16``: BF16/FP16 tensor-core GEMM with the weights decoded in registers
  by byte permutes: each E2M1 code's 16-bit pattern comes from a PRMT lookup
  and one packed FMA applies its block scale, so the weights are exact in the
  activation dtype; the global scale is applied to the FP32 accumulator. With
  no FP32 math per weight it runs 1.6-1.8x faster than an FP32-decode tile at
  the Muse Glimmer shapes on A100, 1.3-1.4x on an RTX 5090. ROCm, which has
  no PTX, decodes in FP32 and rounds the (exact) products to that dtype.

Weights are the same packed NVFP4 tensor for all three. With ``weight_only``
(``ET_CUDA_NVFP4_ACT=w4a16`` or ``w4a8``, or a weight whose ``act_dtype`` is
not ``fp4``; a forced ``w4a4`` never reaches these ops) the ``w4a4`` candidates
are rejected. Near-ties go to the higher-precision candidate. Outside AOTI
timing (eager, or when timing runs out of device memory) the op runs
``w4a16`` without split-K, which is legal and fast for every input.
"""

import torch
import triton
import triton.language as tl

from executorch.backends.cuda.autotune.launch_params import (
    autotune_launch_param,
    InvalidLaunchParam,
)
from executorch.backends.cuda.triton.kernels.nvfp4_quantized_gemm import (
    _check_operands,
    _check_split,
    _check_static_scale,
    _decode_pair,
    _e4m3_f16,
    _has_native_fp4_conversion,
    _quantize_activation,
    _reduce_partials,
    _SMALL_M_CONFIGS,
    _w4a4,
    SPLIT_K_CANDIDATES,
)
from executorch.backends.cuda.triton.kernels.nvfp4_tuning import (
    autotune_do_bench,
    launch_nvfp4_kernel,
    nvfp4_launch_bench,
    prune_nvfp4_stages,
)
from executorch.backends.cuda.triton.kernels.quantized_gemm_family import (
    _compile_every_candidate_at_once,
    _QUEUING_ONLY,
    QuantizedGemmFamily,
)
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.library import wrap_triton

SMALL_M_BUCKETS = (2, 4, 8, 16, 32, 64)
_MODE_STRIDE = 64
# By activation precision: autotune near-ties pick the smallest candidate.
_MODE_IDS = {"rows": 0, "w4a16": 1, "w4a4": 2}
# Register budget of the rows kernel's [MB, BN, BK/2] product.
_ROWS_MAX_ELEMENTS = 32768
_ROWS_MAX_BUCKET = 4


def _prune_rows(configs, named_args, **kwargs):
    values = {**named_args, **kwargs}
    mb = int(values["MB"])
    fit = [
        c
        for c in configs
        if mb * c.kwargs["BN"] * (c.kwargs["BK"] // 2) <= _ROWS_MAX_ELEMENTS
    ]
    return prune_nvfp4_stages(fit or configs[:1], named_args, **kwargs)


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
    key=["M", "N", "K", "SPLIT", "MB", "ROW_PTS", "UNIT_SCALE"],
    prune_configs_by={"early_config_prune": _prune_rows},
    do_bench=autotune_do_bench,
)
@triton.jit
def _gemv_rows(
    X,
    Q,
    S,
    PTS,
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
):
    n = (tl.program_id(0) * BN + tl.arange(0, BN)).to(tl.int64)
    split = tl.program_id(1)
    rows = tl.arange(0, MB)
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
        lo, hi = _decode_pair(q, b, False)
        if UNIT_SCALE:
            w0, w1 = lo, hi
        else:
            w0 = (lo * pts).to(X.dtype.element_ty).to(tl.float32)
            w1 = (hi * pts).to(X.dtype.element_ty).to(tl.float32)
        xmask = (rows[:, None] < M) & kmask[None, :]
        x0 = tl.load(X + rows[:, None] * K + kk[None, :] * 2, xmask, 0).to(tl.float32)
        x1 = tl.load(X + rows[:, None] * K + kk[None, :] * 2 + 1, xmask, 0).to(
            tl.float32
        )
        acc += tl.sum(
            w0[None, :, :] * x0[:, None, :] + w1[None, :, :] * x1[:, None, :], 2
        )
    tl.store(
        Y + split * M * N + rows[:, None] * N + n[None, :],
        acc,
        (rows[:, None] < M) & (n[None, :] < N),
    )


def _e2m1_permute_asm(high_bytes, low_bytes, fma):
    """PTX turning four bytes of E2M1 code pairs into their 16-bit values
    times a 16-bit block scale ($5, $6: the scales of bytes 0-1 and 2-3).
    PRMT looks up each code's high and low byte (sign bit cleared), a third
    PRMT replicates the sign bits, and two more interleave the bytes into
    the (low code, high code) outputs; the FMA adds -0, so the product is
    exact."""
    return tl.constexpr(
        f"""{{
        .reg .b32 m, mh, a, hw, lw, hw2, lw2, sg, sg2, h0, h1, l0, l1, z;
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
        prmt.b32 $0, lw, hw, 0x6240;
        prmt.b32 $1, lw2, hw2, 0x6240;
        prmt.b32 $2, lw, hw, 0x7351;
        prmt.b32 $3, lw2, hw2, 0x7351;
        fma.rn.{fma} $0, $0, $5, z;
        fma.rn.{fma} $1, $1, $6, z;
        fma.rn.{fma} $2, $2, $5, z;
        fma.rn.{fma} $3, $3, $6, z;
        }}"""
    )


# E2M1 magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6 as BF16 / FP16 bytes.
_E2M1_BF16 = _e2m1_permute_asm(
    (0x3F3F3F00, 0x40404040), (0xC0800000, 0xC0804000), "bf16x2"
)
_E2M1_F16 = _e2m1_permute_asm((0x3E3C3800, 0x46444240), (0, 0), "f16x2")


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


def _prune_w4a16(configs, named_args, **kwargs):
    rows = max(16, triton.next_power_of_2(int({**named_args, **kwargs}["M"])))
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
    key=["M", "N", "K", "SPLIT_K", "ROW_PTS", "UNIT_SCALE"],
    prune_configs_by={"early_config_prune": _prune_w4a16},
    do_bench=autotune_do_bench,
)
@triton.jit
def _w4a16_permute(
    X,
    Q,
    S,
    PTS,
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
):
    pid = tl.program_id(0)
    split = tl.program_id(1)
    nn = tl.cdiv(N, BN)
    m = ((pid // nn) * BM + tl.arange(0, BM)).to(tl.int64)
    n = ((pid % nn) * BN + tl.arange(0, BN)).to(tl.int64)
    G: tl.constexpr = BK // 16
    acc = tl.zeros((BM, BN), tl.float32)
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
        if PERMUTE:
            sf = (_e4m3_f16(b) * 256.0).to(X.dtype.element_ty)
            sf = tl.reshape(tl.broadcast_to(sf[:, :, None], (BN, G, 8)), (BN, BK // 2))
            lo, hi = _decode_permute(q, sf)
        else:
            sb = tl.reshape(tl.broadcast_to(b[:, :, None], (BN, G, 8)), (BN, BK // 2))
            lo, hi = _decode_pair(q, sb, False)
            lo = lo.to(X.dtype.element_ty)
            hi = hi.to(X.dtype.element_ty)
        acc = tl.dot(a, tl.trans(tl.join(lo, hi).reshape((BN, BK))), acc)
    if ROW_PTS:
        acc = acc * tl.load(PTS + n, n < N, 0)[None, :]
    elif not UNIT_SCALE:
        acc = acc * tl.load(PTS)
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


def _reduce(partial, g, pts, out, m, n, split, fp4_act):
    if split > 1 and not _QUEUING_ONLY.get():
        wrap_triton(_reduce_partials)[(triton.cdiv(m * n, 256),)](
            partial,
            g,
            pts,
            out,
            m,
            n,
            split,
            fp4_act,
            256,
            # Only the FP4-activation reduce applies the global scale.
            ROW_PTS=fp4_act and pts.numel() != 1,
        )


def launch_rows(bucket, x, qdata, scale, pts, unit_scale, split):
    if bucket > _ROWS_MAX_BUCKET:
        raise InvalidLaunchParam(f"rows spills registers above {_ROWS_MAX_BUCKET} rows")
    if _has_native_fp4_conversion():
        raise InvalidLaunchParam("rows serves GPUs without native FP4")
    m, k = x.shape
    n = qdata.shape[0]
    _check_split(k, split, m=m, n=n)
    out, partial = _workspace(x, m, n, split, x.dtype)
    launch_nvfp4_kernel(
        _gemv_rows,
        lambda meta: (triton.cdiv(n, meta["BN"]), split),
        (x, qdata, scale, pts, partial, m, n, k, split, bucket),
        5,
        ROW_PTS=pts.numel() != 1,
        UNIT_SCALE=unit_scale,
    )
    _reduce(partial, pts, pts, out, m, n, split, False)
    return out


def launch_w4a16(x, qdata, scale, pts, unit_scale, split):
    m, k = x.shape
    n = qdata.shape[0]
    _check_split(k, split, m=m, n=n)
    out, partial = _workspace(x, m, n, split, x.dtype)
    launch_nvfp4_kernel(
        _w4a16_permute,
        lambda meta: (triton.cdiv(m, meta["BM"]) * triton.cdiv(n, meta["BN"]), split),
        (x, qdata, scale, pts, partial, m, n, k, split),
        5,
        PERMUTE=torch.version.hip is None,
        ROW_PTS=pts.numel() != 1,
        UNIT_SCALE=unit_scale,
    )
    _reduce(partial, pts, pts, out, m, n, split, False)
    return out


def launch_w4a4(x, qdata, scale, pts, act_scale, split):
    if not _has_native_fp4_conversion():
        raise InvalidLaunchParam("NVFP4 W4A4 needs native FP4 (SM120+)")
    m, k = x.shape
    n = qdata.shape[0]
    _check_split(k, split, m=m, n=n)
    a, sa, g = _quantize_activation(x, act_scale)
    out, partial = _workspace(x, m, n, split, x.dtype)
    launch_nvfp4_kernel(
        _W4A4_SMALL,
        lambda meta: (triton.cdiv(m, meta["BM"]) * triton.cdiv(n, meta["BN"]), split),
        (a, sa, g, qdata, scale, pts, partial, m, n, k, split),
        7,
        ROW_PTS=pts.numel() != 1,
    )
    _reduce(partial, g, pts, out, m, n, split, True)
    return out


# Split-K 32 never wins at these shapes; dropping it keeps AOTI compile time sane.
SMALL_M_SPLITS = tuple(s for s in SPLIT_K_CANDIDATES if s <= 16)
# "w4a16" split 1 first: the untimed default, legal for every input.
_DEFAULT = _MODE_IDS["w4a16"] * _MODE_STRIDE + 1
_CANDIDATES = (_DEFAULT,) + tuple(
    mode * _MODE_STRIDE + split
    for mode in sorted(_MODE_IDS.values())
    for split in SMALL_M_SPLITS
    if mode * _MODE_STRIDE + split != _DEFAULT
)


def _launch_impl(
    bucket, x, qdata, scale, pts, act_scale, unit_scale, weight_only, *, mode_split
):
    mode, split = divmod(mode_split, _MODE_STRIDE)
    if mode == _MODE_IDS["rows"]:
        return launch_rows(bucket, x, qdata, scale, pts, unit_scale, split)
    if mode == _MODE_IDS["w4a16"]:
        return launch_w4a16(x, qdata, scale, pts, unit_scale, split)
    if weight_only:
        raise InvalidLaunchParam("weight-only NVFP4 keeps BF16/FP16 activations")
    return launch_w4a4(x, qdata, scale, pts, act_scale, split)


_launch = autotune_launch_param(
    "mode_split",
    _CANDIDATES,
    candidate_prepass=_compile_every_candidate_at_once,
    do_bench=nvfp4_launch_bench,
)(_launch_impl)


def _prototype(
    x: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    per_tensor_scale: torch.Tensor,
    act_scale: torch.Tensor | None,
    unit_scale: bool,
    weight_only: bool,
) -> torch.Tensor: ...


def _family_launch(bucket, x, qdata, scale, pts, act_scale, unit_scale, weight_only):
    # Checked once here: timing runs the candidates on random stand-ins.
    x = x.contiguous()
    _check_operands(x, qdata, scale, pts)
    if not weight_only:
        _check_static_scale(act_scale, x)
    return _launch(
        bucket,
        x,
        qdata,
        scale,
        pts,
        act_scale,
        unit_scale,
        weight_only,
    )


def _fake(bucket, x, qdata, scale, pts, act_scale, unit_scale, weight_only):
    return x.new_empty((x.shape[0], qdata.shape[0]))


def _unsupported_reason(
    bucket, x, qdata, scale, pts, act_scale, unit_scale, weight_only
):
    if x.dim() != 2 or qdata.dim() != 2:
        return "expects a 2-D activation and packed weight"
    if x.dtype not in (torch.bfloat16, torch.float16):
        return f"activation dtype {x.dtype} is not BF16/FP16"
    if x.shape[1] != qdata.shape[1] * 2 or x.shape[1] % 16:
        return "K must match the weight and be a multiple of 16"
    if not statically_known_true(x.shape[0] <= bucket):
        return f"M is not statically <= {bucket}"
    return None


NVFP4_SMALL_M_GEMM = QuantizedGemmFamily(
    "nvfp4_small_m_gemm",
    SMALL_M_BUCKETS,
    _prototype,
    _family_launch,
    _fake,
    _unsupported_reason,
)
