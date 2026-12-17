# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""NVFP4 linears for small M (2..16, static or bounded): one op per M bucket
and activation dtype.

Packed decode steps (several sessions, or a speculative verify block) run the
same weights for a handful of rows. Reading the weights once per row, as the
M=1 GEMV does, or tiling M like prefill, both waste bandwidth here. Two
families of bucket ops, one per activation dtype, time their candidates and
split-K at AOTI compile time and keep the fastest; every candidate of a family
computes with the same activations:

- ``triton::nvfp4_bf16_small_m_m{M}`` (BF16/FP16 activations): ``rows``, a
  CUDA-core GEMV that decodes each weight tile once and applies it to all M
  rows, and ``w4a16``, a BF16 tensor-core GEMM on a 16-row tile with the
  weights dequantized in registers.
- ``triton::nvfp4_nvfp4_small_m_m{M}`` (NVFP4 activations, quantized per row
  with K16 E4M3 scales and a row global scale, or the weight's static scale):
  with native FP4 the FP4 tensor-core GEMM (``dot_scaled``) on a 16-row tile;
  elsewhere the activations are quantize-dequantized once with the row global
  scale folded in, ``e2m1 * fl(block scale / gs)`` rounded to the activation
  dtype as a fake-quantized reference computes them, and run the ``rows`` and
  ``w4a16`` candidates.

Outside AOTI timing (eager, or when timing runs out of device memory) each op
runs its first candidate without split-K, which is legal for every input.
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
    _check_options,
    _check_split,
    _check_static_scale,
    _decode_pair,
    _decode_scale,
    _has_native_fp4_conversion,
    _partial_offsets,
    _qdq_activation,
    _quantize_activation,
    _reduce_partials,
    _SMALL_M_CONFIGS,
    _w4a16,
    _w4a4,
    SPLIT_K_CANDIDATES,
)
from executorch.backends.cuda.triton.kernels.nvfp4_tuning import (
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

SMALL_M_BUCKETS = (2, 4, 8, 16)
_MODE_STRIDE = 64
_MODE_IDS = {"rows": 0, "w4a16": 1}
# Register budget of the rows kernel's [MB, BN, BK/2] product.
_ROWS_MAX_ELEMENTS = 32768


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
    key=["M", "N", "K", "SPLIT", "MB", "NATIVE", "ROW_PTS", "UNIT_SCALE", "ACT_SCALE"],
    prune_configs_by={"early_config_prune": _prune_rows},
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
    NATIVE: tl.constexpr,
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
        lo, hi = _decode_pair(q, b, pts, NATIVE, DIV_PTS)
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


_W4A16_SMALL = triton.autotune(
    configs=[
        triton.Config(
            {"BM": 16, "BN": bn, "BK": bk, "GROUP_M": 1}, num_warps=w, num_stages=st
        )
        for bn, bk, w in [
            (32, 128, 4),
            (64, 64, 4),
            (64, 128, 4),
            (64, 256, 8),
            (128, 64, 4),
            (128, 128, 8),
        ]
        for st in (2, 3)
    ],
    key=["M", "N", "K", "SPLIT_K", "NATIVE", "ROW_PTS", "ACT_SCALE"],
    prune_configs_by={"early_config_prune": prune_nvfp4_stages},
    do_bench=autotune_do_bench,
)(_w4a16.fn)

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
        NATIVE=_has_native_fp4_conversion(),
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
    split,
    act_scale_rows=None,
    global_scale=None,
    output_dtype=None,
):
    """``act_scale_rows``, ``global_scale`` and ``output_dtype`` as in
    ``launch_rows``."""
    m, k = x.shape
    n = qdata.shape[0]
    _check_split(k, split, m=bucket, n=n)
    out, partial = _workspace(x, m, n, split, output_dtype or x.dtype)
    act_scale = act_scale_rows is not None
    g = act_scale_rows if act_scale else pts
    w, div_pts = _decode_scale(pts, global_scale)
    launch_nvfp4_kernel(
        _W4A16_SMALL,
        lambda meta: (triton.cdiv(m, meta["BM"]) * triton.cdiv(n, meta["BN"]), split),
        (x, qdata, scale, w, g, partial, m, n, k, split),
        6,
        NATIVE=_has_native_fp4_conversion(),
        ROW_PTS=w.numel() != 1,
        ACT_SCALE=act_scale,
        DIV_PTS=div_pts,
    )
    _reduce(partial, g, pts, out, m, n, split, int(act_scale))
    return out


def launch_w4a4(bucket, x, qdata, scale, pts, act_scale, split, output_dtype=None):
    if not _has_native_fp4_conversion():
        raise InvalidLaunchParam("NVFP4 W4A4 needs native FP4 (SM120+)")
    m, k = x.shape
    n = qdata.shape[0]
    _check_split(k, split, m=bucket, n=n)
    a, sa, g = _quantize_activation(x, act_scale)
    out, partial = _workspace(x, m, n, split, output_dtype or x.dtype)
    launch_nvfp4_kernel(
        _W4A4_SMALL,
        lambda meta: (triton.cdiv(m, meta["BM"]) * triton.cdiv(n, meta["BN"]), split),
        (a, sa, g, qdata, scale, pts, partial, m, n, k, split),
        7,
        ROW_PTS=pts.numel() != 1,
    )
    _reduce(partial, g, pts, out, m, n, split, 2)
    return out


# Split-K 32 never wins at these shapes; dropping it keeps AOTI compile time sane.
SMALL_M_SPLITS = tuple(s for s in SPLIT_K_CANDIDATES if s <= 16)
# "rows" split 1 first: the untimed default, legal for every input.
_CANDIDATES = tuple(
    mode * _MODE_STRIDE + split
    for mode in sorted(_MODE_IDS.values())
    for split in SMALL_M_SPLITS
)


def _launch_impl(
    bucket, x, qdata, scale, pts, unit_scale, act_scale_rows, *decode, mode_split
):
    """``decode``: the optional ``(global_scale, output_dtype)`` of
    ``launch_rows``."""
    mode, split = divmod(mode_split, _MODE_STRIDE)
    extra = (act_scale_rows, *decode)
    if mode == _MODE_IDS["rows"]:
        return launch_rows(bucket, x, qdata, scale, pts, unit_scale, split, *extra)
    return launch_w4a16(bucket, x, qdata, scale, pts, split, *extra)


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
