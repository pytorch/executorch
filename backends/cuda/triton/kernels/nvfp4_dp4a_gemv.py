# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""NVFP4-activation decode GEMV with dp4a for NVIDIA GPUs without native FP4
(compute capability below 12), in the native FP4 MMA's arithmetic.

Without FP4 tensor cores the BF16-activation GEMV is ALU bound: every weight is
decoded to floating point and multiplied in FP32. Here the activations are
quantized to NVFP4 by the quantizer every NVFP4-activation route uses
(``_quantize_activation``: E2M1 codes, K16 E4M3 scales, a row global scale, the
static scale when the weight has one). Each 32-bit word of eight E2M1 codes,
activation and weight alike, becomes two words of int8 ``2 * value`` (0, 1, 2,
3, 4, 6, 8, 12 and negatives) through three PRMT byte permutes, and dp4a
accumulates exact integer dot products per 16-element block (at most
16 * 144 = 2304). A block sum times the two E4M3 block scales (each decoded
exactly as an FP16 bit pattern) has at most 20 significant bits, exact in
FP32, so the only roundings are the FP32 accumulation over blocks and the
epilogue, which applies the activation and weight global scales together
(``_global_scale``) as the native NVFP4 GEMM does. ``triton::nvfp4_nvfp4_decode``
runs it on NVIDIA GPUs without native FP4 when the packed weight is 4-byte
aligned; split-K stays tuned at AOTI compile time. With native FP4 (SM120+)
the op runs the native GEMM and never reaches this kernel.

That arithmetic approximates a fake-quantized reference, which the other
routes without native FP4 reproduce: the reference rounds each activation
``e2m1 * fl(block scale / gs)`` and each weight ``e2m1 * fl(s / gs_w)`` to
BF16 before the dot, while this kernel multiplies the exact NVFP4 values and
scales the FP32 result. Measured against that reference (FP32 accumulation of
its BF16 operands, K = 6656, random codes and activations): 46-49% of the
BF16 outputs are identical and the relative L2 error is 0.29-0.31%, where
rounding the reference's FP32 output to BF16 alone accounts for 0.165%; a
single nonzero product gives 0.1611328125 against 0.16015625, and a weight
whose ``e4m3 / gs`` and ``e4m3 * (1 / gs)`` round differently comes out one
BF16 ulp off. Since both operands stay scale-free (each block sum at most
16 * 2688**2), the FP32 accumulator cannot overflow on finite inputs: only a
result beyond FP32's range does (all-ones activations against weights that
decode to 2**112 give 2**120). Reproducing the reference's rounding here (or
running its folded activations on the BF16-activation tile) costs 56-81% more
kernel time on A100 and H100, about a fifth of A100 decode throughput.
"""

import torch
import triton
import triton.language as tl

from executorch.backends.cuda.autotune.launch_params import (
    autotune_launch_param,
    InvalidLaunchParam,
)
from executorch.backends.cuda.triton.kernels.nvfp4_quantized_gemm import (
    _check_split_workspace,
    _e4m3_f16,
    _global_scale,
    _quantize_activation,
    _reduce_partials,
    SPLIT_K_CANDIDATES,
)
from executorch.backends.cuda.triton.kernels.nvfp4_tuning import (
    launch_nvfp4_kernel,
    prune_nvfp4_stages,
)
from executorch.backends.cuda.triton.kernels.quantized_gemm_family import (
    _compile_every_candidate_at_once,
    _QUEUING_ONLY,
)
from executorch.backends.cuda.triton.kernels.quantized_gemm_utils import (
    autotune_do_bench,
)
from torch.library import wrap_triton


@triton.jit
def _e2m1x8_to_s8(q):
    """Eight E2M1 codes (K order, low nibble first) -> two words of int8 2*value."""
    return tl.inline_asm_elementwise(
        """{
        .reg .b32 t0, t1, t2, t3, s, sel, lo, hi;
        mov.b32 t0, 0x03020100;
        mov.b32 t1, 0x0C080604;
        mov.b32 t2, 0xFDFEFF00;
        mov.b32 t3, 0xF4F8FAFC;
        and.b32 s, $2, 0x77777777;
        and.b32 sel, $2, 0x88888888;
        shr.b32 sel, sel, 1;
        or.b32 sel, sel, 0x32103210;
        prmt.b32 lo, t0, t1, s;
        prmt.b32 hi, t2, t3, s;
        prmt.b32 $0, lo, hi, sel;
        shr.b32 s, s, 16;
        shr.b32 sel, sel, 16;
        prmt.b32 lo, t0, t1, s;
        prmt.b32 hi, t2, t3, s;
        prmt.b32 $1, lo, hi, sel;
        }""",
        constraints="=r,=r,r",
        args=[q],
        dtype=(tl.int32, tl.int32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _dp4a_s8(a, b, c):
    return tl.inline_asm_elementwise(
        "dp4a.s32.s32 $0, $1, $2, $3;",
        constraints="=r,r,r,r",
        args=[a, b, c],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.autotune(
    configs=[
        triton.Config({"BN": bn, "BK": bk}, num_warps=w, num_stages=st)
        for bn, bk, w in [
            (8, 256, 4),
            (8, 512, 4),
            (16, 256, 4),
            (16, 512, 4),
            (16, 1024, 8),
            (32, 256, 4),
            (32, 512, 8),
            (64, 256, 8),
        ]
        for st in (1, 2, 3)
    ],
    key=["M", "N", "K", "SPLIT", "ROW_PTS"],
    prune_configs_by={"early_config_prune": prune_nvfp4_stages},
    do_bench=autotune_do_bench,
)
@triton.jit
def _dp4a_gemv(
    A,
    AS,
    AG,
    Q,
    S,
    PTS,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    SPLIT: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    ROW_PTS: tl.constexpr = False,
):
    # A, Q: packed E2M1 activation [M, K/2] and weight [N, K/2] codes read as
    # int32 words (no dtype view in the AOTI graph); AS, S: their E4M3 K16
    # scales; AG: the activation row global scales.
    A = A.to(tl.pointer_type(tl.int32))
    Q = Q.to(tl.pointer_type(tl.int32))
    n = (tl.program_id(0) * BN + tl.arange(0, BN)).to(tl.int64)
    m = tl.program_id(1).to(tl.int64)
    split = tl.program_id(2)
    chunk: tl.constexpr = tl.cdiv(K, BK * SPLIT) * BK
    W: tl.constexpr = BK // 8
    G: tl.constexpr = BK // 16
    w0 = split * (chunk // 8)
    acc = tl.zeros((BN, G), tl.float32)
    for off in range(tl.cdiv(chunk, BK)):
        wi = w0 + off * W + tl.arange(0, W)
        wv = wi < K // 8
        q = tl.load(
            Q + n[:, None] * (K // 8) + wi[None, :], (n[:, None] < N) & wv[None, :], 0
        )
        lo, hi = _e2m1x8_to_s8(q)
        # One conversion of the activation words serves all BN weight rows.
        alo, ahi = _e2m1x8_to_s8(tl.load(A + m * (K // 8) + wi, wv, 0))
        d = _dp4a_s8(
            lo, tl.broadcast_to(alo[None, :], (BN, W)), tl.zeros((BN, W), tl.int32)
        )
        d = _dp4a_s8(hi, tl.broadcast_to(ahi[None, :], (BN, W)), d)
        d16 = tl.sum(tl.reshape(d, (BN, G, 2)), 2)
        gi = w0 // 2 + off * G + tl.arange(0, G)
        gv = gi < K // 16
        sw = _e4m3_f16(
            tl.load(
                S + n[:, None] * (K // 16) + gi[None, :],
                (n[:, None] < N) & gv[None, :],
                0,
            )
        )
        sa = _e4m3_f16(tl.load(AS + m * (K // 16) + gi, gv, 0))
        acc += d16.to(tl.float32) * (sw * sa[None, :])
    # Both scales carry 2**-8 and both int8 codes are 2 * E2M1: 2**16 / 4.
    val = tl.sum(acc, 1) * 16384.0
    if SPLIT == 1:
        pts = tl.load(PTS + n, n < N, 0) if ROW_PTS else tl.load(PTS)
        val = _global_scale(val, tl.load(AG + m), pts)
    tl.store(Y + (split.to(tl.int64) * M + m) * N + n, val, n < N)


def launch_dp4a_gemv(
    x, qdata, scale, pts, act_scale, max_rows, *, split_k, output_dtype=None
):
    """Unchecked launch (``nvfp4_nvfp4_decode`` validates the operands); the
    output is ``output_dtype`` or ``x.dtype``."""
    m, k = x.shape
    n = qdata.shape[0]
    if split_k not in SPLIT_K_CANDIDATES or k % 16 or split_k > triton.cdiv(k, 256):
        raise InvalidLaunchParam(f"Illegal NVFP4 dp4a GEMV split-K={split_k} for K={k}")
    if qdata.storage_offset() % 4:
        raise InvalidLaunchParam("The NVFP4 dp4a GEMV reads 4-byte aligned weights")
    _check_split_workspace(split_k, max_rows, n)
    a, sa, g = _quantize_activation(x, act_scale)
    out = torch.empty((m, n), device=x.device, dtype=output_dtype or x.dtype)
    partial = (
        torch.empty((split_k, m, n), device=x.device, dtype=torch.float32)
        if split_k > 1
        else out
    )
    launch_nvfp4_kernel(
        _dp4a_gemv,
        lambda meta: (triton.cdiv(n, meta["BN"]), m, split_k),
        (a, sa, g, qdata, scale, pts, partial, m, n, k, split_k),
        7,
        ROW_PTS=pts.numel() != 1,
    )
    if split_k > 1 and not _QUEUING_ONLY.get():
        wrap_triton(_reduce_partials)[(triton.cdiv(m * n, 256),)](
            partial, g, pts, out, m, n, split_k, 2, 256, ROW_PTS=pts.numel() != 1
        )
    return out


launch_dp4a = autotune_launch_param(
    "split_k",
    SPLIT_K_CANDIDATES,
    candidate_prepass=_compile_every_candidate_at_once,
)(launch_dp4a_gemv)
