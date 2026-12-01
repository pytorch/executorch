# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""NVFP4 KV cache for the CUDA backend: fused write + attention that reads
NVFP4 K/V directly.  There is no standalone quantize or dequantize pass.

Cache layout (per layer, per K and V), head_dim D (power of two, >= 32):

    q : uint8   [B, H_kv, L, D/2]   E2M1 codes, two per byte, low nibble first
                                     (element 2m in the low nibble of byte m)
    s : uint8   [B, H_kv, L, D/16]  E4M3 block scale per 16 consecutive
                                     head_dim elements (bit pattern)

    x[d] ~= e2m1(q[d]) * e4m3(s[d // 16])

The NVFP4 global scale is fixed at 1.0 (as in SGLang/flashinfer and
DeepSeek-V4.1): ``s = e4m3(min(amax(|block|) / 6, 448))`` and the codes
saturate at +-6, so magnitudes above 6 * 448 = 2688 clip to 2688.  Storage is
4.5 bits / element (D=128: 72 bytes per token-head vs 256 for BF16, 28.1%).

The off-graph KV cache (``backends/cuda/passes/lower_offgraph_kv.py``) keeps
each layer's K or V in one runtime-owned uint8 buffer of packed rows instead,
sequence-major like its BF16 storage:

    [B, S, H_kv, D/2 + D/16]   per token and head: the D/2 code bytes, then
                               the D/16 scale bytes

``nvfp4_kv_unpack`` views it as the code and scale tensors above (strided), and
``nvfp4_kv_store`` writes it.

Kernels
  * ``triton::nvfp4_kv_write``  -- fused (optional) K RMS-norm + (optional)
    interleaved RoPE + NVFP4 quantization, written straight into the cache slot
    (``pos`` or ``pos % ring`` for sliding-window ring buffers).  Mutates the
    four cache tensors in place; replaces the BF16 ``index_copy_``.
  * ``nvfp4_kv_store``          -- the same (optional) K RMS-norm + RoPE and
    NVFP4 quantization, written straight into the rows of packed storage the
    off-graph cache's layout places each token in.
  * ``triton::nvfp4_sdpa``      -- attention over the NVFP4 cache:
      - L_q == 1           : split-K flash decoding (+ reduce)
      - 2 <= L_q <= 64     : small-query split-K (statically known L_q), its
        rows tiled over CTAs
      - otherwise          : chunked-prefill flash attention.
    Every path decodes K and V exactly from E2M1 x E4M3 to FP16 in registers
    (the products have <= 6 significant bits and fit FP16), converts the BF16
    query to FP16, and runs Q.K^T and P.V on FP16 MMAs with FP32 accumulation.
"""

import math
from typing import Optional

import torch
import triton
import triton.language as tl

from executorch.backends.cuda.autotune.inputs import autotune_inputs
from executorch.backends.cuda.triton.kernels.nvfp4_quantized_gemm import _e4m3_to_f32
from executorch.backends.cuda.triton.kernels.sdpa import (
    _decode_splitk_config,
    _kv_len_scenarios,
    _next_power_of_2_unclamped,
    _sdpa_small_query_reduce_kernel,
    _small_query_tile_fits,
    _visible_mask_scenarios,
)
from torch._subclasses.fake_tensor import is_fake
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.library import triton_op, wrap_triton
from triton.language.extra import libdevice

# ---------------------------------------------------------------------------
# helpers
#
# E4M3 conversions are native on sm_89+ and E2M1 on sm_120+ (the backend's
# native-FP4 rule); older GPUs (A100) take the bit-exact software paths.
# Kernels receive the current device's compute capability as the ARCH
# constexpr, the device Triton compiles for: tl.target_info queries the current
# CUDA device while compiling, which fails in Inductor's forked compile workers.
# ---------------------------------------------------------------------------
# FP16x2 2**14: rescales FP16-placed E2M1 codes to their exact values.
_SOFT_E2M1_HALF2 = tl.constexpr(0x74007400)


def cuda_arch() -> int:
    if torch.version.hip is not None:
        # Even the software paths emit NVIDIA PTX (mul.rn.f16x2).
        raise RuntimeError("NVFP4 Triton kernels require an NVIDIA GPU")
    major, minor = torch.cuda.get_device_capability()
    return major * 10 + minor


@triton.jit
def _e2m1_code(v):
    """fp32 -> E2M1 code, round to nearest even, saturating, sign from the sign
    bit (so tiny negatives give -0 like ``cvt.rn.satfinite``)."""
    a = tl.abs(v)
    c = tl.where(a > 0.25, 1, 0)
    c = tl.where(a >= 0.75, 2, c)
    c = tl.where(a > 1.25, 3, c)
    c = tl.where(a >= 1.75, 4, c)
    c = tl.where(a > 2.5, 5, c)
    c = tl.where(a >= 3.5, 6, c)
    c = tl.where(a > 5.0, 7, c)
    sign = (v.to(tl.uint32, bitcast=True) >> 28) & 8
    return c.to(tl.uint32) | sign


@triton.jit
def _e2m1x2(lo, hi, ARCH: tl.constexpr):
    """Pack two fp32 tensors into E2M1 pairs (lo -> low nibble), RN, satfinite."""
    if ARCH >= 120:
        return tl.inline_asm_elementwise(
            "{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; mov.b32 $0, {tmp,0,0,0}; }",
            constraints="=r,f,f",
            args=[lo, hi],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        ).to(tl.uint8)
    else:
        return (_e2m1_code(lo) | (_e2m1_code(hi) << 4)).to(tl.uint8)


@triton.jit
def _e4m3_encode_nonneg(x, ARCH: tl.constexpr):
    """fp32 in [0, 448] -> E4M3 byte, round to nearest even (``cvt.rn.satfinite``)."""
    if ARCH >= 89:
        return x.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    else:
        u = x.to(tl.uint32, bitcast=True)
        normal = ((u + 0x7FFFF + ((u >> 20) & 1)) >> 20).to(tl.int32) - (120 << 3)
        sub = libdevice.rint(x * 512.0).to(tl.int32)
        code = tl.where(x < 0.015625, sub, normal)
        return tl.minimum(code, 0x7E).to(tl.uint8)


@triton.jit
def _load_kv_tile_f16(
    Q_ptr,
    S_ptr,
    base_q,
    base_s,
    offs_n,
    n_valid,
    stride_qn,
    stride_sn,
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
    ARCH: tl.constexpr,
    SF_GATHER: tl.constexpr = False,
):
    """Load a [BLOCK_N, D] NVFP4 tile and decode it in registers.

    Row n's codes start at ``Q_ptr + base_q + n * stride_qn`` and its scales at
    ``S_ptr + base_s + n * stride_sn``.

    Returns (lo, hi) as FP16 [BLOCK_N, D/2]: lo[:, m] = x[:, 2m] and
    hi[:, m] = x[:, 2m+1].  e2m1 * e4m3 has <= 6 significant bits and a
    nonzero magnitude range [2**-10, 2688], so the FP16 values are exact.  The
    decode stays in packed f16x2 (one cvt + one mul per byte).
    """
    half = tl.arange(0, D // 2)
    grp = tl.arange(0, D // 16)
    q = tl.load(
        Q_ptr + base_q + offs_n[:, None] * stride_qn + half[None, :],
        mask=n_valid[:, None],
        other=0,
    )
    sf_idx = (half // 8)[None, :] if SF_GATHER else grp[None, :]
    sf_raw = tl.load(
        S_ptr + base_s + offs_n[:, None] * stride_sn + sf_idx,
        mask=n_valid[:, None],
        other=0,
    )
    if ARCH >= 89:
        sf16 = sf_raw.to(tl.float8e4nv, bitcast=True).to(tl.float16)
    else:
        sf16 = _e4m3_to_f32(sf_raw, False).to(tl.float16)
    sf_bits = sf16.to(tl.uint16, bitcast=True).to(tl.uint32)
    sf_pair = sf_bits | (sf_bits << 16)
    if not SF_GATHER:
        # [BLOCK_N, D/16] -> [BLOCK_N, D/2]: broadcast each scale over 8 bytes.
        sf_pair = tl.broadcast_to(sf_pair[:, :, None], (BLOCK_N, D // 16, 8)).reshape(
            (BLOCK_N, D // 2)
        )
    if ARCH >= 120:
        prod = tl.inline_asm_elementwise(
            "{ .reg .b8 tmp,z1,z2,z3; .reg .b32 h; mov.b32 {tmp,z1,z2,z3}, $1; "
            "cvt.rn.f16x2.e2m1x2 h, tmp; mul.rn.f16x2 $0, h, $2; }",
            constraints="=r,r,r",
            args=[q.to(tl.uint32), sf_pair],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )
    else:
        # Same exact products as the native path: FP16 E2M1 * 2**-14, then
        # * 2**14 and * scale in two packed multiplies.
        u = q.to(tl.uint32)
        bits = (
            ((u & 8) << 12) | ((u & 7) << 9) | ((u & 0x80) << 24) | ((u & 0x70) << 21)
        )
        prod = tl.inline_asm_elementwise(
            "{ .reg .b32 h; mul.rn.f16x2 h, $1, $2; mul.rn.f16x2 $0, h, $3; }",
            constraints="=r,r,r,r",
            args=[bits, tl.full(bits.shape, _SOFT_E2M1_HALF2, tl.uint32), sf_pair],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )
    lo = (prod & 65535).to(tl.uint16).to(tl.float16, bitcast=True)
    hi = (prod >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
    return lo, hi


@triton.jit
def _load_packed_kv_tile_f16(
    ptr,
    offs_n,
    n_valid,
    stride_n,
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
    ARCH: tl.constexpr,
    SF_GATHER: tl.constexpr = False,
):
    """The (even, odd) halves of a [BLOCK_N, D] tile of packed rows (row n at
    ``ptr + n * stride_n``: D/2 code bytes, then D/16 scale bytes), decoded to
    FP16 as ``_load_kv_tile_f16`` does."""
    return _load_kv_tile_f16(
        ptr,
        ptr + D // 2,
        0,
        0,
        offs_n,
        n_valid,
        stride_n,
        stride_n,
        BLOCK_N,
        D,
        ARCH,
        SF_GATHER,
    )


def nvfp4_kv_packed_dim(head_dim: int) -> int:
    """Bytes per token-head of packed NVFP4 storage."""
    return head_dim // 2 + head_dim // 16


def nvfp4_kv_unpack(storage: torch.Tensor, head_dim: int):
    """The code [B, H_kv, S, D/2] and scale [B, H_kv, S, D/16] views of packed
    storage [B, S, H_kv, D/2 + D/16], as ``nvfp4_sdpa`` reads them."""
    codes = storage[..., : head_dim // 2]
    scales = storage[..., head_dim // 2 :]
    return codes.transpose(1, 2), scales.transpose(1, 2)


# ---------------------------------------------------------------------------
# operand checks (op and fake)
# ---------------------------------------------------------------------------
def _check_cache(k_q, k_s, v_q, v_s, contiguous=True):
    """The four cache tensors: uint8 [B, H_kv, L, D/2] codes and
    [B, H_kv, L, D/16] scales, K and V alike. Returns (B, H_kv, D).

    The write needs them contiguous; attention takes any strides with a
    contiguous last dim, the same for K and V (``nvfp4_kv_unpack``'s views)."""
    if any(t.dtype != torch.uint8 or t.dim() != 4 for t in (k_q, k_s, v_q, v_s)):
        raise ValueError("NVFP4 KV cache tensors must be 4-D uint8")
    if contiguous and not all(t.is_contiguous() for t in (k_q, k_s, v_q, v_s)):
        raise ValueError("NVFP4 KV cache tensors must be contiguous")
    if (
        any(t.stride(3) != 1 for t in (k_q, k_s))
        or v_q.stride() != k_q.stride()
        or v_s.stride() != k_s.stride()
    ):
        raise ValueError(
            "NVFP4 KV cache tensors need a contiguous last dim and the same "
            "strides for K and V"
        )
    B, H, L, half = k_q.shape
    if (
        v_q.shape != k_q.shape
        or k_s.shape != (B, H, L, half // 8)
        or (v_s.shape != k_s.shape)
    ):
        raise ValueError(
            "NVFP4 KV cache shapes must be K/V codes [B, H_kv, L, D/2] and "
            "scales [B, H_kv, L, D/16]"
        )
    if half < 16 or half & (half - 1):
        raise ValueError("NVFP4 KV cache head_dim must be a power of two >= 32")
    return B, H, half * 2


def _check_write(k, v, input_pos, k_q, k_s, v_q, v_s, inv_freq, k_norm_eps):
    B, H, D = _check_cache(k_q, k_s, v_q, v_s)
    if k_norm_eps is not None and k_norm_eps < 0:
        raise ValueError("nvfp4_kv_write: k_norm_eps must be >= 0 (None: no K norm)")
    if k.dim() != 4 or v.shape != k.shape or k.shape[0] != B or k.shape[2:] != (H, D):
        raise ValueError(
            f"nvfp4_kv_write: k and v must be [{B}, T, {H}, {D}] like the cache"
        )
    if input_pos.dim() != 1 or input_pos.shape[0] != k.shape[1]:
        raise ValueError("nvfp4_kv_write: input_pos must have one position per token")
    if inv_freq is not None and inv_freq.shape != (D // 2,):
        raise ValueError(f"nvfp4_kv_write: inv_freq must have {D // 2} values")
    # The kernel reads both with unit stride.
    if not input_pos.is_contiguous() or not (
        inv_freq is None or inv_freq.is_contiguous()
    ):
        raise ValueError("nvfp4_kv_write: input_pos and inv_freq must be contiguous")


def _check_sdpa(query, k_q, k_s, v_q, v_s, attn_mask, is_causal, kv_len, window):
    B, H_kv, D = _check_cache(k_q, k_s, v_q, v_s, contiguous=False)
    if attn_mask is not None and (
        attn_mask.dtype != torch.bool
        or attn_mask.shape != (B, 1, query.shape[2], k_q.shape[2])
    ):
        raise ValueError("nvfp4_sdpa: attn_mask must be bool [B, 1, L_q, L_kv]")
    if kv_len is None and (is_causal or window > 0):
        raise RuntimeError("nvfp4_sdpa: is_causal and a sliding window need kv_len")
    if query.dtype != torch.bfloat16 or query.dim() != 4:
        raise ValueError("nvfp4_sdpa: query must be a 4-D BF16 tensor")
    if query.shape[0] != B or query.shape[3] != D or query.shape[1] % H_kv:
        raise ValueError(
            f"nvfp4_sdpa: query must be [{B}, H_q, L_q, {D}] with H_q a multiple "
            f"of {H_kv}"
        )


# ---------------------------------------------------------------------------
# fused write: [k-norm] + [RoPE] + NVFP4 quantize + cache store
# ---------------------------------------------------------------------------
@triton.jit
def _quantize_row_store(
    even, odd, Q_ptr, S_ptr, in_range, D: tl.constexpr, ARCH: tl.constexpr
):
    """Quantize one head row given as even/odd fp32 halves [D/2] and store its
    codes at ``Q_ptr`` and its scales at ``S_ptr``."""
    e2 = tl.reshape(even, (D // 16, 8))
    o2 = tl.reshape(odd, (D // 16, 8))
    bmax = tl.maximum(tl.max(tl.abs(e2), 1), tl.max(tl.abs(o2), 1))  # [D/16]
    # IEEE division: bf16 values over E4M3 scales often land exactly on an E2M1
    # rounding tie, which div.full.f32 (Triton's ``/``) does not resolve to even.
    sf_bits = _e4m3_encode_nonneg(tl.minimum(tl.div_rn(bmax, 6.0), 448.0), ARCH)
    sff = _e4m3_to_f32(sf_bits, ARCH >= 89)
    den = tl.where(sff > 0, sff, 1.0)[:, None]
    qb = _e2m1x2(tl.div_rn(e2, den), tl.div_rn(o2, den), ARCH)  # [D/16, 8]
    qb = tl.reshape(qb, (D // 2,))
    tl.store(Q_ptr + tl.arange(0, D // 2), qb, mask=in_range)
    tl.store(S_ptr + tl.arange(0, D // 16), sf_bits, mask=in_range)


@triton.jit
def _load_k_row(
    kbase,
    stride_kd,
    pos,
    INVF_ptr,
    eps,
    HAS_ROPE: tl.constexpr,
    NORM_K: tl.constexpr,
    D: tl.constexpr,
):
    """One K head row as even/odd fp32 halves [D/2], RMS-normalized and rotated
    to ``pos`` when asked, in fp32 throughout: the K both NVFP4 writes quantize."""
    half = tl.arange(0, D // 2)
    ke = tl.load(kbase + (2 * half) * stride_kd).to(tl.float32)
    ko = tl.load(kbase + (2 * half + 1) * stride_kd).to(tl.float32)
    if NORM_K:
        ms = (tl.sum(ke * ke, 0) + tl.sum(ko * ko, 0)) / D
        r = 1.0 / tl.sqrt(ms + eps)
        ke = ke * r
        ko = ko * r
    if HAS_ROPE:
        inv = tl.load(INVF_ptr + half)
        ang = pos.to(tl.float32) * inv
        c = tl.cos(ang)
        s = tl.sin(ang)
        r1 = ke * c - ko * s
        r2 = ke * s + ko * c
        ke = r1
        ko = r2
    return ke, ko


@triton.jit
def _nvfp4_kv_write_kernel(
    K_ptr,
    V_ptr,
    POS_ptr,
    INVF_ptr,
    KQ,
    KS,
    VQ,
    VS,
    stride_kb,
    stride_kt,
    stride_kh,
    stride_kd,
    stride_vb,
    stride_vt,
    stride_vh,
    stride_vd,
    H,
    L,
    eps: tl.float32,
    RING: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    NORM_K: tl.constexpr,
    D: tl.constexpr,
    ARCH: tl.constexpr,
):
    t = tl.program_id(0)
    bh = tl.program_id(1)
    eps = eps.to(tl.float32)  # AOTI passes Python floats as f64
    b = bh // H
    h = bh % H
    pos = tl.load(POS_ptr + t)
    if RING:
        slot = pos % L
    else:
        slot = pos
    # Negative positions, and positions past the end of a global cache, are
    # dropped.
    in_range = (pos >= 0) & (slot < L)
    row = (b * H + h).to(tl.int64) * L + slot
    half = tl.arange(0, D // 2)

    kbase = K_ptr + b * stride_kb + t * stride_kt + h * stride_kh
    ke, ko = _load_k_row(kbase, stride_kd, pos, INVF_ptr, eps, HAS_ROPE, NORM_K, D)
    _quantize_row_store(
        ke, ko, KQ + row * (D // 2), KS + row * (D // 16), in_range, D, ARCH
    )

    vbase = V_ptr + b * stride_vb + t * stride_vt + h * stride_vh
    ve = tl.load(vbase + (2 * half) * stride_vd).to(tl.float32)
    vo = tl.load(vbase + (2 * half + 1) * stride_vd).to(tl.float32)
    _quantize_row_store(
        ve, vo, VQ + row * (D // 2), VS + row * (D // 16), in_range, D, ARCH
    )


def _nvfp4_kv_write_impl(
    k: torch.Tensor,
    v: torch.Tensor,
    input_pos: torch.Tensor,
    k_q: torch.Tensor,
    k_s: torch.Tensor,
    v_q: torch.Tensor,
    v_s: torch.Tensor,
    inv_freq: Optional[torch.Tensor] = None,
    ring: bool = False,
    k_norm_eps: Optional[float] = None,
) -> None:
    """Launch body of ``triton::nvfp4_kv_write``.

    ``LowerNVFP4KVWritePass`` (``backends/cuda/passes/lower_nvfp4_kv.py``)
    splices this body in place of the functionalized op, so AOTInductor
    compiles the Triton kernel that writes the cache buffers (no fallback).
    """
    B, T, H, D = k.shape
    L = k_q.shape[2]
    has_rope = inv_freq is not None
    wrap_triton(_nvfp4_kv_write_kernel)[(T, B * H)](
        k,
        v,
        input_pos,
        inv_freq if has_rope else 0,
        k_q,
        k_s,
        v_q,
        v_s,
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        H,
        L,
        0.0 if k_norm_eps is None else float(k_norm_eps),
        RING=ring,
        HAS_ROPE=has_rope,
        NORM_K=k_norm_eps is not None,
        D=D,
        ARCH=cuda_arch(),
        num_warps=1,
    )


@triton_op(
    "triton::nvfp4_kv_write",
    mutates_args={"k_q", "k_s", "v_q", "v_s"},
)
def nvfp4_kv_write(
    k: torch.Tensor,
    v: torch.Tensor,
    input_pos: torch.Tensor,
    k_q: torch.Tensor,
    k_s: torch.Tensor,
    v_q: torch.Tensor,
    v_s: torch.Tensor,
    inv_freq: Optional[torch.Tensor] = None,
    ring: bool = False,
    k_norm_eps: Optional[float] = None,
) -> None:
    """Write new K/V tokens into an NVFP4 cache.

    k, v: [B, T, H_kv, D] (any strides; bf16/fp16/fp32), *pre* k-norm/RoPE when
    ``k_norm_eps`` / ``inv_freq`` are given (those are fused here).
    input_pos: [T] absolute positions.  ring: store at ``pos % L``.  Tokens at
    negative positions are not written. Without ``ring``, a position past the
    cache raises in eager (it would otherwise lose keys silently, where the BF16
    cache's ``index_copy_`` fails); compiled programs cannot check it.
    """
    _check_write(k, v, input_pos, k_q, k_s, v_q, v_s, inv_freq, k_norm_eps)
    real = not is_fake(input_pos) and input_pos.device.type != "meta"
    if not ring and real and input_pos.numel():
        if int(input_pos.max()) >= k_q.shape[2]:
            raise ValueError(
                f"nvfp4_kv_write: position {int(input_pos.max())} is past the "
                f"{k_q.shape[2]}-slot cache"
            )
    _nvfp4_kv_write_impl(
        k, v, input_pos, k_q, k_s, v_q, v_s, inv_freq, ring, k_norm_eps
    )


@nvfp4_kv_write.register_fake
def _nvfp4_kv_write_fake(
    k,
    v,
    input_pos,
    k_q,
    k_s,
    v_q,
    v_s,
    inv_freq=None,
    ring=False,
    k_norm_eps=None,
) -> None:
    _check_write(k, v, input_pos, k_q, k_s, v_q, v_s, inv_freq, k_norm_eps)


# ---------------------------------------------------------------------------
# store into packed storage (off-graph cache)
# ---------------------------------------------------------------------------
@triton.jit
def _nvfp4_kv_store_kernel(
    K_ptr,
    V_ptr,
    POS_ptr,
    CELL_ptr,
    COL_ptr,
    INVF_ptr,
    KC,
    VC,
    stride_kb,
    stride_kh,
    stride_kt,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vt,
    stride_vd,
    H,
    S,
    rows,
    columns,
    eps: tl.float32,
    CELLS: tl.constexpr,
    WRAP: tl.constexpr,
    COLUMNS: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    NORM_K: tl.constexpr,
    D: tl.constexpr,
    ARCH: tl.constexpr,
):
    t = tl.program_id(0)
    bh = tl.program_id(1)
    eps = eps.to(tl.float32)  # AOTI passes Python floats as f64
    b = bh // H
    h = bh % H
    pos = 0
    if HAS_ROPE or not CELLS:
        pos = tl.load(POS_ptr + t)
    if CELLS:
        slot = tl.load(CELL_ptr + t)
    else:
        slot = pos
        if WRAP:
            # torch.remainder: a non-negative row for any position.
            slot = slot % rows
            slot = tl.where(slot < 0, slot + rows, slot)
        if COLUMNS:
            slot = slot * columns + tl.load(COL_ptr + t)
    live = (slot >= 0) & (slot < S)
    row = ((b * S + slot).to(tl.int64) * H + h) * (D // 2 + D // 16)
    kbase = K_ptr + b * stride_kb + h * stride_kh + t * stride_kt
    ke, ko = _load_k_row(kbase, stride_kd, pos, INVF_ptr, eps, HAS_ROPE, NORM_K, D)
    _quantize_row_store(ke, ko, KC + row, KC + row + D // 2, live, D, ARCH)
    half = tl.arange(0, D // 2)
    vbase = V_ptr + b * stride_vb + h * stride_vh + t * stride_vt
    ve = tl.load(vbase + (2 * half) * stride_vd).to(tl.float32)
    vo = tl.load(vbase + (2 * half + 1) * stride_vd).to(tl.float32)
    _quantize_row_store(ve, vo, VC + row, VC + row + D // 2, live, D, ARCH)


def nvfp4_kv_store(
    k: torch.Tensor,
    v: torch.Tensor,
    positions: Optional[torch.Tensor],
    k_storage: torch.Tensor,
    v_storage: torch.Tensor,
    rows: int = 0,
    columns: int = 1,
    seq_cols: Optional[torch.Tensor] = None,
    cells: Optional[torch.Tensor] = None,
    inv_freq: Optional[torch.Tensor] = None,
    k_norm_eps: Optional[float] = None,
) -> None:
    """Quantize ``k``/``v`` [B, H_kv, T, D] (any strides) to NVFP4 and write
    token t into one row of packed storage [B, S, H_kv, D/2 + D/16].

    The row is ``cells[t]`` when given; otherwise ``positions[t]``, modulo
    ``rows`` when positive (as ``torch.remainder``), times ``columns`` plus
    ``seq_cols[t]`` when given. Tokens at rows outside [0, S) are not written.

    With ``k_norm_eps`` and/or ``inv_freq``, ``k`` is K before its gainless
    RMS norm and interleaved RoPE at ``positions``, applied here in fp32 by
    ``triton::nvfp4_kv_write``'s code, so the same K/V and positions write the
    same bytes. A plain launch, not an op: the off-graph lowering traces it
    into the program, which owns the storage mutation.
    """
    B, H, T, D = k.shape
    if (
        v.shape != k.shape
        or k_storage.dtype != torch.uint8
        or v_storage.dtype != k_storage.dtype
        or k_storage.shape != (B, k_storage.shape[1], H, nvfp4_kv_packed_dim(D))
        or v_storage.shape != k_storage.shape
        or not (k_storage.is_contiguous() and v_storage.is_contiguous())
        or (positions is None and (cells is None or inv_freq is not None))
        or not all(
            i is None or (i.shape == (T,) and i.is_contiguous())
            for i in (positions, seq_cols, cells)
        )
        or (inv_freq is not None and inv_freq.shape != (D // 2,))
        or (k_norm_eps is not None and k_norm_eps < 0)
        or D < 32
        or D & (D - 1)
    ):
        raise ValueError(
            "nvfp4_kv_store: k and v [B, H_kv, T, D] (D a power of two >= 32), "
            "contiguous uint8 storage [B, S, H_kv, D/2 + D/16], contiguous [T] "
            "positions (needed unless cells place every token without RoPE), "
            "seq_cols and cells, inv_freq [D/2] and k_norm_eps >= 0"
        )
    index = positions if positions is not None else cells
    wrap_triton(_nvfp4_kv_store_kernel)[(T, B * H)](
        k,
        v,
        index,
        index if cells is None else cells,
        index if seq_cols is None else seq_cols,
        index if inv_freq is None else inv_freq,
        k_storage,
        v_storage,
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        H,
        k_storage.shape[1],
        rows,
        columns,
        0.0 if k_norm_eps is None else float(k_norm_eps),
        CELLS=cells is not None,
        WRAP=rows > 0,
        COLUMNS=seq_cols is not None,
        HAS_ROPE=inv_freq is not None,
        NORM_K=k_norm_eps is not None,
        D=D,
        ARCH=cuda_arch(),
        num_warps=1,
    )


# ---------------------------------------------------------------------------
# split-K attention (decode L_q == 1 and small query blocks)
# ---------------------------------------------------------------------------
@autotune_inputs(KV_LEN_ptr=_kv_len_scenarios, Mask_ptr=_visible_mask_scenarios)
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 32}, num_warps=2, num_stages=2),
        triton.Config({"BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64}, num_warps=2, num_stages=2),
        triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_N": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_N": 128}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_N": 256}, num_warps=8, num_stages=2),
    ],
    key=["Lk", "HEAD_DIM", "NUM_GROUPS", "LQ", "HAS_MASK", "MASK_IS_CAUSAL", "WINDOW"],
)
@triton.jit
def _nvfp4_splitk_kernel(
    Q_ptr,
    KQ,
    KS,
    VQ,
    VS,
    O_partial_ptr,
    M_partial_ptr,
    L_partial_ptr,
    Mask_ptr,
    KV_LEN_ptr,
    H_kv,
    Lk,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_op_s,
    stride_op_b,
    stride_op_h,
    stride_op_m,
    stride_mp_s,
    stride_mp_b,
    stride_mp_h,
    stride_mp_m,
    stride_mb,
    stride_mq,
    stride_mk,
    sm_scale: tl.float32,
    chunk_size,
    CODE_SB: tl.constexpr,
    CODE_SH: tl.constexpr,
    CODE_SN: tl.constexpr,
    SCALE_SB: tl.constexpr,
    SCALE_SH: tl.constexpr,
    SCALE_SN: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_KV_LEN: tl.constexpr,
    MASK_IS_CAUSAL: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    LQ: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ARCH: tl.constexpr,
    WINDOW: tl.constexpr = 0,
):
    D: tl.constexpr = HEAD_DIM
    sm_scale = sm_scale.to(tl.float32)
    split_id = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H_kv
    h_kv = pid_bh % H_kv

    if HAS_KV_LEN:
        kv_len = tl.load(KV_LEN_ptr)
    else:
        kv_len = Lk
    if WINDOW > 0:
        # Sliding window over a ring of Lk slots: sweep only the absolute
        # positions some query row can see and that the ring still holds.
        range_lo = tl.maximum(tl.maximum(kv_len - LQ - WINDOW + 1, kv_len - Lk), 0)
    else:
        range_lo = 0
        if HAS_KV_LEN:
            # Split the live keys rather than the buffer, so that a short
            # history in a long buffer (an off-graph cell pool) still spreads
            # over every split instead of queueing on the first few.
            chunk_size = tl.cdiv(tl.cdiv(kv_len, tl.num_programs(0)), BLOCK_N) * BLOCK_N
    start_n = range_lo + split_id * chunk_size
    end_n = tl.minimum(start_n + chunk_size, kv_len)

    # Query rows and GQA groups flatten to rows; a block wider than one CTA's
    # tile spreads its rows over the third grid axis.
    offs_m = tl.program_id(2) * BLOCK_M + tl.arange(0, BLOCK_M)
    QUERIES: tl.constexpr = BLOCK_M // BLOCK_G
    mask_q = tl.program_id(2) * QUERIES + tl.arange(0, QUERIES)
    # Past a 64 x 128 accumulator, broadcasting each scale over its 8 code
    # bytes costs far more than gathering it per byte; below, it is faster.
    SF_GATHER: tl.constexpr = BLOCK_M * D > 64 * 128
    query_rows = offs_m // BLOCK_G
    group_heads = offs_m % BLOCK_G
    row_valid = (query_rows < LQ) & (group_heads < NUM_GROUPS)
    h_q = h_kv * NUM_GROUPS + group_heads
    half = tl.arange(0, D // 2)
    q_base = (
        Q_ptr
        + b * stride_qb
        + h_q[:, None] * stride_qh
        + query_rows[:, None] * stride_qm
    )
    q_even = tl.load(
        q_base + (2 * half[None, :]) * stride_qd, mask=row_valid[:, None], other=0.0
    ).to(tl.float16)
    q_odd = tl.load(
        q_base + (2 * half[None, :] + 1) * stride_qd, mask=row_valid[:, None], other=0.0
    ).to(tl.float16)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc_lo = tl.zeros([BLOCK_M, D // 2], dtype=tl.float32)
    acc_hi = tl.zeros([BLOCK_M, D // 2], dtype=tl.float32)

    base_q = b.to(tl.int64) * CODE_SB + h_kv.to(tl.int64) * CODE_SH
    base_s = b.to(tl.int64) * SCALE_SB + h_kv.to(tl.int64) * SCALE_SH
    offs_n_init = tl.arange(0, BLOCK_N)

    for tile_start in tl.range(start_n, end_n, BLOCK_N):
        offs_n = tile_start + offs_n_init
        n_valid = offs_n < end_n
        if WINDOW > 0:
            slots = offs_n % Lk
        else:
            slots = offs_n
        visible = 1
        if HAS_MASK:
            # One mask row per query row, broadcast over its GQA group rows.
            mask_rows = tl.load(
                Mask_ptr
                + b * stride_mb
                + mask_q[:, None] * stride_mq
                + slots[None, :] * stride_mk,
                mask=(mask_q < LQ)[:, None] & n_valid[None, :],
                other=False,
            )
            visible = tl.max(tl.max(mask_rows.to(tl.int32), axis=1), axis=0)
            mask_block = tl.reshape(
                tl.broadcast_to(mask_rows[:, None, :], (QUERIES, BLOCK_G, BLOCK_N)),
                (BLOCK_M, BLOCK_N),
            )
        if visible > 0:
            k_lo, k_hi = _load_kv_tile_f16(
                KQ,
                KS,
                base_q,
                base_s,
                slots,
                n_valid,
                CODE_SN,
                SCALE_SN,
                BLOCK_N,
                D,
                ARCH,
                SF_GATHER,
            )
            qk = tl.dot(q_even, tl.trans(k_lo))
            qk = tl.dot(q_odd, tl.trans(k_hi), qk)
            qk = qk * sm_scale
            qk = tl.where(n_valid[None, :], qk, -float("inf"))
            if HAS_MASK:
                qk = tl.where(mask_block, qk, -float("inf"))
            if MASK_IS_CAUSAL:
                absolute_q = (kv_len - LQ) + query_rows
                qk = tl.where(offs_n[None, :] > absolute_q[:, None], -float("inf"), qk)
            if WINDOW > 0:
                row_pos = (kv_len - LQ) + query_rows
                vis = (offs_n[None, :] <= row_pos[:, None]) & (
                    offs_n[None, :] > row_pos[:, None] - WINDOW
                )
                qk = tl.where(vis, qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            safe_m = tl.where(m_ij > -float("inf"), m_ij, 0.0)
            p = tl.exp(qk - safe_m[:, None])
            alpha = tl.exp(m_i - safe_m)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v_lo, v_hi = _load_kv_tile_f16(
                VQ,
                VS,
                base_q,
                base_s,
                slots,
                n_valid,
                CODE_SN,
                SCALE_SN,
                BLOCK_N,
                D,
                ARCH,
                SF_GATHER,
            )
            pv = p.to(tl.float16)
            acc_lo = tl.dot(pv, v_lo, acc_lo * alpha[:, None])
            acc_hi = tl.dot(pv, v_hi, acc_hi * alpha[:, None])
            m_i = m_ij

    acc = tl.reshape(tl.join(acc_lo, acc_hi), (BLOCK_M, D))
    offs_d = tl.arange(0, D)
    # A row that saw no key leaves its accumulator unwritten: the reduce reads
    # a split's accumulator only where its running max is finite.
    tl.store(
        O_partial_ptr
        + split_id * stride_op_s
        + b * stride_op_b
        + h_q[:, None] * stride_op_h
        + query_rows[:, None] * stride_op_m
        + offs_d[None, :],
        acc,
        mask=row_valid[:, None] & (m_i > -float("inf"))[:, None],
    )
    mp = (
        split_id * stride_mp_s
        + b * stride_mp_b
        + h_q * stride_mp_h
        + query_rows * stride_mp_m
    )
    tl.store(M_partial_ptr + mp, m_i, mask=row_valid)
    tl.store(L_partial_ptr + mp, l_i, mask=row_valid)


# Widest static query block split-K serves (packed multi-sequence decode over
# an off-graph cell pool, short static in-graph steps).
_SPLITK_MAX_LQ = 64


def _splitk_block_m(L_q, block_g, head_dim, has_mask):
    """Rows per split-K CTA, or None when the query block takes the prefill
    kernel. Wider blocks spread over the grid's third axis, each CTA sweeping
    the keys for its own rows. Native E2M1 decode makes re-decoding a tile per
    CTA cheap, so narrower CTAs, which skip more of a cell pool's masked
    tiles, win there; the software decode amortizes over more rows. Wider
    accumulators spill."""
    rows = L_q * block_g
    row_tile = (64 if cuda_arch() >= 120 else 128) * 128 // max(head_dim, 128)
    block_m = min(max(16, _next_power_of_2_unclamped(rows)), max(row_tile, block_g))
    if L_q == 1 or (
        L_q <= _SPLITK_MAX_LQ and _small_query_tile_fits(block_m, head_dim, has_mask)
    ):
        return block_m
    return None


def _cache_strides(k_q, k_s):
    """Batch, head and row strides of the codes, then of the scales. They fix
    the cache's addressing, so they are compile-time constants of the kernels:
    unknown to Triton, a stride's alignment would scalarize the tile loads."""
    return (*k_q.stride()[:3], *k_s.stride()[:3])


def _launch_nvfp4_splitk(
    query,
    k_q,
    k_s,
    v_q,
    v_s,
    out,
    mask,
    kv_len_t,
    sm_scale,
    mask_is_causal,
    window=0,
):
    B, H_q, L_q, D = query.shape
    H_kv, L_kv = k_q.shape[1], k_q.shape[2]
    num_groups = H_q // H_kv
    block_g = _next_power_of_2_unclamped(num_groups)
    block_m = _splitk_block_m(L_q, block_g, D, mask is not None)
    row_blocks = triton.cdiv(L_q * block_g, block_m)
    num_splits, chunk_size = _decode_splitk_config(
        L_kv, B * H_kv * row_blocks, query.device
    )
    if window > 0:
        chunk_size = triton.cdiv(window + L_q - 1, num_splits)
    O_partial = torch.empty(
        (num_splits, B, H_q, L_q, D), device=query.device, dtype=torch.float32
    )
    M_partial = torch.empty(
        (num_splits, B, H_q, L_q), device=query.device, dtype=torch.float32
    )
    L_partial = torch.empty(
        (num_splits, B, H_q, L_q), device=query.device, dtype=torch.float32
    )
    HAS_MASK = mask is not None
    if HAS_MASK:
        smb, smq, smk = mask.stride(0), mask.stride(2), mask.stride(3)
    else:
        smb = smq = smk = 0
    sq = query.stride()
    sop = O_partial.stride()
    smp = M_partial.stride()
    wrap_triton(_nvfp4_splitk_kernel)[(num_splits, B * H_kv, row_blocks)](
        query,
        k_q,
        k_s,
        v_q,
        v_s,
        O_partial,
        M_partial,
        L_partial,
        mask if HAS_MASK else 0,
        kv_len_t if kv_len_t is not None else 0,
        H_kv,
        L_kv,
        sq[0],
        sq[1],
        sq[2],
        sq[3],
        sop[0],
        sop[1],
        sop[2],
        sop[3],
        smp[0],
        smp[1],
        smp[2],
        smp[3],
        smb,
        smq,
        smk,
        sm_scale,
        chunk_size,
        *_cache_strides(k_q, k_s),
        HAS_MASK=HAS_MASK,
        HAS_KV_LEN=kv_len_t is not None,
        MASK_IS_CAUSAL=mask_is_causal,
        HEAD_DIM=D,
        NUM_GROUPS=num_groups,
        LQ=L_q,
        BLOCK_G=block_g,
        BLOCK_M=block_m,
        ARCH=cuda_arch(),
        WINDOW=window,
    )
    so = out.stride()
    wrap_triton(_sdpa_small_query_reduce_kernel)[(B * H_q * L_q,)](
        O_partial,
        M_partial,
        L_partial,
        out,
        num_splits,
        sop[0],
        sop[1],
        sop[2],
        sop[3],
        sop[4],
        smp[0],
        smp[1],
        smp[2],
        smp[3],
        smp[0],
        smp[1],
        smp[2],
        smp[3],
        so[0],
        so[1],
        so[2],
        so[3],
        H_q,
        BLOCK_S=_next_power_of_2_unclamped(num_splits),
        LQ=L_q,
        HEAD_DIM=D,
        num_warps=4,
        num_stages=1,
    )


# ---------------------------------------------------------------------------
# chunked-prefill flash attention over the NVFP4 cache
# ---------------------------------------------------------------------------
_PREFILL_CONFIGS = [
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 128}, num_warps=8, num_stages=2),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=8, num_stages=2),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=8, num_stages=3),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=8, num_stages=4),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 128}, num_warps=8, num_stages=2),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 128}, num_warps=8, num_stages=3),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 32}, num_warps=4, num_stages=3),
]


@autotune_inputs(KV_LEN_ptr=_kv_len_scenarios, Mask_ptr=_visible_mask_scenarios)
@triton.autotune(
    configs=_PREFILL_CONFIGS,
    key=["Lq", "Lk", "HEAD_DIM", "HAS_MASK", "MASK_IS_CAUSAL", "NUM_GROUPS", "WINDOW"],
)
@triton.jit
def _nvfp4_prefill_kernel(
    Q_ptr,
    KQ,
    KS,
    VQ,
    VS,
    O_ptr,
    Mask_ptr,
    KV_LEN_ptr,
    H_q,
    Lq,
    Lk,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_ob,
    stride_oh,
    stride_om,
    stride_od,
    stride_mb,
    stride_mq,
    stride_mk,
    sm_scale: tl.float32,
    CODE_SB: tl.constexpr,
    CODE_SH: tl.constexpr,
    CODE_SN: tl.constexpr,
    SCALE_SB: tl.constexpr,
    SCALE_SH: tl.constexpr,
    SCALE_SN: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_KV_LEN: tl.constexpr,
    MASK_IS_CAUSAL: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ARCH: tl.constexpr,
    WINDOW: tl.constexpr = 0,
):
    D: tl.constexpr = HEAD_DIM
    sm_scale = sm_scale.to(tl.float32)
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H_q
    h_q = pid_bh % H_q
    h_kv = h_q // NUM_GROUPS

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    row_valid = offs_m < Lq
    half = tl.arange(0, D // 2)
    q_base = Q_ptr + b * stride_qb + h_q * stride_qh + offs_m[:, None] * stride_qm
    q_even = tl.load(
        q_base + (2 * half[None, :]) * stride_qd, mask=row_valid[:, None], other=0.0
    ).to(tl.float16)
    q_odd = tl.load(
        q_base + (2 * half[None, :] + 1) * stride_qd, mask=row_valid[:, None], other=0.0
    ).to(tl.float16)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc_lo = tl.zeros([BLOCK_M, D // 2], dtype=tl.float32)
    acc_hi = tl.zeros([BLOCK_M, D // 2], dtype=tl.float32)

    if HAS_KV_LEN:
        kv_len = tl.load(KV_LEN_ptr)
        if WINDOW == 0:
            kv_len = tl.minimum(kv_len, Lk)
    else:
        kv_len = Lk
    end_n = kv_len
    start_lo = 0
    if MASK_IS_CAUSAL or WINDOW > 0:
        # Rows are absolute positions (kv_len - Lq) + offs_m: stop at the last
        # key the last row of this tile can see.
        end_n = tl.minimum(kv_len, (kv_len - Lq) + (pid_m + 1) * BLOCK_M)
    if WINDOW > 0:
        # Ring of Lk slots: start at the oldest position the first row of the
        # tile can see that the ring still holds.
        start_lo = tl.maximum(
            tl.maximum((kv_len - Lq) + pid_m * BLOCK_M - WINDOW + 1, kv_len - Lk), 0
        )

    base_q = b.to(tl.int64) * CODE_SB + h_kv.to(tl.int64) * CODE_SH
    base_s = b.to(tl.int64) * SCALE_SB + h_kv.to(tl.int64) * SCALE_SH
    offs_n_init = tl.arange(0, BLOCK_N)

    for start_n in tl.range(start_lo, end_n, BLOCK_N):
        offs_n = start_n + offs_n_init
        n_valid = offs_n < end_n
        if WINDOW > 0:
            slots = offs_n % Lk
        else:
            slots = offs_n
        active = 1
        if HAS_MASK:
            mask_block = tl.load(
                Mask_ptr
                + b * stride_mb
                + offs_m[:, None] * stride_mq
                + slots[None, :] * stride_mk,
                mask=row_valid[:, None] & n_valid[None, :],
                other=False,
            )
            active = tl.max(tl.max(mask_block.to(tl.int32), axis=1), axis=0)
        if active > 0:
            k_lo, k_hi = _load_kv_tile_f16(
                KQ,
                KS,
                base_q,
                base_s,
                slots,
                n_valid,
                CODE_SN,
                SCALE_SN,
                BLOCK_N,
                D,
                ARCH,
                True,
            )
            qk = tl.dot(q_even, tl.trans(k_lo))
            qk = tl.dot(q_odd, tl.trans(k_hi), qk)
            qk = qk * sm_scale
            qk = tl.where(n_valid[None, :], qk, -float("inf"))
            if HAS_MASK:
                qk = tl.where(mask_block, qk, -float("inf"))
            if MASK_IS_CAUSAL or WINDOW > 0:
                absolute_q = (kv_len - Lq) + offs_m
                qk = tl.where(offs_n[None, :] > absolute_q[:, None], -float("inf"), qk)
            if WINDOW > 0:
                qk = tl.where(
                    offs_n[None, :] <= absolute_q[:, None] - WINDOW, -float("inf"), qk
                )
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            safe_m = tl.where(m_ij > -float("inf"), m_ij, 0.0)
            p = tl.exp(qk - safe_m[:, None])
            alpha = tl.exp(m_i - safe_m)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v_lo, v_hi = _load_kv_tile_f16(
                VQ,
                VS,
                base_q,
                base_s,
                slots,
                n_valid,
                CODE_SN,
                SCALE_SN,
                BLOCK_N,
                D,
                ARCH,
                True,
            )
            pv = p.to(tl.float16)
            acc_lo = tl.dot(pv, v_lo, acc_lo * alpha[:, None])
            acc_hi = tl.dot(pv, v_hi, acc_hi * alpha[:, None])
            m_i = m_ij

    inv_l = tl.where(l_i > 0, 1.0 / l_i, 0.0)
    acc = tl.reshape(tl.join(acc_lo, acc_hi), (BLOCK_M, D)) * inv_l[:, None]
    offs_d = tl.arange(0, D)
    tl.store(
        O_ptr
        + b * stride_ob
        + h_q * stride_oh
        + offs_m[:, None] * stride_om
        + offs_d[None, :] * stride_od,
        acc.to(tl.bfloat16),
        mask=row_valid[:, None],
    )


def _launch_nvfp4_prefill(
    query,
    k_q,
    k_s,
    v_q,
    v_s,
    out,
    mask,
    kv_len_t,
    sm_scale,
    mask_is_causal,
    window=0,
):
    B, H_q, L_q, D = query.shape
    H_kv, L_kv = k_q.shape[1], k_q.shape[2]
    HAS_MASK = mask is not None
    if HAS_MASK:
        smb, smq, smk = mask.stride(0), mask.stride(2), mask.stride(3)
    else:
        smb = smq = smk = 0
    sq = query.stride()
    so = out.stride()

    def grid(meta):
        return (triton.cdiv(L_q, meta["BLOCK_M"]), B * H_q)

    wrap_triton(_nvfp4_prefill_kernel)[grid](
        query,
        k_q,
        k_s,
        v_q,
        v_s,
        out,
        mask if HAS_MASK else 0,
        kv_len_t if kv_len_t is not None else 0,
        H_q,
        L_q,
        L_kv,
        sq[0],
        sq[1],
        sq[2],
        sq[3],
        so[0],
        so[1],
        so[2],
        so[3],
        smb,
        smq,
        smk,
        sm_scale,
        *_cache_strides(k_q, k_s),
        HAS_MASK=HAS_MASK,
        HAS_KV_LEN=kv_len_t is not None,
        MASK_IS_CAUSAL=mask_is_causal,
        HEAD_DIM=D,
        NUM_GROUPS=H_q // H_kv,
        ARCH=cuda_arch(),
        WINDOW=window,
    )


# ---------------------------------------------------------------------------
# public op
# ---------------------------------------------------------------------------
@triton_op("triton::nvfp4_sdpa", mutates_args={})
def nvfp4_sdpa(
    query: torch.Tensor,
    k_q: torch.Tensor,
    k_s: torch.Tensor,
    v_q: torch.Tensor,
    v_s: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    is_causal: bool = False,
    scale: float = 0.0,
    kv_len: Optional[torch.Tensor] = None,
    window: int = 0,
) -> torch.Tensor:
    """GQA attention of BF16 ``query`` [B, H_q, L_q, D] over an NVFP4 KV cache.

    ``attn_mask``: optional bool [B, 1, L_q, L_kv] over cache slots (True =
    attend); with ``window`` it is indexed by ring slot and combined with the
    in-kernel window.
    ``is_causal`` requires ``kv_len`` and uses bottom-right alignment (query
    row i is absolute position kv_len - L_q + i).  ``kv_len``: device int
    scalar bounding the KV sweep (CUDA-graph safe).  ``window`` > 0: sliding-window layer
    over a ring of L_kv slots (slot = pos % L_kv); ``kv_len`` is then the
    absolute number of tokens written, and query row i (position
    kv_len - L_q + i) sees positions (pos - window, pos] that the ring still
    holds -- the same visibility as the model's dense sliding mask, computed
    in-kernel so only ~window keys are swept.
    """
    _check_sdpa(query, k_q, k_s, v_q, v_s, attn_mask, is_causal, kv_len, window)
    B, H_q, L_q, D = query.shape
    L_kv = k_q.shape[2]
    out = torch.empty((B, H_q, L_q, D), device=query.device, dtype=query.dtype)
    sm_scale = 1.0 / math.sqrt(D) if scale == 0.0 else scale
    if window > 0:
        kv_len_t = kv_len.reshape(1).to(torch.int32).contiguous()
    elif kv_len is not None:
        kv_len_t = torch.clamp(
            kv_len.reshape(1).to(torch.int32), max=int(L_kv)
        ).contiguous()
    else:
        kv_len_t = None
    mask_is_causal = bool(is_causal) and kv_len_t is not None
    # The split-K launcher bakes L_q as a constexpr: only a concrete L_q, and
    # (beyond decode) one whose rows tile, takes it.
    block_g = _next_power_of_2_unclamped(H_q // k_q.shape[1])
    if statically_known_true(L_q == 1) or (
        isinstance(L_q, int)
        and L_q >= 2
        and _splitk_block_m(L_q, block_g, D, attn_mask is not None) is not None
    ):
        _launch_nvfp4_splitk(
            query,
            k_q,
            k_s,
            v_q,
            v_s,
            out,
            attn_mask,
            kv_len_t,
            sm_scale,
            mask_is_causal and not statically_known_true(L_q == 1),
            window,
        )
    else:
        _launch_nvfp4_prefill(
            query,
            k_q,
            k_s,
            v_q,
            v_s,
            out,
            attn_mask,
            kv_len_t,
            sm_scale,
            mask_is_causal,
            window,
        )
    return out


@nvfp4_sdpa.register_fake
def _nvfp4_sdpa_fake(
    query,
    k_q,
    k_s,
    v_q,
    v_s,
    attn_mask=None,
    is_causal=False,
    scale=0.0,
    kv_len=None,
    window=0,
):
    # Contiguous, like the op's output.
    _check_sdpa(query, k_q, k_s, v_q, v_s, attn_mask, is_causal, kv_len, window)
    return query.new_empty(query.shape)


# ---------------------------------------------------------------------------
# reference helpers (tests)
# ---------------------------------------------------------------------------
def nvfp4_kv_dequantize_reference(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Pure-PyTorch decode of a cache tensor pair to fp32 [..., D]."""
    lut = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        device=q.device,
    )
    lo = lut[(q & 15).long()]
    hi = lut[(q >> 4).long()]
    x = torch.stack([lo, hi], dim=-1).flatten(-2)
    sf = s.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    return x * sf
