# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Off-graph KV storage formats for the CUDA backend, and the q4_gs32_zpf16 codec.

A format is an id in ``KV_FORMATS``, numbered as the cache layer's
``KVStorage`` (extension/llm/cache/cache.h). BF16 (0, its unquantized ``FP32``
storage) stores each token-head as its ``D`` values; NVFP4 (3) the packed rows
of ``nvfp4_kv.py`` (``D/2 + D/16`` bytes). q4_gs32_zpf16 (1) stores
unsigned 4-bit codes with an fp16 scale and an fp16 zero point (``offset``, in
units of the scale) per 32 consecutive head_dim elements, ``D`` a power of
two >= 32, in a packed row of ``D/2 + D/8`` bytes (80 at ``D = 128``):

    codes  D/2 bytes   element 2m in the low nibble of byte m
    pairs  D/8 bytes   for group g (dims [32g, 32g + 32)): fp16 scale, then
                       fp16 offset, little-endian (one uint32)

    x[d] ~= (code[d] + offset[d // 32]) * scale[d // 32]

Per group of the BF16 values, in fp32: ``span = max - min`` (``|max|`` when
0), ``scale = fp16(max(span / 15, 2**-24))`` with ``span / 15`` as PyTorch
computes it on CUDA (``span * fl32(1 / 15)``), ``offset = fp16(min / scale)``,
``code = clamp(rint(x / scale - offset), 0, 15)`` with IEEE division;
dequantization rounds ``(code + offset) * scale`` to BF16.
``q4_gs32_zpf16_kv_quantize_reference`` and
``q4_gs32_zpf16_kv_dequantize_reference`` are the PyTorch definition, which the
row quantizer (``q4_gs32_zpf16_kv_store``) and the tile decode
(``_load_q4_gs32_zpf16_tile``) reproduce bit for bit for finite inputs, as does
the cache layer's reference codec (extension/llm/cache/kv_codec.h).
"""

from typing import Callable, NamedTuple, Optional

import torch
import triton
import triton.language as tl
from torch._subclasses.fake_tensor import is_fake
from torch.library import wrap_triton
from triton.language.extra import libdevice


class KVFormat(NamedTuple):
    name: str
    storage_dtype: torch.dtype
    min_head_dim: int
    # Storage elements (bytes for byte formats) per token and KV head.
    row_width: Callable[[int], int]


KV_FORMAT_BF16 = 0
KV_FORMAT_Q4_GS32_ZPF16 = 1
KV_FORMAT_NVFP4 = 3

KV_FORMATS = {
    KV_FORMAT_BF16: KVFormat("bf16", torch.bfloat16, 16, lambda d: d),
    KV_FORMAT_Q4_GS32_ZPF16: KVFormat(
        "q4_gs32_zpf16", torch.uint8, 32, lambda d: d // 2 + d // 8
    ),
    # Packed rows of nvfp4_kv.py: D/2 code bytes, then D/16 E4M3 scales.
    KV_FORMAT_NVFP4: KVFormat("nvfp4", torch.uint8, 32, lambda d: d // 2 + d // 16),
}

_BF16 = tl.constexpr(KV_FORMAT_BF16)
_Q4_GS32_ZPF16 = tl.constexpr(KV_FORMAT_Q4_GS32_ZPF16)
_NVFP4 = tl.constexpr(KV_FORMAT_NVFP4)


def kv_format_spec(kv_format: int) -> KVFormat:
    if kv_format not in KV_FORMATS:
        raise ValueError(
            f"unknown KV format {kv_format!r}; known: "
            + ", ".join(f"{i} ({f.name})" for i, f in KV_FORMATS.items())
        )
    return KV_FORMATS[kv_format]


def kv_format_id(name: str) -> int:
    for i, fmt in KV_FORMATS.items():
        if fmt.name == name:
            return i
    raise ValueError(
        f"unknown KV format {name!r}; known: "
        + ", ".join(f.name for f in KV_FORMATS.values())
    )


def q4_gs32_zpf16_kv_packed_dim(head_dim: int) -> int:
    """Bytes per token-head of packed q4_gs32_zpf16 storage."""
    return KV_FORMATS[KV_FORMAT_Q4_GS32_ZPF16].row_width(head_dim)


def q4_gs32_zpf16_kv_quantize_reference(x: torch.Tensor) -> torch.Tensor:
    """Pure-PyTorch quantization of ``x`` [..., D] to packed rows [..., D/2 + D/8]."""
    D = x.shape[-1]
    groups = x.float().unflatten(-1, (D // 32, 32))
    # amin's sign for a +-0 minimum is implementation-defined; + 0.0 stores +0.
    low = groups.amin(-1, keepdim=True) + 0.0
    high = groups.amax(-1, keepdim=True)
    span = high - low
    span = torch.where(span > 0, span, high.abs())
    # The multiply PyTorch's CUDA kernels compute for span / 15.
    rcp15 = torch.tensor(1 / 15, dtype=torch.float32, device=span.device)
    scale = (span * rcp15).clamp_min(2**-24).to(torch.float16)
    offset = (low / scale.float()).to(torch.float16)
    codes = torch.round(groups / scale.float() - offset.float()).clamp(0, 15)
    codes = codes.to(torch.uint8).flatten(-2)
    pairs = torch.cat([scale, offset], -1).view(torch.uint8).flatten(-2)
    return torch.cat([codes[..., 0::2] | (codes[..., 1::2] << 4), pairs], -1)


def q4_gs32_zpf16_kv_dequantize_reference(rows: torch.Tensor) -> torch.Tensor:
    """Pure-PyTorch decode of packed rows [..., D/2 + D/8] to BF16 [..., D]."""
    if rows.dtype != torch.uint8 or rows.shape[-1] % 20:
        raise ValueError(
            "q4_gs32_zpf16 rows must be uint8 [..., D/2 + D/8], D a multiple of 32"
        )
    D = rows.shape[-1] * 8 // 5
    q = rows[..., : D // 2]
    codes = torch.stack([q & 15, q >> 4], -1).flatten(-2).float()
    pairs = rows[..., D // 2 :].contiguous().view(torch.float16).float()
    pairs = pairs.unflatten(-1, (D // 32, 2))
    x = (codes.unflatten(-1, (D // 32, 32)) + pairs[..., 1:]) * pairs[..., :1]
    return x.flatten(-2).to(torch.bfloat16)


# Widest head the store's fused K norm (``_bf16_rms_norm``) sums in its fixed
# order.
Q4_GS32_ZPF16_KV_NORM_MAX_HEAD_DIM = 256

# fl32(1 / 15): the scale is span times it, as PyTorch computes span / 15 on CUDA.
_RCP15 = tl.constexpr(float.fromhex("0x1.111112p-4"))


@triton.jit
def _q4_gs32_zpf16_quantize_row(even, odd, Row_ptr, in_range, D: tl.constexpr):
    """Quantize one head row given as the fp32 values of its BF16 even/odd
    elements [D/2] into the packed row at ``Row_ptr`` (4-byte aligned).

    Every division is IEEE (Triton's ``/`` is div.full.f32, which misrounds
    the exact .5 ties of x / scale - offset that BF16 inputs produce)."""
    e = tl.reshape(even, (D // 32, 16))
    o = tl.reshape(odd, (D // 32, 16))
    # tl.min's sign for a +-0 minimum is unspecified; + 0.0 stores offset +0.
    low = tl.minimum(tl.min(e, 1), tl.min(o, 1)) + 0.0
    high = tl.maximum(tl.max(e, 1), tl.max(o, 1))
    span = high - low
    span = tl.where(span > 0, span, tl.abs(high))
    scale = tl.maximum(span * _RCP15, 2**-24).to(tl.float16)
    sf = scale.to(tl.float32)
    offset = tl.div_rn(low, sf).to(tl.float16)
    sf = sf[:, None]
    of = offset.to(tl.float32)[:, None]
    ce = tl.clamp(libdevice.rint(tl.div_rn(e, sf) - of), 0.0, 15.0)
    co = tl.clamp(libdevice.rint(tl.div_rn(o, sf) - of), 0.0, 15.0)
    codes = ce.to(tl.uint8) | (co.to(tl.uint8) << 4)
    pairs = scale.to(tl.uint16, bitcast=True).to(tl.uint32) | (
        offset.to(tl.uint16, bitcast=True).to(tl.uint32) << 16
    )
    tl.store(
        Row_ptr + tl.arange(0, D // 2), tl.reshape(codes, (D // 2,)), mask=in_range
    )
    tl.store(
        (Row_ptr + D // 2).to(tl.pointer_type(tl.uint32)) + tl.arange(0, D // 32),
        pairs,
        mask=in_range,
    )


@triton.jit
def _first(a, b):
    return a


@triton.jit
def _load_q4_gs32_zpf16_tile(
    Row_ptr,
    offs_n,
    n_valid,
    stride_n,
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
):
    """A [BLOCK_N, D] tile of packed rows decoded to BF16 in natural dim order:
    row n at ``Row_ptr + n * stride_n`` (4-byte aligned); rows outside
    ``n_valid`` are 0."""
    rows = Row_ptr + offs_n[:, None] * stride_n
    q = tl.load(rows + tl.arange(0, D // 2)[None, :], mask=n_valid[:, None], other=0)
    pairs = tl.load(
        (rows + D // 2 + 4 * tl.arange(0, D // 32)[None, :]).to(
            tl.pointer_type(tl.uint32)
        ),
        mask=n_valid[:, None],
        other=0,
    )
    scale = (pairs & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
    offset = (pairs >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
    # [BLOCK_N, D/32] -> [BLOCK_N, D/2]: each group spans 16 code bytes.
    scale = tl.broadcast_to(scale.to(tl.float32)[:, :, None], (BLOCK_N, D // 32, 16))
    offset = tl.broadcast_to(offset.to(tl.float32)[:, :, None], (BLOCK_N, D // 32, 16))
    scale = scale.reshape((BLOCK_N, D // 2))
    offset = offset.reshape((BLOCK_N, D // 2))
    # The codes pass through an identity reduction over a size-1 axis: with the
    # uint8 load among a dot operand's producers, Triton lays both MMA operands
    # out with a different K order than for a BF16 tile, and the products would
    # round unlike the same values loaded as BF16. They reach fp32 through the
    # 2**23 mantissa trick (I2F is quarter rate). The high nibble stays
    # 16 * code, taken against 16 * offset and scale / 16: power-of-two
    # rescalings that give the same rounded product.
    qi = tl.reduce(q[:, :, None], 2, _first).to(tl.uint32)
    lo = ((qi & 0x0F) | 0x4B000000).to(tl.float32, bitcast=True) - 8388608.0
    hi = ((qi & 0xF0) | 0x4B000000).to(tl.float32, bitcast=True) - 8388608.0
    lo = ((lo + offset) * scale).to(tl.bfloat16)
    hi = ((hi + offset * 16.0) * (scale * 0.0625)).to(tl.bfloat16)
    return tl.join(lo, hi).reshape((BLOCK_N, D))


@triton.jit
def _e2m1_bf16_bits(c):
    """E2M1 codes (uint32, 0..15) to the BF16 bit patterns of their values."""
    e = (c >> 1) & 3
    m = c & 1
    mag = tl.where(e == 0, m * 0x3F00, ((e + 126) << 7) | (m << 6))
    return mag | ((c & 8) << 12)


@triton.jit
def _load_nvfp4_tile(
    Row_ptr,
    offs_n,
    n_valid,
    stride_n,
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
):
    """A [BLOCK_N, D] tile of NVFP4 rows (``nvfp4_kv.py``: D/2 code bytes,
    element 2m in the low nibble of byte m, then D/16 E4M3 scales) decoded to
    BF16 in natural dim order: row n at ``Row_ptr + n * stride_n``; rows
    outside ``n_valid`` are 0. Every E2M1 x E4M3 product is exact in BF16."""
    rows = Row_ptr + offs_n[:, None] * stride_n
    q = tl.load(rows + tl.arange(0, D // 2)[None, :], mask=n_valid[:, None], other=0)
    s = tl.load(
        rows + D // 2 + tl.arange(0, D // 16)[None, :],
        mask=n_valid[:, None],
        other=0,
    ).to(tl.uint32)
    # Non-negative E4M3 bytes below 0x7F (the store clamps at 448) to fp32.
    normal = (((s & 0x7F) << 20) + (120 << 23)).to(tl.float32, bitcast=True)
    scale = tl.where(((s >> 3) & 15) == 0, (s & 7).to(tl.float32) * 2.0**-9, normal)
    # [BLOCK_N, D/16] -> [BLOCK_N, D/2]: each scale spans 8 code bytes.
    scale = tl.broadcast_to(scale[:, :, None], (BLOCK_N, D // 16, 8))
    scale = scale.reshape((BLOCK_N, D // 2))
    # The identity reduction keeps the MMA operand layout of a BF16 tile, as
    # in _load_q4_gs32_zpf16_tile.
    qi = tl.reduce(q[:, :, None], 2, _first).to(tl.uint32)
    lo = (_e2m1_bf16_bits(qi & 15) << 16).to(tl.float32, bitcast=True)
    hi = (_e2m1_bf16_bits(qi >> 4) << 16).to(tl.float32, bitcast=True)
    lo = (lo * scale).to(tl.bfloat16)
    hi = (hi * scale).to(tl.bfloat16)
    return tl.join(lo, hi).reshape((BLOCK_N, D))


@triton.jit
def _load_kv_tile(
    Row_ptr,
    offs_n,
    n_valid,
    stride_n,
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
    KV_FORMAT: tl.constexpr,
):
    """A [BLOCK_N, D] BF16 tile of the rows at ``Row_ptr + n * stride_n`` in
    ``KV_FORMAT``; rows outside ``n_valid`` are 0."""
    if KV_FORMAT == _Q4_GS32_ZPF16:
        tile = _load_q4_gs32_zpf16_tile(Row_ptr, offs_n, n_valid, stride_n, BLOCK_N, D)
    elif KV_FORMAT == _NVFP4:
        tile = _load_nvfp4_tile(Row_ptr, offs_n, n_valid, stride_n, BLOCK_N, D)
    else:
        tl.static_assert(KV_FORMAT == _BF16, "unknown KV format")
        tile = tl.load(
            Row_ptr + offs_n[:, None] * stride_n + tl.arange(0, D)[None, :],
            mask=n_valid[:, None],
            other=0.0,
        )
    return tile


@triton.jit
def _add_pairs(x, N: tl.constexpr):
    """x[0::2] + x[1::2] of a [N] vector, one addition per output."""
    a, b = tl.split(tl.reshape(x, (N // 2, 2)))
    return a + b


@triton.jit
def _add_halves(x, N: tl.constexpr):
    """x[: N // 2] + x[N // 2 :] of a [N] vector, one addition per output."""
    a, b = tl.split(tl.permute(tl.reshape(x, (2, N // 2)), (1, 0)))
    return a + b


# Triton's HIP libdevice has no mul_rn (as Inductor notes for its own mul_rn).
_HIP = tl.constexpr(torch.version.hip is not None)


@triton.jit
def _square_rn(x):
    """x * x rounded on its own: never contracted into a following addition."""
    if _HIP:
        # x * x + 0 rounds once, to the product (x * x is never -0), and the
        # FMA is not fused further, as a plain product can be with fp fusion.
        return tl.fma(x, x, 0.0)
    else:
        return libdevice.mul_rn(x, x)


@triton.jit
def _bf16_rms_norm(ke, ko, eps, D: tl.constexpr):
    """The gainless RMS norm of a BF16 row (even/odd fp32 halves [D/2]),
    rounded back to BF16: what Inductor computes for ``F.rms_norm`` over the
    last dim of a BF16 tensor, operation for operation.

    Its persistent reduction sums the squares in the order of the tile layout
    it autotunes; the order here, spelled out one addition at a time, is that
    of its multi-row tiles on SM80 (8 elements per thread, D / 8 lanes; at
    D = 32 those of 32 rows and more): an adjacent pairwise tree over each
    thread's 8, then a butterfly over the lanes, halves first. Its one-row
    tile (XBLOCK 1, its only choice for at most 4 rows, such as a one-token
    step of 2 KV heads) sums in another order and rounds about 2e-4 of random
    rows differently, as does eager ``F.rms_norm``.
    """
    # Rounded on their own, as Inductor's kernels (without fp fusion) do.
    s = _square_rn(ke) + _square_rn(ko)
    s = _add_pairs(_add_pairs(s, D // 2), D // 4)
    for i in tl.static_range((D // 8).bit_length() - 1):
        s = _add_halves(s, (D // 8) >> i)
    r = libdevice.rsqrt(tl.sum(s, 0) / D + eps)
    ke = (ke * r).to(tl.bfloat16).to(tl.float32)
    ko = (ko * r).to(tl.bfloat16).to(tl.float32)
    return ke, ko


@triton.jit
def _q4_gs32_zpf16_kv_store_kernel(
    K_ptr,
    V_ptr,
    POS_ptr,
    COL_ptr,
    COLUMNS_ptr,
    KS,
    VS,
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
    eps: tl.float32,
    NORM_K: tl.constexpr,
    D: tl.constexpr,
    ROW: tl.constexpr,
):
    t = tl.program_id(0)
    eps = eps.to(tl.float32)  # AOTI passes Python floats as f64
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    # torch.remainder: a non-negative row for any position.
    slot = tl.load(POS_ptr + t) % rows
    columns = tl.load(COLUMNS_ptr)
    slot = tl.where(slot < 0, slot + rows, slot) * columns + tl.load(COL_ptr + t)
    live = (slot >= 0) & (slot < S)
    row = ((b * S + slot).to(tl.int64) * H + h) * ROW
    # K/V of any strides: their offsets are 64-bit too.
    half = tl.arange(0, D // 2).to(tl.int64)
    b, h, t = b.to(tl.int64), h.to(tl.int64), t.to(tl.int64)
    kbase = K_ptr + b * stride_kb + h * stride_kh + t * stride_kt
    ke = tl.load(kbase + (2 * half) * stride_kd).to(tl.float32)
    ko = tl.load(kbase + (2 * half + 1) * stride_kd).to(tl.float32)
    if NORM_K:
        ke, ko = _bf16_rms_norm(ke, ko, eps, D)
    _q4_gs32_zpf16_quantize_row(ke, ko, KS + row, live, D)
    vbase = V_ptr + b * stride_vb + h * stride_vh + t * stride_vt
    ve = tl.load(vbase + (2 * half) * stride_vd).to(tl.float32)
    vo = tl.load(vbase + (2 * half + 1) * stride_vd).to(tl.float32)
    _q4_gs32_zpf16_quantize_row(ve, vo, VS + row, live, D)


def q4_gs32_zpf16_kv_store(
    k: torch.Tensor,
    v: torch.Tensor,
    positions: torch.Tensor,
    k_storage: torch.Tensor,
    v_storage: torch.Tensor,
    seq_cols: torch.Tensor,
    rows: int,
    columns: torch.Tensor,
    k_norm_eps: Optional[float] = None,
) -> None:
    """Quantize BF16 ``k``/``v`` [B, H_kv, T, D] (any strides) to q4_gs32_zpf16 and
    write token t into one packed row of storage [B, S, H_kv, D/2 + D/8].

    The row is ``positions[t]`` modulo ``rows`` (as ``torch.remainder``),
    times ``columns`` plus ``seq_cols[t]``: the batched-sequence layout's
    ``[rows, columns]`` slots. ``columns`` is a one-element int32 tensor on the
    device, read by the kernel, so a compiled or captured store follows the
    physical width the runtime sets. Tokens at rows outside [0, S) are not
    written.
    Each ``seq_cols[t]`` must lie in [0, ``columns``), and no two tokens may
    write one row of a live column, since their bytes would mix; the last
    column is the layout's scratch, which every padding token of a static step
    writes and no step reads. Eager calls outside CUDA-graph capture check both
    (a device sync), traced, compiled and captured calls do not. With
    ``k_norm_eps``, ``k`` is K before its gainless RMS norm, which the store
    applies to each row as the graph would (``_bf16_rms_norm``; D at most 256)
    before quantizing it. A plain Triton launch, not a custom op, so the caller
    that traces it owns the storage mutation.
    """
    fmt = KV_FORMATS[KV_FORMAT_Q4_GS32_ZPF16]
    B, H, T, D = k.shape
    if (
        k.dtype != torch.bfloat16
        or v.dtype != k.dtype
        or v.shape != k.shape
        or k_storage.dtype != fmt.storage_dtype
        or v_storage.dtype != k_storage.dtype
        or k_storage.shape != (B, k_storage.shape[1], H, fmt.row_width(D))
        or v_storage.shape != k_storage.shape
        or not (k_storage.is_contiguous() and v_storage.is_contiguous())
        # The pairs are stored as uint32 words.
        or k_storage.storage_offset() % 4
        or v_storage.storage_offset() % 4
        or not all(i.shape == (T,) and i.is_contiguous() for i in (positions, seq_cols))
        or columns.shape != (1,)
        or columns.dtype != torch.int32
        or rows <= 0
        or D < fmt.min_head_dim
        or D & (D - 1)
        or (
            k_norm_eps is not None
            and (not k_norm_eps >= 0 or D > Q4_GS32_ZPF16_KV_NORM_MAX_HEAD_DIM)
        )
    ):
        raise ValueError(
            "q4_gs32_zpf16_kv_store: BF16 k and v [B, H_kv, T, D] (D a power of two >= "
            "32, at most 256 with k_norm_eps), contiguous uint8 storage "
            "[B, S, H_kv, D/2 + D/8] starting on a 4-byte boundary, contiguous "
            "[T] positions and seq_cols, int32 [1] columns, rows > 0 and "
            "k_norm_eps >= 0"
        )
    if not is_fake(positions) and not torch.cuda.is_current_stream_capturing():
        width = int(columns.item())
        if width <= 0 or not bool(((seq_cols >= 0) & (seq_cols < width)).all()):
            raise ValueError(
                "q4_gs32_zpf16_kv_store: columns must be positive and every "
                "seq_cols in [0, columns)"
            )
        slots = torch.remainder(positions, rows) * width + seq_cols
        live = (slots >= 0) & (slots < k_storage.shape[1]) & (seq_cols != width - 1)
        written = slots[live]
        if written.unique().numel() != written.numel():
            raise ValueError("q4_gs32_zpf16_kv_store: two tokens write one storage row")
    wrap_triton(_q4_gs32_zpf16_kv_store_kernel)[(T, B * H)](
        k,
        v,
        positions,
        seq_cols,
        columns,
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
        0.0 if k_norm_eps is None else float(k_norm_eps),
        NORM_K=k_norm_eps is not None,
        D=D,
        ROW=fmt.row_width(D),
        num_warps=1,
    )
