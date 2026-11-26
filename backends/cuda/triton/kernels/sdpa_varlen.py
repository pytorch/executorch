# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#
# Optimized by KernelAgent-Oink(https://github.com/meta-pytorch/KernelAgent)

"""Length-aware SDPA over a batched-sequence off-graph KV cache.

A step packs the tokens of several sequences on one axis; each sequence keeps
its K/V in its own column of a ``[rows, columns, H_kv, D]`` storage, row = its
logical position (or ``position % ring`` for a sliding-window ring). Each
sequence's query rows attend only that sequence's column, bounded by its own
length, so a step costs the sum of the contexts rather than a sweep of every
sequence's cells.

The runtime describes the step in ``seq_info`` (``Int32[S, 5]``), one row per
segment of consecutive query rows of one sequence:

* ``q_start``, ``q_len``: the segment's rows on the packed query axis
  (``q_len == 0`` marks an unused row);
* ``col``: the sequence's storage column;
* ``kv_end``: one past the logical position of the segment's last row, i.e. the
  sequence's length once this step's writes land.

The last field is the physical column count, read from row 0. It sets the K/V
row pitch even when the compiled tensor declares a larger maximum width.

Rows are the segment's newest positions: row ``r`` sits at
``kv_end - q_len + r``. Active segments must be disjoint and in bounds;
``seq_info`` is read on the device, so a captured CUDA graph replays it with new
contents. Head dimension ``D`` must be a power of two in ``[16, 256]``.

Paged storage
-------------
With a ``page_table`` the K/V storage is one shared pool ``[pages * PAGE, H_kv,
D]`` of ``PAGE``-token pages instead of a column per sequence. ``col`` then names
the sequence's row of ``page_table`` (``Int32[max_seqs + 1, P]``), whose entry
``l`` is the pool page holding logical positions ``[l * PAGE, (l + 1) * PAGE)``.
A sliding-window group keeps a ring of table entries (``page_wrap``): logical
page ``l`` sits at entry ``l % P``. Rows are still logical positions, so keys
are visited in the same order as the column layout, and a windowed query sweeps
only the pages its window overlaps. Each key tile reads its page id once, and
the next tile's id is loaded while the current tile computes. The physical
column count (field 4) is unused.
"""

import functools
from typing import Optional

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

_SPLITK_MAX_QUERY = 4
_SPLITK_ROWS_PER_SPLIT = 256
_SPLITK_MAX_SPLITS = 16
# A decode step with few programs (one long sequence) splits its keys further,
# up to this many programs in total and this many splits.
_SPLITK_FEW_PROGRAM_CTAS = 128
_SPLITK_FEW_PROGRAM_MAX_SPLITS = 128
# A static step of a few more rows (several decoding sequences, a short
# chunk) runs the generic kernel; it splits its keys up to this many programs
# per segment-row block, up to this many query rows.
_SPLITK_GENERIC_MAX_QUERY = 64
_SPLITK_GENERIC_CTAS = 128
# Rows per K/V tile of the decode kernel; its in-tile offsets are int32.
_DECODE_BLOCK_N = 128
# Tokens per page of the paged storage. The generic kernel's key tile is one
# page, the decode kernel's two.
PAGE_SIZE = 64
# Software-pipelining depth of the decode kernel's key loop: three stages for
# a launch of at most _SPLITK_FEW_PROGRAM_CTAS programs (each then sweeps
# several tiles of a long context; a paged tile's loads, whose addresses come
# from the page id loaded during the previous tile, then issue a tile ahead),
# two otherwise, where the extra stage costs more than it hides. Either is
# lowered to what the device's shared memory holds; see _decode_num_stages.
_DECODE_STAGES = 2
_DECODE_DEEP_STAGES = 3
# Rows per K/V tile of the generic kernel; its in-tile offsets are int32 too.
_GENERIC_BLOCK_N = 64


@triton.jit
def _page_id(pt_row, lpage, valid, PT_COLS: tl.constexpr, PAGE_WRAP: tl.constexpr):
    """Pool page of logical page ``lpage``; page 0 (scratch) when not valid."""
    if PAGE_WRAP:
        lpage = lpage % PT_COLS
    else:
        valid = valid & (lpage < PT_COLS)
    return tl.load(pt_row + lpage, mask=valid, other=0).to(tl.int64)


@triton.jit
def _decode_span(
    kv_end,
    q_len,
    q_start,
    t,
    split,
    owned,
    rows_available,
    NUM_SPLITS: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    CONTEXT_WINDOW: tl.constexpr,
    SYMMETRIC_WINDOW: tl.constexpr,
    WINDOW: tl.constexpr,
    RING: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PAGED: tl.constexpr,
    PAGE: tl.constexpr,
):
    """Query row ``t``'s position, first visible key, and this split's keys."""
    pos = kv_end - q_len + t - q_start
    if RING > 0:
        lo = 0
        hi = tl.minimum(kv_end, RING)
    else:
        hi = pos + 1 if IS_CAUSAL else kv_end
        if SYMMETRIC_WINDOW and WINDOW > 0:
            hi = tl.minimum(hi, pos + WINDOW)
        lo = 0
        if WINDOW > 0:
            if CONTEXT_WINDOW:
                lo = tl.maximum(kv_end - q_len - WINDOW, 0)
            else:
                lo = tl.maximum(pos - WINDOW + 1, 0)
    # A row no segment covers reads nothing.
    hi = tl.where(owned, hi, 0)
    lo_seen = lo
    if PAGED:
        # Tiles start on page boundaries (see the generic kernel).
        lo = (lo // PAGE) * PAGE
    else:
        hi = tl.minimum(hi, rows_available)
    span = tl.maximum(hi - lo, 0)
    chunk = tl.cdiv(tl.cdiv(span, NUM_SPLITS), BLOCK_N) * BLOCK_N
    start = lo + split * chunk
    stop = tl.minimum(start + chunk, hi)
    return pos, lo_seen, start, stop


@triton.jit
def _sdpa_varlen_kernel(  # noqa: C901
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    O_part_ptr,
    M_part_ptr,
    L_part_ptr,
    Info_ptr,
    PT_ptr,
    Hq,
    T,
    stride_qh,
    stride_qt,
    stride_kc,
    stride_kh,
    stride_vc,
    stride_vh,
    stride_oh,
    stride_ot,
    stride_pt,
    sm_scale,
    rows_available,
    num_qb,
    NUM_SPLITS: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    CONTEXT_WINDOW: tl.constexpr,
    SYMMETRIC_WINDOW: tl.constexpr,
    WINDOW: tl.constexpr,
    RING: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    PAGED: tl.constexpr = False,
    PAGE: tl.constexpr = 64,
    PT_COLS: tl.constexpr = 1,
    PAGE_WRAP: tl.constexpr = False,
):
    sm_scale = sm_scale.to(tl.float32)
    pid0 = tl.program_id(0)
    h_kv = tl.program_id(1)
    split = tl.program_id(2)
    seg = pid0 // num_qb
    qb = pid0 % num_qb

    q_start = tl.load(Info_ptr + seg * 5 + 0)
    q_len = tl.load(Info_ptr + seg * 5 + 1)
    col = tl.load(Info_ptr + seg * 5 + 2)
    kv_end = tl.load(Info_ptr + seg * 5 + 3)
    if PAGED:
        # A pool row is one token; stride_kc/stride_vc are the row strides.
        stride_kr = stride_kc
        stride_vr = stride_vc
    else:
        # Offsets within a BLOCK_N-row tile use int32: they stay below
        # BLOCK_N * columns * H_kv * D, which sdpa_varlen bounds by 2**31 at
        # the declared width. Each tile's base pointer is computed in 64 bits,
        # so offsets across the whole storage may exceed int32.
        columns = tl.load(Info_ptr + 4)
        # A row holds whole power-of-two head dims, as sdpa_varlen checks, so
        # the runtime pitch keeps the 16-element alignment a static stride
        # would show.
        stride_kr = tl.multiple_of(columns * stride_kc, 16)
        stride_vr = tl.multiple_of(columns * stride_vc, 16)
    if qb * BLOCK_M >= q_len * NUM_GROUPS:
        return

    offs_p = qb * BLOCK_M + tl.arange(0, BLOCK_M)
    r = offs_p // NUM_GROUPS
    h_q = h_kv * NUM_GROUPS + offs_p % NUM_GROUPS
    row_valid = r < q_len
    t = q_start + r
    pos = kv_end - q_len + r
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(
        Q_ptr + h_q[:, None] * stride_qh + t[:, None] * stride_qt + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )

    # The rows this tile may see, before the split divides them.
    r_last = tl.minimum(q_len - 1, (qb * BLOCK_M + BLOCK_M - 1) // NUM_GROUPS)
    r_first = (qb * BLOCK_M) // NUM_GROUPS
    if RING > 0:
        lo = 0
        hi = tl.minimum(kv_end, RING)
    else:
        hi = kv_end
        if IS_CAUSAL:
            hi = kv_end - q_len + r_last + 1
        elif SYMMETRIC_WINDOW and WINDOW > 0:
            hi = tl.minimum(hi, kv_end - q_len + r_last + WINDOW)
        lo = 0
        if WINDOW > 0:
            if CONTEXT_WINDOW:
                lo = tl.maximum(kv_end - q_len - WINDOW, 0)
            else:
                lo = tl.maximum(kv_end - q_len + r_first - WINDOW + 1, 0)
    lo_seen = lo
    if PAGED:
        # Tiles start on page boundaries; rows below the window's first
        # position are masked off the loads, since a page may hold anything
        # there (stale rows of a released page included).
        lo = (lo // PAGE) * PAGE
    else:
        hi = tl.minimum(hi, rows_available)
    span = tl.maximum(hi - lo, 0)
    chunk = tl.cdiv(tl.cdiv(span, NUM_SPLITS), BLOCK_N) * BLOCK_N
    start = lo + split * chunk
    stop = tl.minimum(start + chunk, hi)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    offs_b = tl.arange(0, BLOCK_N)
    if PAGED:
        tl.static_assert(PAGE % BLOCK_N == 0)
        pt_row = PT_ptr + col.to(tl.int64) * stride_pt
        k_base = K_ptr + h_kv * stride_kh
        v_base = V_ptr + h_kv * stride_vh
        # The first tile's page id; each tile then loads the next one's.
        next_page = _page_id(pt_row, start // PAGE, start < stop, PT_COLS, PAGE_WRAP)
    else:
        row0 = start.to(tl.int64)
        k_row = K_ptr + col * stride_kc + h_kv * stride_kh + row0 * stride_kr
        v_row = V_ptr + col * stride_vc + h_kv * stride_vh + row0 * stride_vr

    for n0 in tl.range(start, stop, BLOCK_N):
        offs_n = n0 + offs_b
        if PAGED:
            n_valid = (offs_n < stop) & (offs_n >= lo_seen)
            page = next_page
            n1 = n0 + BLOCK_N
            next_page = _page_id(pt_row, n1 // PAGE, n1 < stop, PT_COLS, PAGE_WRAP)
            rows = page * PAGE + (n0 % PAGE) + offs_b
            k_ptrs = k_base + rows[:, None] * stride_kr + offs_d[None, :]
            v_ptrs = v_base + rows[:, None] * stride_vr + offs_d[None, :]
        else:
            n_valid = offs_n < stop
            tile = (n0 - start).to(tl.int64)
            k_tile = k_row + tile * stride_kr
            v_tile = v_row + tile * stride_vr
            k_ptrs = k_tile + offs_b[:, None] * stride_kr + offs_d[None, :]
            v_ptrs = v_tile + offs_b[:, None] * stride_vr + offs_d[None, :]
        k = tl.load(k_ptrs, mask=n_valid[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
        if RING > 0:
            # The newest logical position that landed in each ring row.
            kv_pos = offs_n + RING * ((kv_end - 1 - offs_n) // RING)
        else:
            kv_pos = offs_n
        visible = n_valid[None, :] & row_valid[:, None] & (kv_pos[None, :] >= 0)
        if IS_CAUSAL:
            visible = visible & (kv_pos[None, :] <= pos[:, None])
        else:
            visible = visible & (kv_pos[None, :] < kv_end)
        if WINDOW > 0:
            if CONTEXT_WINDOW:
                visible = visible & (kv_pos[None, :] >= kv_end - q_len - WINDOW)
            else:
                visible = visible & (kv_pos[None, :] > pos[:, None] - WINDOW)
            if SYMMETRIC_WINDOW:
                visible = visible & (kv_pos[None, :] < pos[:, None] + WINDOW)
        qk = tl.where(visible, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.where(m_ij[:, None] > -float("inf"), tl.exp(qk - m_ij[:, None]), 0.0)
        alpha = tl.where(m_ij > -float("inf"), tl.exp(m_i - m_ij), 0.0)
        v = tl.load(v_ptrs, mask=n_valid[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    if NUM_SPLITS == 1:
        out = acc * tl.where(l_i > 0, 1.0 / l_i, 0.0)[:, None]
        tl.store(
            O_ptr + h_q[:, None] * stride_oh + t[:, None] * stride_ot + offs_d[None, :],
            out.to(O_ptr.dtype.element_ty),
            mask=row_valid[:, None],
        )
    else:
        part = (split * Hq + h_q) * T + t
        # A split that saw no key leaves its partial unwritten; the reduction
        # reads a partial only where its maximum is finite.
        tl.store(
            O_part_ptr + part[:, None] * HEAD_DIM + offs_d[None, :],
            acc,
            mask=(row_valid & (m_i > -float("inf")))[:, None],
        )
        tl.store(M_part_ptr + part, m_i, mask=row_valid)
        tl.store(L_part_ptr + part, l_i, mask=row_valid)


@triton.jit
def _sdpa_varlen_decode_kernel(  # noqa: C901
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    O_part_ptr,
    M_part_ptr,
    L_part_ptr,
    Info_ptr,
    PT_ptr,
    Hq,
    T,
    stride_qh,
    stride_qt,
    stride_kc,
    stride_kh,
    stride_vc,
    stride_vh,
    stride_oh,
    stride_ot,
    stride_pt,
    sm_scale,
    rows_available,
    NUM_SEGMENTS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    CONTEXT_WINDOW: tl.constexpr,
    SYMMETRIC_WINDOW: tl.constexpr,
    WINDOW: tl.constexpr,
    RING: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    BLOCK_G: tl.constexpr,
    PAGED: tl.constexpr = False,
    PAGE: tl.constexpr = 64,
    PT_COLS: tl.constexpr = 1,
    PAGE_WRAP: tl.constexpr = False,
    SEG_BLOCK: tl.constexpr = 1,
):
    sm_scale = sm_scale.to(tl.float32)
    t = tl.program_id(0)
    h_kv = tl.program_id(1)
    split = tl.program_id(2)

    # Issued ahead of the segment scan so its latency overlaps the scan's.
    columns = tl.load(Info_ptr + 4)
    # A decode step usually gives token t segment row t. Active segments
    # are disjoint, so if row t covers the token it is the owner and no
    # scan is needed.
    own_row = t < NUM_SEGMENTS
    q_start = tl.load(Info_ptr + t * 5, mask=own_row, other=0)
    q_len = tl.load(Info_ptr + t * 5 + 1, mask=own_row, other=0)
    col = tl.load(Info_ptr + t * 5 + 2, mask=own_row, other=0)
    kv_end = tl.load(Info_ptr + t * 5 + 3, mask=own_row, other=0)
    owned = own_row & (t >= q_start) & (t < q_start + q_len)
    if not owned:
        # Every segment row at once: one round of loads rather than a
        # chain of NUM_SEGMENTS.
        offs_s = tl.arange(0, SEG_BLOCK)
        s_valid = offs_s < NUM_SEGMENTS
        seg_q_start = tl.load(Info_ptr + offs_s * 5, mask=s_valid, other=0)
        seg_q_len = tl.load(Info_ptr + offs_s * 5 + 1, mask=s_valid, other=0)
        seg_col = tl.load(Info_ptr + offs_s * 5 + 2, mask=s_valid, other=0)
        seg_kv_end = tl.load(Info_ptr + offs_s * 5 + 3, mask=s_valid, other=0)
        take = s_valid & (t >= seg_q_start) & (t < seg_q_start + seg_q_len)
        owned = tl.max(take.to(tl.int32), axis=0) > 0
        q_start = tl.sum(tl.where(take, seg_q_start, 0), axis=0)
        q_len = tl.sum(tl.where(take, seg_q_len, 0), axis=0)
        col = tl.sum(tl.where(take, seg_col, 0), axis=0)
        kv_end = tl.sum(tl.where(take, seg_kv_end, 0), axis=0)
    # Offsets within a BLOCK_N-row tile, and a tile's advance, use int32: they
    # stay below BLOCK_N * columns * H_kv * D, which sdpa_varlen bounds by
    # 2**31 at the declared width. Row pointers advance in 64 bits, so offsets
    # across the whole storage may exceed int32.
    if PAGED:
        stride_kr = stride_kc
        stride_vr = stride_vc
    else:
        stride_kr = columns * stride_kc
        stride_vr = columns * stride_vc

    offs_g = tl.arange(0, BLOCK_G)
    offs_d = tl.arange(0, HEAD_DIM)
    g_valid = offs_g < NUM_GROUPS
    row_valid = owned & g_valid
    h_q = h_kv * NUM_GROUPS + offs_g
    q = tl.load(
        Q_ptr + h_q[:, None] * stride_qh + t * stride_qt + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )

    pos, lo_seen, start, stop = _decode_span(
        kv_end,
        q_len,
        q_start,
        t,
        split,
        owned,
        rows_available,
        NUM_SPLITS,
        IS_CAUSAL,
        CONTEXT_WINDOW,
        SYMMETRIC_WINDOW,
        WINDOW,
        RING,
        BLOCK_N,
        PAGED,
        PAGE,
    )

    m_i = tl.full([BLOCK_G], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_G], dtype=tl.float32)
    acc = tl.zeros([BLOCK_G, HEAD_DIM], dtype=tl.float32)
    offs_b = tl.arange(0, BLOCK_N)
    if PAGED:
        # A tile spans one or two whole pages: BLOCK_N is PAGE or 2 * PAGE,
        # and tiles start page-aligned.
        tl.static_assert(BLOCK_N == PAGE or BLOCK_N == 2 * PAGE)
        pt_row = PT_ptr + col.to(tl.int64) * stride_pt
        k_head = K_ptr + h_kv * stride_kh
        v_head = V_ptr + h_kv * stride_vh
        in_second = (offs_b >= PAGE)[:, None]
        # In-page offsets are int32 and loop-invariant; each tile only picks
        # its pages' 64-bit base pointers.
        k_in_page = (offs_b % PAGE)[:, None] * stride_kr + offs_d[None, :]
        v_in_page = (offs_b % PAGE)[:, None] * stride_vr + offs_d[None, :]
        k_page_pitch = PAGE * stride_kr
        v_page_pitch = PAGE * stride_vr
        # The first tile's page ids; each tile then loads the next one's.
        lp = start // PAGE
        nx0 = _page_id(pt_row, lp, start < stop, PT_COLS, PAGE_WRAP)
        nx1 = nx0
        if BLOCK_N > PAGE:
            nx1 = _page_id(pt_row, lp + 1, start + PAGE < stop, PT_COLS, PAGE_WRAP)
    else:
        row0 = start.to(tl.int64)
        k_row = K_ptr + col * stride_kc + h_kv * stride_kh + row0 * stride_kr
        v_row = V_ptr + col * stride_vc + h_kv * stride_vh + row0 * stride_vr
    for n0 in tl.range(start, stop, BLOCK_N):
        offs_n = n0 + offs_b
        if PAGED:
            n_valid = offs_n < stop
            if WINDOW > 0:
                n_valid &= offs_n >= lo_seen
            pg0 = nx0
            pg1 = nx1
            n1 = n0 + BLOCK_N
            nx0 = _page_id(pt_row, n1 // PAGE, n1 < stop, PT_COLS, PAGE_WRAP)
            if BLOCK_N > PAGE:
                nx1 = _page_id(
                    pt_row, n1 // PAGE + 1, n1 + PAGE < stop, PT_COLS, PAGE_WRAP
                )
            if BLOCK_N > PAGE:
                pg = tl.where(in_second, pg1, pg0)
            else:
                pg = pg0
            k_ptrs = (k_head + pg * k_page_pitch) + k_in_page
            v_ptrs = (v_head + pg * v_page_pitch) + v_in_page
        else:
            n_valid = offs_n < stop
            k_ptrs = k_row + offs_b[:, None] * stride_kr + offs_d[None, :]
            v_ptrs = v_row + offs_b[:, None] * stride_vr + offs_d[None, :]
        k = tl.load(k_ptrs, mask=n_valid[:, None] & owned, other=0.0)
        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
        if RING > 0:
            kv_pos = offs_n + RING * ((kv_end - 1 - offs_n) // RING)
        else:
            kv_pos = offs_n
        visible = n_valid[None, :] & row_valid[:, None] & (kv_pos[None, :] >= 0)
        if IS_CAUSAL:
            visible &= kv_pos[None, :] <= pos
        else:
            visible &= kv_pos[None, :] < kv_end
        if WINDOW > 0:
            if CONTEXT_WINDOW:
                visible &= kv_pos[None, :] >= kv_end - q_len - WINDOW
            else:
                visible &= kv_pos[None, :] > pos - WINDOW
            if SYMMETRIC_WINDOW:
                visible &= kv_pos[None, :] < pos + WINDOW
        qk = tl.where(visible, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.where(m_ij[:, None] > -float("inf"), tl.exp(qk - m_ij[:, None]), 0.0)
        alpha = tl.where(m_ij > -float("inf"), tl.exp(m_i - m_ij), 0.0)
        v = tl.load(v_ptrs, mask=n_valid[:, None] & owned, other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij
        if not PAGED:
            k_row += BLOCK_N * stride_kr
            v_row += BLOCK_N * stride_vr

    if NUM_SPLITS == 1:
        out = acc * tl.where(l_i > 0, 1.0 / l_i, 0.0)[:, None]
        tl.store(
            O_ptr + h_q[:, None] * stride_oh + t * stride_ot + offs_d[None, :],
            out.to(O_ptr.dtype.element_ty),
            mask=g_valid[:, None],
        )
    else:
        part = (split * Hq + h_q) * T + t
        tl.store(
            O_part_ptr + part[:, None] * HEAD_DIM + offs_d[None, :],
            acc,
            mask=(g_valid & (m_i > -float("inf")))[:, None],
        )
        tl.store(M_part_ptr + part, m_i, mask=g_valid)
        tl.store(L_part_ptr + part, l_i, mask=g_valid)


@triton.jit
def _sdpa_varlen_reduce_kernel(
    O_part_ptr,
    M_part_ptr,
    L_part_ptr,
    O_ptr,
    Hq,
    T,
    stride_oh,
    stride_ot,
    NUM_SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid = tl.program_id(0)
    h_q = pid // T
    t = pid % T
    offs_s = tl.arange(0, BLOCK_S)
    s_valid = offs_s < NUM_SPLITS
    part = (offs_s * Hq + h_q) * T + t
    m = tl.load(M_part_ptr + part, mask=s_valid, other=-float("inf"))
    m_max = tl.max(m, axis=0)
    seen = s_valid & (m > -float("inf"))
    alpha = tl.where(seen, tl.exp(m - m_max), 0.0)
    l_sum = tl.sum(tl.load(L_part_ptr + part, mask=seen, other=0.0) * alpha, 0)
    offs_d = tl.arange(0, HEAD_DIM)
    # Only splits that saw a key wrote their partial.
    o = tl.load(
        O_part_ptr + part[:, None] * HEAD_DIM + offs_d[None, :],
        mask=seen[:, None],
        other=0.0,
    )
    out = tl.sum(o * alpha[:, None], axis=0) * tl.where(l_sum > 0, 1.0 / l_sum, 0.0)
    tl.store(
        O_ptr + h_q * stride_oh + t * stride_ot + offs_d,
        out.to(O_ptr.dtype.element_ty),
    )


def _num_splits(T: int, rows: int, kv_heads: int = 0) -> int:
    """Static key splits of a step of ``T`` query rows.

    ``rows`` is the longest span a row may sweep. With ``kv_heads``, a step with
    few programs (``T * kv_heads`` small, e.g. one long sequence) may split up
    to ``_SPLITK_FEW_PROGRAM_CTAS`` programs in total rather than stopping at
    ``_SPLITK_MAX_SPLITS``; a step that already has many keeps the fixed cap.
    A generic-kernel step of up to ``_SPLITK_GENERIC_MAX_QUERY`` rows splits
    so that ``T * kv_heads * splits`` stays near ``_SPLITK_GENERIC_CTAS``.
    """
    if T > _SPLITK_MAX_QUERY:
        if kv_heads <= 0 or T > _SPLITK_GENERIC_MAX_QUERY:
            return 1
        cap = max(1, _SPLITK_GENERIC_CTAS // (T * kv_heads))
        return max(1, min(cap, triton.cdiv(rows, _SPLITK_ROWS_PER_SPLIT)))
    cap = _SPLITK_MAX_SPLITS
    if kv_heads > 0:
        few = _SPLITK_FEW_PROGRAM_CTAS // (T * kv_heads)
        cap = max(cap, min(_SPLITK_FEW_PROGRAM_MAX_SPLITS, few))
    return max(1, min(cap, triton.cdiv(rows, _SPLITK_ROWS_PER_SPLIT)))


def _attn_smem_bytes(
    stages: int, head_dim: int, block_m: int, block_n: int, major: int
) -> int:
    """Upper bound on an attention kernel's shared memory at ``stages``.

    For a ``block_m``-row query tile (the decode kernel's group tile) swept
    over ``block_n``-row K and V tiles on a device of compute capability
    ``major``. Bounds what Triton allocates for the decode and generic
    kernels, cross-compiled for sm80, sm86, sm89, sm90, sm100, sm103, sm110,
    sm120 and sm121: with the mma.sync path, one K or V tile at one stage and
    ``stages - 1`` buffered K and V tiles beyond, plus the query and
    probability tiles; with the wgmma/tcgen05 path that a 64-row query tile
    takes on sm90 and later (except the mma.sync-only sm12x parts), K and V
    tiles at every stage plus the query and a few barriers.
    """
    tile = block_n * head_dim * 2
    query = block_m * head_dim * 2
    if block_m >= 64 and major >= 9 and major != 12:
        return 2 * tile * max(1, stages) + query + 1024
    buffers = tile if stages <= 1 else 2 * tile * (stages - 1)
    return buffers + query + block_m * block_n * 2


@functools.lru_cache(maxsize=None)
def _device_smem(device: torch.device) -> "tuple[int, int]":
    """Opt-in shared memory per block of ``device`` and its major version."""
    props = torch.cuda.get_device_properties(device)
    return props.shared_memory_per_block_optin, props.major


def _fit_stages(
    stages: int,
    head_dim: int,
    block_m: int,
    block_n: int,
    smem_limit: int,
    major: int,
    kernel: str,
) -> int:
    """Lower ``stages`` until the estimate fits ``smem_limit`` bytes.

    Raises ``ValueError`` when even one stage would not fit, so the failure
    surfaces when the op is traced rather than as a launch error.
    """
    while (
        stages > 1
        and _attn_smem_bytes(stages, head_dim, block_m, block_n, major) > smem_limit
    ):
        stages -= 1
    need = _attn_smem_bytes(stages, head_dim, block_m, block_n, major)
    if need > smem_limit:
        raise ValueError(
            f"sdpa_varlen {kernel} kernel needs up to {need} bytes of shared "
            f"memory per block for D={head_dim} with a {block_m}-row query tile; "
            f"this device (sm{major}x) allows {smem_limit}"
        )
    return stages


def _decode_num_stages(
    programs: int,
    splits: int,
    head_dim: int,
    block_g: int,
    smem_limit: int,
    major: int,
) -> int:
    """Pipelining depth of a decode launch of ``programs`` programs.

    Three stages when the launch is split and has at most
    ``_SPLITK_FEW_PROGRAM_CTAS`` programs (one to four decode rows over few KV
    heads); two otherwise. On H100 the third stage saves 1.4-3 us per layer at
    32K-128K context in that case but costs up to 0.7 us at 1K, and costs
    10-20% once there are more programs. The context is a runtime value under a
    captured graph, so only the program count decides. The depth then drops
    until the estimate fits ``smem_limit`` bytes
    (``shared_memory_per_block_optin``) on a device of compute capability
    ``major``: D=128 keeps two stages on sm86/sm89/sm120 (99 KiB), and D=256
    runs two on sm80/sm90 and one there.
    """
    deep = splits > 1 and programs <= _SPLITK_FEW_PROGRAM_CTAS
    stages = _DECODE_DEEP_STAGES if deep else _DECODE_STAGES
    return _fit_stages(
        stages, head_dim, block_g, _DECODE_BLOCK_N, smem_limit, major, "decode"
    )


def _generic_num_stages(
    static_small: bool,
    head_dim: int,
    block_m: int,
    smem_limit: int,
    major: int,
) -> int:
    """Pipelining depth of a generic-kernel launch.

    Three stages for a static step of at most ``_SPLITK_GENERIC_MAX_QUERY``
    rows (``static_small``), two otherwise, lowered to what ``smem_limit``
    holds as in ``_decode_num_stages``. Only D=256 drops: to two stages on
    sm80 with a 64-row query tile and on the 99 KiB parts (sm86/sm89/sm12x)
    with a 16-row one, and to one on those parts with a 64-row tile.
    """
    stages = 3 if static_small else 2
    return _fit_stages(
        stages, head_dim, block_m, _GENERIC_BLOCK_N, smem_limit, major, "generic"
    )


def paged_sweep_extent(page_table_cols: int, window: int, query_rows: int) -> int:
    """The most logical positions one row of a paged step may sweep.

    A full-history group spans its whole table; a windowed one at most the
    window plus the step's other rows, from a page-aligned start.
    """
    extent = page_table_cols * PAGE_SIZE
    if window > 0:
        extent = min(extent, window + query_rows - 1 + PAGE_SIZE - 1)
    return extent


@triton_op("triton::sdpa_varlen", mutates_args={})
def sdpa_varlen(  # noqa: C901
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    seq_info: torch.Tensor,
    scale: float,
    is_causal: bool = True,
    window: int = 0,
    ring: int = 0,
    rows_available: int = -1,
    context_window: bool = False,
    symmetric_window: bool = False,
    page_table: Optional[torch.Tensor] = None,
    page_wrap: bool = False,
) -> torch.Tensor:
    """Attend each segment of ``query`` to its own sequence's K/V.

    Args:
        query: ``[1, H_q, T, D]`` bfloat16, the step's queries in packed order.
        key, value: ``[rows, columns, H_kv, D]`` bfloat16 storage; one column per
            sequence. Head and column lanes must be contiguous. The row pitch
            is field 4 times the column stride, not key.stride(0). With a
            ``page_table``, ``[pages * PAGE_SIZE, H_kv, D]`` instead: the
            shared page pool, one token per row, head lanes contiguous.
        seq_info: ``Int32[S, 5]`` on the query's device, ``(q_start, q_len,
            col, kv_end, physical_columns)`` per segment; see the module
            docstring. With a ``page_table``, ``col`` is the sequence's
            page-table row and the last field is unused.
        scale: softmax scale.
        is_causal: row ``r`` sees positions up to its own; otherwise every
            row sees all of ``[0, kv_end)``.
        window: a sliding window: a row sees only its last ``window``
            positions. Zero for full attention.
        ring: the storage holds a ring of this many rows, indexed by
            ``position % ring``. Zero when the row is the position. Not used
            with a ``page_table``, whose groups wrap table entries instead.
        rows_available: rows actually backed by storage, when fewer than its
            declared extent; negative means all of them. Ignored with a
            ``page_table``: every page it names is backed.
        context_window: non-causal draft queries share the last ``window``
            context positions before ``kv_end - q_len`` and see the entire
            query block. Ordinary attention keeps its per-query window.
        symmetric_window: non-causal per-query visibility with
            ``abs(query_position - key_position) < window``, as in DFlash.
            Mutually exclusive with ``context_window``; zero window is full
            attention in either mode.
        page_table: ``Int32[max_seqs + 1, P]`` on the query's device, row
            ``col`` lists the pool pages of that sequence's logical pages.
            None for column storage.
        page_wrap: logical page ``l`` sits at table entry ``l % P`` (a
            sliding-window group's ring of entries) rather than entry ``l``.
    Returns:
        ``[1, H_q, T, D]``; rows no segment covers are zero.
    """
    paged = page_table is not None
    if query.dim() != 4 or key.dim() != (3 if paged else 4) or value.dim() != key.dim():
        raise ValueError(
            "query must be rank 4, and key and value rank 3 with a page table "
            "or rank 4 without"
        )
    if query.shape[0] != 1:
        raise ValueError("query must have shape [1, H_q, T, D]")
    if key.shape != value.shape:
        raise ValueError("key and value must have the same shape")
    _, Hq, T, D = query.shape
    if paged:
        rows, Hkv, Dkv = key.shape
    else:
        rows, _, Hkv, Dkv = key.shape
    if D != Dkv:
        raise ValueError("query, key, and value must have the same head dimension")
    if (
        query.dtype != torch.bfloat16
        or key.dtype != torch.bfloat16
        or value.dtype != torch.bfloat16
    ):
        raise ValueError("query, key, and value must be bfloat16")
    if (
        query.device.type != "cuda"
        or key.device != query.device
        or value.device != query.device
    ):
        raise ValueError("query, key, and value must be on the same CUDA device")
    if Hkv == 0 or Hq % Hkv != 0:
        raise ValueError(f"H_q={Hq} is not a multiple of H_kv={Hkv}")
    if D < 16 or D > 256 or D & (D - 1):
        raise ValueError("head dimension must be a power of two in [16, 256]")
    if query.stride(-1) != 1 or key.stride(-1) != 1 or value.stride(-1) != 1:
        raise ValueError("sdpa_varlen needs a contiguous head dimension")
    if (
        seq_info.dtype != torch.int32
        or seq_info.dim() != 2
        or seq_info.shape[0] < 1
        or seq_info.shape[1] != 5
    ):
        raise ValueError("seq_info must be Int32[S, 5]")
    if seq_info.device != query.device or not seq_info.is_contiguous():
        raise ValueError("seq_info must be contiguous on the query device")
    if paged:
        if (
            page_table.dtype != torch.int32
            or page_table.dim() != 2
            or page_table.shape[0] < 1
            or page_table.shape[1] < 1
        ):
            raise ValueError("page_table must be Int32[max_seqs + 1, P]")
        if page_table.device != query.device or page_table.stride(1) != 1:
            raise ValueError("page_table must have contiguous rows on the query device")
        if key.stride(1) != D or value.stride(1) != D:
            raise ValueError("paged KV needs contiguous head lanes")
        if rows % PAGE_SIZE != 0:
            raise ValueError(f"paged KV rows must be a multiple of {PAGE_SIZE}")
        if ring:
            raise ValueError("paged KV wraps page-table entries (page_wrap), not rows")
        if page_wrap and window <= 0:
            raise ValueError("page_wrap needs a sliding window")
        if context_window or symmetric_window:
            raise ValueError(
                "paged KV serves causal or full attention with an optional "
                "sliding window; context_window and symmetric_window need "
                "column storage"
            )
    else:
        if page_wrap:
            raise ValueError("page_wrap needs a page_table")
        if (
            key.stride(2) != D
            or key.stride(1) != Hkv * D
            or value.stride(2) != D
            or value.stride(1) != Hkv * D
        ):
            raise ValueError("runtime-pitch KV needs contiguous column and head lanes")
    if context_window and is_causal:
        raise ValueError("context_window requires non-causal attention")
    if symmetric_window and (is_causal or context_window):
        raise ValueError("symmetric_window requires non-causal per-query attention")
    groups = Hq // Hkv
    available = rows if rows_available < 0 else min(rows_available, rows)
    # Branching on a symbolic T would guard (and AOTI then pin) the exported
    # range, so a dynamic step takes the generic path, valid for any T.
    static = isinstance(T, int)
    use_decode = static and T <= _SPLITK_MAX_QUERY
    # The runtime pitch never exceeds the declared columns, so bounding a
    # tile at the declared width checks it once, when traced or lowered. A
    # paged tile's offsets are 64-bit.
    block_n = _DECODE_BLOCK_N if use_decode else _GENERIC_BLOCK_N
    if not paged and block_n * key.shape[1] * key.stride(1) >= 2**31:
        raise ValueError(
            f"sdpa_varlen needs {block_n} * columns * H_kv * D < 2**31 for its "
            f"int32 tile offsets; got columns={key.shape[1]}, H_kv={Hkv}, D={D}"
        )
    block_m = 16 if static and T * groups <= 16 else 64
    num_qb = (T * groups + block_m - 1) // block_m
    if not static:
        splits = 1
    elif paged:
        extent = paged_sweep_extent(page_table.shape[1], window, T)
        splits = _num_splits(T, extent, Hkv)
    else:
        splits = _num_splits(T, rows, Hkv)
    # The row-complete decode path writes uncovered rows and empty split
    # slots, and the split reduction writes every row.
    if use_decode or splits > 1:
        out = torch.empty_like(query)
    else:
        out = torch.zeros_like(query)
    if splits > 1:
        o_part = torch.empty(
            (splits, Hq, T, D), device=query.device, dtype=torch.float32
        )
        shape = (splits, Hq, T)
        if use_decode:
            m_part = torch.empty(shape, device=query.device, dtype=torch.float32)
        else:
            # The generic kernel writes only rows a segment covers; the rest
            # read as splits that saw no key.
            m_part = torch.full(
                shape, -float("inf"), device=query.device, dtype=torch.float32
            )
        l_part = torch.empty((splits, Hq, T), device=query.device, dtype=torch.float32)
    else:
        o_part = m_part = l_part = out
    if paged:
        pt, stride_pt, pt_cols = page_table, page_table.stride(0), page_table.shape[1]
        stride_kc, stride_vc = key.stride(0), value.stride(0)
        stride_kh, stride_vh = key.stride(1), value.stride(1)
    else:
        # Unused by the column path; any int32 tensor on the device will do.
        pt, stride_pt, pt_cols = seq_info, 0, 1
        stride_kc, stride_vc = key.stride(1), value.stride(1)
        stride_kh, stride_vh = key.stride(2), value.stride(2)
    common = (
        query,
        key,
        value,
        out,
        o_part,
        m_part,
        l_part,
        seq_info,
        pt,
        Hq,
        T,
        query.stride(1),
        query.stride(2),
        stride_kc,
        stride_kh,
        stride_vc,
        stride_vh,
        out.stride(1),
        out.stride(2),
        stride_pt,
        scale,
        available,
    )
    paging = {
        "PAGED": paged,
        "PAGE": PAGE_SIZE,
        "PT_COLS": pt_cols,
        "PAGE_WRAP": page_wrap,
    }
    if use_decode:
        grid = (T, Hkv, splits)
        wrap_triton(_sdpa_varlen_decode_kernel)[grid](
            *common,
            NUM_SEGMENTS=seq_info.shape[0],
            NUM_SPLITS=splits,
            IS_CAUSAL=is_causal,
            CONTEXT_WINDOW=context_window,
            SYMMETRIC_WINDOW=symmetric_window,
            WINDOW=window,
            RING=ring,
            BLOCK_N=_DECODE_BLOCK_N,
            HEAD_DIM=D,
            NUM_GROUPS=groups,
            BLOCK_G=triton.next_power_of_2(groups),
            **paging,
            SEG_BLOCK=triton.next_power_of_2(seq_info.shape[0]),
            num_warps=4,
            num_stages=_decode_num_stages(
                T * Hkv * splits,
                splits,
                D,
                triton.next_power_of_2(groups),
                *_device_smem(query.device),
            ),
        )
    else:
        generic_num_stages = _generic_num_stages(
            static and T <= _SPLITK_GENERIC_MAX_QUERY,
            D,
            block_m,
            *_device_smem(query.device),
        )
        grid = (seq_info.shape[0] * num_qb, Hkv, splits)
        wrap_triton(_sdpa_varlen_kernel)[grid](
            *common,
            num_qb,
            NUM_SPLITS=splits,
            IS_CAUSAL=is_causal,
            CONTEXT_WINDOW=context_window,
            SYMMETRIC_WINDOW=symmetric_window,
            WINDOW=window,
            RING=ring,
            BLOCK_M=block_m,
            BLOCK_N=_GENERIC_BLOCK_N,
            HEAD_DIM=D,
            NUM_GROUPS=groups,
            **paging,
            num_warps=4,
            num_stages=generic_num_stages,
        )
    if splits > 1:
        wrap_triton(_sdpa_varlen_reduce_kernel)[(Hq * T,)](
            o_part,
            m_part,
            l_part,
            out,
            Hq,
            T,
            out.stride(1),
            out.stride(2),
            NUM_SPLITS=splits,
            BLOCK_S=triton.next_power_of_2(splits),
            HEAD_DIM=D,
        )
    return out


@sdpa_varlen.register_fake
def _sdpa_varlen_fake(
    query,
    key,
    value,
    seq_info,
    scale,
    is_causal=True,
    window=0,
    ring=0,
    rows_available=-1,
    context_window=False,
    symmetric_window=False,
    page_table=None,
    page_wrap=False,
):
    return torch.empty_like(query)
