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

The runtime describes the step in ``seq_info`` (``Int32[S, 4]``), one row per
segment of consecutive query rows of one sequence:

* ``q_start``, ``q_len``: the segment's rows on the packed query axis
  (``q_len == 0`` marks an unused row);
* ``col``: the sequence's storage column;
* ``kv_end``: one past the logical position of the segment's last row, i.e. the
  sequence's length once this step's writes land.

Rows are the segment's newest positions: row ``r`` sits at
``kv_end - q_len + r``. Active segments must be disjoint and in bounds;
``seq_info`` is read on the device, so a captured CUDA graph replays it with new
contents. Head dimension ``D`` must be a power of two in ``[16, 256]``.
"""

import torch
import triton
import triton.language as tl
from executorch.backends.cuda.triton.kernels.sdpa import (
    _device_sm_count,
    _SPLITK_MAX_SPLITS,
)
from torch.library import triton_op, wrap_triton

# Static steps up to this many tokens (batched decode) run each token as a
# decode row, split along the keys to fill two waves of programs.
_DECODE_MAX_QUERY = 64
_DECODE_WAVES = 2
_DECODE_BLOCK_N = 64
# Keys a decode row's base split takes at most; a longer row is planned on the
# device.
_DECODE_BASE_KEYS = 512
# Splits of a device-planned decode row the reduce merges at a time.
_REDUCE_BLOCK = 16


@triton.jit
def _sdpa_varlen_kernel(  # noqa: C901
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    Info_ptr,
    stride_qh,
    stride_qt,
    stride_kr,
    stride_kc,
    stride_kh,
    stride_vr,
    stride_vc,
    stride_vh,
    stride_oh,
    stride_ot,
    sm_scale,
    rows_available,
    num_qb,
    IS_CAUSAL: tl.constexpr,
    CONTEXT_WINDOW: tl.constexpr,
    SYMMETRIC_WINDOW: tl.constexpr,
    WINDOW: tl.constexpr,
    RING: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
):
    sm_scale = sm_scale.to(tl.float32)
    stride_kr = stride_kr.to(tl.int64)
    stride_vr = stride_vr.to(tl.int64)
    pid0 = tl.program_id(0)
    h_kv = tl.program_id(1)
    seg = pid0 // num_qb
    qb = pid0 % num_qb

    q_start = tl.load(Info_ptr + seg * 4 + 0)
    q_len = tl.load(Info_ptr + seg * 4 + 1)
    col = tl.load(Info_ptr + seg * 4 + 2)
    kv_end = tl.load(Info_ptr + seg * 4 + 3)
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

    # The rows this tile may see.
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
    start = lo
    stop = tl.minimum(hi, rows_available)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    k_base = K_ptr + col * stride_kc + h_kv * stride_kh
    v_base = V_ptr + col * stride_vc + h_kv * stride_vh

    for n0 in tl.range(start, stop, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        n_valid = offs_n < stop
        k = tl.load(
            k_base + offs_n[:, None] * stride_kr + offs_d[None, :],
            mask=n_valid[:, None],
            other=0.0,
        )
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
        v = tl.load(
            v_base + offs_n[:, None] * stride_vr + offs_d[None, :],
            mask=n_valid[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    out = acc * tl.where(l_i > 0, 1.0 / l_i, 0.0)[:, None]
    tl.store(
        O_ptr + h_q[:, None] * stride_oh + t[:, None] * stride_ot + offs_d[None, :],
        out.to(O_ptr.dtype.element_ty),
        mask=row_valid[:, None],
    )


@triton.jit
def _span_blocks(q_len, kv_end, WINDOW, RING, BLOCK_N):
    """Key blocks a decode row of the segment `(q_len, kv_end)` spans at
    most."""
    span = kv_end
    if WINDOW > 0:
        span = tl.minimum(span, WINDOW + q_len)
    if RING > 0:
        span = tl.minimum(span, RING)
    return tl.cdiv(span, BLOCK_N)


@triton.jit
def _decode_row(  # noqa: C901
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    O_part_ptr,
    M_part_ptr,
    L_part_ptr,
    stride_qh,
    stride_qt,
    stride_kr,
    stride_kc,
    stride_kh,
    stride_vr,
    stride_vc,
    stride_vh,
    stride_oh,
    stride_ot,
    sm_scale,
    rows_available,
    h_kv,
    q_start,
    q_len,
    col,
    kv_end,
    owned,
    row,
    max_keys,
    split,
    splits,
    slot,
    alone,
    IS_CAUSAL: tl.constexpr,
    CONTEXT_WINDOW: tl.constexpr,
    SYMMETRIC_WINDOW: tl.constexpr,
    WINDOW: tl.constexpr,
    RING: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    """Row `row` of the segment `(q_start, q_len, col, kv_end)` for KV head
    h_kv: the split-th of `splits` chunks of its first max_keys visible keys,
    into partial `slot`, or into the output if it is the row's `alone` split.
    A row no segment owns sees no key."""
    t = q_start + row

    offs_g = tl.arange(0, BLOCK_G)
    offs_d = tl.arange(0, HEAD_DIM)
    g_valid = offs_g < NUM_GROUPS
    h_q = h_kv * NUM_GROUPS + offs_g
    q_ptrs = Q_ptr + h_q[:, None] * stride_qh + t * stride_qt
    q = tl.load(q_ptrs + offs_d[None, :], mask=g_valid[:, None], other=0.0)

    pos = kv_end - q_len + row
    lo = 0
    hi = pos + 1 if IS_CAUSAL else kv_end
    if SYMMETRIC_WINDOW and WINDOW > 0:
        hi = tl.minimum(hi, pos + WINDOW)
    if WINDOW > 0:
        if CONTEXT_WINDOW:
            lo = tl.maximum(kv_end - q_len - WINDOW, 0)
        else:
            lo = tl.maximum(pos - WINDOW + 1, 0)
    if RING > 0:
        lo = tl.maximum(lo, kv_end - RING)
    else:
        hi = tl.minimum(hi, rows_available)
    hi = tl.minimum(tl.where(owned, hi, lo), lo + max_keys)
    span = tl.maximum(hi - lo, 0)
    chunk = tl.cdiv(tl.cdiv(span, splits), BLOCK_N) * BLOCK_N
    start = lo + split * chunk
    stop = tl.minimum(start + chunk, hi)

    m_i = tl.full([BLOCK_G], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_G], dtype=tl.float32)
    acc = tl.zeros([BLOCK_G, HEAD_DIM], dtype=tl.float32)
    k_base = K_ptr + col * stride_kc + h_kv * stride_kh
    v_base = V_ptr + col * stride_vc + h_kv * stride_vh
    for n0 in tl.range(start, stop, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        n_valid = offs_n < stop
        if RING > 0:
            rows = offs_n % RING
            n_valid &= rows < rows_available
        else:
            rows = offs_n
        k = tl.load(
            k_base + rows[:, None] * stride_kr + offs_d[None, :],
            mask=n_valid[:, None],
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
        visible = n_valid[None, :] & g_valid[:, None]
        qk = tl.where(visible, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.where(m_ij[:, None] > -float("inf"), tl.exp(qk - m_ij[:, None]), 0.0)
        alpha = tl.where(m_ij > -float("inf"), tl.exp(m_i - m_ij), 0.0)
        v = tl.load(
            v_base + rows[:, None] * stride_vr + offs_d[None, :],
            mask=n_valid[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    if (splits == 1) & alone:
        out = acc * tl.where(l_i > 0, 1.0 / l_i, 0.0)[:, None]
        tl.store(
            O_ptr + h_q[:, None] * stride_oh + t * stride_ot + offs_d[None, :],
            out.to(O_ptr.dtype.element_ty),
            mask=g_valid[:, None],
        )
    else:
        part = slot * tl.num_programs(1) * NUM_GROUPS + h_q
        # A split that saw no key leaves its partial unread (see the reduce).
        tl.store(
            O_part_ptr + part[:, None] * HEAD_DIM + offs_d[None, :],
            acc,
            mask=(g_valid & (m_i > -float("inf")))[:, None],
        )
        tl.store(M_part_ptr + part, m_i, mask=g_valid)
        tl.store(L_part_ptr + part, l_i, mask=g_valid)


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
    Rows_ptr,
    stride_qh,
    stride_qt,
    stride_kr,
    stride_kc,
    stride_kh,
    stride_vr,
    stride_vc,
    stride_vh,
    stride_oh,
    stride_ot,
    sm_scale,
    rows_available,
    NUM_SEGMENTS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    NUM_ROWS: tl.constexpr,
    BASE_SPLITS: tl.constexpr,
    BASE_KEYS: tl.constexpr,
    PROGRAMS: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    CONTEXT_WINDOW: tl.constexpr,
    SYMMETRIC_WINDOW: tl.constexpr,
    WINDOW: tl.constexpr,
    RING: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    # Program (r, h_kv, split) takes that base split of token r (zero if no
    # segment covers it). A row longer than its base splits take is left
    # whole to the device-planned (row, split) items every program then loops
    # over; most steps have none. Rows that split list (token, first slot,
    # splits) in Rows_ptr for the reduce: at their row with BASE_SPLITS > 1
    # (whose base partials, empty for a long row, sit at fixed slots), else
    # after the count of such rows.
    sm_scale = sm_scale.to(tl.float32)
    stride_kr = stride_kr.to(tl.int64)
    stride_vr = stride_vr.to(tl.int64)
    r = tl.program_id(0)
    h_kv = tl.program_id(1)
    split = tl.program_id(2)
    p = r * BASE_SPLITS + split
    offs_s = tl.arange(0, BLOCK_S)
    s_valid = offs_s < NUM_SEGMENTS
    base_slots = NUM_ROWS * BASE_SPLITS if BASE_SPLITS > 1 else 0
    seg_q_len = tl.load(Info_ptr + offs_s * 4 + 1, mask=s_valid, other=0)
    seg_kv_end = tl.load(Info_ptr + offs_s * 4 + 3, mask=s_valid, other=0)
    rows = seg_q_len
    base_keys = BASE_KEYS
    seg_q_start = tl.load(Info_ptr + offs_s * 4, mask=s_valid, other=0)
    take = (r >= seg_q_start) & (r < seg_q_start + seg_q_len)
    seg = tl.max(tl.where(take, offs_s, -1), 0)
    owned = seg >= 0
    seg = tl.maximum(seg, 0)
    q_start = tl.load(Info_ptr + seg * 4)
    q_len = tl.load(Info_ptr + seg * 4 + 1)
    col = tl.load(Info_ptr + seg * 4 + 2)
    kv_end = tl.load(Info_ptr + seg * 4 + 3)
    row = r - q_start
    over = owned & (
        _span_blocks(q_len, kv_end, WINDOW, RING, BLOCK_N) * BLOCK_N > base_keys
    )
    if (BASE_SPLITS > 1) & (split == 0) & (h_kv == 0) & (over == 0):
        entry = Rows_ptr + 1 + 3 * r
        tl.store(entry, r)
        tl.store(entry + 2, 0)
    # A long row's base splits, if several, leave empty partials for the
    # reduce.
    if (over == 0) | (BASE_SPLITS > 1):
        _decode_row(
            Q_ptr,
            K_ptr,
            V_ptr,
            O_ptr,
            O_part_ptr,
            M_part_ptr,
            L_part_ptr,
            stride_qh,
            stride_qt,
            stride_kr,
            stride_kc,
            stride_kh,
            stride_vr,
            stride_vc,
            stride_vh,
            stride_oh,
            stride_ot,
            sm_scale,
            rows_available,
            h_kv,
            q_start,
            q_len,
            col,
            kv_end,
            owned,
            row,
            tl.where(over, 0, base_keys),
            split,
            BASE_SPLITS,
            p,
            True,
            IS_CAUSAL,
            CONTEXT_WINDOW,
            SYMMETRIC_WINDOW,
            WINDOW,
            RING,
            BLOCK_N,
            HEAD_DIM,
            NUM_GROUPS,
            BLOCK_G,
        )
    # The long rows' items.
    blocks = _span_blocks(seg_q_len, seg_kv_end, WINDOW, RING, BLOCK_N)
    blocks = tl.where(blocks * BLOCK_N > base_keys, blocks, 0)
    rows = tl.where(blocks > 0, rows, 0)
    work = tl.sum(rows * blocks, 0)
    if (p == 0) & (h_kv == 0) & (work == 0):
        tl.store(Rows_ptr, 0)
    if work > 0:
        seg_q_start = tl.load(Info_ptr + offs_s * 4, mask=s_valid, other=0)
        # The chunk that gives each of PROGRAMS programs one item, about.
        chunk = tl.maximum(tl.cdiv(work, PROGRAMS), 1)
        splits = tl.minimum(tl.maximum(tl.cdiv(blocks, chunk), 1), MAX_SPLITS)
        items = rows * splits
        if BASE_SPLITS > 1:
            split_rows = rows
        else:
            split_rows = tl.where(splits > 1, rows, 0)
        ends = tl.cumsum(
            tl.join(tl.join(items, split_rows * splits), tl.join(split_rows, items)),
            0,
        )
        item_ends, row_ends = tl.split(ends)
        item_end, part_end = tl.split(item_ends)
        split_row_end, _ = tl.split(row_ends)
        if (p == 0) & (h_kv == 0):
            tl.store(Rows_ptr, tl.sum(split_rows, 0))
        for item in tl.range(
            split * NUM_ROWS + r, tl.sum(items, 0), NUM_ROWS * BASE_SPLITS
        ):
            # One reduction picks the item's segment: its index, splits, first
            # item, slot and split row, and most of its seq_info row.
            mine = (item >= item_end - items) & (item < item_end)
            plan, info = tl.split(
                tl.sum(
                    tl.where(
                        mine[:, None, None, None],
                        tl.join(
                            tl.join(
                                tl.join(offs_s, splits),
                                tl.join(
                                    item_end - items, part_end - split_rows * splits
                                ),
                            ),
                            tl.join(
                                tl.join(split_row_end - split_rows, seg_q_start),
                                tl.join(seg_q_len, seg_kv_end),
                            ),
                        ),
                        0,
                    ),
                    0,
                )
            )
            seg_splits, firsts = tl.split(plan)
            seg, n_splits = tl.split(seg_splits)
            first_item, first_slot = tl.split(firsts)
            rows_info, lens = tl.split(info)
            first_row, q_start = tl.split(rows_info)
            q_len, kv_end = tl.split(lens)
            col = tl.load(Info_ptr + seg * 4 + 2)
            local = item - first_item
            row = local // n_splits
            split = local % n_splits
            slot = base_slots + first_slot + local
            if (split == 0) & (h_kv == 0) & ((BASE_SPLITS > 1) | (n_splits > 1)):
                if BASE_SPLITS == 1:
                    entry = Rows_ptr + 1 + 3 * (first_row + row)
                else:
                    entry = Rows_ptr + 1 + 3 * (q_start + row)
                tl.store(entry, q_start + row)
                tl.store(entry + 1, slot)
                tl.store(entry + 2, n_splits)
            _decode_row(
                Q_ptr,
                K_ptr,
                V_ptr,
                O_ptr,
                O_part_ptr,
                M_part_ptr,
                L_part_ptr,
                stride_qh,
                stride_qt,
                stride_kr,
                stride_kc,
                stride_kh,
                stride_vr,
                stride_vc,
                stride_vh,
                stride_oh,
                stride_ot,
                sm_scale,
                rows_available,
                h_kv,
                q_start,
                q_len,
                col,
                kv_end,
                True,
                row,
                1 << 30,
                split,
                n_splits,
                slot,
                BASE_SPLITS == 1,
                IS_CAUSAL,
                CONTEXT_WINDOW,
                SYMMETRIC_WINDOW,
                WINDOW,
                RING,
                BLOCK_N,
                HEAD_DIM,
                NUM_GROUPS,
                BLOCK_G,
            )


@triton.jit
def _merge_splits(
    O_part_ptr,
    M_part_ptr,
    L_part_ptr,
    first,
    count,
    h_q,
    m_run,
    l_run,
    acc,
    HEAD_DIM: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    """Folds query head h_q's partials of slots [first, first + count) into
    the running softmax state."""
    offs_d = tl.arange(0, HEAD_DIM)
    for s0 in tl.range(0, count, BLOCK_P):
        offs_p = s0 + tl.arange(0, BLOCK_P)
        p_valid = offs_p < count
        part = (first + offs_p) * tl.num_programs(1) + h_q
        m = tl.load(M_part_ptr + part, mask=p_valid, other=-float("inf"))
        l_p = tl.load(L_part_ptr + part, mask=p_valid, other=0.0)
        o = tl.load(
            O_part_ptr + part[:, None] * HEAD_DIM + offs_d[None, :],
            mask=p_valid[:, None],
            other=0.0,
        )
        m_new = tl.maximum(m_run, tl.max(m, axis=0))
        alpha = tl.where(m_new > -float("inf"), tl.exp(m_run - m_new), 0.0)
        beta = tl.where(m > -float("inf"), tl.exp(m - m_new), 0.0)
        # A split that saw no key left its O partial unwritten.
        o = tl.where((beta > 0)[:, None], o, 0.0)
        acc = acc * alpha + tl.sum(o * beta[:, None], axis=0)
        l_run = l_run * alpha + tl.sum(tl.where(beta > 0, l_p, 0.0) * beta, axis=0)
        m_run = m_new
    return m_run, l_run, acc


@triton.jit
def _sdpa_varlen_reduce_kernel(
    O_part_ptr,
    M_part_ptr,
    L_part_ptr,
    O_ptr,
    Rows_ptr,
    stride_oh,
    stride_ot,
    HEAD_DIM: tl.constexpr,
    BASE_SPLITS: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    # Program (r, h_q) merges query head h_q of the r-th row the decode
    # kernel listed: its base splits, then its further ones.
    r = tl.program_id(0)
    h_q = tl.program_id(1)
    entry = Rows_ptr + 1 + 3 * r
    t = tl.load(entry)
    first = tl.load(entry + 1)
    n_splits = tl.load(entry + 2)
    m_run = tl.full([], -float("inf"), dtype=tl.float32)
    l_run = tl.zeros([], dtype=tl.float32)
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)
    if BASE_SPLITS > 1:
        # Every row has base slots; merging them need not wait for the entry.
        m_run, l_run, acc = _merge_splits(
            O_part_ptr,
            M_part_ptr,
            L_part_ptr,
            r * BASE_SPLITS,
            BASE_SPLITS,
            h_q,
            m_run,
            l_run,
            acc,
            HEAD_DIM,
            BLOCK_B,
        )
    else:
        t = tl.where(r < tl.load(Rows_ptr), t, -1)
    if t >= 0:
        m_run, l_run, acc = _merge_splits(
            O_part_ptr,
            M_part_ptr,
            L_part_ptr,
            first,
            n_splits,
            h_q,
            m_run,
            l_run,
            acc,
            HEAD_DIM,
            BLOCK_P,
        )
        out = acc * tl.where(l_run > 0, 1.0 / l_run, 0.0)
        tl.store(
            O_ptr + h_q * stride_oh + t * stride_ot + tl.arange(0, HEAD_DIM),
            out.to(O_ptr.dtype.element_ty),
        )


def _sm_count(device) -> int:
    return _device_sm_count(
        device.index if device.index is not None else torch.cuda.current_device()
    )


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
) -> torch.Tensor:
    """Attend each segment of ``query`` to its own sequence's K/V.

    Args:
        query: ``[1, H_q, T, D]`` bfloat16, the step's queries in packed order.
        key, value: ``[rows, columns, H_kv, D]`` bfloat16 storage; one column per
            sequence. Only the head dimension must be contiguous.
        seq_info: ``Int32[S, 4]`` on the query's device, ``(q_start, q_len,
            col, kv_end)`` per segment; see the module docstring.
        scale: softmax scale.
        is_causal: row ``r`` sees positions up to its own; otherwise every
            row sees all of ``[0, kv_end)``.
        window: a sliding window: a row sees only its last ``window``
            positions. Zero for full attention.
        ring: the storage holds a ring of this many rows, indexed by
            ``position % ring``. Zero when the row is the position.
        rows_available: rows actually backed by storage, when fewer than its
            declared extent; negative means all of them.
        context_window: non-causal draft queries share the last ``window``
            context positions before ``kv_end - q_len`` and see the entire
            query block. Ordinary attention keeps its per-query window.
        symmetric_window: non-causal per-query visibility with
            ``abs(query_position - key_position) < window``, as in DFlash.
            Mutually exclusive with ``context_window``; zero window is full
            attention in either mode.
    Returns:
        ``[1, H_q, T, D]``; rows no segment covers are zero.
    """
    if query.dim() != 4 or key.dim() != 4 or value.dim() != 4:
        raise ValueError("query, key, and value must be rank 4")
    if query.shape[0] != 1:
        raise ValueError("query must have shape [1, H_q, T, D]")
    if key.shape != value.shape:
        raise ValueError("key and value must have the same shape")
    _, Hq, T, D = query.shape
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
    if seq_info.dtype != torch.int32 or seq_info.dim() != 2 or seq_info.shape[1] != 4:
        raise ValueError("seq_info must be Int32[S, 4]")
    if seq_info.device != query.device or not seq_info.is_contiguous():
        raise ValueError("seq_info must be contiguous on the query device")
    if context_window and is_causal:
        raise ValueError("context_window requires non-causal attention")
    if symmetric_window and (is_causal or context_window):
        raise ValueError("symmetric_window requires non-causal per-query attention")
    num_segments = seq_info.shape[0]
    groups = Hq // Hkv
    available = rows if rows_available < 0 else min(rows_available, rows)
    block_s = triton.next_power_of_2(num_segments)
    # Branching on a symbolic T would guard (and AOTI then pin) the exported
    # range, so a dynamic step takes the generic path, valid for any T.
    if not (isinstance(T, int) and T <= _DECODE_MAX_QUERY):
        # Uncovered rows stay zero.
        out = torch.zeros_like(query)
        num_qb = (T * groups + 63) // 64
        wrap_triton(_sdpa_varlen_kernel)[(num_segments * num_qb, Hkv)](
            query,
            key,
            value,
            out,
            seq_info,
            query.stride(1),
            query.stride(2),
            key.stride(0),
            key.stride(1),
            key.stride(2),
            value.stride(0),
            value.stride(1),
            value.stride(2),
            out.stride(1),
            out.stride(2),
            scale,
            available,
            num_qb,
            IS_CAUSAL=is_causal,
            CONTEXT_WINDOW=context_window,
            SYMMETRIC_WINDOW=symmetric_window,
            WINDOW=window,
            RING=ring,
            BLOCK_M=64,
            BLOCK_N=64,
            HEAD_DIM=D,
            NUM_GROUPS=groups,
            num_warps=4,
            num_stages=2,
        )
        return out
    # Every token is a decode row; the decode kernel zeroes uncovered ones.
    out = torch.empty_like(query)
    # Each decode row takes the base share of the splits that fill two waves
    # of `programs` per KV head, each over at most _DECODE_BASE_KEYS keys: all
    # a uniform step needs. A longer row is split on the device by its length
    # (a long context beside short ones), into at most about `programs` items
    # whose partials fill at most two waves.
    programs = triton.cdiv(_DECODE_WAVES * _sm_count(query.device), Hkv)
    num_rows = T
    # A windowed row sees its window plus, at most, a draft block.
    keys = min(rows, window + _DECODE_MAX_QUERY) if window else rows
    base = max(
        1,
        min(
            triton.cdiv(programs, num_rows),
            triton.cdiv(keys, _DECODE_BLOCK_N),
            _SPLITK_MAX_SPLITS,
        ),
    )
    base_slots = num_rows * base if base > 1 else 0
    slots = (base_slots + 2 * programs, Hq)
    o_part = torch.empty(slots + (D,), device=query.device, dtype=torch.float32)
    m_part = torch.empty(slots, device=query.device, dtype=torch.float32)
    l_part = torch.empty(slots, device=query.device, dtype=torch.float32)
    # With base > 1, num_rows < programs.
    listed = min(programs, num_rows)
    split_rows = torch.empty(1 + 3 * listed, device=query.device, dtype=torch.int32)
    wrap_triton(_sdpa_varlen_decode_kernel)[(num_rows, Hkv, base)](
        query,
        key,
        value,
        out,
        o_part,
        m_part,
        l_part,
        seq_info,
        split_rows,
        query.stride(1),
        query.stride(2),
        key.stride(0),
        key.stride(1),
        key.stride(2),
        value.stride(0),
        value.stride(1),
        value.stride(2),
        out.stride(1),
        out.stride(2),
        scale,
        available,
        NUM_SEGMENTS=num_segments,
        BLOCK_S=block_s,
        NUM_ROWS=num_rows,
        BASE_SPLITS=base,
        BASE_KEYS=base * _DECODE_BASE_KEYS,
        PROGRAMS=programs,
        MAX_SPLITS=_SPLITK_MAX_SPLITS,
        IS_CAUSAL=is_causal,
        CONTEXT_WINDOW=context_window,
        SYMMETRIC_WINDOW=symmetric_window,
        WINDOW=window,
        RING=ring,
        BLOCK_N=_DECODE_BLOCK_N,
        HEAD_DIM=D,
        NUM_GROUPS=groups,
        BLOCK_G=triton.next_power_of_2(groups),
        num_warps=4,
        num_stages=2,
    )
    wrap_triton(_sdpa_varlen_reduce_kernel)[(listed, Hq)](
        o_part,
        m_part,
        l_part,
        out,
        split_rows,
        out.stride(1),
        out.stride(2),
        HEAD_DIM=D,
        BASE_SPLITS=base,
        BLOCK_B=triton.next_power_of_2(base),
        BLOCK_P=_REDUCE_BLOCK,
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
):
    return torch.empty_like(query)
