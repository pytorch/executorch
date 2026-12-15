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
row pitch even when the compiled tensor declares a larger maximum width: a
program is compiled for the declared columns, so the strides it passes are the
declared ones. Physical width can grow up to the declared width, but never
exceeds it. Every kernel below walks the storage at the physical column count
times the column stride, never at ``key.stride(0)``.

Rows are the segment's newest positions: row ``r`` sits at
``kv_end - q_len + r``. Active segments must be disjoint and in bounds;
``seq_info`` is read on the device, so a captured CUDA graph replays it with new
contents. Head dimension ``D`` must be a power of two in ``[16, 256]``.

The storage may also hold q4_gs32_zpf16 rows (``kv_format``, see ``quant_kv.py``):
``uint8 [rows, columns, H_kv, D/2 + D/8]`` packed rows, ``D`` at least 32.
Their tiles decode to the BF16 values the rows hold and take the BF16 path's
math, so the output is bit-identical to BF16 storage of those values at the
same tiles (but for a static step's verify segments, see ``_launch_group``).
Decoding a key tile once per query tile leaves a prompt bound by
the decode, so a step over a full-history q4_gs32_zpf16 layer first decodes its
longest multi-row segment's keys once into a BF16 scratch, if they fit in its
``_SCRATCH_BYTES``, and runs that segment as BF16; the other segments, and a
longest one past the scratch, decode in their tiles.
"""

import torch
import triton
import triton.language as tl
from executorch.backends.cuda.autotune.launch_params import (
    _random_like,
    _size_hint,
    autotune_launch_param,
)
from executorch.backends.cuda.triton.kernels.quant_kv import (
    _BF16,
    _load_kv_tile,
    KV_FORMAT_BF16,
    KV_FORMAT_Q4_GS32_ZPF16,
    kv_format_spec,
)
from executorch.backends.cuda.triton.kernels.sdpa import (
    _device_sm_count,
    _SPLITK_MAX_SPLITS,
)
from torch.library import triton_op, wrap_triton

# Static steps up to this many tokens (batched decode) run each token as a
# decode row, split along the keys to fill two waves of programs.
_DECODE_MAX_QUERY = 64
_DECODE_WAVES = 2
# Keys a decode row's base split takes at most; a longer row is planned on the
# device.
_DECODE_BASE_KEYS = 512
# Splits of a device-planned decode row the reduce merges at a time.
_REDUCE_BLOCK = 16
# A dynamic step splits its query tiles along the keys when that shortens it:
# the cost of a split count is the waves of programs it takes times each
# program's keys, a split partial costing as much as this many more keys.
_GENERIC_MAX_SPLITS = 8
_GENERIC_SPLIT_OVERHEAD = 128
# Partials held, in waves of programs.
_GENERIC_SPLIT_WAVES = 3
# Keys of the prompt segment AOTI compile times the generic kernel's tiles on.
_TIMING_KEYS = 32768
# Bytes of the BF16 scratch's K and V, so the longest context it serves:
# 128k rows at 2 KV heads of 128. Its offsets fit int32.
_SCRATCH_BYTES = 1 << 27
_SCRATCH_BLOCK_N = 64
# The group kernel splits a segment's keys into chunks of at least this many.
_GROUP_MIN_KEYS = 64
# A static step's segment of several rows over a full-history layer takes the
# group kernel from this many rows times keys: below it, the decode kernel's
# programs per row finish sooner than the group kernel's fewer, longer ones.
_GROUP_MIN_WORK = 1 << 16


@triton.jit
def _storage_pitch(Info_ptr, stride_kc, stride_vc):
    """The K and V row pitches of the batched-sequence storage: its physical
    columns, which every segment of ``seq_info`` carries, times the column
    stride, in 64 bits.

    The compiled program passes the strides of the declared maximum width, so
    ``key.stride(0)`` is not the pitch of the storage the runtime holds. A row
    is whole columns of whole heads (``sdpa_varlen`` checks the column and head
    lanes), so the pitch keeps the alignment a static stride would show:
    whole power-of-two head dims for BF16 rows, 4-byte words for packed ones."""
    columns = tl.load(Info_ptr + 4).to(tl.int64)
    return columns * stride_kc, columns * stride_vc


@triton.jit
def _generic_plan(
    seg_q_len,
    span,
    BLOCK_M,
    BLOCK_N,
    NUM_GROUPS,
    WINDOW,
    WAVE_CTAS,
    NUM_SPLITS,
    SPLIT_TILES,
    SPLIT_OVERHEAD,
):
    """The step's query tiles per segment, their total, and its key splits.

    Tiles cover the segments of more than one row (the decode kernel takes
    the others). A split count s puts tiles * H_kv * s programs in waves of
    WAVE_CTAS, each sweeping 1/s of the longest span in whole BLOCK_N tiles
    plus SPLIT_OVERHEAD keys if s > 1; the cheapest s with
    tiles * s <= SPLIT_TILES wins.

    Takes q_len and kv_end already loaded: PyTorch's write analysis counts
    every argument of a call whose result feeds a store address as written,
    so passing seq_info would mark it mutated."""
    tiles = tl.where(
        seg_q_len > 1, (seg_q_len * NUM_GROUPS + BLOCK_M - 1) // BLOCK_M, 0
    )
    total = tl.sum(tiles, 0)
    if WINDOW > 0:
        span = tl.minimum(span, WINDOW + seg_q_len)
    longest = tl.max(tl.where(tiles > 0, span, 0), 0)
    s = tl.arange(0, NUM_SPLITS) + 1
    waves = tl.cdiv(total * tl.num_programs(1) * s, WAVE_CTAS)
    cost = waves * (
        tl.cdiv(longest, s * BLOCK_N) * BLOCK_N + tl.where(s > 1, SPLIT_OVERHEAD, 0)
    )
    cost = tl.where((s == 1) | (total * s <= SPLIT_TILES), cost, 1 << 30)
    splits = tl.min(tl.where(cost == tl.min(cost, 0), s, NUM_SPLITS), 0)
    splits = tl.where(total * splits <= SPLIT_TILES, splits, 1)
    return tiles, total, splits


@triton.jit
def _scratch_segment(seg_q_len, seg_keys, offs_s, SCRATCH_ROWS):
    """The segment the step's BF16 scratch holds, or -1: the first with the
    most rows if it has several (the generic kernel's) and its keys (the
    `seg_keys` it sees) fit. Takes them loaded (see _generic_plan)."""
    longest = tl.max(seg_q_len, 0)
    first = tl.min(tl.where(seg_q_len == longest, offs_s, offs_s.shape[0]), 0)
    keys = tl.sum(tl.where(offs_s == first, seg_keys, 0), 0)
    return tl.where((longest > 1) & (keys <= SCRATCH_ROWS), first, -1)


@triton.jit
def _generic_tile(  # noqa: C901
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    O_part_ptr,
    M_part_ptr,
    L_part_ptr,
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
    tiles,
    total,
    tile,
    split,
    splits,
    MODE: tl.constexpr,
    BLOCK_S: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    CONTEXT_WINDOW: tl.constexpr,
    SYMMETRIC_WINDOW: tl.constexpr,
    WINDOW: tl.constexpr,
    RING: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    KV_FORMAT: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    SCRATCH: tl.constexpr,
):
    """Query tile `tile` of the step, for this program's KV head. MODE 0
    attends all of its keys, MODE 1 its split-th chunk into a partial, and
    MODE 2 merges its partials."""
    # A SCRATCH 1 pass reads the BF16 scratch, whose offsets fit int32 (see
    # _SCRATCH_BYTES), which keeps its key loop's index 32-bit. Every other
    # pass walks the storage at the 64-bit runtime pitch its caller computed.
    if SCRATCH != 1:
        stride_kr = stride_kr.to(tl.int64)
        stride_vr = stride_vr.to(tl.int64)
    h_kv = tl.program_id(1)
    # A segment's last tiles see the most keys, so start first.
    offs_s = tl.arange(0, BLOCK_S)
    seg = tl.sum((tl.cumsum(tiles, 0) <= tile).to(tl.int32), 0)
    local = tile - tl.sum(tl.where(offs_s < seg, tiles, 0), 0)
    qb = tl.sum(tl.where(offs_s == seg, tiles, 0), 0) - 1 - local

    q_start = tl.load(Info_ptr + seg * 5 + 0)
    q_len = tl.load(Info_ptr + seg * 5 + 1)
    col = tl.load(Info_ptr + seg * 5 + 2)
    kv_end = tl.load(Info_ptr + seg * 5 + 3)

    offs_p = qb * BLOCK_M + tl.arange(0, BLOCK_M)
    r = offs_p // NUM_GROUPS
    h_q = h_kv * NUM_GROUPS + offs_p % NUM_GROUPS
    row_valid = r < q_len
    t = q_start + r
    pos = kv_end - q_len + r
    offs_d = tl.arange(0, HEAD_DIM)
    offs_m = tl.arange(0, BLOCK_M)
    # Partial slots of a tile are H_kv * tiles apart.
    first = tile * tl.num_programs(1) + h_kv
    step = total * tl.num_programs(1)

    if MODE == 2:
        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
        for i in range(0, splits):
            part = (first + i * step) * BLOCK_M + offs_m
            m_s = tl.load(M_part_ptr + part)
            m_ij = tl.maximum(m_i, m_s)
            alpha = tl.where(m_ij > -float("inf"), tl.exp(m_i - m_ij), 0.0)
            beta = tl.where(m_s > -float("inf"), tl.exp(m_s - m_ij), 0.0)
            o = tl.load(
                O_part_ptr + part[:, None] * HEAD_DIM + offs_d[None, :],
                mask=(m_s > -float("inf"))[:, None],
                other=0.0,
            )
            acc = acc * alpha[:, None] + o * beta[:, None]
            l_i = l_i * alpha + tl.load(L_part_ptr + part) * beta
            m_i = m_ij
    else:
        q_ptrs = Q_ptr + h_q[:, None] * stride_qh + t[:, None] * stride_qt
        q = tl.load(q_ptrs + offs_d[None, :], mask=row_valid[:, None], other=0.0)

        # The rows this tile may see.
        r_last = tl.minimum(q_len - 1, (qb * BLOCK_M + BLOCK_M - 1) // NUM_GROUPS)
        r_first = (qb * BLOCK_M) // NUM_GROUPS
        start = 0
        stop = kv_end - q_len + r_last + 1 if IS_CAUSAL else kv_end
        if SYMMETRIC_WINDOW and WINDOW > 0:
            stop = tl.minimum(stop, kv_end - q_len + r_last + WINDOW)
        if WINDOW > 0:
            if CONTEXT_WINDOW:
                start = tl.maximum(kv_end - q_len - WINDOW, 0)
            else:
                start = tl.maximum(kv_end - q_len + r_first - WINDOW + 1, 0)
        # Keys are swept by logical position; a ring still holds the last RING.
        if RING > 0:
            start = tl.maximum(start, kv_end - RING)
        else:
            # Keys at or past rows_available are never read, whatever kv_end.
            stop = tl.minimum(stop, rows_available)
        if MODE == 1:
            chunk = tl.cdiv(tl.cdiv(tl.maximum(stop - start, 0), splits), BLOCK_N)
            start += split * chunk * BLOCK_N
            stop = tl.minimum(start + chunk * BLOCK_N, stop)
        # Every row of the tile sees the keys in [inner_lo, inner_hi), so the
        # tiles inside it skip the masks: most of a long span's tiles.
        inner_lo = start
        inner_hi = kv_end - q_len + r_first + 1 if IS_CAUSAL else stop
        inner_hi = tl.minimum(inner_hi, stop)
        if WINDOW > 0 and not CONTEXT_WINDOW:
            inner_lo = tl.maximum(inner_lo, kv_end - q_len + r_last - WINDOW + 1)
        if SYMMETRIC_WINDOW and WINDOW > 0:
            inner_hi = tl.minimum(inner_hi, kv_end - q_len + r_first + WINDOW)
        if RING > 0:
            inner_hi = tl.where(rows_available >= RING, inner_hi, inner_lo)

        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
        if KV_FORMAT == _BF16:
            k_base = K_ptr + col * stride_kc + h_kv * stride_kh
            v_base = V_ptr + col * stride_vc + h_kv * stride_vh
        else:
            # A constant head stride keeps the packed rows' alignment known.
            k_base = K_ptr + col * stride_kc + h_kv * ROW_WIDTH
            v_base = V_ptr + col * stride_vc + h_kv * ROW_WIDTH

        for n0 in tl.range(start, stop, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            n_valid = offs_n < stop
            if RING > 0:
                rows = offs_n % RING
                n_valid &= rows < rows_available
            else:
                rows = offs_n
            k = _load_kv_tile(
                k_base, rows, n_valid, stride_kr, BLOCK_N, HEAD_DIM, KV_FORMAT
            )
            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
            # Rows past the segment stay unmasked: their output is never stored.
            if (n0 < inner_lo) | (n0 + BLOCK_N > inner_hi):
                visible = n_valid[None, :]
                if IS_CAUSAL:
                    visible = visible & (offs_n[None, :] <= pos[:, None])
                if WINDOW > 0 and not CONTEXT_WINDOW:
                    visible = visible & (offs_n[None, :] > pos[:, None] - WINDOW)
                if SYMMETRIC_WINDOW and WINDOW > 0:
                    visible = visible & (offs_n[None, :] < pos[:, None] + WINDOW)
                qk = tl.where(visible, qk, -float("inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            safe_m = tl.where(m_ij > -float("inf"), m_ij, 0.0)
            p = tl.exp(qk - safe_m[:, None])
            alpha = tl.exp(m_i - safe_m)
            v = _load_kv_tile(
                v_base, rows, n_valid, stride_vr, BLOCK_N, HEAD_DIM, KV_FORMAT
            )
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_ij
    if MODE == 1:
        part = (first + split * step) * BLOCK_M + offs_m
        # A split that saw no key leaves its partial unread (see the merge).
        tl.store(
            O_part_ptr + part[:, None] * HEAD_DIM + offs_d[None, :],
            acc,
            mask=(m_i > -float("inf"))[:, None],
        )
        tl.store(M_part_ptr + part, m_i)
        tl.store(L_part_ptr + part, l_i)
    else:
        out = acc * tl.where(l_i > 0, 1.0 / l_i, 0.0)[:, None]
        tl.store(
            O_ptr + h_q[:, None] * stride_oh + t[:, None] * stride_ot + offs_d[None, :],
            out.to(O_ptr.dtype.element_ty),
            mask=row_valid[:, None],
        )


@triton.jit
def _sdpa_varlen_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    O_part_ptr,
    M_part_ptr,
    L_part_ptr,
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
    NUM_SEGMENTS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    SPLIT: tl.constexpr,
    WAVE_CTAS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    SPLIT_TILES: tl.constexpr,
    SPLIT_OVERHEAD: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    CONTEXT_WINDOW: tl.constexpr,
    SYMMETRIC_WINDOW: tl.constexpr,
    WINDOW: tl.constexpr,
    RING: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    KV_FORMAT: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    SCRATCH: tl.constexpr,
    SCRATCH_ROWS: tl.constexpr,
):
    # The grid spans the step's tiles rather than every segment times the
    # widest. A split step runs twice: the SPLIT launch's programs loop over
    # its (tile, split) partials, then the other merges each tile's. SCRATCH
    # 1 takes only the segment whose keys the BF16 scratch (K_ptr / V_ptr)
    # holds, 2 every other one, 0 all of them.
    sm_scale = sm_scale.to(tl.float32)
    pid0 = tl.program_id(0)
    offs_s = tl.arange(0, BLOCK_S)
    s_valid = offs_s < NUM_SEGMENTS
    if SCRATCH != 1:
        # The step's own passes read the storage; a SCRATCH 1 pass reads the
        # BF16 scratch the launch allocated, whose stride it passes.
        stride_kr, stride_vr = _storage_pitch(Info_ptr, stride_kc, stride_vc)
    seg_q_len = tl.load(Info_ptr + offs_s * 5 + 1, mask=s_valid, other=0)
    seg_kv_end = tl.load(Info_ptr + offs_s * 5 + 3, mask=s_valid, other=0)
    tiles, total, splits = _generic_plan(
        seg_q_len,
        seg_kv_end,
        BLOCK_M,
        BLOCK_N,
        NUM_GROUPS,
        WINDOW,
        WAVE_CTAS,
        NUM_SPLITS,
        SPLIT_TILES,
        SPLIT_OVERHEAD,
    )
    if SCRATCH > 0:
        # The split count stays the whole step's, as one pass would plan it.
        scratch = offs_s == _scratch_segment(
            seg_q_len,
            tl.minimum(seg_kv_end, rows_available),
            offs_s,
            SCRATCH_ROWS,
        )
        if SCRATCH == 1:
            seg_q_len = tl.where(scratch, seg_q_len, 0)
        else:
            seg_q_len = tl.where(scratch, 0, seg_q_len)
        tiles, total, _ = _generic_plan(
            seg_q_len,
            seg_kv_end,
            BLOCK_M,
            BLOCK_N,
            NUM_GROUPS,
            WINDOW,
            WAVE_CTAS,
            NUM_SPLITS,
            SPLIT_TILES,
            SPLIT_OVERHEAD,
        )
    if SPLIT:
        n_parts = tl.where(splits > 1, splits * total, 0)
        for item in tl.range(pid0, n_parts, tl.num_programs(0)):
            _generic_tile(
                Q_ptr,
                K_ptr,
                V_ptr,
                O_ptr,
                O_part_ptr,
                M_part_ptr,
                L_part_ptr,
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
                tiles,
                total,
                item % total,
                item // total,
                splits,
                1,
                BLOCK_S,
                IS_CAUSAL,
                CONTEXT_WINDOW,
                SYMMETRIC_WINDOW,
                WINDOW,
                RING,
                BLOCK_M,
                BLOCK_N,
                HEAD_DIM,
                NUM_GROUPS,
                KV_FORMAT,
                ROW_WIDTH,
                SCRATCH,
            )
    elif pid0 < total:
        if splits > 1:
            _generic_tile(
                Q_ptr,
                K_ptr,
                V_ptr,
                O_ptr,
                O_part_ptr,
                M_part_ptr,
                L_part_ptr,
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
                tiles,
                total,
                pid0,
                0,
                splits,
                2,
                BLOCK_S,
                IS_CAUSAL,
                CONTEXT_WINDOW,
                SYMMETRIC_WINDOW,
                WINDOW,
                RING,
                BLOCK_M,
                BLOCK_N,
                HEAD_DIM,
                NUM_GROUPS,
                KV_FORMAT,
                ROW_WIDTH,
                SCRATCH,
            )
        else:
            _generic_tile(
                Q_ptr,
                K_ptr,
                V_ptr,
                O_ptr,
                O_part_ptr,
                M_part_ptr,
                L_part_ptr,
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
                tiles,
                total,
                pid0,
                0,
                1,
                0,
                BLOCK_S,
                IS_CAUSAL,
                CONTEXT_WINDOW,
                SYMMETRIC_WINDOW,
                WINDOW,
                RING,
                BLOCK_M,
                BLOCK_N,
                HEAD_DIM,
                NUM_GROUPS,
                KV_FORMAT,
                ROW_WIDTH,
                SCRATCH,
            )


@triton.jit
def _sdpa_varlen_scratch_kernel(
    K_ptr,
    V_ptr,
    KS_ptr,
    VS_ptr,
    Info_ptr,
    stride_kc,
    stride_vc,
    rows_available,
    NUM_SEGMENTS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    SCRATCH_ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    KV_FORMAT: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
):
    # Program (p, h_kv) decodes every p-th block of BLOCK_N keys of the
    # scratch segment, head h_kv, into the [SCRATCH_ROWS, H_kv, D] scratch.
    offs_s = tl.arange(0, BLOCK_S)
    s_valid = offs_s < NUM_SEGMENTS
    # Keys at or past rows_available are never read, whatever kv_end.
    seg_keys = tl.minimum(
        tl.load(Info_ptr + offs_s * 5 + 3, mask=s_valid, other=0), rows_available
    )
    seg = _scratch_segment(
        tl.load(Info_ptr + offs_s * 5 + 1, mask=s_valid, other=0),
        seg_keys,
        offs_s,
        SCRATCH_ROWS,
    )
    stride_kr, stride_vr = _storage_pitch(Info_ptr, stride_kc, stride_vc)
    if seg >= 0:
        col = tl.load(Info_ptr + seg * 5 + 2)
        end = tl.sum(tl.where(offs_s == seg, seg_keys, 0), 0)
        h_kv = tl.program_id(1)
        k_base = K_ptr + col * stride_kc + h_kv * ROW_WIDTH
        v_base = V_ptr + col * stride_vc + h_kv * ROW_WIDTH
        offs_d = tl.arange(0, HEAD_DIM)
        for n0 in tl.range(
            tl.program_id(0) * BLOCK_N, end, tl.num_programs(0) * BLOCK_N
        ):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            n_valid = offs_n < end
            out = (offs_n[:, None] * tl.num_programs(1) + h_kv) * HEAD_DIM
            out += offs_d[None, :]
            k = _load_kv_tile(
                k_base, offs_n, n_valid, stride_kr, BLOCK_N, HEAD_DIM, KV_FORMAT
            )
            tl.store(KS_ptr + out, k, mask=n_valid[:, None])
            v = _load_kv_tile(
                v_base, offs_n, n_valid, stride_vr, BLOCK_N, HEAD_DIM, KV_FORMAT
            )
            tl.store(VS_ptr + out, v, mask=n_valid[:, None])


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
    KV_FORMAT: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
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
        # Keys at or past rows_available are never read, whatever kv_end.
        hi = tl.minimum(hi, rows_available)
    hi = tl.minimum(tl.where(owned, hi, lo), lo + max_keys)
    span = tl.maximum(hi - lo, 0)
    chunk = tl.cdiv(tl.cdiv(span, splits), BLOCK_N) * BLOCK_N
    start = lo + split * chunk
    stop = tl.minimum(start + chunk, hi)

    m_i = tl.full([BLOCK_G], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_G], dtype=tl.float32)
    acc = tl.zeros([BLOCK_G, HEAD_DIM], dtype=tl.float32)
    if KV_FORMAT == _BF16:
        k_base = K_ptr + col * stride_kc + h_kv * stride_kh
        v_base = V_ptr + col * stride_vc + h_kv * stride_vh
    else:
        # A constant head stride keeps the packed rows' alignment known.
        k_base = K_ptr + col * stride_kc + h_kv * ROW_WIDTH
        v_base = V_ptr + col * stride_vc + h_kv * ROW_WIDTH
    for n0 in tl.range(start, stop, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        n_valid = offs_n < stop
        if RING > 0:
            rows = offs_n % RING
            n_valid &= rows < rows_available
        else:
            rows = offs_n
        k = _load_kv_tile(
            k_base, rows, n_valid, stride_kr, BLOCK_N, HEAD_DIM, KV_FORMAT
        )
        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
        visible = n_valid[None, :] & g_valid[:, None]
        qk = tl.where(visible, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.where(m_ij[:, None] > -float("inf"), tl.exp(qk - m_ij[:, None]), 0.0)
        alpha = tl.where(m_ij > -float("inf"), tl.exp(m_i - m_ij), 0.0)
        v = _load_kv_tile(
            v_base, rows, n_valid, stride_vr, BLOCK_N, HEAD_DIM, KV_FORMAT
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
    stride_kc,
    stride_kh,
    stride_vc,
    stride_vh,
    stride_oh,
    stride_ot,
    sm_scale,
    rows_available,
    NUM_SEGMENTS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BY_SEGMENT: tl.constexpr,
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
    KV_FORMAT: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    GROUP_WORK: tl.constexpr,
):
    # Program (r, h_kv, split) takes that base split of row r: a token in the
    # per-token mode (zero if no segment covers it), a segment in the
    # by-segment one if it is a single row (the generic kernel writes the
    # others). A row longer than its base splits take is left whole to the
    # device-planned (row, split) items every program then loops over; most
    # steps have none. Rows that split list (token, first slot, splits) in
    # Rows_ptr for the reduce: at their row with BASE_SPLITS > 1 (whose base
    # partials, empty for a long row, sit at fixed slots), else after the
    # count of such rows.
    sm_scale = sm_scale.to(tl.float32)
    stride_kr, stride_vr = _storage_pitch(Info_ptr, stride_kc, stride_vc)
    r = tl.program_id(0)
    h_kv = tl.program_id(1)
    split = tl.program_id(2)
    p = r * BASE_SPLITS + split
    offs_s = tl.arange(0, BLOCK_S)
    s_valid = offs_s < NUM_SEGMENTS
    base_slots = NUM_ROWS * BASE_SPLITS if BASE_SPLITS > 1 else 0
    seg_q_len = tl.load(Info_ptr + offs_s * 5 + 1, mask=s_valid, other=0)
    seg_kv_end = tl.load(Info_ptr + offs_s * 5 + 3, mask=s_valid, other=0)
    if BY_SEGMENT:
        rows = (seg_q_len == 1).to(tl.int32)
        # More decode rows than programs fill the GPU by themselves, so each
        # row's one base split takes proportionally more keys.
        base_keys = BASE_KEYS * tl.maximum(tl.sum(rows, 0) // PROGRAMS, 1)
    else:
        rows = seg_q_len
        base_keys = BASE_KEYS
    if BY_SEGMENT:
        seg = r
        owned = tl.load(Info_ptr + seg * 5 + 1) == 1
    else:
        seg_q_start = tl.load(Info_ptr + offs_s * 5, mask=s_valid, other=0)
        take = (r >= seg_q_start) & (r < seg_q_start + seg_q_len)
        seg = tl.max(tl.where(take, offs_s, -1), 0)
        owned = seg >= 0
        seg = tl.maximum(seg, 0)
    q_start = tl.load(Info_ptr + seg * 5)
    q_len = tl.load(Info_ptr + seg * 5 + 1)
    col = tl.load(Info_ptr + seg * 5 + 2)
    kv_end = tl.load(Info_ptr + seg * 5 + 3)
    if BY_SEGMENT:
        row = 0
    else:
        row = r - q_start
    over = owned & (
        _span_blocks(q_len, kv_end, WINDOW, RING, BLOCK_N) * BLOCK_N > base_keys
    )
    if GROUP_WORK > 0:
        # The group kernel takes the rows of a segment of several rows and
        # rows times keys of at least GROUP_WORK: they leave empty base
        # partials, and their Rows_ptr entry to it.
        grouped = owned & (q_len > 1) & (q_len * kv_end >= GROUP_WORK)
        over = over | grouped
    if (BASE_SPLITS > 1) & (split == 0) & (h_kv == 0) & (over == 0):
        entry = Rows_ptr + 1 + 3 * r
        if BY_SEGMENT:
            tl.store(entry, tl.where(owned, q_start, -1))
        else:
            tl.store(entry, r)
        tl.store(entry + 2, 0)
    # A segment of several rows is the generic kernel's. A long row's base
    # splits, if several, leave empty partials for the reduce.
    if (owned | (not BY_SEGMENT)) & ((over == 0) | (BASE_SPLITS > 1)):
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
            KV_FORMAT,
            ROW_WIDTH,
        )
    # The long rows' items.
    blocks = _span_blocks(seg_q_len, seg_kv_end, WINDOW, RING, BLOCK_N)
    blocks = tl.where(blocks * BLOCK_N > base_keys, blocks, 0)
    rows = tl.where(blocks > 0, rows, 0)
    if GROUP_WORK > 0:
        grouped = (seg_q_len > 1) & (seg_q_len * seg_kv_end >= GROUP_WORK)
        rows = tl.where(grouped, 0, rows)
    work = tl.sum(rows * blocks, 0)
    if (p == 0) & (h_kv == 0) & (work == 0):
        tl.store(Rows_ptr, 0)
    if work > 0:
        seg_q_start = tl.load(Info_ptr + offs_s * 5, mask=s_valid, other=0)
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
            col = tl.load(Info_ptr + seg * 5 + 2)
            local = item - first_item
            row = local // n_splits
            split = local % n_splits
            slot = base_slots + first_slot + local
            if (split == 0) & (h_kv == 0) & ((BASE_SPLITS > 1) | (n_splits > 1)):
                if BASE_SPLITS == 1:
                    entry = Rows_ptr + 1 + 3 * (first_row + row)
                elif BY_SEGMENT:
                    entry = Rows_ptr + 1 + 3 * seg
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
                KV_FORMAT,
                ROW_WIDTH,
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
    GO_part_ptr,
    GM_part_ptr,
    GL_part_ptr,
    stride_oh,
    stride_ot,
    HEAD_DIM: tl.constexpr,
    BASE_SPLITS: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_P: tl.constexpr,
    GROUPED: tl.constexpr,
):
    # Program (r, h_q) merges query head h_q of the r-th row the decode
    # kernel listed: its base splits, then its further ones. With GROUPED, a
    # negative split count lists the group kernel's partials (GO_part_ptr,
    # ...) instead.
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
    if GROUPED:
        group = (t >= 0) & (n_splits < 0)
        if group:
            m_run, l_run, acc = _merge_splits(
                GO_part_ptr,
                GM_part_ptr,
                GL_part_ptr,
                first,
                -n_splits,
                h_q,
                m_run,
                l_run,
                acc,
                HEAD_DIM,
                BLOCK_P,
            )
        n_splits = tl.where(group, 0, n_splits)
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


@triton.jit
def _group_tile(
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
    unit,
    split,
    splits,
    first_slot,
    IS_CAUSAL: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    BLOCK_G: tl.constexpr,
    KV_FORMAT: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
):
    """Rows [unit * ROWS, unit * ROWS + ROWS) of the full-history segment
    `(q_start, q_len, col, kv_end)` with every query head of KV head h_kv at
    once, so each key tile is loaded (and decoded) once for all of them: the
    split-th of `splits` chunks of the keys its last row sees, into partial
    slot `first_slot + row * splits + split` of each row, or into the output
    if `splits` is 1."""
    offs_m = tl.arange(0, ROWS * BLOCK_G)
    g = offs_m % BLOCK_G
    r = unit * ROWS + offs_m // BLOCK_G
    row_valid = (r < q_len) & (g < NUM_GROUPS)
    h_q = h_kv * NUM_GROUPS + g
    t = q_start + r
    pos = kv_end - q_len + r
    offs_d = tl.arange(0, HEAD_DIM)
    q_ptrs = Q_ptr + h_q[:, None] * stride_qh + t[:, None] * stride_qt
    q = tl.load(q_ptrs + offs_d[None, :], mask=row_valid[:, None], other=0.0)

    r_first = unit * ROWS
    r_last = tl.minimum(q_len - 1, r_first + ROWS - 1)
    hi = kv_end - q_len + r_last + 1 if IS_CAUSAL else kv_end
    # Keys at or past rows_available are never read, whatever kv_end.
    hi = tl.minimum(hi, rows_available)
    chunk = tl.cdiv(tl.cdiv(tl.maximum(hi, 0), splits), BLOCK_N) * BLOCK_N
    start = split * chunk
    stop = tl.minimum(start + chunk, hi)
    # Every row of the unit sees the keys below inner_hi, so the tiles there
    # skip the mask.
    if IS_CAUSAL:
        inner_hi = tl.minimum(kv_end - q_len + r_first + 1, stop)
    else:
        inner_hi = stop

    m_i = tl.full([ROWS * BLOCK_G], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([ROWS * BLOCK_G], dtype=tl.float32)
    acc = tl.zeros([ROWS * BLOCK_G, HEAD_DIM], dtype=tl.float32)
    if KV_FORMAT == _BF16:
        k_base = K_ptr + col * stride_kc + h_kv * stride_kh
        v_base = V_ptr + col * stride_vc + h_kv * stride_vh
    else:
        # A constant head stride keeps the packed rows' alignment known.
        k_base = K_ptr + col * stride_kc + h_kv * ROW_WIDTH
        v_base = V_ptr + col * stride_vc + h_kv * ROW_WIDTH
    for n0 in tl.range(start, stop, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        n_valid = offs_n < stop
        k = _load_kv_tile(
            k_base, offs_n, n_valid, stride_kr, BLOCK_N, HEAD_DIM, KV_FORMAT
        )
        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
        # Rows past the segment stay unmasked: their output is never stored.
        if n0 + BLOCK_N > inner_hi:
            visible = n_valid[None, :]
            if IS_CAUSAL:
                visible = visible & (offs_n[None, :] <= pos[:, None])
            qk = tl.where(visible, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.where(m_ij[:, None] > -float("inf"), tl.exp(qk - m_ij[:, None]), 0.0)
        alpha = tl.where(m_ij > -float("inf"), tl.exp(m_i - m_ij), 0.0)
        v = _load_kv_tile(
            v_base, offs_n, n_valid, stride_vr, BLOCK_N, HEAD_DIM, KV_FORMAT
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    if splits == 1:
        out = acc * tl.where(l_i > 0, 1.0 / l_i, 0.0)[:, None]
        tl.store(
            O_ptr + h_q[:, None] * stride_oh + t[:, None] * stride_ot + offs_d[None, :],
            out.to(O_ptr.dtype.element_ty),
            mask=row_valid[:, None],
        )
    else:
        part = (first_slot + r * splits + split) * (tl.num_programs(1) * NUM_GROUPS)
        part += h_q
        # A split that saw no key leaves its partial unread (see the reduce).
        tl.store(
            O_part_ptr + part[:, None] * HEAD_DIM + offs_d[None, :],
            acc,
            mask=(row_valid & (m_i > -float("inf")))[:, None],
        )
        tl.store(M_part_ptr + part, m_i, mask=row_valid)
        tl.store(L_part_ptr + part, l_i, mask=row_valid)


@triton.jit
def _sdpa_varlen_group_kernel(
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
    stride_kc,
    stride_kh,
    stride_vc,
    stride_vh,
    stride_oh,
    stride_ot,
    sm_scale,
    rows_available,
    NUM_SEGMENTS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    GROUP_WORK: tl.constexpr,
    PROGRAMS: tl.constexpr,
    MIN_BLOCKS: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    BLOCK_G: tl.constexpr,
    KV_FORMAT: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
):
    # Program (p, h_kv) takes every PROGRAMS-th (unit, split) item of the
    # step's segments of two or more rows whose rows times keys reach
    # GROUP_WORK (the decode kernel leaves them): a unit is ROWS of a
    # segment's rows, a split a chunk of its keys of at least MIN_BLOCKS
    # tiles, sized on the device so that the items give each program about one
    # chunk. Each of their rows lists (token, or -1 if not split; first slot;
    # -splits) at its row of Rows_ptr for the decode kernel's reduce, which
    # merges these partials.
    sm_scale = sm_scale.to(tl.float32)
    stride_kr, stride_vr = _storage_pitch(Info_ptr, stride_kc, stride_vc)
    pid = tl.program_id(0)
    h_kv = tl.program_id(1)
    offs_s = tl.arange(0, BLOCK_S)
    s_valid = offs_s < NUM_SEGMENTS
    seg_q_len = tl.load(Info_ptr + offs_s * 5 + 1, mask=s_valid, other=0)
    seg_kv_end = tl.load(Info_ptr + offs_s * 5 + 3, mask=s_valid, other=0)
    grouped = (seg_q_len > 1) & (seg_q_len * seg_kv_end >= GROUP_WORK)
    units = tl.where(grouped, tl.cdiv(seg_q_len, ROWS), 0)
    hi = tl.minimum(seg_kv_end, rows_available)
    blocks = tl.where(grouped, tl.cdiv(tl.maximum(hi, 0), BLOCK_N), 0)
    chunk = tl.maximum(tl.cdiv(tl.sum(units * blocks, 0), PROGRAMS), MIN_BLOCKS)
    splits = tl.minimum(tl.maximum(tl.cdiv(blocks, chunk), 1), MAX_SPLITS)
    items = units * splits
    split_rows = tl.where(grouped & (splits > 1), seg_q_len, 0)
    item_end = tl.cumsum(items, 0)
    slot_end = tl.cumsum(split_rows * splits, 0)
    for item in tl.range(pid, tl.sum(items, 0), PROGRAMS):
        mine = (item >= item_end - items) & (item < item_end)
        seg = tl.sum(tl.where(mine, offs_s, 0), 0)
        n_splits = tl.sum(tl.where(mine, splits, 0), 0)
        local = item - tl.sum(tl.where(mine, item_end - items, 0), 0)
        first_slot = tl.sum(tl.where(mine, slot_end - split_rows * splits, 0), 0)
        q_start = tl.load(Info_ptr + seg * 5)
        q_len = tl.load(Info_ptr + seg * 5 + 1)
        col = tl.load(Info_ptr + seg * 5 + 2)
        kv_end = tl.load(Info_ptr + seg * 5 + 3)
        unit = local // n_splits
        split = local % n_splits
        if (split == 0) & (h_kv == 0):
            r = unit * ROWS + tl.arange(0, ROWS)
            entry = Rows_ptr + 1 + 3 * (q_start + r)
            listed = r < q_len
            tl.store(entry, tl.where(n_splits > 1, q_start + r, -1), mask=listed)
            tl.store(entry + 1, first_slot + r * n_splits, mask=listed)
            tl.store(entry + 2, -n_splits, mask=listed)
        _group_tile(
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
            unit,
            split,
            n_splits,
            first_slot,
            IS_CAUSAL,
            ROWS,
            BLOCK_N,
            HEAD_DIM,
            NUM_GROUPS,
            BLOCK_G,
            KV_FORMAT,
            ROW_WIDTH,
        )


def _sm_count(device) -> int:
    return _device_sm_count(
        device.index if device.index is not None else torch.cuda.current_device()
    )


def _generic_tiles(kv_format, head_dim, scratch=False):
    """The generic kernel's candidate tiles, (BLOCK_M, BLOCK_N, num_warps,
    programs resident per SM): one, or two that AOTI compile times on the
    device (the first runs everywhere else), from sweeps at H_q 32, H_kv 2,
    D 128. Above D = 128 every format takes 32 keys: BF16's 64-key tile needs
    more than 99 KB of shared memory there, all some GPUs have per block, and
    q4_gs32_zpf16's output is BF16's at the same tiles. q4_gs32_zpf16 decodes
    its tiles in software: 256-row query tiles spread each key tile's decode
    over more queries, 64 x 64 tiles keep more programs resident, and which is
    faster depends on the GPU; so does whether 64- or 32-key tiles are faster
    for a q4_gs32_zpf16 step's BF16 ``scratch`` (prompt chunks of thousands of
    tokens)."""
    if head_dim > 128:
        return ((64, 32, 4, 2),)
    if kv_format == KV_FORMAT_Q4_GS32_ZPF16:
        # The 256 x 32 tile can produce incorrect output on gfx950. Use
        # the existing 64 x 64 tile for packed Q4 generic attention on ROCm.
        if torch.version.hip is not None:
            return ((64, 64, 4, 2),)
        return ((256, 32, 8, 1), (64, 64, 4, 2))
    if scratch:
        return ((64, 64, 4, 2), (64, 32, 4, 2))
    return ((64, 64, 4, 2),)


def _group_tiles(kv_format, head_dim):
    """The group kernel's candidate (BLOCK_M, BLOCK_N, num_warps, num_stages,
    waves) tiles, from sweeps at H_q 32, H_kv 2, D 128; AOTI compile times
    them on the device, the first runs everywhere else. BLOCK_M is the most
    (row, query head) pairs a unit takes, so each key tile is decoded once per
    BLOCK_M of them; waves are of programs per SM. 128 x 64 tiles over eight
    warps, one program per SM, are the fastest with Hopper's warpgroup MMA and
    with mma.sync; four-warp tiles two to an SM are a close second with
    mma.sync. Each takes at most 70 KB of shared memory per block, within the
    99 KB some GPUs have; larger units decode less but need more. Above D = 128
    a 64 x 32 tile keeps that bound."""
    if head_dim > 128:
        return ((64, 32, 8, 2, 1),)
    return ((128, 64, 8, 3, 1), (128, 32, 4, 2, 2), (64, 64, 4, 3, 2))


def _decode_tiles(kv_format, head_dim):
    """The decode kernel's candidate (BLOCK_N, num_warps, num_stages) tiles:
    one, or two that AOTI compile times on the device for a step of decode
    rows only (the first runs everywhere else). q4_gs32_zpf16's software decode
    keeps many registers live, so a third stage keeps its loads in flight;
    whether 32- or 64-key tiles are faster depends on the GPU, but above
    D = 128 the BF16 path at 64 keys and three stages, whose output q4_gs32_zpf16's
    equals, needs more than 99 KB of shared memory."""
    if kv_format == KV_FORMAT_Q4_GS32_ZPF16:
        return ((32, 4, 3),) if head_dim > 128 else ((32, 4, 3), (64, 4, 3))
    return ((64, 4, 2),)


def _timing_step(args):
    """The step AOTI compile times the generic or decode kernel's tiles on:
    one segment of the step's rows over the storage's first column, ending at
    ``_TIMING_KEYS`` keys (fewer if the storage holds fewer, at least the
    rows), over storage of only those rows (a declared capacity can be
    millions). A step of more tokens than the storage has rows ends past
    them; the kernels read only the rows ``available`` names. A pass over the
    segments other than the scratch's is timed on a segment it covers itself."""
    query, key = args["query"], args["key"]
    t = _size_hint(query.shape[2])
    rows = _size_hint(key.shape[0])
    kv_end = max(t, min(rows, _TIMING_KEYS))
    held = min(rows, kv_end)
    seq_info = torch.zeros(
        args["seq_info"].shape, dtype=torch.int32, device=query.device
    )
    shape = (held, *(_size_hint(s) for s in key.shape[1:]))
    seq_info[0, 1] = t
    seq_info[0, 3] = kv_end
    # The timing storage is as wide as the step's, so it has the same pitch.
    seq_info[0, 4] = shape[1]
    step = {
        "key": _random_like(key, shape),
        "value": _random_like(args["value"], shape),
        "seq_info": seq_info,
        "available": held,
    }
    if args.get("group_work"):
        # The decode kernel's tiles are timed on rows it takes itself, with
        # none of the group kernel's partials or row list (traced tensors
        # under export).
        step["group_work"] = 0
        step["group_parts"] = None
        step["split_rows"] = None
    if args.get("scratch") == 2:
        step["scratch_rows"] = 0
    return step


@autotune_launch_param("choice", (0, 1), timing_inputs=_timing_step)
def _launch_generic(
    query,
    key,
    value,
    out,
    seq_info,
    scale,
    available,
    is_causal,
    context_window,
    symmetric_window,
    window,
    ring,
    kv_format,
    scratch,
    scratch_rows,
    tiles,
    *,
    choice,
):
    """Writes the rows of the step's segments of two or more rows into ``out``
    (those of ``scratch`` mode, see ``_sdpa_varlen_kernel``) with the generic
    kernel at ``tiles[choice]`` (see ``_generic_tiles``): of two candidates,
    the faster on the device at AOTI compile, else the first. With one
    candidate the caller passes ``choice=0``."""
    _, Hq, T, D = query.shape
    Hkv = key.shape[2]
    num_segments = seq_info.shape[0]
    block_m, block_n, num_warps, per_sm = tiles[choice]
    wave_ctas = per_sm * _sm_count(query.device)
    split_tiles = triton.cdiv(_GENERIC_SPLIT_WAVES * wave_ctas, Hkv)
    slots = (split_tiles * Hkv, block_m)
    o_part = torch.empty(slots + (D,), device=query.device, dtype=torch.float32)
    m_part = torch.empty(slots, device=query.device, dtype=torch.float32)
    l_part = torch.empty(slots, device=query.device, dtype=torch.float32)
    # Each active segment of two or more rows adds at most one partial tile to
    # the unsplit launch; the SPLIT launch is one wave. It writes only
    # partials: given out, Inductor would zero-fill a copy of it for that
    # launch alone.
    for split, n, o in (
        (True, triton.cdiv(wave_ctas, Hkv), query.new_empty(0)),
        (
            False,
            triton.cdiv(T * (Hq // Hkv), block_m) + torch.sym_min(num_segments, T // 2),
            out,
        ),
    ):
        wrap_triton(_sdpa_varlen_kernel)[(n, Hkv)](
            query,
            key,
            value,
            o,
            o_part,
            m_part,
            l_part,
            seq_info,
            query.stride(1),
            query.stride(2),
            # The storage's own pitch comes from seq_info; these are the BF16
            # scratch's, which a SCRATCH 1 pass reads instead (see
            # _sdpa_varlen_kernel).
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
            BLOCK_S=triton.next_power_of_2(num_segments),
            SPLIT=split,
            WAVE_CTAS=wave_ctas,
            NUM_SPLITS=_GENERIC_MAX_SPLITS,
            SPLIT_TILES=split_tiles,
            SPLIT_OVERHEAD=_GENERIC_SPLIT_OVERHEAD,
            IS_CAUSAL=is_causal,
            CONTEXT_WINDOW=context_window,
            SYMMETRIC_WINDOW=symmetric_window,
            WINDOW=window,
            RING=ring,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            HEAD_DIM=D,
            NUM_GROUPS=Hq // Hkv,
            KV_FORMAT=kv_format,
            ROW_WIDTH=key.shape[3],
            SCRATCH=scratch,
            SCRATCH_ROWS=scratch_rows,
            num_warps=num_warps,
            num_stages=2,
        )


@autotune_launch_param("choice", (0, 1), timing_inputs=_timing_step)
def _launch_decode(
    query,
    key,
    value,
    out,
    seq_info,
    scale,
    available,
    is_causal,
    context_window,
    symmetric_window,
    window,
    ring,
    kv_format,
    by_segment,
    tiles,
    group_work=0,
    group_parts=None,
    split_rows=None,
    *,
    choice,
):
    """Writes the step's decode rows (``by_segment``: its single-row segments)
    into ``out`` with the decode kernel at ``tiles[choice]`` (see
    ``_decode_tiles``), and merges their splits: of two candidates, the faster
    on the device at AOTI compile, else the first. With one candidate, or
    rows by segment, the caller passes ``choice=0``. With ``group_work``, the
    rows the group kernel took (see ``_launch_group``) are left to it, and the
    reduce merges its ``group_parts`` listed in ``split_rows``."""
    _, Hq, T, D = query.shape
    _, _, Hkv, row_width = key.shape
    num_segments = seq_info.shape[0]
    groups = Hq // Hkv
    block_s = triton.next_power_of_2(num_segments)
    decode_n, decode_warps, decode_stages = tiles[choice]
    num_rows = num_segments if by_segment else T
    programs, base = _decode_splits(query, key, window, num_rows, decode_n)
    base_slots = num_rows * base if base > 1 else 0
    slots = (base_slots + 2 * programs, Hq)
    o_part = torch.empty(slots + (D,), device=query.device, dtype=torch.float32)
    m_part = torch.empty(slots, device=query.device, dtype=torch.float32)
    l_part = torch.empty(slots, device=query.device, dtype=torch.float32)
    # With base > 1, num_rows < programs.
    listed = min(programs, num_rows)
    if split_rows is None:
        split_rows = torch.empty(1 + 3 * listed, device=query.device, dtype=torch.int32)
    elif base == 1:
        raise ValueError("the group kernel's rows need base splits")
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
        key.stride(1),
        key.stride(2),
        value.stride(1),
        value.stride(2),
        out.stride(1),
        out.stride(2),
        scale,
        available,
        NUM_SEGMENTS=num_segments,
        BLOCK_S=block_s,
        BY_SEGMENT=by_segment,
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
        BLOCK_N=decode_n,
        HEAD_DIM=D,
        NUM_GROUPS=groups,
        BLOCK_G=triton.next_power_of_2(groups),
        KV_FORMAT=kv_format,
        ROW_WIDTH=row_width,
        GROUP_WORK=group_work,
        num_warps=decode_warps,
        num_stages=decode_stages,
    )
    wrap_triton(_sdpa_varlen_reduce_kernel)[(listed, Hq)](
        o_part,
        m_part,
        l_part,
        out,
        split_rows,
        *(group_parts if group_parts is not None else (o_part, m_part, l_part)),
        out.stride(1),
        out.stride(2),
        HEAD_DIM=D,
        BASE_SPLITS=base,
        BLOCK_B=triton.next_power_of_2(base),
        BLOCK_P=_REDUCE_BLOCK,
        GROUPED=group_parts is not None,
    )


@autotune_launch_param("choice", (0, 1, 2), timing_inputs=_timing_step)
def _launch_group(
    query,
    key,
    value,
    out,
    seq_info,
    scale,
    available,
    is_causal,
    kv_format,
    min_work,
    split_rows,
    tiles,
    *,
    choice,
):
    """Writes the rows of a static step's segments of two or more rows and
    rows times keys of at least ``min_work`` over a full-history layer with
    the group kernel at ``tiles[choice]`` (see ``_group_tiles``): into ``out``
    where a unit takes all of a row's keys, else into the partials it returns,
    which it lists in ``split_rows`` for the decode kernel's reduce to merge
    (see ``_launch_decode``)."""
    _, Hq, T, D = query.shape
    _, _, Hkv, row_width = key.shape
    num_segments = seq_info.shape[0]
    groups = Hq // Hkv
    block_g = triton.next_power_of_2(groups)
    block_m, block_n, num_warps, num_stages, waves = tiles[choice]
    rows = max(1, min(triton.next_power_of_2(T), block_m // block_g))
    programs = triton.cdiv(waves * _sm_count(query.device), Hkv)
    # The items give each program about one chunk, plus at most one per row
    # of a split segment, so their rows' partials take at most this many slots.
    slots = (rows * programs + T, Hq)
    o_part = torch.empty(slots + (D,), device=query.device, dtype=torch.float32)
    m_part = torch.empty(slots, device=query.device, dtype=torch.float32)
    l_part = torch.empty(slots, device=query.device, dtype=torch.float32)
    wrap_triton(_sdpa_varlen_group_kernel)[(programs, Hkv)](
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
        key.stride(1),
        key.stride(2),
        value.stride(1),
        value.stride(2),
        out.stride(1),
        out.stride(2),
        scale,
        available,
        NUM_SEGMENTS=num_segments,
        BLOCK_S=triton.next_power_of_2(num_segments),
        GROUP_WORK=min_work,
        PROGRAMS=programs,
        MIN_BLOCKS=triton.cdiv(_GROUP_MIN_KEYS, block_n),
        MAX_SPLITS=_SPLITK_MAX_SPLITS,
        IS_CAUSAL=is_causal,
        ROWS=rows,
        BLOCK_N=block_n,
        HEAD_DIM=D,
        NUM_GROUPS=groups,
        BLOCK_G=block_g,
        KV_FORMAT=kv_format,
        ROW_WIDTH=row_width,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return o_part, m_part, l_part


def _decode_splits(query, key, window, num_rows, decode_n):
    """The decode kernel's programs per KV head and base splits per row.

    Each decode row takes the base share of the splits that fill two waves of
    `programs` per KV head, each over at most _DECODE_BASE_KEYS keys: all a
    uniform step needs. A longer row is split on the device by its length (a
    long context beside short ones), into at most about `programs` items whose
    partials fill at most two waves."""
    rows, _, Hkv, _ = key.shape
    programs = triton.cdiv(_DECODE_WAVES * _sm_count(query.device), Hkv)
    # A windowed row sees its window plus, at most, a draft block.
    keys = min(rows, window + _DECODE_MAX_QUERY) if window else rows
    base = max(
        1,
        min(
            triton.cdiv(programs, num_rows),
            triton.cdiv(keys, decode_n),
            _SPLITK_MAX_SPLITS,
        ),
    )
    return programs, base


def _check_declared_kv_rows(key, value):
    # Validate the declared layout, not the device-side physical pitch.
    if any(
        s.ndim == 4 and s.stride(0) != s.shape[1] * s.stride(1) for s in (key, value)
    ):
        raise ValueError("runtime-pitch KV needs packed rows without padding")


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
    kv_format: int = KV_FORMAT_BF16,
) -> torch.Tensor:
    """Attend each segment of ``query`` to its own sequence's K/V.

    Args:
        query: ``[1, H_q, T, D]`` bfloat16, the step's queries in packed order.
        key, value: ``[rows, columns, H_kv, D]`` bfloat16 storage; one column per
            sequence. Or, for q4_gs32_zpf16 ``kv_format``, its packed rows
            ``[rows, columns, H_kv, D/2 + D/8]``, contiguous past the column
            dim. The declared layout must have packed rows with contiguous
            column and head lanes. The physical row pitch is ``seq_info``'s
            field 4 times the column stride, not ``key.stride(0)``.
        seq_info: ``Int32[S, 5]`` on the query's device, ``(q_start, q_len,
            col, kv_end, physical_columns)`` per segment; see the module
            docstring.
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
        kv_format: the storage's format id (``quant_kv.KV_FORMATS``).
    Returns:
        ``[1, H_q, T, D]``; rows no segment covers are zero.
    """
    if query.dim() != 4 or key.dim() != 4 or value.dim() != 4:
        raise ValueError("query, key, and value must be rank 4")
    if query.shape[0] != 1:
        raise ValueError("query must have shape [1, H_q, T, D]")
    if key.shape != value.shape:
        raise ValueError("key and value must have the same shape")
    fmt = kv_format_spec(kv_format)
    _, Hq, T, D = query.shape
    rows, _, Hkv, Dkv = key.shape
    row_width = fmt.row_width(D)
    if Dkv != row_width:
        raise ValueError(
            f"key and value must hold {row_width} elements per head for "
            f"kv_format {kv_format} ({fmt.name}) and the query's head dimension {D}"
        )
    if (
        query.dtype != torch.bfloat16
        or key.dtype != fmt.storage_dtype
        or value.dtype != key.dtype
    ):
        raise ValueError(
            f"query must be bfloat16, and key and value {fmt.storage_dtype} for "
            f"{fmt.name} storage"
        )
    if (
        query.device.type != "cuda"
        or key.device != query.device
        or value.device != query.device
    ):
        raise ValueError("query, key, and value must be on the same CUDA device")
    if Hkv == 0 or Hq % Hkv != 0:
        raise ValueError(f"H_q={Hq} is not a multiple of H_kv={Hkv}")
    min_d = fmt.min_head_dim
    if D < min_d or D > 256 or D & (D - 1):
        raise ValueError(f"head dimension must be a power of two in [{min_d}, 256]")
    if query.stride(-1) != 1 or key.stride(-1) != 1 or value.stride(-1) != 1:
        raise ValueError("sdpa_varlen needs a contiguous head dimension")
    # Packed rows are read with a constant head stride, and their scale and
    # offset pairs as 4-byte words.
    if kv_format != KV_FORMAT_BF16 and any(
        s.stride(2) != Dkv
        or s.stride(0) % 4
        or s.stride(1) % 4
        or s.storage_offset() % 4
        for s in (key, value)
    ):
        raise ValueError(
            f"{fmt.name} storage must be contiguous past the column dim and "
            "4-byte aligned"
        )
    # The kernels read a row at the physical columns seq_info holds times the
    # column stride, which is the row's extent only if it is whole columns of
    # whole heads.
    if any(s.stride(2) != Dkv or s.stride(1) != Hkv * Dkv for s in (key, value)):
        raise ValueError("runtime-pitch KV needs contiguous column and head lanes")
    _check_declared_kv_rows(key, value)
    if seq_info.dtype != torch.int32 or seq_info.dim() != 2 or seq_info.shape[1] != 5:
        raise ValueError("seq_info must be Int32[S, 5]")
    if seq_info.device != query.device or not seq_info.is_contiguous():
        raise ValueError("seq_info must be contiguous on the query device")
    if context_window and is_causal:
        raise ValueError("context_window requires non-causal attention")
    if symmetric_window and (is_causal or context_window):
        raise ValueError("symmetric_window requires non-causal per-query attention")
    num_segments = seq_info.shape[0]
    if num_segments == 0 or (isinstance(T, int) and T == 0):
        return torch.zeros_like(query)
    available = rows if rows_available < 0 else min(rows_available, rows)
    mask = (is_causal, context_window, symmetric_window, window, ring)
    # Branching on a symbolic T would guard (and AOTI then pin) the exported
    # range, so a dynamic step takes the generic path, valid for any T.
    by_segment = not (isinstance(T, int) and T <= _DECODE_MAX_QUERY)
    if by_segment:
        # Several launches read the query. Inductor copies an input it has
        # not materialized once per launch, so pin it to one buffer.
        query = query.as_strided(query.shape, query.stride(), query.storage_offset())
        # Uncovered rows stay zero.
        out = torch.zeros_like(query)
        # A full-history q4_gs32_zpf16 layer runs its scratch segment (see the module
        # docstring) as BF16 over the scratch, then the other segments.
        passes = [(0, key, value, kv_format)]
        scratch_rows = 0
        if kv_format == KV_FORMAT_Q4_GS32_ZPF16 and not window and not ring:
            scratch_rows = min(available, _SCRATCH_BYTES // (4 * Hkv * D))
        if scratch_rows > 0:
            k_scratch, v_scratch = (
                torch.empty(
                    scratch_rows, Hkv, D, device=query.device, dtype=torch.bfloat16
                )
                for _ in range(2)
            )
            # Two waves of programs, as the decode kernel's.
            wrap_triton(_sdpa_varlen_scratch_kernel)[
                (triton.cdiv(_DECODE_WAVES * _sm_count(query.device), Hkv), Hkv)
            ](
                key,
                value,
                k_scratch,
                v_scratch,
                seq_info,
                key.stride(1),
                value.stride(1),
                available,
                NUM_SEGMENTS=num_segments,
                BLOCK_S=triton.next_power_of_2(num_segments),
                SCRATCH_ROWS=scratch_rows,
                BLOCK_N=_SCRATCH_BLOCK_N,
                HEAD_DIM=D,
                KV_FORMAT=kv_format,
                ROW_WIDTH=row_width,
                num_warps=4,
            )
            # Every column reads the one scratch.
            k_scratch, v_scratch = (
                x[:, None].expand(scratch_rows, key.shape[1], Hkv, D)
                for x in (k_scratch, v_scratch)
            )
            passes = [
                (1, k_scratch, v_scratch, KV_FORMAT_BF16),
                (2, key, value, kv_format),
            ]
        for mode, k, v, tile_format in passes:
            tiles = _generic_tiles(tile_format, D, mode == 1)
            args = (query, k, v, out, seq_info, scale, available, *mask)
            args += (tile_format, mode, scratch_rows, tiles)
            if len(tiles) > 1:
                _launch_generic(*args)
            else:
                _launch_generic(*args, choice=0)
        # The decode kernel then takes the single-row segments (decodes
        # batched with a prompt).
    else:
        # Every token is a decode row; the decode kernel zeroes uncovered ones.
        out = torch.empty_like(query)
    tiles = _decode_tiles(kv_format, D)
    step = (query, key, value, out, seq_info, scale, available)
    tail = (kv_format, by_segment, tiles)
    group_tiles = _group_tiles(kv_format, D)
    if (
        not by_segment
        and T > 1
        and kv_format == KV_FORMAT_Q4_GS32_ZPF16
        and not window
        and not ring
        and all(_decode_splits(query, key, window, T, n)[1] > 1 for n, _, _ in tiles)
        and all(triton.next_power_of_2(Hq // Hkv) <= m for m, *_ in group_tiles)
    ):
        # A static step decodes each row on its own, which would decode the
        # key tiles of a segment of several rows (a verify step's draft block)
        # once per row. Over a full-history q4_gs32_zpf16 layer, such a
        # segment with enough rows times keys takes the group kernel instead,
        # which decodes each key tile once for all its rows and query heads;
        # the decode kernel takes the other rows and merges its splits. Its
        # rows are listed at fixed entries, so each needs base splits: a step
        # of more rows than the decode kernel has programs runs as before.
        split_rows = torch.empty(1 + 3 * T, device=query.device, dtype=torch.int32)
        args = (query, key, value, out, seq_info, scale, available, is_causal)
        args += (kv_format, _GROUP_MIN_WORK, split_rows, group_tiles)
        if len(group_tiles) > 1:
            parts = _launch_group(*args)
        else:
            parts = _launch_group(*args, choice=0)
        tail += (_GROUP_MIN_WORK, parts, split_rows)
    if len(tiles) > 1 and not by_segment:
        _launch_decode(*step, *mask, *tail)
    else:
        _launch_decode(*step, *mask, *tail, choice=0)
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
    kv_format=KV_FORMAT_BF16,
):
    _check_declared_kv_rows(key, value)
    return torch.empty_like(query)
