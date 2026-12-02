# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""triton::sdpa_varlen over paged KV storage.

Every case builds one logical history per sequence and stores it twice: in
pages of a shared pool, assigned in random order through a page table, and in
the batched-sequence column layout. The paged result is checked against a
float32 reference over logical positions and against the column layout: equal
bit for bit for full-history (global) attention at the same split count, and
no less accurate than the column layout for a sliding window over a ring of
table entries. Pool rows a query must not read hold NaN, so reading one shows
up in the output.
"""

import math
import unittest

import torch

from executorch.backends.cuda.triton.kernels.sdpa_varlen import (
    _num_splits,
    PAGE_SIZE,
    paged_sweep_extent,
    sdpa_varlen,
)

PAGE = PAGE_SIZE


def _logical(slots, positions, hkv, d, gen):
    return {
        s: (
            torch.randn(positions, hkv, d, generator=gen, device="cuda").bfloat16(),
            torch.randn(positions, hkv, d, generator=gen, device="cuda").bfloat16(),
        )
        for s in slots
    }


def _needed_pages(q_len, kv_end, window, context_window=False):
    if not window:
        first = 0
    elif context_window:
        # Every query of the segment reads the window below its first row.
        first = max(kv_end - q_len - window, 0)
    else:
        first = max(kv_end - q_len - window + 1, 0)
    return first, range(first // PAGE, (kv_end - 1) // PAGE + 1)


def _paged(
    hist, segments, max_seqs, table_cols, window, page_wrap, gen, context_window=False
):
    """Pool, page table and seq_info for ``segments`` of (slot, q_len, kv_end).

    Each live logical page gets a distinct pool page in random order; page 0 is
    scratch. Only positions a query may read hold data: the rest of the pool
    (scratch page, slots past ``kv_end``, positions below the window inside a
    page) holds NaN.
    """
    _, hkv, d = next(iter(hist.values()))[0].shape
    spans = {}
    for slot, q_len, kv_end in segments:
        first, _ = _needed_pages(q_len, kv_end, window, context_window)
        lo, hi = spans.get(slot, (first, kv_end))
        spans[slot] = (min(lo, first), max(hi, kv_end))
    wanted = [
        (slot, first, kv_end, range(first // PAGE, (kv_end - 1) // PAGE + 1))
        for slot, (first, kv_end) in spans.items()
    ]
    count = sum(len(p) for *_, p in wanted)
    perm = torch.randperm(count, generator=torch.Generator().manual_seed(count)) + 1
    pool_pages = count + 1 + 3  # a few pages nobody maps
    k_pool = torch.full(
        (pool_pages * PAGE, hkv, d), float("nan"), device="cuda", dtype=torch.bfloat16
    )
    v_pool = torch.full_like(k_pool, float("nan"))
    table = torch.zeros(max_seqs + 1, table_cols, dtype=torch.int32)
    used = 0
    for slot, first, kv_end, pages in wanted:
        k_log, v_log = hist[slot]
        for lp in pages:
            page = int(perm[used])
            used += 1
            entry = lp % table_cols if page_wrap else lp
            assert table[slot, entry] == 0, "a step's live entries never alias"
            table[slot, entry] = page
            lo, hi = max(lp * PAGE, first), min(lp * PAGE + PAGE, kv_end)
            rows = page * PAGE + torch.arange(lo, hi) % PAGE
            k_pool[rows] = k_log[lo:hi]
            v_pool[rows] = v_log[lo:hi]
    return k_pool, v_pool, table.cuda()


def _column(hist, segments, rows, cols, ring):
    _, hkv, d = next(iter(hist.values()))[0].shape
    k = torch.zeros(rows, cols, hkv, d, device="cuda", dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    for slot, _, kv_end in segments:
        k_log, v_log = hist[slot]
        lo = max(kv_end - rows, 0) if ring else 0
        positions = torch.arange(lo, kv_end, device="cuda")
        r = positions % rows if ring else positions
        k[r, slot] = k_log[lo:kv_end]
        v[r, slot] = v_log[lo:kv_end]
    return k, v


def _info(segments, max_segments, last_field, padding_slot):
    rows, start = [], 0
    for slot, q_len, kv_end in segments:
        rows.append((start, q_len, slot, kv_end, last_field))
        start += q_len
    rows += [(0, 0, padding_slot, 0, last_field)] * (max_segments - len(rows))
    return torch.tensor(rows, dtype=torch.int32, device="cuda")


def _reference(
    q,
    hist,
    segments,
    scale,
    causal,
    window,
    context_window=False,
    symmetric_window=False,
):
    out = torch.zeros_like(q, dtype=torch.float32)
    hq = q.shape[1]
    start = 0
    for slot, q_len, kv_end in segments:
        k_log, v_log = hist[slot]
        groups = hq // k_log.shape[1]
        k = k_log[:kv_end].float().repeat_interleave(groups, 1).transpose(0, 1)
        v = v_log[:kv_end].float().repeat_interleave(groups, 1).transpose(0, 1)
        qs = q[0, :, start : start + q_len].float()
        scores = qs @ k.transpose(1, 2) * scale
        kpos = torch.arange(kv_end, device="cuda")
        qpos = torch.arange(kv_end - q_len, kv_end, device="cuda")
        visible = torch.ones(q_len, kv_end, dtype=torch.bool, device="cuda")
        if causal:
            visible &= kpos[None, :] <= qpos[:, None]
        if window and context_window:
            visible &= kpos[None, :] >= kv_end - q_len - window
        elif window:
            visible &= kpos[None, :] > qpos[:, None] - window
            if symmetric_window:
                visible &= kpos[None, :] < qpos[:, None] + window
        scores = scores.masked_fill(~visible, float("-inf"))
        out[0, :, start : start + q_len] = torch.softmax(scores, -1) @ v
        start += q_len
    return out


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class PagedSdpaVarlenTest(unittest.TestCase):
    MAX_SEQS = 6

    def _case(
        self,
        segments,
        *,
        hq=8,
        hkv=2,
        d=64,
        window=0,
        causal=True,
        max_write=256,
        capacity=2048,
        t=None,
        seed=0,
        context_window=False,
        symmetric_window=False,
    ):
        """Paged vs reference vs column; returns (paged, column, reference)."""
        modes = {
            "context_window": context_window,
            "symmetric_window": symmetric_window,
        }
        gen = torch.Generator(device="cuda").manual_seed(seed)
        max_segments = 2 * self.MAX_SEQS
        page_wrap = window > 0
        if page_wrap:
            ring_rows = window + max_write - 1
            table_cols = math.ceil(ring_rows / PAGE) + 1
        else:
            table_cols = math.ceil(capacity / PAGE)
        hist = _logical(
            {s for s, _, _ in segments}, max(e for *_, e in segments), hkv, d, gen
        )
        t = t or sum(q for _, q, _ in segments)
        q = torch.randn(1, hq, t, d, generator=gen, device="cuda").bfloat16()
        scale = d**-0.5
        k_pool, v_pool, table = _paged(
            hist,
            segments,
            self.MAX_SEQS,
            table_cols,
            window,
            page_wrap,
            gen,
            context_window,
        )
        info_p = _info(segments, max_segments, 0, self.MAX_SEQS)
        got = sdpa_varlen(
            q,
            k_pool,
            v_pool,
            info_p,
            scale,
            causal,
            window,
            page_table=table,
            page_wrap=page_wrap,
            **modes,
        )
        cols = self.MAX_SEQS + 1
        if page_wrap:
            rows, ring = ring_rows, ring_rows
        else:
            # The column layout's split count comes from its rows; match it.
            rows, ring = table_cols * PAGE, 0
        k_col, v_col = _column(hist, segments, rows, cols, ring)
        info_c = _info(segments, max_segments, cols, self.MAX_SEQS)
        column = sdpa_varlen(
            q, k_col, v_col, info_c, scale, causal, window, ring, **modes
        )
        want = _reference(q, hist, segments, scale, causal, window, **modes)
        self.assertTrue(torch.isfinite(got).all())
        covered = torch.zeros(t, dtype=torch.bool)
        start = 0
        for _, q_len, _ in segments:
            covered[start : start + q_len] = True
            start += q_len
        self.assertTrue((got[0, :, ~covered] == 0).all())
        torch.testing.assert_close(got.float(), want, atol=2e-2, rtol=2e-2)
        if not page_wrap:
            # Same keys in the same order and tiles: bit for bit.
            self.assertTrue(torch.equal(got, column))
        else:
            err = (got.float() - want).abs()
            col_err = (column.float() - want).abs()
            self.assertLessEqual(err.mean().item(), col_err.mean().item() * 1.05)
            # Within bf16 rounding of the reference plus one ulp of the output.
            bound = (want.bfloat16().float() - want).abs().max().item()
            self.assertLessEqual(err.max().item(), 2 * bound + 2**-8)
        return got, column, want

    def test_decode_global(self):
        for kv in (1, 63, 64, 65, 200, 1500):
            self._case([(3, 1, kv), (0, 1, 37), (5, 1, 2048), (1, 1, 129)])

    def test_decode_single_long_sequence_splits(self):
        # One sequence: the few-program split cap applies.
        self.assertGreater(_num_splits(1, 8192, 2), 16)
        self._case([(2, 1, 8000)], capacity=8192)

    def test_generic_global_and_mixed_prefill_decode(self):
        self._case([(0, 100, 150), (4, 1, 300), (1, 30, 30), (2, 1, 1024)])
        self._case([(5, 97, 97)])

    def test_production_head_geometry(self):
        self._case(
            [(0, 1, 600), (1, 1, 900), (2, 1, 2047), (3, 1, 33)],
            hq=32,
            hkv=2,
            d=128,
        )
        self._case(
            [(0, 1, 2300), (1, 1, 4000), (2, 1, 64)],
            hq=32,
            hkv=2,
            d=128,
            window=1024,
            capacity=8192,
        )

    def test_wide_heads_and_many_kv_heads(self):
        # D=256 over one long sequence (32 splits, two stages on H100, where
        # three do not fit), windowed D=256, and eight KV heads at T=4 (16
        # splits, 512 programs: two stages).
        self._case([(0, 1, 6000)], hq=16, hkv=1, d=256, capacity=8192)
        self._case(
            [(0, 1, 2500), (4, 1, 700)],
            hq=32,
            hkv=2,
            d=256,
            window=1024,
            capacity=4096,
        )
        self.assertEqual(_num_splits(4, 4096, 8), 16)
        self._case(
            [(0, 1, 3000), (1, 1, 900), (2, 1, 64), (3, 1, 4000)],
            hq=64,
            hkv=8,
            d=128,
            capacity=4096,
        )

    def test_ring_wraps_the_table(self):
        # Positions far past the table's entries * PAGE: logical page l lives
        # at entry l % P, so live entries wrap around the row.
        window, max_write = 256, 64
        cols = math.ceil((window + max_write - 1) / PAGE) + 1
        far = 5 * cols * PAGE + 37
        for segs in (
            [(0, 1, far), (3, 1, far + 63), (4, 1, 300)],
            [(1, 4, far + 1), (2, 1, far + 64)],
            [(0, 40, far), (5, 1, 12)],
        ):
            self._case(segs, window=window, max_write=max_write)

    def test_sliding_window_starts_mid_page(self):
        for window in (1, 16, 100, 128):
            self._case(
                [(0, 64, 200), (3, 1, 300), (2, 1, 1000)],
                window=window,
                max_write=64,
            )

    def test_padding_segments_and_uncovered_rows(self):
        # T wider than the step: trailing rows no segment covers stay zero.
        self._case([(0, 3, 90), (2, 2, 7)], t=8)
        self._case([(0, 1, 90), (2, 2, 7)], t=4)
        self._case([(1, 1, 500)], t=3, window=128, max_write=64)

    def test_non_causal(self):
        self._case([(0, 3, 130), (1, 1, 4000)], causal=False, capacity=4096)
        self._case([(0, 9, 130), (1, 1, 1000)], causal=False)

    def test_dflash_symmetric_window(self):
        # Draft block queries (q_len = block) over each owner's history: one
        # page-aligned block, one mid-page, and one past the table's wrap.
        draft = {"causal": False, "symmetric_window": True, "max_write": 96}
        for window in (128, 200):
            self._case(
                [(0, 16, 300), (2, 16, 1000), (3, 16, 70)], window=window, **draft
            )
        self._case([(1, 16, 5000), (4, 16, 129)], window=128, **draft)
        # Flat draft layers: full non-causal attention over the history.
        self._case([(0, 16, 300), (2, 16, 1000)], window=0, **draft)

    def test_dflash_context_window(self):
        draft = {"causal": False, "context_window": True, "max_write": 96}
        for window in (128, 200):
            self._case(
                [(0, 16, 300), (2, 16, 1000), (3, 16, 70)], window=window, **draft
            )
        self._case([(1, 16, 5000), (4, 16, 128)], window=128, **draft)

    def test_dflash_draft_muse_geometry(self):
        # The Muse Glimmer DFlash2 draft's heads over a 2048-token window.
        for mode in ("symmetric_window", "context_window"):
            self._case(
                [(0, 16, 2100), (1, 16, 9000), (2, 16, 40), (3, 16, 4096)],
                hq=32,
                hkv=2,
                d=128,
                window=2048,
                causal=False,
                max_write=192,
                **{mode: True},
            )

    def test_one_owner_split_across_segments(self):
        # Two runs of one sequence's rows in one step.
        self._case([(2, 4, 44), (1, 3, 10), (2, 5, 49)])

    def test_scratch_padding_row_is_never_read(self):
        # Padding segment rows name the padding sequence (all scratch) and
        # carry q_len 0; the scratch page is NaN in every case above.
        got, _, _ = self._case([(0, 1, 100)], t=2)
        self.assertTrue((got[0, :, 1] == 0).all())

    def test_split_count_follows_the_table(self):
        self.assertEqual(paged_sweep_extent(32, 0, 1), 32 * PAGE)
        self.assertEqual(paged_sweep_extent(97, 2048, 1), 2048 + PAGE - 1)
        self.assertEqual(paged_sweep_extent(4, 2048, 1), 4 * PAGE)
        # Few-program decode splits up to 128 programs; four tokens keep the
        # fixed cap of 16.
        # Small generic-kernel steps split too, up to 128 programs per row
        # block; wide ones do not.
        self.assertEqual(_num_splits(8, 1 << 17, 2), 8)
        self.assertEqual(_num_splits(16, 1 << 17, 2), 4)
        self.assertEqual(_num_splits(64, 1 << 17, 2), 1)
        self.assertEqual(_num_splits(65, 1 << 17, 2), 1)
        self.assertEqual(_num_splits(8, 1 << 17), 1)
        self.assertEqual(_num_splits(4, 1 << 17, 2), 16)
        self.assertEqual(_num_splits(2, 1 << 17, 2), 32)
        self.assertEqual(_num_splits(1, 1 << 17, 2), 64)
        self.assertEqual(_num_splits(1, 1024, 2), 4)
        self.assertEqual(_num_splits(1, 1 << 17), 16)

    def test_graph_replay_reads_new_tables(self):
        gen = torch.Generator(device="cuda").manual_seed(7)
        hq, hkv, d, cols = 8, 2, 64, 16
        hist = _logical(range(4), cols * PAGE, hkv, d, gen)
        q = torch.randn(1, hq, 4, d, generator=gen, device="cuda").bfloat16()
        first = [(0, 1, 100), (1, 1, 600), (2, 1, 900), (3, 1, 1000)]
        second = [(3, 1, 1024), (2, 1, 17), (1, 1, 700), (0, 1, 64)]
        pools = []
        for segs in (first, second):
            pools.append(_paged(hist, segs, self.MAX_SEQS, cols, 0, False, gen))
        # One pool large enough for both steps' pages, refilled per step.
        rows = max(p[0].shape[0] for p in pools)
        k_pool = torch.empty(rows, hkv, d, device="cuda", dtype=torch.bfloat16)
        v_pool = torch.empty_like(k_pool)
        table = torch.zeros_like(pools[0][2])
        info = _info(first, 2 * self.MAX_SEQS, 0, self.MAX_SEQS)

        def load(i, segs):
            k_pool.fill_(float("nan"))
            v_pool.fill_(float("nan"))
            k_pool[: pools[i][0].shape[0]] = pools[i][0]
            v_pool[: pools[i][1].shape[0]] = pools[i][1]
            table.copy_(pools[i][2])
            info.copy_(_info(segs, 2 * self.MAX_SEQS, 0, self.MAX_SEQS))

        load(0, first)
        sdpa_varlen(q, k_pool, v_pool, info, 0.125, page_table=table)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = sdpa_varlen(q, k_pool, v_pool, info, 0.125, page_table=table)
        for i, segs in enumerate((first, second)):
            load(i, segs)
            graph.replay()
            want = _reference(q, hist, segs, 0.125, True, 0)
            torch.testing.assert_close(out.float(), want, atol=2e-2, rtol=2e-2)

    def test_torch_compile(self):
        gen = torch.Generator(device="cuda").manual_seed(8)
        segs = [(0, 1, 300), (1, 3, 500)]
        hist = _logical(range(2), 512, 2, 64, gen)
        k_pool, v_pool, table = _paged(hist, segs, self.MAX_SEQS, 8, 256, True, gen)
        info = _info(segs, 2 * self.MAX_SEQS, 0, self.MAX_SEQS)
        q = torch.randn(1, 8, 4, 64, generator=gen, device="cuda").bfloat16()

        def fn(q, k, v, info, table):
            return sdpa_varlen(
                q, k, v, info, 0.125, True, 256, page_table=table, page_wrap=True
            )

        got = torch.compile(fn, fullgraph=True)(q, k_pool, v_pool, info, table)
        want = _reference(q, hist, segs, 0.125, True, 256)
        torch.testing.assert_close(got.float(), want, atol=2e-2, rtol=2e-2)

    def test_kernels_only_read_seq_info_and_page_table(self):
        # AOTI clones a user Triton kernel's argument when its analysis finds
        # the kernel may write it; seq_info and the page tables are
        # runtime-owned constants that must stay in place.
        from torch._higher_order_ops import triton_kernel_wrap

        def mutated_names(kernel, kwargs):
            if hasattr(triton_kernel_wrap, "identify_mutated_tensors"):
                return set(
                    triton_kernel_wrap.identify_mutated_tensors(kernel, kwargs, None)
                )
            accesses = triton_kernel_wrap.identify_accessed_tensors(kernel, kwargs, {})
            return {dep.name for dep in accesses.read_writes.writes}

        from executorch.backends.cuda.triton.kernels import sdpa_varlen as module

        seen = []
        original = module.wrap_triton

        def spy(kernel):
            wrapped = original(kernel)

            class _Grid:
                def __getitem__(self, grid):
                    launch = wrapped[grid]

                    def call(*args, **kwargs):
                        names = kernel.arg_names
                        bound = dict(zip(names, args))
                        bound.update(kwargs)
                        seen.append((kernel, bound))
                        return launch(*args, **kwargs)

                    return call

            return _Grid()

        gen = torch.Generator(device="cuda").manual_seed(9)
        segs = [(0, 1, 300), (1, 1, 900)]
        hist = _logical(range(2), 1024, 2, 64, gen)
        k_pool, v_pool, table = _paged(hist, segs, self.MAX_SEQS, 16, 0, False, gen)
        info = _info(segs, 2 * self.MAX_SEQS, 0, self.MAX_SEQS)
        for t in (2, 8):
            q = torch.randn(1, 8, t, 64, generator=gen, device="cuda").bfloat16()
            module.wrap_triton = spy
            try:
                sdpa_varlen(q, k_pool, v_pool, info, 0.125, page_table=table)
            finally:
                module.wrap_triton = original
        attention = [
            (kernel, bound)
            for kernel, bound in seen
            if kernel.fn.__name__ != "_sdpa_varlen_reduce_kernel"
        ]
        self.assertEqual(len(attention), 2)
        for kernel, bound in attention:
            tensors = {k: v for k, v in bound.items() if isinstance(v, torch.Tensor)}
            constexprs = {
                k: v for k, v in bound.items() if not isinstance(v, torch.Tensor)
            }
            mutated = mutated_names(kernel, {**tensors, **constexprs})
            # Only outputs: the analysis neither gave up (which reports every
            # argument) nor found a write to an input.
            self.assertTrue(mutated)
            self.assertLessEqual(
                mutated, {"O_ptr", "O_part_ptr", "M_part_ptr", "L_part_ptr"}
            )

    def test_rejects_unsupported_paged_inputs(self):
        q = torch.randn(1, 8, 1, 64, device="cuda", dtype=torch.bfloat16)
        pool = torch.zeros(4 * PAGE, 2, 64, device="cuda", dtype=torch.bfloat16)
        info = torch.tensor([[0, 1, 0, 10, 0]], dtype=torch.int32, device="cuda")
        table = torch.ones(2, 4, dtype=torch.int32, device="cuda")
        with self.assertRaisesRegex(ValueError, "rank 3 with a page table"):
            sdpa_varlen(q, pool[None], pool[None], info, 0.125, page_table=table)
        with self.assertRaisesRegex(ValueError, "page_table must be Int32"):
            sdpa_varlen(q, pool, pool, info, 0.125, page_table=table.long())
        with self.assertRaisesRegex(ValueError, "not rows"):
            sdpa_varlen(q, pool, pool, info, 0.125, True, 64, 96, page_table=table)
        with self.assertRaisesRegex(ValueError, "page_wrap needs a sliding window"):
            sdpa_varlen(q, pool, pool, info, 0.125, page_table=table, page_wrap=True)
        with self.assertRaisesRegex(ValueError, "multiple of"):
            sdpa_varlen(q, pool[:65], pool[:65], info, 0.125, page_table=table)
        # The DFlash draft modes need non-causal attention, paged or not.
        for draft in ({"context_window": True}, {"symmetric_window": True}):
            with self.assertRaisesRegex(ValueError, "requires non-causal"):
                sdpa_varlen(
                    q, pool, pool, info, 0.125, True, 64, page_table=table, **draft
                )
        column = torch.zeros(64, 2, 2, 64, device="cuda", dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "page_wrap needs a page_table"):
            sdpa_varlen(q, column, column, info, 0.125, True, 64, page_wrap=True)


if __name__ == "__main__":
    unittest.main()
