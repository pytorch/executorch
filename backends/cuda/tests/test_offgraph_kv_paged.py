# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The paged off-graph KV layout on CUDA, against the neutral op.

The lowered decomposition reads batched-sequence's step buffers (``seq_cols``,
``seq_info``) and one page table per window group; ``_PagedRuntime`` plays the
runtime cache: it maps pages from a shuffled free list before each step and,
for the sliding-window group, releases pages that fall out of every future
window after it. The oracle is the batched-sequence reference cache, so the
paged layout must agree with the same per-sequence histories.
"""

import json
import random
import unittest

import torch

from executorch.backends.cuda.cuda_backend import CudaBackend
from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
from executorch.backends.cuda.passes.lower_offgraph_kv import (
    batched_sequence_max_segments,
    CheckOffGraphKVStepWidthPass,
    DEFAULT_ROLLBACK_MARGIN,
    LowerOffGraphKVPass,
    OFFGRAPH_KV_COMPILE_SPEC,
    OFFGRAPH_KV_FQN_PREFIX,
    OFFGRAPH_KV_PAGE_TABLE_GLOBAL_FQN,
    OFFGRAPH_KV_PAGE_TABLE_RING_FQN,
    OFFGRAPH_KV_SEQ_COLS_FQN,
    OFFGRAPH_KV_SEQ_INFO_FQN,
    OFFGRAPH_KV_STEP_WIDTH_COMPILE_SPEC,
    paged_global_table_cols,
    paged_ring_pool_pages,
    paged_ring_table_cols,
    paged_slots,
    parse_offgraph_kv_manifest,
)
from executorch.backends.cuda.tests.host_memory_test_utils import (
    IS_LINUX,
    PeakResidentBytes,
)
from executorch.backends.cuda.tests.test_offgraph_kv_batched_sequence import (
    _batch,
    _FlatAndRing,
    _inputs,
    _max_abs_diff,
    _Oracle,
    _STEPS,
    _UpdateAndAttend,
    HEAD_DIM,
    N_KV_HEADS,
)
from executorch.backends.cuda.triton.kernels.sdpa_varlen import PAGE_SIZE
from executorch.exir import EdgeCompileConfig, to_edge, to_edge_transform_and_lower
from executorch.exir.backend.compile_spec_schema import CompileSpec
from executorch.exir.dialects._ops import ops as exir_ops

PAGE = PAGE_SIZE


class _PagedRuntime:
    """One window group's page pool and page table, as the runtime keeps it."""

    def __init__(self, max_seqs, max_pages, cols, window=0, seed=0):
        self.cols = cols
        self.window = window
        self.free = list(range(1, max_pages))  # page 0 is scratch
        random.Random(seed).shuffle(self.free)
        self.table = torch.zeros(max_seqs + 1, cols, dtype=torch.int32)
        self.pages = {}  # (slot, logical page) -> pool page
        self.peak_per_slot = 0  # most pages one slot held at once

    def _entry(self, lp):
        return lp % self.cols if self.window else lp

    def map(self, slot, first_query, kv_end):
        first = max(first_query - self.window + 1, 0) if self.window else 0
        for lp in range(first // PAGE, (kv_end - 1) // PAGE + 1):
            if (slot, lp) not in self.pages:
                page = self.free.pop()
                self.pages[slot, lp] = page
                entry = self._entry(lp)
                assert self.table[slot, entry] == 0, "live entries alias"
                self.table[slot, entry] = page
        held = sum(1 for s, _ in self.pages if s == slot)
        self.peak_per_slot = max(self.peak_per_slot, held)

    def release(self, slot, kv_end):
        """Free the pages no future query of ``slot`` reads (ring only)."""
        if not self.window:
            return
        horizon = kv_end - self.window + 1
        for (s, lp), page in list(self.pages.items()):
            if s == slot and (lp + 1) * PAGE <= horizon:
                del self.pages[s, lp]
                self.table[slot, self._entry(lp)] = 0
                self.free.append(page)


def _paged_plan(seq_ids, position, slots, width, max_segments, padding_slot):
    seq_cols = [slots[s] for s in seq_ids] + [padding_slot] * (width - len(seq_ids))
    info, start = [], 0
    positions = position.tolist()
    runs = []
    while start < len(seq_ids):
        end = start
        while end < len(seq_ids) and seq_ids[end] == seq_ids[start]:
            end += 1
        info.append(
            (start, end - start, slots[seq_ids[start]], positions[end - 1] + 1, 0)
        )
        runs.append((seq_ids[start], positions[start], positions[end - 1] + 1))
        start = end
    info += [(0, 0, padding_slot, 0, 0)] * (max_segments - len(info))
    return (
        torch.tensor(seq_cols, dtype=torch.long, device="cuda"),
        torch.tensor(info, dtype=torch.int32, device="cuda"),
        runs,
    )


class LowerPagedPassTest(unittest.TestCase):
    CAPACITY = 512
    MAX_WRITE = 8
    MAX_SEQS = 3
    MAX_SEGMENTS = 6
    WINDOW = 4

    @classmethod
    def manifest(cls, **overrides) -> bytes:
        manifest = {
            "version": 1,
            "layout": "paged",
            "maximum_capacity": cls.CAPACITY,
            "max_write": cls.MAX_WRITE,
            "max_seqs": cls.MAX_SEQS,
            "max_segments": cls.MAX_SEGMENTS,
            "layers": [
                {"layer_id": 0, "policy": "flat"},
                {"layer_id": 1, "policy": "ring", "window": cls.WINDOW},
            ],
        }
        manifest.update(overrides)
        return json.dumps(manifest).encode()

    def _lowered(self, manifest: bytes | None = None, module=None, width=None):
        # A dynamic step width runs sdpa_varlen's generic kernel; a static
        # width of at most four rows, its decode kernel.
        q, k, v, position = _inputs(0, width or self.MAX_WRITE)
        t = torch.export.Dim("t", min=1, max=self.MAX_WRITE)
        program = torch.export.export(
            module or _FlatAndRing(),
            (q, k, v, position.reshape(-1, 1)),
            dynamic_shapes=None if width else ({2: t}, {2: t}, {2: t}, {0: t}),
            strict=False,
        )
        edge = to_edge(
            program, compile_config=EdgeCompileConfig(_check_ir_validity=False)
        ).exported_program()
        return LowerOffGraphKVPass(
            parse_offgraph_kv_manifest(manifest or self.manifest())
        )(edge)

    def test_manifest_fills_and_checks_the_derived_sizes(self) -> None:
        parsed = parse_offgraph_kv_manifest(self.manifest())
        pg = paged_global_table_cols(self.CAPACITY)
        pr = paged_ring_table_cols(self.WINDOW, self.MAX_WRITE)
        self.assertEqual(pg, self.CAPACITY // PAGE)
        self.assertEqual(pr, 2)
        # The contract's formulas at Muse Glimmer's geometry.
        self.assertEqual(paged_global_table_cols(131072), 2048)
        self.assertEqual(paged_ring_table_cols(2048, 4096), 97)
        # The ring pool holds every sequence's step span plus its rollback
        # margin: one page by default, 64 more pages at a max_write margin.
        self.assertEqual(DEFAULT_ROLLBACK_MARGIN, PAGE)
        self.assertEqual(paged_ring_pool_pages(64, 97, 64), 64 * 98 + 1)
        self.assertEqual(paged_ring_pool_pages(64, 97, 4096), 64 * 161 + 1)
        self.assertEqual(paged_ring_pool_pages(64, 97, 0), 64 * 97 + 1)
        self.assertEqual(paged_ring_pool_pages(64, 97, 65), 64 * 99 + 1)
        self.assertEqual(parsed["page_size"], PAGE)
        self.assertEqual(parsed["page_table_cols_global"], pg)
        self.assertEqual(parsed["page_table_cols_ring"], pr)
        self.assertEqual(parsed["max_pages_global"], self.MAX_SEQS * pg + 1)
        self.assertEqual(parsed["rollback_margin"], DEFAULT_ROLLBACK_MARGIN)
        self.assertEqual(parsed["max_pages_ring"], self.MAX_SEQS * (pr + 1) + 1)
        self.assertEqual(parsed["ring_window"], self.WINDOW)
        self.assertTrue(parsed["causal"])
        # A stated, consistent manifest parses unchanged; a smaller global
        # pool is fine (overcommitted), a larger ring pool too.
        stated = {k: parsed[k] for k in ("page_size", "page_table_cols_ring")}
        parse_offgraph_kv_manifest(
            self.manifest(**stated, max_pages_global=4, max_pages_ring=100)
        )
        # The largest pool whose rows fit int32.
        parse_offgraph_kv_manifest(self.manifest(max_pages_global=(1 << 25) - 1))
        # Non-causal attention without the draft modes is fine.
        parse_offgraph_kv_manifest(self.manifest(causal=False))
        # The ring extent follows the stated margin.
        for margin, pages in ((0, pr), (64, pr + 1), (65, pr + 2), (200, pr + 4)):
            with self.subTest(margin=margin):
                parsed = parse_offgraph_kv_manifest(
                    self.manifest(rollback_margin=margin)
                )
                self.assertEqual(parsed["rollback_margin"], margin)
                self.assertEqual(parsed["max_pages_ring"], self.MAX_SEQS * pages + 1)
        for bad in (
            {"max_seqs": 0},
            {"max_segments": 5},
            {"page_size": 32},
            {"page_table_cols_global": pg + 1},
            {"page_table_cols_ring": pr - 1},
            {"ring_window": self.WINDOW + 1},
            {"max_pages_ring": 1},
            # One page short of every sequence's window and default margin.
            {"max_pages_ring": self.MAX_SEQS * (pr + 1)},
            {"rollback_margin": 128, "max_pages_ring": self.MAX_SEQS * (pr + 1) + 1},
            {"rollback_margin": -1},
            {"rollback_margin": 1.5},
            {"rollback_margin": True},
            {"max_pages_global": "8"},
            {"max_write": self.CAPACITY + 1},
            {
                "layers": [
                    {"layer_id": 0, "policy": "ring", "window": 4},
                    {"layer_id": 1, "policy": "ring", "window": 8},
                ]
            },
            {
                "layers": [{"layer_id": 0, "policy": "flat"}],
                "max_pages_ring": 9,
            },
            {"layers": [{"layer_id": 0, "policy": "flat"}], "ring_window": 4},
            {"layers": [{"layer_id": 0, "policy": "flat"}], "rollback_margin": 64},
            {"max_pages_global": True},
            # The DFlash draft modes are non-causal.
            {"causal": True, "context_window": True},
            {"causal": True, "symmetric_window": True},
            {"causal": False, "context_window": True, "symmetric_window": True},
            # A context window reads below what a paged sequence retains.
            {"causal": False, "context_window": True},
            # Pool rows and table entries are int32 at run time.
            {"max_pages_global": 1 << 25},
            {"max_pages_ring": 1 << 25},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_offgraph_kv_manifest(self.manifest(**bad))

    def test_dflash_draft_modes_lower_over_pages(self) -> None:
        # A DFlash draft's manifest (non-causal, symmetric window) states the
        # same derived sizes, and every attention reads its pages in that mode.
        plain = parse_offgraph_kv_manifest(self.manifest(causal=False))
        for mode in ("symmetric_window",):
            with self.subTest(mode=mode):
                manifest = self.manifest(causal=False, **{mode: True})
                parsed = parse_offgraph_kv_manifest(manifest)
                for key in ("max_pages_global", "max_pages_ring", "rollback_margin"):
                    self.assertEqual(parsed[key], plain[key])
                graph = self._lowered(manifest).graph_module.graph
                calls = [
                    n
                    for n in graph.nodes
                    if n.op == "call_function" and "sdpa_varlen" in str(n.target)
                ]
                self.assertEqual(len(calls), 2)
                for node in calls:
                    names = [a.name for a in node.target._schema.arguments]
                    args = {**dict(zip(names, node.args)), **node.kwargs}
                    self.assertIs(args[mode], True)
                    self.assertIsNotNone(args["page_table"])
                    self.assertIs(args["is_causal"], False)

    def test_declares_pools_and_step_buffers(self) -> None:
        lowered = self._lowered()
        graph = lowered.graph_module.graph
        target = exir_ops.edge.kvcache.update_and_attend.default
        self.assertFalse(any(n.target == target for n in graph.nodes))
        buffers = {
            n.name: tuple(n.meta["val"].shape)
            for n in graph.nodes
            if n.op == "placeholder" and n.name.startswith(OFFGRAPH_KV_FQN_PREFIX)
        }
        parsed = parse_offgraph_kv_manifest(self.manifest())
        flat = (1, parsed["max_pages_global"] * PAGE, N_KV_HEADS, HEAD_DIM)
        ring = (1, parsed["max_pages_ring"] * PAGE, N_KV_HEADS, HEAD_DIM)
        self.assertEqual(
            buffers,
            {
                f"{OFFGRAPH_KV_FQN_PREFIX}layer_0_k": flat,
                f"{OFFGRAPH_KV_FQN_PREFIX}layer_0_v": flat,
                f"{OFFGRAPH_KV_FQN_PREFIX}layer_1_k": ring,
                f"{OFFGRAPH_KV_FQN_PREFIX}layer_1_v": ring,
                OFFGRAPH_KV_SEQ_COLS_FQN: (self.MAX_WRITE,),
                OFFGRAPH_KV_SEQ_INFO_FQN: (self.MAX_SEGMENTS, 5),
                OFFGRAPH_KV_PAGE_TABLE_GLOBAL_FQN: (
                    self.MAX_SEQS + 1,
                    parsed["page_table_cols_global"],
                ),
                OFFGRAPH_KV_PAGE_TABLE_RING_FQN: (
                    self.MAX_SEQS + 1,
                    parsed["page_table_cols_ring"],
                ),
            },
        )
        dtypes = {
            n.name: n.meta["val"].dtype
            for n in graph.nodes
            if n.op == "placeholder" and "page_table" in n.name
        }
        self.assertEqual(set(dtypes.values()), {torch.int32})
        calls = [
            n for n in graph.nodes if n.target == torch.ops.triton.sdpa_varlen.default
        ]
        self.assertEqual(len(calls), 2)

        def arg(call, name, index, default):
            return call.kwargs.get(
                name, call.args[index] if len(call.args) > index else default
            )

        wraps = sorted(bool(arg(c, "page_wrap", 12, False)) for c in calls)
        self.assertEqual(wraps, [False, True])
        for call in calls:
            self.assertIn("page_table", arg(call, "page_table", 11, None).name)
            self.assertEqual(arg(call, "ring", 7, 0), 0)

    def test_flat_only_program_declares_no_ring_table(self) -> None:
        manifest = self.manifest(layers=[{"layer_id": 0, "policy": "flat"}])
        lowered = self._lowered(manifest, _UpdateAndAttend())
        names = {
            n.name for n in lowered.graph_module.graph.nodes if n.op == "placeholder"
        }
        self.assertIn(OFFGRAPH_KV_PAGE_TABLE_GLOBAL_FQN, names)
        self.assertNotIn(OFFGRAPH_KV_PAGE_TABLE_RING_FQN, names)

    def test_slots(self) -> None:
        table = torch.tensor([[5, 7, 9], [2, 0, 4], [0, 0, 0]], dtype=torch.int32)
        position = torch.tensor([0, 63, 64, 130, 200, 5])
        seq = torch.tensor([0, 0, 0, 0, 1, 2])
        # Global: entry = page; a position past the row (seq 1's page 3)
        # writes the scratch page, never a real one; the padding row is
        # scratch.
        got = paged_slots(position, seq, table, False)
        want = [5 * 64, 5 * 64 + 63, 7 * 64, 9 * 64 + 2, 8, 5]
        self.assertEqual(got.tolist(), want)
        # Ring: entry = page % cols.
        got = paged_slots(position, seq, table, True)
        want[4] = 2 * 64 + 8  # page 3 -> entry 0
        self.assertEqual(got.tolist(), want)

    def _run_lowered(self, steps, width_pad=1, seed=21, width=None):
        torch.manual_seed(seed)
        manifest = self.manifest()
        parsed = parse_offgraph_kv_manifest(manifest)
        lowered = self._lowered(manifest, width=width)
        runtime = {}
        for name, value in list(lowered.constants.items()):
            if name.startswith(OFFGRAPH_KV_FQN_PREFIX):
                runtime[name] = torch.zeros(
                    value.shape, device="cuda", dtype=value.dtype
                )
                if "layer_" in name:
                    # Unmapped pages must never be read.
                    runtime[name].fill_(float("nan"))
                lowered.constants[name] = runtime[name]
        module = lowered.module()
        oracle = _Oracle(4 * self.CAPACITY, (0, self.WINDOW))
        self.addCleanup(oracle.close)
        groups = {
            "global": _PagedRuntime(
                self.MAX_SEQS,
                parsed["max_pages_global"],
                parsed["page_table_cols_global"],
                seed=seed,
            ),
            "ring": _PagedRuntime(
                self.MAX_SEQS,
                parsed["max_pages_ring"],
                parsed["page_table_cols_ring"],
                window=self.WINDOW,
                seed=seed + 1,
            ),
        }
        slots = {seq: self.MAX_SEQS - 1 - seq for seq in range(self.MAX_SEQS)}
        written = []
        for groups_of_step in steps:
            seq_ids, q, k, v, position = _batch(groups_of_step)
            flat, ring = oracle.step(seq_ids, q, k, v, position)
            if width:
                pad = width - len(seq_ids)
            else:
                pad = min(width_pad, self.MAX_WRITE - len(seq_ids))
            if pad:
                q = torch.cat([q, q.new_zeros(1, q.shape[1], pad, HEAD_DIM)], 2)
                k = torch.cat([k, k.new_zeros(1, N_KV_HEADS, pad, HEAD_DIM)], 2)
                v = torch.cat([v, v.new_zeros(1, N_KV_HEADS, pad, HEAD_DIM)], 2)
                position = torch.cat([position, position.new_full((pad,), 3)])
            seq_cols, seq_info, runs = _paged_plan(
                seq_ids,
                position[: len(seq_ids)],
                slots,
                self.MAX_WRITE,
                self.MAX_SEGMENTS,
                self.MAX_SEQS,
            )
            for seq, first, kv_end in runs:
                for group in groups.values():
                    group.map(slots[seq], first, kv_end)
            runtime[OFFGRAPH_KV_SEQ_COLS_FQN].copy_(seq_cols)
            runtime[OFFGRAPH_KV_SEQ_INFO_FQN].copy_(seq_info)
            runtime[OFFGRAPH_KV_PAGE_TABLE_GLOBAL_FQN].copy_(groups["global"].table)
            runtime[OFFGRAPH_KV_PAGE_TABLE_RING_FQN].copy_(groups["ring"].table)
            out = module(q, k, v, position.reshape(-1, 1))
            n = len(seq_ids)
            self.assertLess(_max_abs_diff(out[:, :, :n], flat + ring), 3e-2)
            # The fused write put each real token at its page slot, in both
            # groups' pools.
            for name, group in (("layer_0", "global"), ("layer_1", "ring")):
                pool = runtime[f"{OFFGRAPH_KV_FQN_PREFIX}{name}_k"][0]
                rows = paged_slots(
                    position[:n].cpu(),
                    seq_cols[:n].cpu(),
                    groups[group].table,
                    group == "ring",
                )
                self.assertTrue(
                    torch.equal(pool[rows.cuda()], k[0, :, :n].transpose(0, 1))
                )
            written.append((seq_ids, position[:n]))
            for seq, _, kv_end in runs:
                groups["ring"].release(slots[seq], kv_end)
        return runtime, groups

    def test_lowered_program_matches_the_neutral_op(self) -> None:
        runtime, groups = self._run_lowered(_STEPS)
        # Padding wrote only the scratch page of each pool.
        parsed = parse_offgraph_kv_manifest(self.manifest())
        for name in ("layer_0", "layer_1"):
            pool = runtime[f"{OFFGRAPH_KV_FQN_PREFIX}{name}_k"][0]
            scratch = pool[:PAGE]
            self.assertFalse(torch.isnan(scratch[3]).any())
        unmapped = set(range(1, parsed["max_pages_global"])) - set(
            groups["global"].pages.values()
        )
        pool = runtime[f"{OFFGRAPH_KV_FQN_PREFIX}layer_0_k"][0]
        for page in unmapped:
            self.assertTrue(torch.isnan(pool[page * PAGE : page * PAGE + PAGE]).all())

    def test_ring_table_wraps_across_steps(self) -> None:
        # Two sequences long enough to wrap the ring group's table (2 entries
        # of 64 tokens) several times; released pages are reused.
        steps = [((0, 0, 7),), ((1, 0, 5),)]
        pos0, pos1 = 7, 5
        while pos0 < 400:
            steps.append(((0, pos0, 6), (1, pos1, 1)))
            pos0, pos1 = pos0 + 6, pos1 + 1
        steps.append(((1, pos1, 7),))
        runtime, groups = self._run_lowered(steps, seed=5)
        ring = groups["ring"]
        self.assertLessEqual(len(ring.pages), 2 * ring.cols)

    def test_full_width_ring_steps_use_every_entry(self) -> None:
        # Steps of max_write tokens: a step crossing a page boundary maps all
        # Pr entries of its ring row (its window reaches back into the page
        # before), and the table wraps every Pr pages.
        steps = [((0, 8 * i, self.MAX_WRITE),) for i in range(40)]
        steps += [((0, 320, 2), (1, 0, 6)), ((1, 6, self.MAX_WRITE),)]
        _, groups = self._run_lowered(steps, seed=9)
        ring = groups["ring"]
        self.assertEqual(ring.cols, 2)
        self.assertEqual(ring.peak_per_slot, ring.cols)

    def test_decode_kernel_through_the_lowering(self) -> None:
        # A static four-row program runs sdpa_varlen's decode kernel: decode
        # steps of three sequences plus one padding row, past several page
        # boundaries of both groups and windows that start mid-page.
        steps = [((0, 0, 4),), ((1, 0, 3), (2, 0, 1))]
        pos = [4, 3, 1]
        for _ in range(70):
            steps.append(tuple((s, pos[s], 1) for s in range(3)))
            pos = [p + 1 for p in pos]
        steps.append(((0, pos[0], 2), (2, pos[2], 2)))
        runtime, groups = self._run_lowered(steps, seed=13, width=4)
        self.assertGreater(len(groups["global"].pages), 3)

    def test_step_width_pass_accepts_paged(self) -> None:
        CheckOffGraphKVStepWidthPass(b"0:0", layout="paged")
        with self.assertRaises(ValueError):
            CheckOffGraphKVStepWidthPass(b"0:0", layout="pages")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
@unittest.skipUnless(IS_LINUX, "reads /proc/self/statm")
class PagedCompileHostMemoryTest(unittest.TestCase):
    """Compiling one paged layer through AOTI keeps its declared pool (the
    runtime supplies it) off the host, as the lazy zero mapping does for the
    column layout.
    """

    CAPACITY = 1 << 16
    MAX_SEQS = 63
    MAX_WRITE = 8

    def test_declared_pool_stays_off_the_host(self) -> None:
        pages = self.MAX_SEQS * paged_global_table_cols(self.CAPACITY) + 1
        declared = 2 * pages * PAGE * N_KV_HEADS * HEAD_DIM * 2
        limit = declared // 2
        priming_bytes = 4 * declared
        free, _ = torch.cuda.mem_get_info()
        if free < priming_bytes:
            self.skipTest(
                f"needs {priming_bytes >> 30} GiB of free GPU memory, has "
                f"{free >> 30} GiB"
            )
        manifest = json.dumps(
            {
                "version": 1,
                "layout": "paged",
                "maximum_capacity": self.CAPACITY,
                "max_write": self.MAX_WRITE,
                "max_seqs": self.MAX_SEQS,
                "max_segments": batched_sequence_max_segments(self.MAX_SEQS),
                "layers": [{"layer_id": 0, "policy": "flat"}],
            }
        ).encode()
        q, k, v, position = _inputs(0, self.MAX_WRITE)
        t = torch.export.Dim("t", min=2, max=self.MAX_WRITE)
        program = torch.export.export(
            _UpdateAndAttend(),
            (q, k, v, position.reshape(-1, 1)),
            dynamic_shapes=({2: t}, {2: t}, {2: t}, {0: t}),
            strict=False,
        )
        # See BatchedSequenceCompileHostMemoryTest: keep autotune clones of
        # written arguments on the GPU.
        self.addCleanup(torch.cuda.reset_peak_memory_stats)
        priming = torch.empty(priming_bytes, dtype=torch.uint8, device="cuda")
        del priming
        torch.cuda.empty_cache()
        import torch._inductor.config as inductor_config

        with inductor_config.patch(
            {"aot_inductor.precompile_headers": False}
        ), PeakResidentBytes() as resident:
            lowered = to_edge_transform_and_lower(
                {"forward": program},
                partitioner={
                    "forward": [
                        CudaPartitioner(
                            [
                                CudaBackend.generate_method_name_compile_spec(
                                    "forward"
                                ),
                                CompileSpec(OFFGRAPH_KV_COMPILE_SPEC, manifest),
                                CompileSpec(
                                    OFFGRAPH_KV_STEP_WIDTH_COMPILE_SPEC, b"3:0"
                                ),
                                CompileSpec("low_memory_mode", b"ON"),
                            ]
                        )
                    ]
                },
                compile_config=EdgeCompileConfig(_check_ir_validity=False),
            )
        graph = lowered.exported_program("forward").graph
        self.assertTrue(
            any("executorch_call_delegate" in str(n.target) for n in graph.nodes)
        )
        self.assertLess(
            resident.growth,
            limit,
            f"compiling grew the host by {resident.growth >> 20} MiB, limit "
            f"{limit >> 20} MiB, for {declared >> 20} MiB of declared KV storage",
        )


if __name__ == "__main__":
    unittest.main()
