# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""NVFP4 storage of the off-graph KV cache.

The same lowered steps as the BF16 cache, over packed NVFP4 rows. Each step is
checked three ways: against the neutral op fed the K/V the cache actually holds
(dequantized), against the in-graph NVFP4 attention over the same bytes in its
own layout (bit for bit for the sequence and cell layouts; within 1e-2 for
batched-sequence, which sdpa_varlen reads with different kernels), and against
the BF16 off-graph cache within NVFP4's quantization error.
"""

import json
import re
import unittest

import torch
import torch.nn.functional as F
from executorch.backends.cuda.cuda_backend import CudaBackend
from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
from executorch.backends.cuda.passes.lower_offgraph_kv import (
    _Slots,
    _store_prologue,
    batched_sequence_max_segments,
    batched_sequence_step,
    cell_step,
    LowerOffGraphKVPass,
    OFFGRAPH_KV_CELLS_FQN,
    OFFGRAPH_KV_COMPILE_SPEC,
    OFFGRAPH_KV_FQN_PREFIX,
    offgraph_kv_mask_fqn,
    OFFGRAPH_KV_READ_LEN_FQN,
    OFFGRAPH_KV_SEQ_COLS_FQN,
    OFFGRAPH_KV_SEQ_INFO_FQN,
    OFFGRAPH_KV_STEP_WIDTH_COMPILE_SPEC,
    offgraph_step,
    parse_offgraph_kv_manifest,
    ring_attention_mask,
    ring_physical_capacity,
)
from executorch.backends.cuda.tests.nvfp4_test_utils import EXHAUSTIVE, sweep
from executorch.backends.cuda.tests.offgraph_kv_test_utils import (
    batched_sequence_plan,
    BATCHED_SEQUENCE_STEPS,
)
from executorch.backends.cuda.triton.kernels import nvfp4_kv
from executorch.backends.cuda.triton.kernels.nvfp4_kv import (
    nvfp4_kv_dequantize_reference,
    nvfp4_kv_packed_dim,
    nvfp4_kv_store,
    nvfp4_kv_unpack,
)
from executorch.exir import EdgeCompileConfig, to_edge, to_edge_transform_and_lower
from executorch.exir.backend.compile_spec_schema import CompileSpec
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.extension.llm.cache.reference_cache import (
    BatchedSequenceReferenceCache,
    CacheConfig,
    CellReferenceCache,
    LayerPolicy,
    SequenceReferenceCache,
)
from executorch.extension.llm.cache.update_and_attend import REGISTRY
from torch._higher_order_ops.triton_kernel_wrap import triton_kernel_wrapper_functional
from torch._inductor.utils import run_and_get_cpp_code

N_KV_HEADS = 2
N_Q_HEADS = 4
SCALE = 0.125
HEAD_DIMS = sweep((64, 128), (64,))
_TUNED_CONFIGS = {}


def setUpModule():
    # Numerics, not tuning: two configs per NVFP4 attention kernel, as in
    # test_nvfp4_kv_cache.py; all of them with EXECUTORCH_CUDA_EXHAUSTIVE_TESTS=1.
    if EXHAUSTIVE:
        return
    for kernel, keep in (
        (nvfp4_kv._nvfp4_splitk_kernel, (0, 1)),
        (nvfp4_kv._nvfp4_prefill_kernel, (0, 3)),
    ):
        _TUNED_CONFIGS[kernel] = kernel.configs
        kernel.configs = [kernel.configs[i] for i in keep]
        kernel.cache.clear()


def tearDownModule():
    for kernel, configs in _TUNED_CONFIGS.items():
        kernel.configs = configs
        kernel.cache.clear()


def _inputs(start: int, length: int, head_dim: int):
    q = torch.randn(1, N_Q_HEADS, length, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(
        1, N_KV_HEADS, length, head_dim, device="cuda", dtype=torch.bfloat16
    )
    v = torch.randn_like(k)
    return q, k, v, torch.arange(start, start + length, device="cuda")


def _packed(rows: int, head_dim: int):
    shape = (1, rows, N_KV_HEADS, nvfp4_kv_packed_dim(head_dim))
    return (
        torch.zeros(shape, device="cuda", dtype=torch.uint8),
        torch.zeros(shape, device="cuda", dtype=torch.uint8),
    )


def _bf16(rows: int, head_dim: int):
    shape = (1, rows, N_KV_HEADS, head_dim)
    return (
        torch.zeros(shape, device="cuda", dtype=torch.bfloat16),
        torch.zeros(shape, device="cuda", dtype=torch.bfloat16),
    )


def _held(k, v, position=None, inv_freq=None, k_norm_eps=None):
    """The K/V an NVFP4 cache holds for ``k``/``v``, dequantized (BHSD fp32);
    with ``k_norm_eps`` / ``inv_freq``, for K before its norm / RoPE."""
    head_dim = k.shape[-1]
    k_rows, v_rows = _packed(k.shape[2], head_dim)
    slots = torch.arange(k.shape[2], device="cuda")
    nvfp4_kv_store(
        k,
        v,
        position,
        k_rows,
        v_rows,
        cells=slots,
        inv_freq=inv_freq,
        k_norm_eps=k_norm_eps,
    )
    return tuple(
        nvfp4_kv_dequantize_reference(*nvfp4_kv_unpack(rows, head_dim))
        for rows in (k_rows, v_rows)
    )


def _in_graph(q, k_storage, v_storage, mask, is_causal, kv_len):
    """triton::nvfp4_sdpa over contiguous in-graph caches holding the bytes."""
    head_dim = q.shape[-1]
    caches = [
        t.contiguous()
        for rows in (k_storage, v_storage)
        for t in nvfp4_kv_unpack(rows, head_dim)
    ]
    return torch.ops.triton.nvfp4_sdpa(q, *caches, mask, is_causal, SCALE, kv_len)


EPS = 1e-5


def _inv_freq(head_dim: int, device="cuda") -> torch.Tensor:
    exponents = torch.arange(0, head_dim, 2, device=device) / head_dim
    return 1.0 / (500_000.0 ** exponents.float())


def _max_abs_diff(actual, expected) -> float:
    return (actual.float().cpu() - expected).abs().max().item()


def _rel(actual, expected) -> float:
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


# NVFP4's error against the BF16 cache on these Gaussian K/V: about 0.13, up to
# 0.25 for a decode step over a few keys.
_BF16_REL_TOL = 0.3


def _skip_if_no_cuda() -> None:
    if not torch.cuda.is_available():
        raise unittest.SkipTest("CUDA not available")


class _Oracle:
    """The neutral op over a reference cache, fed the dequantized K/V."""

    def __init__(self, cache) -> None:
        self._key = f"cuda-offgraph-nvfp4-{id(self)}"
        self.cache = cache
        REGISTRY.install(self._key, cache)

    @classmethod
    def sequence(cls, capacity: int, head_dim: int, window: int = 0):
        return cls(
            SequenceReferenceCache(
                CacheConfig(
                    n_layers=1,
                    n_kv_heads=N_KV_HEADS,
                    head_dim=head_dim,
                    capacity=capacity,
                    dtype=torch.float32,
                    layers=(
                        LayerPolicy.ring(window) if window else LayerPolicy.flat(),
                    ),
                )
            )
        )

    @classmethod
    def cells(cls, max_cells: int, head_dim: int, windows, kind=CellReferenceCache):
        return cls(
            kind(
                CacheConfig(
                    n_layers=len(windows),
                    n_kv_heads=N_KV_HEADS,
                    head_dim=head_dim,
                    capacity=max_cells,
                    dtype=torch.float32,
                    layers=tuple(
                        LayerPolicy.ring(w) if w else LayerPolicy.flat()
                        for w in windows
                    ),
                )
            )
        )

    def step(self, q, k, v, position, layer_id=0, held=None):
        k_held, v_held = held or _held(k, v)
        with REGISTRY.active(self._key):
            return torch.ops.kvcache.update_and_attend(
                q.float().cpu(),
                k_held.cpu(),
                v_held.cpu(),
                position.reshape(-1, 1).cpu(),
                layer_id,
                SCALE,
                torch.float32,
            )

    def close(self) -> None:
        REGISTRY.uninstall(self._key)


class NVFP4StoreTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _skip_if_no_cuda()

    def test_store_writes_the_in_graph_write_bytes(self) -> None:
        # Without K norm and RoPE the fused in-graph write quantizes the same
        # K/V; only the layout differs. Magnitudes span the E4M3 range and past
        # the 2688 clip, with exact zeros.
        torch.manual_seed(0)
        for head_dim in HEAD_DIMS:
            rows, tokens = 24, 10
            _, k, v, _ = _inputs(0, tokens, head_dim)
            k = k * torch.logspace(-6, 4, tokens, device="cuda")[None, None, :, None]
            k = k.to(torch.bfloat16)
            v[..., :16] = 0
            slots = torch.randperm(rows, device="cuda")[:tokens]
            slots[3] = -1
            slots[5] = rows
            # One row past the storage, which a slot of `rows` must not reach.
            k_buf, v_buf = _packed(rows + 1, head_dim)
            k_rows, v_rows = k_buf[:, :rows], v_buf[:, :rows]
            nvfp4_kv_store(k, v, slots, k_rows, v_rows)

            in_graph = [
                torch.zeros(1, N_KV_HEADS, rows, w, device="cuda", dtype=torch.uint8)
                for w in (head_dim // 2, head_dim // 16) * 2
            ]
            # The in-graph write refuses a position past its cache up front.
            torch.ops.triton.nvfp4_kv_write(
                k.transpose(1, 2),
                v.transpose(1, 2),
                torch.where(slots < rows, slots, -1),
                *in_graph,
            )
            packed = [
                t
                for rows_ in (k_rows, v_rows)
                for t in nvfp4_kv_unpack(rows_, head_dim)
            ]
            for actual, expected in zip(packed, in_graph):
                self.assertTrue(torch.equal(actual, expected), head_dim)
            # Tokens at slots outside the storage are dropped, as the in-graph
            # write drops them.
            written = torch.zeros(rows, dtype=torch.bool, device="cuda")
            written[slots[(slots >= 0) & (slots < rows)]] = True
            self.assertFalse(k_rows[:, ~written].any())
            self.assertFalse(k_buf[:, rows].any() or v_buf[:, rows].any())

    def test_store_rejects_invalid_operands(self) -> None:
        _, k, v, pos = _inputs(0, 4, 64)
        ks, vs = _packed(8, 64)
        k_rows, v_rows = _bf16(8, 64)
        cases = {
            "BF16 storage": lambda: nvfp4_kv_store(k, v, pos, k_rows, v_rows),
            "K and V storage dtypes": lambda: nvfp4_kv_store(k, v, pos, ks, v_rows),
            "RoPE without positions": lambda: nvfp4_kv_store(
                k, v, None, ks, vs, cells=pos, inv_freq=_inv_freq(64)
            ),
            "inv_freq shape": lambda: nvfp4_kv_store(
                k, v, pos, ks, vs, inv_freq=_inv_freq(128)
            ),
            "negative eps": lambda: nvfp4_kv_store(k, v, pos, ks, vs, k_norm_eps=-1.0),
            "seq_cols shape": lambda: nvfp4_kv_store(
                k, v, pos, ks, vs, 8, 3, seq_cols=pos[:3]
            ),
        }
        for name, store in cases.items():
            with self.subTest(name), self.assertRaisesRegex(
                ValueError, "nvfp4_kv_store"
            ):
                store()

    def test_fused_norm_and_rope_write_the_in_graph_write_bytes(self) -> None:
        # Every layout's row rule, with K before its norm and RoPE: token t
        # holds the bytes the in-graph write stores for it at its position.
        torch.manual_seed(5)
        tokens, rows, cols = 10, 24, 3
        for head_dim in HEAD_DIMS:
            _, k, v, _ = _inputs(0, tokens, head_dim)
            k = k * torch.logspace(-3, 2, tokens, device="cuda")[None, None, :, None]
            k = k.to(torch.bfloat16)
            # Distinct rows in every layout below.
            position = torch.randperm(rows, device="cuda")[:tokens]
            position += rows * torch.randint(0, 160, (tokens,), device="cuda")
            inv_freq = _inv_freq(head_dim)
            in_graph = [
                torch.zeros(1, N_KV_HEADS, 4000, w, device="cuda", dtype=torch.uint8)
                for w in (head_dim // 2, head_dim // 16) * 2
            ]
            torch.ops.triton.nvfp4_kv_write(
                k.transpose(1, 2),
                v.transpose(1, 2),
                position,
                *in_graph,
                inv_freq,
                False,
                EPS,
            )
            expected_rows = [
                torch.cat([c[0, :, position], s[0, :, position]], -1).transpose(0, 1)
                for c, s in (in_graph[:2], in_graph[2:])
            ]
            seq_cols = torch.randint(0, cols, (tokens,), device="cuda")
            cells = torch.randperm(rows * cols, device="cuda")[:tokens]
            for slots in (
                _Slots(position, rows),
                _Slots(position, rows, cols, seq_cols),
                _Slots(position, cells=cells),
            ):
                k_rows, v_rows = _packed(rows * cols, head_dim)
                nvfp4_kv_store(
                    k, v, *slots[:1], k_rows, v_rows, *slots[1:], inv_freq, EPS
                )
                for actual, expected in zip((k_rows, v_rows), expected_rows):
                    self.assertTrue(torch.equal(actual[0, slots.tensor()], expected))
                    self.assertEqual(
                        actual.flatten(2).any(-1).sum().item(), tokens, head_dim
                    )

    def test_store_rows_follow_the_slot_rule(self) -> None:
        # The kernel's rows are _Slots.tensor()'s (torch.remainder for
        # negative positions), which the BF16 storage indexes with.
        torch.manual_seed(6)
        rows, cols = 7, 3
        _, k, v, _ = _inputs(0, 6, 64)
        position = torch.tensor([-9, -1, 0, 8, 16, 24], device="cuda")
        seq_cols = torch.tensor([2, 0, 1, 1, 0, 2], device="cuda")
        for slots in (_Slots(position, rows), _Slots(position, rows, cols, seq_cols)):
            k_rows, v_rows = _packed(rows * cols, 64)
            nvfp4_kv_store(k, v, slots.position, k_rows, v_rows, *slots[1:4])
            expected, _ = _packed(rows * cols, 64)
            nvfp4_kv_store(k, v, slots.tensor(), expected, torch.empty_like(expected))
            self.assertTrue(torch.equal(k_rows, expected))


class NVFP4SequenceStepTest(unittest.TestCase):
    """offgraph_step over NVFP4 storage."""

    @classmethod
    def setUpClass(cls) -> None:
        _skip_if_no_cuda()

    def _run(self, steps, rows, head_dim, window=0):
        oracle = _Oracle.sequence(4096, head_dim, window)
        self.addCleanup(oracle.close)
        k_rows, v_rows = _packed(rows, head_dim)
        k_bf16, v_bf16 = _bf16(rows, head_dim)
        for start, length in steps:
            q, k, v, position = _inputs(start, length, head_dim)
            mask = ring_attention_mask(position, rows, window) if window else None
            args = (SCALE, rows, mask)
            out = offgraph_step(q, k, v, position, k_rows, v_rows, *args)
            self.assertLess(_max_abs_diff(out, oracle.step(q, k, v, position)), 1e-2)
            kv_len = position[0] + position.shape[0]
            expected = _in_graph(q, k_rows, v_rows, mask, mask is None, kv_len)
            self.assertTrue(torch.equal(out, expected))
            bf16 = offgraph_step(q, k, v, position, k_bf16, v_bf16, *args)
            self.assertLess(_rel(out, bf16), _BF16_REL_TOL)

    def test_flat_prefill_then_decode(self) -> None:
        torch.manual_seed(1)
        for head_dim in HEAD_DIMS:
            # Crosses the split-K decode threshold, then decodes.
            self._run(((0, 300), (300, 1), (301, 1), (302, 9)), 512, head_dim)

    def test_ring_wraps(self) -> None:
        torch.manual_seed(2)
        window, max_write = 16, 16
        rows = ring_physical_capacity(window, max_write)
        steps = sweep(
            ((0, 12), (12, 12), (24, 12)) + tuple((36 + i, 1) for i in range(12)),
            ((0, 20),) + tuple((20 + i, 1) for i in range(4)) + ((24, 16),),
        )
        for head_dim in HEAD_DIMS:
            self._run(steps, rows, head_dim, window)

    def test_writes_land_in_their_rows_only(self) -> None:
        torch.manual_seed(3)
        k_rows, v_rows = _packed(64, 64)
        q, k, v, position = _inputs(8, 8, 64)
        offgraph_step(q, k, v, position, k_rows, v_rows, SCALE, 64)
        for rows in (k_rows, v_rows):
            self.assertTrue(rows[:, 8:16].any(dim=(0, 2, 3)).all())
            self.assertFalse(rows[:, :8].any())
            self.assertFalse(rows[:, 16:].any())

    def test_runs_over_an_allocation_smaller_than_declared(self) -> None:
        # The runtime binds the declared shape over the rows grown so far.
        # Past them every byte is 0xFF, whose scale decodes to NaN: a read past
        # the allocation would poison the output, a write would change it.
        torch.manual_seed(4)
        head_dim, declared, allocated = 64, 4096, 512
        row = N_KV_HEADS * nvfp4_kv_packed_dim(head_dim)
        bufs = [
            torch.full((declared * row,), 0xFF, device="cuda", dtype=torch.uint8)
            for _ in range(2)
        ]
        for buf in bufs:
            buf[: allocated * row].zero_()
        storage = [b.view(1, declared, N_KV_HEADS, -1) for b in bufs]
        oracle = _Oracle.sequence(declared, head_dim)
        self.addCleanup(oracle.close)
        for start, length in ((0, 300), (300, 1), (301, 64)):
            q, k, v, position = _inputs(start, length, head_dim)
            out = offgraph_step(q, k, v, position, *storage, SCALE, declared)
            self.assertLess(_max_abs_diff(out, oracle.step(q, k, v, position)), 1e-2)
        for buf in bufs:
            self.assertTrue((buf[allocated * row :] == 0xFF).all())


# Two sequences prefilling in one step, decoding together, then one decoding
# beside the other's chunk.
_INTERLEAVED = (
    ((0, 0, 5), (1, 0, 3)),
    ((0, 5, 1), (1, 3, 1)),
    ((1, 4, 4), (0, 6, 1)),
    ((0, 7, 1),),
)


def _batch(groups, head_dim):
    parts = [_inputs(start, length, head_dim) for _, start, length in groups]
    seq_ids = [seq for seq, _, length in groups for _ in range(length)]
    q, k, v = (torch.cat([p[i] for p in parts], dim=2) for i in range(3))
    return seq_ids, q, k, v, torch.cat([p[3] for p in parts])


class NVFP4CellStepTest(unittest.TestCase):
    """cell_step over NVFP4 pools, fed the reference cache's plan."""

    MAX_WRITE = 320

    @classmethod
    def setUpClass(cls) -> None:
        _skip_if_no_cuda()

    def _run(self, steps, max_cells, head_dim, windows=(0,)):
        oracle = _Oracle.cells(max_cells, head_dim, windows)
        self.addCleanup(oracle.close)
        pools = [_packed(max_cells, head_dim) for _ in windows]
        bf16_pools = [_bf16(max_cells, head_dim) for _ in windows]
        cells = torch.zeros(self.MAX_WRITE, dtype=torch.long, device="cuda")
        read_len = torch.zeros(1, dtype=torch.long, device="cuda")
        masks = {
            w: torch.zeros(
                1, 1, self.MAX_WRITE, max_cells, dtype=torch.bool, device="cuda"
            )
            for w in windows
        }
        for groups in steps:
            seq_ids, q, k, v, position = _batch(groups, head_dim)
            oracle.cache.declare_step(seq_ids)
            expected = [
                oracle.step(q, k, v, position, layer) for layer in range(len(windows))
            ]
            plan = oracle.cache._plan
            width = plan.cells.numel()
            cells[:width] = plan.cells.to("cuda")
            read_len.fill_(plan.base.shape[-1])
            for window, mask in masks.items():
                mask.zero_()
                mask[0, 0, :width, : plan.base.shape[-1]] = plan.mask_for(window).to(
                    "cuda"
                )
            for layer, window in enumerate(windows):
                step = (cells, read_len, masks[window], SCALE)
                out = cell_step(q, k, v, *pools[layer], *step)
                self.assertLess(_max_abs_diff(out, expected[layer]), 1e-2)
                mask = masks[window][:, :, : q.shape[2], :]
                self.assertTrue(
                    torch.equal(out, _in_graph(q, *pools[layer], mask, False, read_len))
                )
                bf16 = cell_step(q, k, v, *bf16_pools[layer], *step)
                self.assertLess(_rel(out, bf16), _BF16_REL_TOL)
        return pools, cells

    def test_interleaved_sequences(self) -> None:
        torch.manual_seed(10)
        for head_dim in HEAD_DIMS:
            self._run(_INTERLEAVED, 64, head_dim)

    def test_windowed_layer_and_split_k_decode(self) -> None:
        torch.manual_seed(11)
        steps = (((0, 0, 300), (1, 0, 6)),) + tuple(
            ((0, 300 + i, 1), (1, 6 + i, 1)) for i in range(sweep(5, 2))
        )
        for head_dim in HEAD_DIMS:
            self._run(steps, 512, head_dim, windows=(0, 4))

    def test_padding_rows_touch_only_the_scratch_row(self) -> None:
        # A static method one wider than its tokens: the padding row writes the
        # scratch cell, the last of the pool, and nothing else.
        torch.manual_seed(12)
        head_dim, max_cells = 64, 32
        (pools,), cells = self._run(_INTERLEAVED[:1], max_cells, head_dim)
        before = [p.clone() for p in pools]
        q, k, v, _ = _inputs(0, 9, head_dim)
        cells[8] = max_cells - 1
        mask = torch.zeros(1, 1, self.MAX_WRITE, max_cells, dtype=torch.bool)
        read_len = torch.tensor([8], device="cuda")
        cell_step(q, k, v, *pools, cells, read_len, mask.cuda(), SCALE)
        for pool, old in zip(pools, before):
            changed = (pool != old).any(dim=(0, 2, 3))
            self.assertFalse(changed[8 : max_cells - 1].any())
            self.assertTrue(changed[max_cells - 1])


MAX_SEQS = 3


def _random_rows(rows: int, cols: int, head_dim: int):
    """Two random packed storages [rows, cols, H_kv, D/2 + D/16] with E4M3
    scales in [0.5, 1), and the BF16 values they hold."""
    packed = []
    for _ in range(2):
        p = torch.randint(
            0, 256, (rows, cols, N_KV_HEADS, nvfp4_kv_packed_dim(head_dim))
        ).to(device="cuda", dtype=torch.uint8)
        p[..., head_dim // 2 :] = 0x30 + p[..., head_dim // 2 :] % 8
        packed.append(p)
    held = [
        nvfp4_kv_dequantize_reference(
            p[..., : head_dim // 2], p[..., head_dim // 2 :]
        ).to(torch.bfloat16)
        for p in packed
    ]
    return packed, held


class NVFP4BatchedSequenceStepTest(unittest.TestCase):
    """batched_sequence_step over NVFP4 columns: sdpa_varlen decodes them."""

    @classmethod
    def setUpClass(cls) -> None:
        _skip_if_no_cuda()

    def _run(self, steps, capacity, head_dim, window=0, max_write=16):
        oracle = _Oracle.cells(
            4 * capacity, head_dim, (window,), BatchedSequenceReferenceCache
        )
        self.addCleanup(oracle.close)
        cols = MAX_SEQS + 1
        rows = (
            min(capacity, ring_physical_capacity(window, max_write))
            if window
            else capacity
        )
        k_rows, v_rows = _packed(rows * cols, head_dim)
        k_bf16, v_bf16 = _bf16(rows * cols, head_dim)
        max_segments = batched_sequence_max_segments(MAX_SEQS)
        for groups in steps:
            seq_ids, q, k, v, position = _batch(groups, head_dim)
            oracle.cache.declare_step(seq_ids)
            expected = oracle.step(q, k, v, position)
            # A static method one wider than the step: one padding row.
            width = len(seq_ids) + 1
            seq_cols, seq_info, segments = batched_sequence_plan(
                seq_ids, position, max_write, max_segments, cols - 1
            )
            padded = [
                torch.cat([t, torch.randn_like(t[:, :, :1])], 2) for t in (q, k, v)
            ]
            pos = torch.cat([position, position.new_zeros(1)])
            step = (seq_cols, seq_info, SCALE, rows, cols, window, window > 0, True)
            out = batched_sequence_step(*padded, pos, k_rows, v_rows, *step)
            self.assertLess(_max_abs_diff(out[:, :, : width - 1], expected), 1e-2)
            self.assertTrue((out[:, :, width - 1 :] == 0).all())
            bf16 = batched_sequence_step(*padded, pos, k_bf16, v_bf16, *step)
            self.assertLess(_rel(out, bf16), _BF16_REL_TOL)
            # Each sequence's column read as an in-graph cache.
            grid = (r.view(rows, cols, N_KV_HEADS, -1) for r in (k_rows, v_rows))
            k_grid, v_grid = grid
            for q_start, q_len, col, kv_end in segments:
                seq_q = q[:, :, q_start : q_start + q_len]
                column = [g[:, col].unsqueeze(0) for g in (k_grid, v_grid)]
                kv_len = torch.tensor([kv_end], device="cuda")
                caches = [
                    t.contiguous() for c in column for t in nvfp4_kv_unpack(c, head_dim)
                ]
                if window:
                    in_graph = torch.ops.triton.nvfp4_sdpa(
                        seq_q, *caches, None, False, SCALE, kv_len, window
                    )
                else:
                    in_graph = torch.ops.triton.nvfp4_sdpa(
                        seq_q, *caches, None, True, SCALE, kv_len
                    )
                actual = out[:, :, q_start : q_start + q_len]
                self.assertLess((actual - in_graph).abs().max().item(), 1e-2)
        return k_rows, v_rows, rows, cols

    def test_sequences_see_only_their_own_history(self) -> None:
        torch.manual_seed(20)
        for head_dim in HEAD_DIMS:
            self._run(BATCHED_SEQUENCE_STEPS, 32, head_dim)

    def test_windowed_ring_wraps(self) -> None:
        torch.manual_seed(21)
        steps = sweep(
            BATCHED_SEQUENCE_STEPS + (((0, 9, 8),), ((0, 17, 8),), ((0, 25, 2),)),
            (((0, 0, 8),), ((0, 8, 8),), ((0, 16, 8),), ((0, 24, 2),)),
        )
        for head_dim in HEAD_DIMS:
            self._run(steps, 32, head_dim, window=4)

    def test_long_prefill_and_split_k_decode(self) -> None:
        torch.manual_seed(22)
        steps = (((0, 0, 300), (1, 0, 6)),) + tuple(
            ((0, 300 + i, 1), (1, 6 + i, 1)) for i in range(sweep(4, 2))
        )
        for head_dim in HEAD_DIMS:
            # The windowed layer's 323-row ring takes two splits.
            for window in (0, 4):
                self._run(steps, 512, head_dim, window=window, max_write=320)

    def test_padding_writes_only_the_scratch_column(self) -> None:
        torch.manual_seed(23)
        *storages, rows, cols = self._run(BATCHED_SEQUENCE_STEPS[:1], 16, 64)
        for storage in storages:
            grid = storage.view(rows, cols, N_KV_HEADS, -1)
            self.assertFalse(grid[:, 2].any())
            self.assertTrue(grid[0, cols - 1].any())
            self.assertFalse(grid[1:, cols - 1].any())


class NVFP4SdpaVarlenTest(unittest.TestCase):
    """sdpa_varlen over packed rows matches BF16 storage of the values those
    rows hold, and rejects storage it cannot read."""

    @classmethod
    def setUpClass(cls) -> None:
        _skip_if_no_cuda()

    def test_head_dims_and_masks_match_held_values(self) -> None:
        torch.manual_seed(25)
        # (segments, causal, window, context_window): a causal step on the
        # generic kernel, a non-causal one on the decode kernel, and a DFlash
        # context window.
        cases = (
            ([(0, 1, 0, 70), (1, 5, 2, 40)], True, 0, False),
            ([(0, 4, 1, 90)], False, 0, False),
            ([(0, 4, 0, 60), (4, 4, 1, 80)], False, 16, True),
        )
        for head_dim in sweep((32, 64, 128, 256), (32, 256)):
            packed, held = _random_rows(96, 3, head_dim)
            for segments, causal, window, context_window in cases:
                t = max(s + n for s, n, _, _ in segments)
                q = torch.randn(
                    1, N_Q_HEADS, t, head_dim, device="cuda", dtype=torch.bfloat16
                )
                info = torch.tensor(
                    segments + [(0, 0, 0, 0)], device="cuda", dtype=torch.int32
                )
                step = (info, SCALE, causal, window, 0)
                got, want = (
                    torch.ops.triton.sdpa_varlen(
                        q, *kv, *step, context_window=context_window
                    )
                    for kv in (packed, held)
                )
                self.assertLess(_rel(got, want), 1e-2, (head_dim, segments))

    def test_decode_and_generic_paths_match_held_values(self) -> None:
        # Muse Glimmer's attention geometry: the per-token path at the step's
        # width, and the generic one with the query padded past 64 rows.
        torch.manual_seed(24)
        head_dim = 128
        packed, held = _random_rows(1024, 5, head_dim)
        cases = (
            ([(0, 1, 1, 700), (1, 1, 3, 90), (2, 5, 0, 260)], True, 0, 0, False),
            ([(0, 4, 2, 1000), (4, 1, 0, 60)], True, 64, 96, False),
            ([(0, 16, 0, 700), (16, 16, 2, 300)], False, 128, 144, True),
            # Every program sweeps several key tiles: an unsplit full-history
            # prefill, and a decode-kernel step over 1000 keys.
            ([(0, 1000, 0, 1000)], True, 0, 0, False),
            ([(0, 32, 2, 1000)], True, 0, 0, False),
        )
        for segments, causal, window, ring, context_window in cases:
            t = max(s + n for s, n, _, _ in segments)
            q = torch.randn(
                1, 32, max(t, 80), head_dim, device="cuda", dtype=torch.bfloat16
            )
            info = torch.tensor(
                segments + [(0, 0, 0, 0)] * 4, device="cuda", dtype=torch.int32
            )
            step = (info, SCALE, causal, window, ring)
            for width in sorted({t, max(t, 80)}):
                got, want = (
                    torch.ops.triton.sdpa_varlen(
                        q[:, :, :width], *kv, *step, context_window=context_window
                    )
                    for kv in (packed, held)
                )
                for s, n, _, _ in segments:
                    rows = slice(s, s + n)
                    self.assertLess(
                        _rel(got[:, :, rows], want[:, :, rows]), 1e-2, (segments, width)
                    )

    def test_rejects_storage_it_cannot_read(self) -> None:
        info = torch.tensor([(0, 1, 0, 1)], device="cuda", dtype=torch.int32)

        def rows(width, dtype=torch.uint8):
            return torch.zeros(8, 2, N_KV_HEADS, width, device="cuda", dtype=dtype)

        def query(head_dim):
            return torch.zeros(
                1, N_Q_HEADS, 1, head_dim, device="cuda", dtype=torch.bfloat16
            )

        cases = (
            (64, rows(64), rows(64), r"D/2 \+ D/16 bytes"),
            (64, rows(36), rows(36, torch.int8), "NVFP4 uint8"),
            (16, rows(9), rows(9), r"power of two in \[32, 256\]"),
            (64, rows(72)[..., :36], rows(72)[..., :36], "contiguous past the column"),
        )
        for head_dim, key, value, message in cases:
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                torch.ops.triton.sdpa_varlen(query(head_dim), key, value, info, SCALE)


class _FlatAndRing(torch.nn.Module):
    def forward(self, q, k, v, position):
        flat = torch.ops.kvcache.update_and_attend(
            q, k, v, position, 0, SCALE, torch.bfloat16
        )
        ring = torch.ops.kvcache.update_and_attend(
            q, k, v, position, 1, SCALE, torch.bfloat16
        )
        return flat + ring


class LowerOffGraphKVNVFP4PassTest(unittest.TestCase):
    CAPACITY = 64
    MAX_WRITE = 8
    WINDOW = 4
    HEAD_DIM = 64
    # The module's q/k/v dim of the step's tokens.
    TOKEN_DIM = 2

    @classmethod
    def setUpClass(cls) -> None:
        _skip_if_no_cuda()

    @classmethod
    def manifest(cls, layout="sequence", **overrides) -> dict:
        manifest = {
            "version": 1,
            "layout": layout,
            "kv_dtype": "nvfp4",
            "maximum_capacity": cls.CAPACITY,
            "max_write": cls.MAX_WRITE,
            "layers": [
                {"layer_id": 0, "policy": "flat"},
                {"layer_id": 1, "policy": "ring", "window": cls.WINDOW},
            ],
        }
        if layout == "cell":
            manifest["max_cells"] = cls.CAPACITY
        manifest.update(overrides)
        return manifest

    def _module(self, head_dim):
        return _FlatAndRing()

    def _module_args(self, q, k, v, position):
        return q, k, v, position.reshape(-1, 1)

    def _layer_inputs(self, q, k, v, position):
        """Per layer, the query its neutral op receives and the K/V its cache
        holds (dequantized)."""
        held = _held(k, v)
        return [(q, held), (q, held)]

    def _expected(self, oracles, q, k, v, position):
        return sum(
            oracle.step(layer_q, None, None, position, layer, held=held)
            for (oracle, layer), (layer_q, held) in zip(
                oracles, self._layer_inputs(q, k, v, position)
            )
        )

    def _lowered(self, manifest, head_dim=HEAD_DIM):
        q, k, v, position = _inputs(0, self.MAX_WRITE, head_dim)
        t = torch.export.Dim("t", min=1, max=self.MAX_WRITE)
        args = self._module_args(q, k, v, position)
        program = torch.export.export(
            self._module(head_dim),
            args,
            dynamic_shapes=(*({self.TOKEN_DIM: t},) * 3, {0: t}),
            strict=False,
        )
        edge = to_edge(
            program,
            compile_config=EdgeCompileConfig(
                _check_ir_validity=False, preserve_ops=_PRESERVED
            ),
        ).exported_program()
        parsed = parse_offgraph_kv_manifest(json.dumps(manifest).encode())
        lowered = LowerOffGraphKVPass(parsed)(edge)
        runtime = {}
        for name, value in list(lowered.constants.items()):
            if name.startswith(OFFGRAPH_KV_FQN_PREFIX):
                runtime[name] = torch.zeros(
                    value.shape, device="cuda", dtype=value.dtype
                )
        return lowered, runtime

    def test_manifest_kv_dtype_is_validated(self) -> None:
        self.assertEqual(
            parse_offgraph_kv_manifest(
                json.dumps(self.manifest(kv_dtype="bf16")).encode()
            )["kv_dtype"],
            "bf16",
        )
        unset = self.manifest()
        del unset["kv_dtype"]
        self.assertEqual(
            parse_offgraph_kv_manifest(json.dumps(unset).encode())["kv_dtype"], "bf16"
        )
        with self.assertRaises(ValueError):
            parse_offgraph_kv_manifest(
                json.dumps(self.manifest(kv_dtype="fp8")).encode()
            )
        with self.assertRaisesRegex(ValueError, "power-of-two head_dim"):
            self._lowered(self.manifest(), head_dim=16)

    def test_declares_packed_storage_and_reads_it_with_nvfp4_sdpa(self) -> None:
        ring = ring_physical_capacity(self.WINDOW, self.MAX_WRITE)
        width = nvfp4_kv_packed_dim(self.HEAD_DIM)
        for layout, rows in (("sequence", (self.CAPACITY, ring)), ("cell", None)):
            lowered, _ = self._lowered(self.manifest(layout))
            graph = lowered.graph_module.graph
            storage = {
                name: (tuple(value.shape), value.dtype)
                for name, value in lowered.constants.items()
                if "layer_" in name
            }
            flat, windowed = rows or (self.CAPACITY, self.CAPACITY)
            expected = {}
            for layer, layer_rows in ((0, flat), (1, windowed)):
                for kv in "kv":
                    expected[f"{OFFGRAPH_KV_FQN_PREFIX}layer_{layer}_{kv}"] = (
                        (1, layer_rows, N_KV_HEADS, width),
                        torch.uint8,
                    )
            self.assertEqual(storage, expected, layout)
            for name in storage:
                self.assertEqual(lowered.constants[name].untyped_storage().nbytes(), 0)
            targets = [n.target for n in graph.nodes if n.op == "call_function"]
            self.assertEqual(targets.count(triton_kernel_wrapper_functional), 2)
            self.assertEqual(targets.count(torch.ops.aten.copy_.default), 4)
            self.assertEqual(targets.count(torch.ops.triton.nvfp4_sdpa.default), 2)
            # Unlifting the program, which eliminates dead code, keeps them.
            unlifted = [n.target for n in lowered.module().graph.nodes]
            self.assertEqual(unlifted.count(triton_kernel_wrapper_functional), 2)
            self.assertNotIn(torch.ops.triton.sdpa.default, targets)

    def test_lowered_sequence_program_matches_the_neutral_op(self) -> None:
        torch.manual_seed(13)
        lowered, runtime = self._lowered(self.manifest())
        lowered.constants.update(runtime)
        module = lowered.module()
        flat = _Oracle.sequence(self.CAPACITY, self.HEAD_DIM)
        ring = _Oracle.sequence(self.CAPACITY, self.HEAD_DIM, self.WINDOW)
        self.addCleanup(flat.close)
        self.addCleanup(ring.close)
        for start, length in ((0, 8), (8, 1), (9, 1), (10, 6)):
            q, k, v, position = _inputs(start, length, self.HEAD_DIM)
            out = module(*self._module_args(q, k, v, position))
            expected = self._expected(((flat, 0), (ring, 0)), q, k, v, position)
            self.assertLess(_max_abs_diff(out, expected), 3e-2)

    def test_lowered_cell_program_matches_the_neutral_op(self) -> None:
        torch.manual_seed(14)
        lowered, runtime = self._lowered(self.manifest("cell"))
        lowered.constants.update(runtime)
        module = lowered.module()
        oracle = _Oracle.cells(self.CAPACITY, self.HEAD_DIM, (0, self.WINDOW))
        self.addCleanup(oracle.close)
        for groups in _INTERLEAVED:
            seq_ids, q, k, v, position = _batch(groups, self.HEAD_DIM)
            oracle.cache.declare_step(seq_ids)
            expected = self._expected(((oracle, 0), (oracle, 1)), q, k, v, position)
            plan = oracle.cache._plan
            width, read_len = plan.cells.numel(), plan.base.shape[-1]
            runtime[OFFGRAPH_KV_CELLS_FQN][:width] = plan.cells.to("cuda")
            runtime[OFFGRAPH_KV_READ_LEN_FQN].fill_(read_len)
            for window in (0, self.WINDOW):
                mask = runtime[offgraph_kv_mask_fqn(window)]
                mask.zero_()
                mask[0, 0, :width, :read_len] = plan.mask_for(window).to("cuda")
            out = module(*self._module_args(q, k, v, position))
            self.assertLess(_max_abs_diff(out, expected), 3e-2)

    def test_lowered_batched_sequence_program_matches_the_neutral_op(self) -> None:
        torch.manual_seed(24)
        max_segments = batched_sequence_max_segments(MAX_SEQS)
        manifest = self.manifest(
            "batched-sequence", max_seqs=MAX_SEQS, max_segments=max_segments
        )
        lowered, runtime = self._lowered(manifest)
        cols = MAX_SEQS + 1
        ring = min(self.CAPACITY, ring_physical_capacity(self.WINDOW, self.MAX_WRITE))
        width = nvfp4_kv_packed_dim(self.HEAD_DIM)
        for layer, rows in ((0, self.CAPACITY), (1, ring)):
            storage = lowered.constants[f"{OFFGRAPH_KV_FQN_PREFIX}layer_{layer}_k"]
            self.assertEqual(tuple(storage.shape), (1, rows * cols, N_KV_HEADS, width))
            self.assertEqual(storage.dtype, torch.uint8)
        lowered.constants.update(runtime)
        module = lowered.module()
        oracle = _Oracle.cells(
            4 * self.CAPACITY,
            self.HEAD_DIM,
            (0, self.WINDOW),
            BatchedSequenceReferenceCache,
        )
        self.addCleanup(oracle.close)
        for groups in BATCHED_SEQUENCE_STEPS:
            seq_ids, q, k, v, position = _batch(groups, self.HEAD_DIM)
            oracle.cache.declare_step(seq_ids)
            expected = self._expected(((oracle, 0), (oracle, 1)), q, k, v, position)
            seq_cols, seq_info, _ = batched_sequence_plan(
                seq_ids, position, self.MAX_WRITE, max_segments, MAX_SEQS
            )
            runtime[OFFGRAPH_KV_SEQ_COLS_FQN].copy_(seq_cols)
            runtime[OFFGRAPH_KV_SEQ_INFO_FQN].copy_(seq_info)
            out = module(*self._module_args(q, k, v, position))
            self.assertLess(_max_abs_diff(out, expected), 3e-2)


def _rotate(x, cos, sin):
    """rotate_interleaved of examples/models/muse-glimmer/model/model.py."""
    xc = x.float()
    x1, x2 = xc[..., 0::2], xc[..., 1::2]
    rotated = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return rotated.flatten(-2).to(x.dtype)


def _angles(position, inv_freq):
    freqs = torch.outer(position.float(), inv_freq)
    return torch.cos(freqs)[None, None], torch.sin(freqs)[None, None]


class _NormRopeAttention(torch.nn.Module):
    """Muse Glimmer's off-graph attention (``_offgraph_attention_forward``)
    from the [B, T, H, D] projections on: QK-norm, then RoPE on the flat
    layer and none (NoPE) on the ring layer."""

    def __init__(self, head_dim: int):
        super().__init__()
        self.register_buffer("inv_freq", _inv_freq(head_dim))

    def forward(self, q, k, v, position):
        q, k = (F.rms_norm(t, (t.shape[-1],), None, EPS) for t in (q, k))
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        cos, sin = _angles(position, self.inv_freq)
        pos = position.reshape(-1, 1)
        flat = torch.ops.kvcache.update_and_attend(
            _rotate(q, cos, sin), _rotate(k, cos, sin), v, pos, 0, SCALE, q.dtype
        )
        ring = torch.ops.kvcache.update_and_attend(q, k, v, pos, 1, SCALE, q.dtype)
        return flat + ring


# What the CUDA partitioner keeps whole in the edge program.
_PRESERVED = [
    torch.ops.aten.rms_norm.default,
    torch.ops.aten.outer.default,
    torch.ops.aten.stack.default,
]


class LowerOffGraphKVNVFP4FusedStoreTest(LowerOffGraphKVNVFP4PassTest):
    """The same lowered steps, with K's norm and RoPE in the graph: the NVFP4
    store takes them over and reads the [B, T, H, D] K/V directly."""

    TOKEN_DIM = 1

    def _module(self, head_dim):
        return _NormRopeAttention(head_dim)

    def _module_args(self, q, k, v, position):
        return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), position

    def _layer_inputs(self, q, k, v, position):
        inv_freq = _inv_freq(self.HEAD_DIM)
        q = F.rms_norm(q, (q.shape[-1],), None, EPS)
        return [
            (
                _rotate(q, *_angles(position, inv_freq)),
                _held(k, v, position, inv_freq, EPS),
            ),
            (q, _held(k, v, position, None, EPS)),
        ]

    def test_store_takes_over_k_norm_and_rope(self) -> None:
        manifests = (
            self.manifest(),
            self.manifest("cell"),
            self.manifest(
                "batched-sequence",
                max_seqs=MAX_SEQS,
                max_segments=batched_sequence_max_segments(MAX_SEQS),
            ),
        )
        for manifest in manifests:
            lowered, _ = self._lowered(manifest)
            targets = [n.target for n in lowered.graph.nodes if n.op == "call_function"]
            name = manifest["layout"]
            # Only Q's norm and RoPE are left; nothing transposes K or V.
            self.assertEqual(
                targets.count(exir_ops.edge.aten.rms_norm.default), 1, name
            )
            self.assertEqual(targets.count(exir_ops.edge.aten.stack.default), 1, name)
            self.assertEqual(
                targets.count(exir_ops.edge.aten.permute_copy.default), 1, name
            )
            stores = [
                n
                for n in lowered.graph.nodes
                if n.target is triton_kernel_wrapper_functional
            ]
            self.assertEqual(len(stores), 2, name)
            launches = [n.kwargs["kwargs"] for n in stores]
            self.assertEqual([a["HAS_ROPE"] for a in launches], [True, False], name)
            self.assertEqual([a["eps"] for a in launches], [EPS, EPS], name)
            self.assertEqual(launches[0]["INVF_ptr"].name, "b_inv_freq", name)
            # The module's own inputs, through views of the traced step.
            for launch in launches:
                self.assertEqual(launch["K_ptr"].args[0].name, "k", name)
                self.assertEqual(launch["V_ptr"].args[0].name, "v", name)


class _KPrologue(torch.nn.Module):
    """K's gainless norm and RoPE ahead of one neutral op, or the variants
    of them the NVFP4 store must leave in the graph."""

    def __init__(self, gain=False, shifted_rope=False, stack_dim=-1):
        super().__init__()
        self.register_buffer("inv_freq", _inv_freq(64, "cpu"))
        self.weight = torch.nn.Parameter(torch.ones(64)) if gain else None
        self.shifted_rope = shifted_rope
        self.stack_dim = stack_dim

    def forward(self, q, k, v, position):
        k = F.rms_norm(k, (64,), self.weight, EPS).transpose(1, 2)
        v = v.transpose(1, 2)
        rope_position = position + 1 if self.shifted_rope else position
        cos, sin = _angles(rope_position, self.inv_freq)
        xc = k.float()
        x1, x2 = xc[..., 0::2], xc[..., 1::2]
        rotated = [x1 * cos - x2 * sin, x1 * sin + x2 * cos]
        k = torch.stack(rotated, self.stack_dim).reshape(v.shape).to(v.dtype)
        return torch.ops.kvcache.update_and_attend(
            q, k, v, position.reshape(-1, 1), 0, SCALE, q.dtype
        )


class StorePrologueTest(unittest.TestCase):
    """What _store_prologue hands the NVFP4 store, on CPU edge programs."""

    def _prologue(self, module):
        q = torch.randn(1, N_Q_HEADS, 4, 64, dtype=torch.bfloat16)
        k, v = (torch.randn(1, 4, N_KV_HEADS, 64, dtype=torch.bfloat16) for _ in "kv")
        program = torch.export.export(module, (q, k, v, torch.arange(4)), strict=False)
        edge = to_edge(
            program,
            compile_config=EdgeCompileConfig(
                _check_ir_validity=False, preserve_ops=_PRESERVED
            ),
        ).exported_program()
        target = exir_ops.edge.kvcache.update_and_attend.default
        return _store_prologue(next(n for n in edge.graph.nodes if n.target == target))

    def test_takes_over_norm_and_rope_at_the_step_positions(self) -> None:
        prologue = self._prologue(_KPrologue())
        self.assertEqual(
            (prologue.k.name, prologue.v.name, prologue.k_norm_eps),
            ("k", "v", EPS),
        )
        self.assertEqual(prologue.inv_freq.name, "b_inv_freq")

    def test_leaves_a_norm_with_gain_in_the_graph(self) -> None:
        prologue = self._prologue(_KPrologue(gain=True))
        self.assertIsNone(prologue.k_norm_eps)
        self.assertIs(prologue.k.target, exir_ops.edge.aten.rms_norm.default)

    def test_leaves_rope_at_other_positions_and_other_shapes_in_the_graph(self):
        for module in (_KPrologue(shifted_rope=True), _KPrologue(stack_dim=0)):
            self.assertIsNone(self._prologue(module))


class _CellAttention(torch.nn.Module):
    def forward(self, q, k, v, position):
        return torch.ops.kvcache.update_and_attend(
            q, k, v, position.reshape(-1, 1), 0, SCALE, torch.bfloat16
        )


class OffGraphKVNVFP4CompileTest(unittest.TestCase):
    """AOTI compiles the NVFP4 store into the runtime-owned storage and the
    attention over its strided views, for a static one-token method and a
    dynamic one from two tokens, as the batching executor runs them."""

    MAX_CELLS = 512
    MAX_WRITE = 32

    @classmethod
    def setUpClass(cls) -> None:
        _skip_if_no_cuda()

    def _assert_lowers(self, fused=False, **layout) -> None:
        import torch._inductor.config as inductor_config

        layers = [{"layer_id": 0, "policy": "flat"}]
        module, token_dim = _CellAttention(), 2
        if fused:
            layers.append({"layer_id": 1, "policy": "ring", "window": 16})
            module, token_dim = _NormRopeAttention(128), 1
        manifest = json.dumps(
            {
                "version": 1,
                "kv_dtype": "nvfp4",
                "maximum_capacity": self.MAX_CELLS,
                "max_write": self.MAX_WRITE,
                "layers": layers,
                **layout,
            }
        ).encode()

        def args(length):
            q, k, v, position = _inputs(0, length, 128)
            if fused:
                return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), position
            return q, k, v, position

        t = torch.export.Dim("t", min=2, max=self.MAX_WRITE)
        programs = {
            "decode": torch.export.export(module, args(1), strict=True),
            "prefill": torch.export.export(
                module,
                args(8),
                dynamic_shapes=(*({token_dim: t},) * 3, {0: t}),
                strict=True,
            ),
        }

        def specs(name):
            return [
                CudaBackend.generate_method_name_compile_spec(name),
                CompileSpec(OFFGRAPH_KV_COMPILE_SPEC, manifest),
                CompileSpec(OFFGRAPH_KV_STEP_WIDTH_COMPILE_SPEC, b"3:0"),
                CompileSpec("low_memory_mode", b"ON"),
            ]

        with inductor_config.patch({"aot_inductor.precompile_headers": False}):
            lowered, code = run_and_get_cpp_code(
                to_edge_transform_and_lower,
                programs,
                partitioner={name: [CudaPartitioner(specs(name))] for name in programs},
                compile_config=EdgeCompileConfig(_check_ir_validity=False),
            )
        for name in programs:
            graph = lowered.exported_program(name).graph
            self.assertTrue(
                any("executorch_call_delegate" in str(n.target) for n in graph.nodes),
                name,
            )
        # The store writes the runtime-bound storage in place: no uint8 buffer
        # stands in for it and nothing copies it.
        launches = re.findall(
            r"^\s*call__nvfp4_kv_store_kernel_\d+\((.*)\);$", code, re.M
        )
        self.assertTrue(launches)
        for launch in launches:
            self.assertRegex(
                launch, r"__et_offgraph_kv_layer_(\d+)_k, __et_offgraph_kv_layer_\1_v"
            )
        self.assertNotRegex(
            code, r"aoti_torch_empty_strided\([^;]*cached_torch_dtype_uint8"
        )
        self.assertNotRegex(
            code, r"aoti_torch_(copy_|clone)\w*\(__et_offgraph_kv_layer"
        )

    def test_cell_layout_lowers(self) -> None:
        self._assert_lowers(layout="cell", max_cells=self.MAX_CELLS)

    @unittest.skipUnless(EXHAUSTIVE, "EXECUTORCH_CUDA_EXHAUSTIVE_TESTS=1")
    def test_sequence_layout_lowers(self) -> None:
        self._assert_lowers()

    def test_batched_sequence_layout_lowers(self) -> None:
        self._assert_lowers(
            layout="batched-sequence",
            max_seqs=MAX_SEQS,
            max_segments=batched_sequence_max_segments(MAX_SEQS),
        )

    def test_store_with_k_norm_and_rope_lowers(self) -> None:
        self._assert_lowers(fused=True, layout="cell", max_cells=self.MAX_CELLS)
        self._assert_lowers(
            fused=True,
            layout="batched-sequence",
            max_seqs=MAX_SEQS,
            max_segments=batched_sequence_max_segments(MAX_SEQS),
        )


if __name__ == "__main__":
    unittest.main()
