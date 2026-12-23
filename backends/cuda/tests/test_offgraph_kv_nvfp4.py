# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""NVFP4 storage of the off-graph KV cache, in the batched-sequence layout.

The same lowered steps as the BF16 cache, over packed NVFP4 rows. Each step is
checked three ways: against the neutral op fed the K/V the cache actually holds
(dequantized), within two BF16 ulps of the in-graph NVFP4 attention over each
sequence's column (sdpa_varlen reads it with other kernels and BF16 math), and
against the BF16 off-graph cache within NVFP4's quantization error.
"""

import json
import re
import unittest
from unittest import mock

import torch
import torch.nn.functional as F
from executorch.backends.cuda.cuda_backend import CudaBackend
from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
from executorch.backends.cuda.passes.lower_offgraph_kv import (
    _store_prologue,
    batched_sequence_max_segments,
    batched_sequence_step,
    LowerOffGraphKVPass,
    OFFGRAPH_KV_COMPILE_SPEC,
    OFFGRAPH_KV_FQN_PREFIX,
    offgraph_kv_layer_dtypes,
    OFFGRAPH_KV_SEQ_COLS_FQN,
    OFFGRAPH_KV_SEQ_INFO_FQN,
    OFFGRAPH_KV_STEP_WIDTH_COMPILE_SPEC,
    parse_offgraph_kv_manifest,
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
)
from executorch.backends.cuda.triton.kernels.quant_kv import (
    KV_FORMAT_BF16,
    KV_FORMAT_NVFP4,
)
from executorch.exir import EdgeCompileConfig, to_edge, to_edge_transform_and_lower
from executorch.exir.backend.compile_spec_schema import CompileSpec
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.extension.llm.cache.reference_cache import (
    BatchedSequenceReferenceCache,
    CacheConfig,
    LayerPolicy,
)
from executorch.extension.llm.cache.update_and_attend import REGISTRY
from torch._higher_order_ops.triton_kernel_wrap import triton_kernel_wrapper_functional
from torch._inductor.utils import run_and_get_cpp_code

N_KV_HEADS = 2
N_Q_HEADS = 4
SCALE = 0.125
HEAD_DIMS = sweep((64, 128), (64,))
MAX_SEQS = 3
# DFlash verify on the target's full-attention layers, as (seq, start, tokens)
# per step: a 16-row block per owner, causal over each owner's history, then
# each owner rolls back (SPECULATIVE_REWINDS: the (seq, length) pairs before a
# step) to its accepted length and the next block overwrites the rejected rows.
# Two one-row steps then read up to rolled-back ends next to rejected rows not
# yet overwritten, and a 72-row step, wider than sdpa_varlen's decode kernel
# takes, runs the by-segment kernels and the BF16 scratch. Every step carries
# one padding row, so the declared width is the widest step plus one.
SPECULATIVE_STEPS = (
    ((0, 0, 20), (1, 0, 9)),
    ((0, 20, 16), (1, 9, 16)),
    ((0, 24, 16), (1, 10, 16)),
    ((1, 12, 16), (0, 40, 1)),
    ((0, 41, 16), (1, 20, 16), (2, 0, 7)),
    ((0, 45, 1), (1, 30, 1)),
    ((0, 46, 16), (1, 31, 16), (2, 7, 40)),
)
SPECULATIVE_REWINDS = {
    2: ((0, 24), (1, 10)),
    3: ((1, 12),),
    4: ((1, 20),),
    5: ((0, 45), (1, 30)),
}
SPECULATIVE_CAPACITY = 64
SPECULATIVE_MAX_WRITE = 73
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


def _unpack(storage: torch.Tensor, head_dim: int):
    """The in-graph cache's code [B, H_kv, S, D/2] and scale [B, H_kv, S, D/16]
    views of packed storage [B, S, H_kv, D/2 + D/16]."""
    codes = storage[..., : head_dim // 2]
    scales = storage[..., head_dim // 2 :]
    return codes.transpose(1, 2), scales.transpose(1, 2)


def _columns(n):
    """The store's physical column count, as the device tensor it reads."""
    return torch.tensor([n], dtype=torch.int32, device="cuda")


def _store_at(k, v, slots, k_rows, v_rows, position=None, **fused) -> None:
    """nvfp4_kv_store writing token t into row ``slots[t]``: one row of S + 1
    columns, so the row rule is ``seq_cols`` and a slot of S, the scratch
    column past the storage, is dropped. RoPE rotates to ``position``."""
    position = slots if position is None else position
    columns = _columns(k_rows.shape[1] + 1)
    nvfp4_kv_store(k, v, position, k_rows, v_rows, 1, columns, slots, **fused)


def _held(k, v, position=None, inv_freq=None, k_norm_eps=None):
    """The K/V an NVFP4 cache holds for ``k``/``v``, dequantized (BHSD fp32);
    with ``k_norm_eps`` / ``inv_freq``, for K before its norm / RoPE."""
    head_dim = k.shape[-1]
    k_rows, v_rows = _packed(k.shape[2], head_dim)
    slots = torch.arange(k.shape[2], device="cuda")
    _store_at(
        k, v, slots, k_rows, v_rows, position, inv_freq=inv_freq, k_norm_eps=k_norm_eps
    )
    return tuple(
        nvfp4_kv_dequantize_reference(*_unpack(rows, head_dim))
        for rows in (k_rows, v_rows)
    )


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
    if not torch.cuda.is_available() or torch.version.hip is not None:
        raise unittest.SkipTest("NVIDIA CUDA required")


class _Oracle:
    """The neutral op over a reference cache, fed the dequantized K/V."""

    def __init__(self, cache) -> None:
        self._key = f"cuda-offgraph-nvfp4-{id(self)}"
        self.cache = cache
        REGISTRY.install(self._key, cache)

    @classmethod
    def batched(cls, capacity: int, head_dim: int, windows):
        return cls(
            BatchedSequenceReferenceCache(
                CacheConfig(
                    n_layers=len(windows),
                    n_kv_heads=N_KV_HEADS,
                    head_dim=head_dim,
                    capacity=capacity,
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


def _manifest(layout: str, **overrides) -> dict:
    manifest = {
        "version": 1,
        "layout": layout,
        "kv_dtype": "nvfp4",
        "maximum_capacity": 64,
        "max_write": 8,
        "layers": [
            {"layer_id": 0, "policy": "flat"},
            {"layer_id": 1, "policy": "ring", "window": 4},
        ],
    }
    if layout == "cell":
        manifest["max_cells"] = 64
    if layout == "batched-sequence":
        manifest["max_seqs"] = MAX_SEQS
        manifest["max_segments"] = batched_sequence_max_segments(MAX_SEQS)
    manifest.update(overrides)
    return manifest


class NVFP4ManifestTest(unittest.TestCase):
    def test_only_the_batched_sequence_layout_stores_nvfp4(self) -> None:
        for layout in ("sequence", "cell"):
            manifest = _manifest(layout, kv_dtype="bf16")
            manifest["layers"][0]["kv_dtype"] = "nvfp4"
            with self.subTest(layout), self.assertRaisesRegex(
                NotImplementedError,
                f"layer 0.*only for the batched-sequence layout, not '{layout}'",
            ):
                parse_offgraph_kv_manifest(json.dumps(manifest).encode())
        parsed = parse_offgraph_kv_manifest(
            json.dumps(_manifest("batched-sequence")).encode()
        )
        self.assertEqual(offgraph_kv_layer_dtypes(parsed), ["nvfp4", "nvfp4"])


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
            slots[5] = rows
            # One row past the storage, which a slot of `rows` must not reach.
            k_buf, v_buf = _packed(rows + 1, head_dim)
            k_rows, v_rows = k_buf[:, :rows], v_buf[:, :rows]
            _store_at(k, v, slots, k_rows, v_rows)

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
            packed = [t for rows_ in (k_rows, v_rows) for t in _unpack(rows_, head_dim)]
            for actual, expected in zip(packed, in_graph):
                self.assertTrue(torch.equal(actual, expected), head_dim)
            # Tokens at slots outside the storage are dropped, as the in-graph
            # write drops them.
            written = torch.zeros(rows, dtype=torch.bool, device="cuda")
            written[slots[(slots >= 0) & (slots < rows)]] = True
            self.assertFalse(k_rows[:, ~written].any())
            self.assertFalse(k_buf[:, rows].any() or v_buf[:, rows].any())

    def test_store_follows_the_training_scale_convention(self) -> None:
        # The activation quantizer's diagnostic block-scale convention reaches
        # the off-graph store: it still writes the in-graph write's bytes, and
        # an all-zero block gets the convention's 2**-9 floor (E4M3 byte 1).
        env = {"ET_CUDA_NVFP4_SCALE_CONVENTION": "training"}
        with mock.patch.dict("os.environ", env):
            self.test_store_writes_the_in_graph_write_bytes()
            _, k, v, _ = _inputs(0, 4, 64)
            k_rows, v_rows = _packed(4, 64)
            _store_at(
                k, torch.zeros_like(v), torch.arange(4, device="cuda"), k_rows, v_rows
            )
            self.assertTrue((_unpack(v_rows, 64)[1] == 1).all())

    def test_store_rejects_invalid_operands(self) -> None:
        _, k, v, pos = _inputs(0, 4, 64)
        ks, vs = _packed(8, 64)
        k_rows, v_rows = _bf16(8, 64)
        cols = torch.zeros_like(pos)
        cases = {
            "BF16 storage": lambda: nvfp4_kv_store(
                k, v, pos, k_rows, v_rows, 8, _columns(1), cols
            ),
            "K and V storage dtypes": lambda: nvfp4_kv_store(
                k, v, pos, ks, v_rows, 8, _columns(1), cols
            ),
            "non-positive rows": lambda: nvfp4_kv_store(
                k, v, pos, ks, vs, 0, _columns(1), cols
            ),
            "inv_freq shape": lambda: nvfp4_kv_store(
                k, v, pos, ks, vs, 8, _columns(1), cols, inv_freq=_inv_freq(128)
            ),
            # The kernel loads inv_freq as contiguous FP32.
            "strided inv_freq": lambda: nvfp4_kv_store(
                k, v, pos, ks, vs, 8, _columns(1), cols, inv_freq=_inv_freq(128)[::2]
            ),
            "BF16 inv_freq": lambda: nvfp4_kv_store(
                k,
                v,
                pos,
                ks,
                vs,
                8,
                _columns(1),
                cols,
                inv_freq=_inv_freq(64).bfloat16(),
            ),
            "host inv_freq": lambda: nvfp4_kv_store(
                k, v, pos, ks, vs, 8, _columns(1), cols, inv_freq=_inv_freq(64, "cpu")
            ),
            "negative eps": lambda: nvfp4_kv_store(
                k, v, pos, ks, vs, 8, _columns(1), cols, k_norm_eps=-1.0
            ),
            "seq_cols shape": lambda: nvfp4_kv_store(
                k, v, pos, ks, vs, 8, _columns(3), cols[:3]
            ),
            "int64 columns": lambda: nvfp4_kv_store(
                k, v, pos, ks, vs, 8, _columns(1).long(), cols
            ),
        }
        for name, store in cases.items():
            with self.subTest(name), self.assertRaisesRegex(
                ValueError, "nvfp4_kv_store"
            ):
                store()

    def test_store_rejects_tokens_sharing_a_row(self) -> None:
        # Column 0 of two holds a sequence, column 1 is the scratch.
        _, k, v, _ = _inputs(0, 2, 64)
        ks, vs = _packed(30, 64)
        cols = torch.zeros(2, dtype=torch.long, device="cuda")
        for position in ([3, 11], [3, -5]):
            position = torch.tensor(position, device="cuda")
            with self.assertRaisesRegex(ValueError, "two tokens write one storage row"):
                nvfp4_kv_store(k, v, position, ks, vs, 8, _columns(2), cols)
        # A row past the storage is not written, so tokens may share it.
        position = torch.tensor([20, 60], device="cuda")
        nvfp4_kv_store(k, v, position, ks, vs, 40, _columns(2), cols)
        self.assertFalse(ks.any() or vs.any())
        # Padding tokens of a static step all write the scratch column.
        position = torch.zeros(2, dtype=torch.long, device="cuda")
        nvfp4_kv_store(k, v, position, ks, vs, 8, _columns(2), torch.ones_like(cols))
        self.assertTrue(ks[0, 1].any())
        self.assertFalse(ks[0, 0].any() or ks[0, 2:].any())

    def test_store_rejects_columns_outside_the_layout(self) -> None:
        # Row 3's column 2 of two would be row 4's column 0, and its column -1
        # row 2's column 1: another token's slot inside the storage.
        _, k, v, _ = _inputs(0, 1, 64)
        ks, vs = _packed(30, 64)
        position = torch.tensor([3], device="cuda")
        for col, columns in ((2, 2), (-1, 2), (0, 0)):
            cols = torch.tensor([col], device="cuda")
            with self.subTest(col=col, columns=columns), self.assertRaisesRegex(
                ValueError, r"seq_cols in \[0, columns\)"
            ):
                nvfp4_kv_store(k, v, position, ks, vs, 8, _columns(columns), cols)
        self.assertFalse(ks.any() or vs.any())

    def test_fused_norm_and_rope_write_the_in_graph_write_bytes(self) -> None:
        # The batched-sequence row rule, with K before its norm and RoPE: token
        # t holds the bytes the in-graph write stores for it at its position.
        torch.manual_seed(5)
        tokens, rows, cols = 10, 24, 3
        for head_dim in HEAD_DIMS:
            _, k, v, _ = _inputs(0, tokens, head_dim)
            k = k * torch.logspace(-3, 2, tokens, device="cuda")[None, None, :, None]
            k = k.to(torch.bfloat16)
            # Distinct rows.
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
            slots = torch.remainder(position, rows) * cols + seq_cols
            k_rows, v_rows = _packed(rows * cols, head_dim)
            nvfp4_kv_store(
                k,
                v,
                position,
                k_rows,
                v_rows,
                rows,
                _columns(cols),
                seq_cols,
                inv_freq,
                EPS,
            )
            for actual, expected in zip((k_rows, v_rows), expected_rows):
                self.assertTrue(torch.equal(actual[0, slots], expected))
                self.assertEqual(
                    actual.flatten(2).any(-1).sum().item(), tokens, head_dim
                )

    def test_store_rows_follow_the_slot_rule(self) -> None:
        # The kernel's rows are torch.remainder(position, rows) * columns +
        # seq_cols, also for negative positions.
        torch.manual_seed(6)
        rows, cols = 7, 3
        _, k, v, _ = _inputs(0, 6, 64)
        position = torch.tensor([-9, -1, 0, 8, 16, 24], device="cuda")
        seq_cols = torch.tensor([2, 0, 1, 1, 0, 2], device="cuda")
        k_rows, v_rows = _packed(rows * cols, 64)
        nvfp4_kv_store(k, v, position, k_rows, v_rows, rows, _columns(cols), seq_cols)
        expected, _ = _packed(rows * cols, 64)
        slots = torch.remainder(position, rows) * cols + seq_cols
        _store_at(k, v, slots, expected, torch.empty_like(expected))
        self.assertTrue(torch.equal(k_rows, expected))

    def test_captured_store_reads_the_current_columns(self) -> None:
        # The column count is read on the device, so one captured store writes
        # at whatever physical width the runtime sets before each replay, below
        # the width the storage was sized for, with and without the fused K
        # norm and RoPE.
        torch.manual_seed(7)
        T, rows, head_dim = 8, 16, 64
        _, k, v, _ = _inputs(0, T, head_dim)
        position = torch.arange(T, device="cuda") + 5
        seq_cols = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], device="cuda")
        for fused in ({}, {"inv_freq": _inv_freq(head_dim), "k_norm_eps": EPS}):
            ks, vs = _packed(rows * 9, head_dim)
            columns = _columns(9)
            args = (k, v, position, ks, vs, rows, columns, seq_cols)
            nvfp4_kv_store(*args, **fused)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                nvfp4_kv_store(*args, **fused)
            for width in (3, 2, 9):
                ks.zero_()
                vs.zero_()
                columns.fill_(width)
                graph.replay()
                target = (position % rows) * width + seq_cols
                expected_k, expected_v = _packed(rows * 9, head_dim)
                _store_at(k, v, target, expected_k, expected_v, position, **fused)
                self.assertTrue(torch.equal(ks, expected_k), (fused, width))
                self.assertTrue(torch.equal(vs, expected_v), (fused, width))
                self.assertTrue(ks[0, target].flatten(1).any(-1).all())


def _batch(groups, head_dim):
    parts = [_inputs(start, length, head_dim) for _, start, length in groups]
    seq_ids = [seq for seq, _, length in groups for _ in range(length)]
    q, k, v = (torch.cat([p[i] for p in parts], dim=2) for i in range(3))
    return seq_ids, q, k, v, torch.cat([p[3] for p in parts])


def _seq_info(segments, columns: int) -> torch.Tensor:
    """``sdpa_varlen``'s five-field ``seq_info``: each (q_start, q_len, col,
    kv_end) segment with the storage's physical column count."""
    rows = [(*segment, columns) for segment in segments]
    return torch.tensor(rows, device="cuda", dtype=torch.int32)


def _random_rows(rows: int, cols: int, head_dim: int):
    """Two random packed storages [rows, cols, H_kv, D/2 + D/16] with E4M3
    scales in [0.5, 1), and the BF16 values they hold."""
    packed = []
    for _ in range(2):
        p = torch.randint(
            0,
            256,
            (rows, cols, N_KV_HEADS, nvfp4_kv_packed_dim(head_dim)),
            device="cuda",
            dtype=torch.uint8,
        )
        p[..., head_dim // 2 :] = 0x30 + p[..., head_dim // 2 :] % 8
        packed.append(p)
    held = [
        nvfp4_kv_dequantize_reference(
            p[..., : head_dim // 2], p[..., head_dim // 2 :]
        ).to(torch.bfloat16)
        for p in packed
    ]
    return packed, held


class SpeculativeStepTableTest(unittest.TestCase):
    """SPECULATIVE_STEPS' geometry, checked without a GPU."""

    def test_steps_fit_their_storage_and_cross_the_decode_limit(self) -> None:
        widths = [sum(n for *_, n in groups) + 1 for groups in SPECULATIVE_STEPS]
        self.assertLessEqual(max(widths), SPECULATIVE_MAX_WRITE)
        # sdpa_varlen's decode kernel takes up to 64 query rows.
        self.assertGreater(max(widths), 64)
        frontier = {}
        for i, groups in enumerate(SPECULATIVE_STEPS):
            frontier.update(SPECULATIVE_REWINDS.get(i, ()))
            for seq, start, n in groups:
                self.assertLess(seq, MAX_SEQS)
                self.assertEqual(start, frontier.get(seq, 0), (i, seq))
                self.assertLessEqual(start + n, SPECULATIVE_CAPACITY)
                frontier[seq] = start + n


class NVFP4BatchedSequenceStepTest(unittest.TestCase):
    """batched_sequence_step over NVFP4 columns: sdpa_varlen decodes them."""

    @classmethod
    def setUpClass(cls) -> None:
        _skip_if_no_cuda()

    def _run(
        self,
        steps,
        capacity,
        head_dim,
        window=0,
        max_write=16,
        rewinds=None,
        fused=False,
    ):
        """``rewinds`` maps a step's index to the (sequence, length) pairs the
        sequences roll back to before it; the device storage needs nothing,
        as the next step's positions overwrite the dropped rows. ``fused``
        hands the NVFP4 store K before its norm and RoPE, which it applies;
        the references get K normed and rotated here."""
        prologue = {}
        if fused:
            prologue = {"k_norm_eps": EPS, "inv_freq": _inv_freq(head_dim)}
        oracle = _Oracle.batched(4 * capacity, head_dim, (window,))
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
        for i, groups in enumerate(steps):
            for seq, length in (rewinds or {}).get(i, ()):
                oracle.cache.rewind(seq, length)
            seq_ids, q, k, v, position = _batch(groups, head_dim)
            self.assertLess(len(seq_ids), max_write, "no room for the padding row")
            if fused:
                # Rows far from unit RMS, so that the store's norm matters.
                rms = torch.logspace(-2, 2, k.shape[2], device="cuda", dtype=k.dtype)
                k = k * rms[:, None]
            # A static method one wider than the step: one padding row.
            width = len(seq_ids) + 1
            padded = [
                torch.cat([t, torch.randn_like(t[:, :, :1])], 2) for t in (q, k, v)
            ]
            pos = torch.cat([position, position.new_zeros(1)])
            k_ref = padded[1]
            if fused:
                k_ref = F.rms_norm(k_ref, (head_dim,), None, EPS)
                k_ref = _rotate(k_ref, *_angles(pos, prologue["inv_freq"]))
            oracle.cache.declare_step(seq_ids)
            expected = oracle.step(q, k_ref[:, :, :-1], v, position)
            seq_cols, seq_info = batched_sequence_plan(
                seq_ids, position, max_write, max_segments, cols - 1
            )
            segments = [row for row in seq_info.tolist() if row[1] > 0]
            step = (seq_cols, seq_info, SCALE, rows, cols, window, window > 0, True)
            out = batched_sequence_step(
                *padded, pos, k_rows, v_rows, *step, kv_dtype="nvfp4", **prologue
            )
            self.assertLess(_max_abs_diff(out[:, :, : width - 1], expected), 1e-2)
            self.assertTrue((out[:, :, width - 1 :] == 0).all())
            bf16 = batched_sequence_step(
                padded[0], k_ref, padded[2], pos, k_bf16, v_bf16, *step
            )
            self.assertLess(_rel(out, bf16), _BF16_REL_TOL)
            # Each sequence's column read as an in-graph cache.
            grid = (r.view(rows, cols, N_KV_HEADS, -1) for r in (k_rows, v_rows))
            k_grid, v_grid = grid
            for q_start, q_len, col, kv_end, _ in segments:
                seq_q = q[:, :, q_start : q_start + q_len]
                column = [g[:, col].unsqueeze(0) for g in (k_grid, v_grid)]
                kv_len = torch.tensor([kv_end], device="cuda")
                caches = [t.contiguous() for c in column for t in _unpack(c, head_dim)]
                if window:
                    in_graph = torch.ops.triton.nvfp4_sdpa(
                        seq_q, *caches, None, False, SCALE, kv_len, window
                    )
                else:
                    in_graph = torch.ops.triton.nvfp4_sdpa(
                        seq_q, *caches, None, True, SCALE, kv_len
                    )
                actual = out[:, :, q_start : q_start + q_len]
                # Other kernels, with BF16 probabilities where nvfp4_sdpa keeps
                # FP16 ones: within two BF16 ulps of outputs below 4.
                self.assertLess((actual - in_graph).abs().max().item(), 2**-5)
        return k_rows, v_rows, rows, cols

    def test_sequences_see_only_their_own_history(self) -> None:
        torch.manual_seed(20)
        for head_dim in HEAD_DIMS:
            self._run(BATCHED_SEQUENCE_STEPS, 32, head_dim)

    def test_speculative_verify_steps_overwrite_rejected_rows(self) -> None:
        # Also with the store's own K norm and RoPE, as a lowered target
        # step runs it.
        torch.manual_seed(26)
        for head_dim in HEAD_DIMS:
            for fused in (False, True):
                with self.subTest(head_dim=head_dim, fused=fused):
                    self._run(
                        SPECULATIVE_STEPS,
                        SPECULATIVE_CAPACITY,
                        head_dim,
                        max_write=SPECULATIVE_MAX_WRITE,
                        rewinds=SPECULATIVE_REWINDS,
                        fused=fused,
                    )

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
                info = _seq_info(segments + [(0, 0, 0, 0)], 3)
                step = (info, SCALE, causal, window, 0)
                got, want = (
                    torch.ops.triton.sdpa_varlen(
                        q, *kv, *step, context_window=context_window, kv_format=fmt
                    )
                    for kv, fmt in ((packed, KV_FORMAT_NVFP4), (held, KV_FORMAT_BF16))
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
            info = _seq_info(segments + [(0, 0, 0, 0)] * 4, 5)
            step = (info, SCALE, causal, window, ring)
            for width in sorted({t, max(t, 80)}):
                got, want = (
                    torch.ops.triton.sdpa_varlen(
                        q[:, :, :width],
                        *kv,
                        *step,
                        context_window=context_window,
                        kv_format=fmt,
                    )
                    for kv, fmt in ((packed, KV_FORMAT_NVFP4), (held, KV_FORMAT_BF16))
                )
                for s, n, _, _ in segments:
                    rows = slice(s, s + n)
                    self.assertLess(
                        _rel(got[:, :, rows], want[:, :, rows]), 1e-2, (segments, width)
                    )

    def test_rejects_storage_it_cannot_read(self) -> None:
        info = _seq_info([(0, 1, 0, 1)], 2)

        def rows(width, dtype=torch.uint8):
            return torch.zeros(8, 2, N_KV_HEADS, width, device="cuda", dtype=dtype)

        def query(head_dim):
            return torch.zeros(
                1, N_Q_HEADS, 1, head_dim, device="cuda", dtype=torch.bfloat16
            )

        cases = (
            (64, rows(64), rows(64), "must hold 36 elements per head"),
            (64, rows(36), rows(36, torch.int8), "torch.uint8 for nvfp4 storage"),
            (16, rows(9), rows(9), r"power of two in \[32, 256\]"),
            (64, rows(72)[..., :36], rows(72)[..., :36], "contiguous past the column"),
        )
        for head_dim, key, value, message in cases:
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                torch.ops.triton.sdpa_varlen(
                    query(head_dim),
                    key,
                    value,
                    info,
                    SCALE,
                    kv_format=KV_FORMAT_NVFP4,
                )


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
    def manifest(cls, **overrides) -> dict:
        manifest = {
            "version": 1,
            "layout": "batched-sequence",
            "kv_dtype": "nvfp4",
            "maximum_capacity": cls.CAPACITY,
            "max_write": cls.MAX_WRITE,
            "max_seqs": MAX_SEQS,
            "max_segments": batched_sequence_max_segments(MAX_SEQS),
            "layers": [
                {"layer_id": 0, "policy": "flat"},
                {"layer_id": 1, "policy": "ring", "window": cls.WINDOW},
            ],
        }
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

    def _run_steps(self, lowered, runtime, quantized_layers=(0, 1)) -> None:
        """The lowered program over BATCHED_SEQUENCE_STEPS against the neutral
        op, fed what each layer's cache holds."""
        max_segments = batched_sequence_max_segments(MAX_SEQS)
        lowered.constants.update(runtime)
        module = lowered.module()
        oracle = _Oracle.batched(4 * self.CAPACITY, self.HEAD_DIM, (0, self.WINDOW))
        self.addCleanup(oracle.close)
        for groups in BATCHED_SEQUENCE_STEPS:
            seq_ids, q, k, v, position = _batch(groups, self.HEAD_DIM)
            oracle.cache.declare_step(seq_ids)
            expected = sum(
                oracle.step(
                    layer_q,
                    None,
                    None,
                    position,
                    layer,
                    held if layer in quantized_layers else (k.float(), v.float()),
                )
                for layer, (layer_q, held) in enumerate(
                    self._layer_inputs(q, k, v, position)
                )
            )
            seq_cols, seq_info = batched_sequence_plan(
                seq_ids, position, self.MAX_WRITE, max_segments, MAX_SEQS
            )
            runtime[OFFGRAPH_KV_SEQ_COLS_FQN].copy_(seq_cols)
            runtime[OFFGRAPH_KV_SEQ_INFO_FQN].copy_(seq_info)
            out = module(*self._module_args(q, k, v, position))
            self.assertLess(_max_abs_diff(out, expected), 3e-2)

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

    def test_layers_store_their_own_format(self) -> None:
        # An NVFP4 flat layer beside a BF16 ring, as Muse Glimmer stores them.
        cols = MAX_SEQS + 1
        ring = min(self.CAPACITY, ring_physical_capacity(self.WINDOW, self.MAX_WRITE))
        manifest = self.manifest()
        manifest["layers"][1]["kv_dtype"] = "bf16"
        parsed = parse_offgraph_kv_manifest(json.dumps(manifest).encode())
        self.assertEqual(offgraph_kv_layer_dtypes(parsed), ["nvfp4", "bf16"])
        lowered, runtime = self._lowered(manifest)
        storage = {
            name: (tuple(value.shape), value.dtype)
            for name, value in lowered.constants.items()
            if "layer_" in name
        }
        width = nvfp4_kv_packed_dim(self.HEAD_DIM)
        prefix = OFFGRAPH_KV_FQN_PREFIX
        self.assertEqual(
            storage,
            {
                f"{prefix}layer_0_{kv}": (
                    (1, self.CAPACITY * cols, N_KV_HEADS, width),
                    torch.uint8,
                )
                for kv in "kv"
            }
            | {
                f"{prefix}layer_1_{kv}": (
                    (1, ring * cols, N_KV_HEADS, self.HEAD_DIM),
                    torch.bfloat16,
                )
                for kv in "kv"
            },
        )
        for name in storage:
            self.assertEqual(lowered.constants[name].untyped_storage().nbytes(), 0)
        targets = [
            n.target
            for n in lowered.graph_module.graph.nodes
            if n.op == "call_function"
        ]
        self.assertEqual(targets.count(triton_kernel_wrapper_functional), 1)
        self.assertEqual(targets.count(torch.ops.triton.sdpa_varlen.default), 2)
        # Unlifting the program, which eliminates dead code, keeps the store.
        unlifted = [n.target for n in lowered.module().graph.nodes]
        self.assertEqual(unlifted.count(triton_kernel_wrapper_functional), 1)
        torch.manual_seed(15)
        self._run_steps(lowered, runtime, quantized_layers=(0,))

    def test_lowered_batched_sequence_program_matches_the_neutral_op(self) -> None:
        torch.manual_seed(24)
        lowered, runtime = self._lowered(self.manifest())
        cols = MAX_SEQS + 1
        ring = min(self.CAPACITY, ring_physical_capacity(self.WINDOW, self.MAX_WRITE))
        width = nvfp4_kv_packed_dim(self.HEAD_DIM)
        for layer, rows in ((0, self.CAPACITY), (1, ring)):
            storage = lowered.constants[f"{OFFGRAPH_KV_FQN_PREFIX}layer_{layer}_k"]
            self.assertEqual(tuple(storage.shape), (1, rows * cols, N_KV_HEADS, width))
            self.assertEqual(storage.dtype, torch.uint8)
        self._run_steps(lowered, runtime)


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
    from the [B, T, H, D] projections on: QK-norm, then RoPE on one layer and
    none (NoPE) on the other. The model's sliding-window (ring) layers use
    RoPE and its global (flat) layers NoPE: ``rope_layer=1``."""

    def __init__(self, head_dim: int, rope_layer: int = 1):
        super().__init__()
        self.register_buffer("inv_freq", _inv_freq(head_dim))
        self.rope_layer = rope_layer

    def forward(self, q, k, v, position):
        q, k = (F.rms_norm(t, (t.shape[-1],), None, EPS) for t in (q, k))
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        cos, sin = _angles(position, self.inv_freq)
        pos = position.reshape(-1, 1)
        out = 0
        for layer in (0, 1):
            layer_q, layer_k = q, k
            if layer == self.rope_layer:
                layer_q, layer_k = _rotate(q, cos, sin), _rotate(k, cos, sin)
            out = out + torch.ops.kvcache.update_and_attend(
                layer_q, layer_k, v, pos, layer, SCALE, q.dtype
            )
        return out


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
    ROPE_LAYER = 1

    # Its BF16 reference feeds the module's raw K/V; covered without the fusion.
    @unittest.skip("covered by LowerOffGraphKVNVFP4PassTest")
    def test_layers_store_their_own_format(self) -> None:
        pass

    def _module(self, head_dim):
        return _NormRopeAttention(head_dim, self.ROPE_LAYER)

    def _module_args(self, q, k, v, position):
        return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), position

    def _layer_inputs(self, q, k, v, position):
        inv_freq = _inv_freq(self.HEAD_DIM)
        q = F.rms_norm(q, (q.shape[-1],), None, EPS)
        rope = (
            _rotate(q, *_angles(position, inv_freq)),
            _held(k, v, position, inv_freq, EPS),
        )
        nope = (q, _held(k, v, position, None, EPS))
        return [rope if layer == self.ROPE_LAYER else nope for layer in (0, 1)]

    def test_store_takes_over_k_norm_and_rope(self) -> None:
        lowered, _ = self._lowered(self.manifest())
        targets = [n.target for n in lowered.graph.nodes if n.op == "call_function"]
        # Only Q's norm and RoPE are left; nothing transposes K or V.
        self.assertEqual(targets.count(exir_ops.edge.aten.rms_norm.default), 1)
        self.assertEqual(targets.count(exir_ops.edge.aten.stack.default), 1)
        self.assertEqual(targets.count(exir_ops.edge.aten.permute_copy.default), 1)
        stores = [
            n
            for n in lowered.graph.nodes
            if n.target is triton_kernel_wrapper_functional
        ]
        self.assertEqual(len(stores), 2)
        launches = [n.kwargs["kwargs"] for n in stores]
        self.assertEqual(
            [a["HAS_ROPE"] for a in launches],
            [layer == self.ROPE_LAYER for layer in (0, 1)],
        )
        self.assertEqual([a["eps"] for a in launches], [EPS, EPS])
        self.assertEqual(launches[self.ROPE_LAYER]["INVF_ptr"].name, "b_inv_freq")
        # The module's own inputs, through views of the traced step.
        for launch in launches:
            self.assertEqual(launch["K_ptr"].args[0].name, "k")
            self.assertEqual(launch["V_ptr"].args[0].name, "v")


class LowerOffGraphKVNVFP4FusedStoreFlatRopeTest(LowerOffGraphKVNVFP4FusedStoreTest):
    """The other assignment: RoPE fused into the flat layer's store."""

    ROPE_LAYER = 0


class _KPrologue(torch.nn.Module):
    """K's gainless norm and RoPE ahead of one neutral op, or the variants
    of them the NVFP4 store must leave in the graph."""

    def __init__(self, gain=False, shifted_rope=False, stack_dim=-1):
        super().__init__()
        self.register_buffer("inv_freq", _inv_freq(64, "cpu"))
        self.weight = torch.nn.Parameter(torch.ones(64)) if gain else None
        self.shifted_rope = shifted_rope
        self.stack_dim = stack_dim

    def forward(self, q, k, v, position, inv_freq=None):
        k = F.rms_norm(k, (64,), self.weight, EPS).transpose(1, 2)
        v = v.transpose(1, 2)
        rope_position = position + 1 if self.shifted_rope else position
        inv_freq = self.inv_freq if inv_freq is None else inv_freq
        cos, sin = _angles(rope_position, inv_freq)
        xc = k.float()
        x1, x2 = xc[..., 0::2], xc[..., 1::2]
        rotated = [x1 * cos - x2 * sin, x1 * sin + x2 * cos]
        k = torch.stack(rotated, self.stack_dim).reshape(v.shape).to(v.dtype)
        return torch.ops.kvcache.update_and_attend(
            q, k, v, position.reshape(-1, 1), 0, SCALE, q.dtype
        )


class StorePrologueTest(unittest.TestCase):
    """What _store_prologue hands the NVFP4 store, on CPU edge programs."""

    def _prologue(self, module, *inv_freq):
        q = torch.randn(1, N_Q_HEADS, 4, 64, dtype=torch.bfloat16)
        k, v = (torch.randn(1, 4, N_KV_HEADS, 64, dtype=torch.bfloat16) for _ in "kv")
        program = torch.export.export(
            module, (q, k, v, torch.arange(4), *inv_freq), strict=False
        )
        edge = to_edge(
            program,
            compile_config=EdgeCompileConfig(
                _check_ir_validity=False, preserve_ops=_PRESERVED
            ),
        ).exported_program()
        target = exir_ops.edge.kvcache.update_and_attend.default
        node = next(n for n in edge.graph.nodes if n.target == target)
        return _store_prologue(node, rope=True)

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

    def test_takes_over_rope_only_with_a_contiguous_inv_freq(self) -> None:
        # The store loads inv_freq with unit stride.
        inv_freq = _inv_freq(128, "cpu")
        prologue = self._prologue(_KPrologue(), inv_freq[:32])
        self.assertEqual(prologue.inv_freq.name, "inv_freq")
        self.assertIsNone(self._prologue(_KPrologue(), inv_freq[::2]))


class _Attention(torch.nn.Module):
    def forward(self, q, k, v, position):
        return torch.ops.kvcache.update_and_attend(
            q, k, v, position.reshape(-1, 1), 0, SCALE, torch.bfloat16
        )


class OffGraphKVNVFP4CompileTest(unittest.TestCase):
    """AOTI compiles the NVFP4 store into the runtime-owned storage, for a
    static one-token method and a dynamic one from two tokens, as the batching
    executor runs them."""

    MAX_CONTEXT = 512
    MAX_WRITE = 32

    @classmethod
    def setUpClass(cls) -> None:
        _skip_if_no_cuda()

    def _assert_lowers(self, fused=False) -> None:
        import torch._inductor.config as inductor_config

        layers = [{"layer_id": 0, "policy": "flat"}]
        module, token_dim = _Attention(), 2
        if fused:
            layers.append({"layer_id": 1, "policy": "ring", "window": 16})
            module, token_dim = _NormRopeAttention(128), 1

        manifest = json.dumps(
            {
                "version": 1,
                "layout": "batched-sequence",
                "kv_dtype": "nvfp4",
                "maximum_capacity": self.MAX_CONTEXT,
                "max_write": self.MAX_WRITE,
                "max_seqs": MAX_SEQS,
                "max_segments": batched_sequence_max_segments(MAX_SEQS),
                "layers": layers,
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
            # The physical column count, read in place from the runtime's
            # step buffer.
            self.assertIn(OFFGRAPH_KV_SEQ_INFO_FQN, launch)
        self.assertNotRegex(
            code, r"aoti_torch_empty_strided\([^;]*cached_torch_dtype_uint8"
        )
        self.assertNotRegex(
            code, r"aoti_torch_(copy_|clone)\w*\(__et_offgraph_kv_layer"
        )

    def test_batched_sequence_layout_lowers(self) -> None:
        self._assert_lowers()

    def test_store_with_k_norm_and_rope_lowers(self) -> None:
        self._assert_lowers(fused=True)


if __name__ == "__main__":
    unittest.main()
