# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""q4_gs32_zpf16 off-graph KV storage per layer in the batched-sequence layout.

A q4_gs32_zpf16 flat layer beside a BF16 ring layer, as a full-attention and a
sliding-window layer lower: the q4_gs32_zpf16 layer declares packed uint8
storage, writes it with ``q4_gs32_zpf16_kv_store`` and reads it with
``sdpa_varlen``'s q4_gs32_zpf16 tiles. The oracle is the neutral op over the
K/V q4_gs32_zpf16 storage holds (each token's K and V quantized and
dequantized), against the BF16 values for the BF16 layer.
"""

import json
import re
import unittest

import torch
from executorch.backends.cuda.cuda_backend import CudaBackend
from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
from executorch.backends.cuda.passes.lower_offgraph_kv import (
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
from executorch.backends.cuda.tests.offgraph_kv_test_utils import (
    batched_sequence_plan,
    BATCHED_SEQUENCE_STEPS,
)
from executorch.backends.cuda.triton.kernels.quant_kv import (
    KV_FORMAT_BF16,
    KV_FORMAT_Q4_GS32_ZPF16,
    KV_FORMATS,
    q4_gs32_zpf16_kv_dequantize_reference,
    q4_gs32_zpf16_kv_packed_dim,
    q4_gs32_zpf16_kv_quantize_reference,
)
from executorch.exir import EdgeCompileConfig, to_edge, to_edge_transform_and_lower
from executorch.exir.backend.compile_spec_schema import CompileSpec
from executorch.extension.llm.cache.reference_cache import (
    BatchedSequenceReferenceCache,
    CacheConfig,
    LayerPolicy,
)
from executorch.extension.llm.cache.update_and_attend import REGISTRY
from executorch.extension.llm.export.model_metadata import OFFGRAPH_KV_FORMATS
from torch._higher_order_ops.triton_kernel_wrap import triton_kernel_wrapper_functional
from torch._inductor.utils import run_and_get_cpp_code

N_KV_HEADS = 2
N_Q_HEADS = 4
HEAD_DIM = 64
SCALE = 0.125
CAPACITY = 32
MAX_WRITE = 8
MAX_SEQS = 3
MAX_SEGMENTS = batched_sequence_max_segments(MAX_SEQS)
WINDOW = 4
ROW = q4_gs32_zpf16_kv_packed_dim(HEAD_DIM)
LAYER_DTYPES = ("q4_gs32_zpf16", "bf16")


def _held(x):
    """K or V as q4_gs32_zpf16 storage holds it."""
    return q4_gs32_zpf16_kv_dequantize_reference(q4_gs32_zpf16_kv_quantize_reference(x))


def _manifest(layout="batched-sequence", **overrides) -> dict:
    manifest = {
        "version": 1,
        "layout": layout,
        "maximum_capacity": CAPACITY,
        "max_write": MAX_WRITE,
        "layers": [
            {"layer_id": 0, "policy": "flat", "kv_dtype": "q4_gs32_zpf16"},
            {"layer_id": 1, "policy": "ring", "window": WINDOW},
        ],
    }
    if layout == "batched-sequence":
        manifest.update(max_seqs=MAX_SEQS, max_segments=MAX_SEGMENTS)
    if layout == "cell":
        manifest["max_cells"] = CAPACITY
    manifest.update(overrides)
    return manifest


def _parse(manifest: dict) -> dict:
    return parse_offgraph_kv_manifest(json.dumps(manifest).encode())


class _FlatAndRing(torch.nn.Module):
    def forward(self, q, k, v, position):
        flat = torch.ops.kvcache.update_and_attend(
            q, k, v, position, 0, SCALE, torch.bfloat16
        )
        ring = torch.ops.kvcache.update_and_attend(
            q, k, v, position, 1, SCALE, torch.bfloat16
        )
        return flat + ring


def _inputs(length: int, head_dim: int = HEAD_DIM):
    q, k, v = (
        torch.randn(1, h, length, head_dim, device="cuda", dtype=torch.bfloat16)
        for h in (N_Q_HEADS, N_KV_HEADS, N_KV_HEADS)
    )
    return q, k, v, torch.arange(length, device="cuda").reshape(-1, 1)


def _batch(groups):
    """Packs (seq_id, start, length) groups onto one token axis."""
    seq_ids = [seq for seq, _, length in groups for _ in range(length)]
    position = torch.cat([torch.arange(s, s + n, device="cuda") for _, s, n in groups])
    q, k, v, _ = _inputs(len(seq_ids))
    return seq_ids, q, k, v, position


class _Oracle:
    """The neutral op over every sequence's own history, per layer."""

    def __init__(self) -> None:
        self._cache = BatchedSequenceReferenceCache(
            CacheConfig(
                n_layers=2,
                n_kv_heads=N_KV_HEADS,
                head_dim=HEAD_DIM,
                capacity=4 * CAPACITY,
                dtype=torch.float32,
                layers=(LayerPolicy.flat(), LayerPolicy.ring(WINDOW)),
            )
        )
        self._key = f"cuda-offgraph-q4_gs32_zpf16-{id(self)}"
        REGISTRY.install(self._key, self._cache)

    def step(self, seq_ids, q, k, v, position):
        self._cache.declare_step(seq_ids)
        with REGISTRY.active(self._key):
            return [
                torch.ops.kvcache.update_and_attend(
                    q.float().cpu(),
                    *(x.float().cpu() for x in kv),
                    position.reshape(-1, 1).cpu(),
                    layer_id,
                    SCALE,
                    torch.float32,
                )
                for layer_id, kv in enumerate(((_held(k), _held(v)), (k, v)))
            ]

    def close(self) -> None:
        REGISTRY.uninstall(self._key)


def _skip_if_no_cuda() -> None:
    if not torch.cuda.is_available():
        raise unittest.SkipTest("CUDA not available")


class ManifestTest(unittest.TestCase):
    def test_format_ids_are_the_published_ones(self) -> None:
        # The id a lowered layer passes to sdpa_varlen is the one its program
        # publishes for the runtime.
        self.assertEqual(
            {fmt.name: i for i, fmt in KV_FORMATS.items()}, OFFGRAPH_KV_FORMATS
        )

    def test_layers_name_their_storage(self) -> None:
        parsed = _parse(_manifest())
        self.assertEqual(parsed["kv_dtype"], "bf16")
        self.assertEqual(offgraph_kv_layer_dtypes(parsed), list(LAYER_DTYPES))
        uniform = _manifest(kv_dtype="q4_gs32_zpf16")
        del uniform["layers"][0]["kv_dtype"]
        self.assertEqual(
            offgraph_kv_layer_dtypes(_parse(uniform)), ["q4_gs32_zpf16"] * 2
        )

    def test_rejects_storage_it_cannot_lower(self) -> None:
        bad_layer = _manifest()
        bad_layer["layers"][1]["kv_dtype"] = "fp8"
        cases = {
            "invalid off-graph KV dtype 'fp8'": (_manifest(kv_dtype="fp8"), bad_layer),
            "needs the batched-sequence layout": (
                _manifest("sequence"),
                _manifest("cell"),
            ),
        }
        for message, manifests in cases.items():
            for manifest in manifests:
                with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                    _parse(manifest)
        sparse = _manifest()
        sparse["layers"][1]["layer_id"] = 2
        with self.assertRaisesRegex(ValueError, "layer ids must be 0..n-1"):
            offgraph_kv_layer_dtypes(_parse(sparse))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class Q4Gs32Zpf16StepTest(unittest.TestCase):
    """batched_sequence_step over q4_gs32_zpf16 storage: the store writes the
    reference bytes of each token at its column's row, and attention matches
    the neutral op over the K/V those rows hold."""

    def test_flat_and_ring_steps_match_the_oracle(self) -> None:
        torch.manual_seed(40)
        oracle = _Oracle()
        self.addCleanup(oracle.close)
        cols = MAX_SEQS + 1
        ring_rows = ring_physical_capacity(WINDOW, MAX_WRITE)
        storage = {
            "q4_gs32_zpf16": [
                torch.zeros(1, CAPACITY * cols, N_KV_HEADS, ROW, device="cuda").byte()
                for _ in range(2)
            ],
            "bf16": [
                torch.zeros(
                    1, ring_rows * cols, N_KV_HEADS, HEAD_DIM, device="cuda"
                ).bfloat16()
                for _ in range(2)
            ],
        }
        # Each written row's K and V, and which rows were written.
        written = torch.zeros(CAPACITY, cols, dtype=torch.bool)
        kv = [
            torch.zeros(CAPACITY, cols, N_KV_HEADS, HEAD_DIM).bfloat16()
            for _ in range(2)
        ]
        for groups in BATCHED_SEQUENCE_STEPS:
            seq_ids, q, k, v, position = _batch(groups)
            flat, ring = oracle.step(seq_ids, q, k, v, position)
            seq_cols, seq_info = batched_sequence_plan(
                seq_ids, position, MAX_WRITE, MAX_SEGMENTS, MAX_SEQS
            )
            for kv_dtype, rows, window, want in (
                ("q4_gs32_zpf16", CAPACITY, 0, flat),
                ("bf16", ring_rows, WINDOW, ring),
            ):
                out = batched_sequence_step(
                    q,
                    k,
                    v,
                    position,
                    *storage[kv_dtype],
                    seq_cols,
                    seq_info,
                    SCALE,
                    rows,
                    cols,
                    window,
                    window > 0,
                    True,
                    kv_dtype=kv_dtype,
                )
                diff = (out.float().cpu() - want).abs().max().item()
                self.assertLess(diff, 2e-2, (groups, kv_dtype))
            slots = (position.cpu(), torch.tensor(seq_ids))
            written[slots] = True
            for stored, x in zip(kv, (k, v)):
                stored[slots] = x[0].transpose(0, 1).cpu()
        # The written rows hold exactly each token's reference bytes.
        for rows, stored in zip(storage["q4_gs32_zpf16"], kv):
            got = rows.view(CAPACITY, cols, N_KV_HEADS, ROW).cpu()[written]
            want = q4_gs32_zpf16_kv_quantize_reference(stored[written])
            self.assertTrue(torch.equal(got, want))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class LowerQ4Gs32Zpf16Test(unittest.TestCase):
    def _lowered(self, manifest=None, head_dim=HEAD_DIM):
        t = torch.export.Dim("t", min=1, max=MAX_WRITE)
        program = torch.export.export(
            _FlatAndRing(),
            _inputs(MAX_WRITE, head_dim),
            dynamic_shapes=({2: t}, {2: t}, {2: t}, {0: t}),
            strict=False,
        )
        edge = to_edge(
            program, compile_config=EdgeCompileConfig(_check_ir_validity=False)
        ).exported_program()
        return LowerOffGraphKVPass(_parse(manifest or _manifest()))(edge)

    def test_declares_packed_storage_and_reads_it_with_its_format(self) -> None:
        lowered = self._lowered()
        cols = MAX_SEQS + 1
        ring = ring_physical_capacity(WINDOW, MAX_WRITE)
        for layer, shape, dtype in (
            (0, (1, CAPACITY * cols, N_KV_HEADS, ROW), torch.uint8),
            (1, (1, ring * cols, N_KV_HEADS, HEAD_DIM), torch.bfloat16),
        ):
            for kv in "kv":
                storage = lowered.constants[
                    f"{OFFGRAPH_KV_FQN_PREFIX}layer_{layer}_{kv}"
                ]
                self.assertEqual((tuple(storage.shape), storage.dtype), (shape, dtype))
        nodes = [n for n in lowered.graph.nodes if n.op == "call_function"]
        stores = [n for n in nodes if n.target is triton_kernel_wrapper_functional]
        self.assertEqual(len(stores), 1)
        formats = sorted(
            n.kwargs.get("kv_format", n.args[11] if len(n.args) > 11 else 0)
            for n in nodes
            if n.target == torch.ops.triton.sdpa_varlen.default
        )
        self.assertEqual(formats, [KV_FORMAT_BF16, KV_FORMAT_Q4_GS32_ZPF16])

    def test_rejects_head_dims_q4_gs32_zpf16_cannot_pack(self) -> None:
        with self.assertRaisesRegex(ValueError, "power-of-two head_dim >= 32"):
            self._lowered(head_dim=16)

    def test_lowered_program_matches_the_step_and_the_oracle(self) -> None:
        torch.manual_seed(41)
        lowered = self._lowered()
        runtime = {}
        for name, value in list(lowered.constants.items()):
            if name.startswith(OFFGRAPH_KV_FQN_PREFIX):
                runtime[name] = torch.zeros(
                    value.shape, device="cuda", dtype=value.dtype
                )
                lowered.constants[name] = runtime[name]
        module = lowered.module()
        storage = {
            name: torch.zeros_like(value)
            for name, value in runtime.items()
            if "layer_" in name
        }
        oracle = _Oracle()
        self.addCleanup(oracle.close)
        cols = MAX_SEQS + 1
        ring = ring_physical_capacity(WINDOW, MAX_WRITE)
        for groups in BATCHED_SEQUENCE_STEPS:
            seq_ids, q, k, v, position = _batch(groups)
            expected = oracle.step(seq_ids, q, k, v, position)
            seq_cols, seq_info = batched_sequence_plan(
                seq_ids, position, MAX_WRITE, MAX_SEGMENTS, MAX_SEQS
            )
            runtime[OFFGRAPH_KV_SEQ_COLS_FQN].copy_(seq_cols)
            runtime[OFFGRAPH_KV_SEQ_INFO_FQN].copy_(seq_info)
            out = module(q, k, v, position.reshape(-1, 1))
            layers = [
                batched_sequence_step(
                    q,
                    k,
                    v,
                    position,
                    storage[f"{OFFGRAPH_KV_FQN_PREFIX}layer_{layer}_k"],
                    storage[f"{OFFGRAPH_KV_FQN_PREFIX}layer_{layer}_v"],
                    seq_cols,
                    seq_info,
                    SCALE,
                    rows,
                    cols,
                    window,
                    window > 0,
                    True,
                    torch.bfloat16,
                    kv_dtype=kv_dtype,
                )
                for layer, (kv_dtype, rows, window) in enumerate(
                    (("q4_gs32_zpf16", CAPACITY, 0), ("bf16", ring, WINDOW))
                )
            ]
            self.assertTrue(torch.equal(out, layers[0] + layers[1]), groups)
            for got, want in zip(layers, expected):
                diff = (got.float().cpu() - want).abs().max().item()
                self.assertLess(diff, 2e-2, groups)
        for name, value in storage.items():
            self.assertTrue(torch.equal(runtime[name], value), name)


class Q4Gs32Zpf16CompileTest(unittest.TestCase):
    """AOTI compiles the q4_gs32_zpf16 store into the runtime-owned storage and the
    attention over it, for a static one-token method and a dynamic one: every
    kernel reads and writes the storage in place. The runtime binds fewer rows
    than declared, so a copy would read past its allocation."""

    @classmethod
    def setUpClass(cls) -> None:
        _skip_if_no_cuda()

    def test_store_and_attention_use_the_storage_in_place(self) -> None:
        import torch._inductor.config as inductor_config

        manifest = json.dumps(_manifest(maximum_capacity=512, max_write=32))
        t = torch.export.Dim("t", min=2, max=32)
        programs = {
            "decode": torch.export.export(_FlatAndRing(), _inputs(1), strict=True),
            "prefill": torch.export.export(
                _FlatAndRing(),
                _inputs(8),
                dynamic_shapes=({2: t}, {2: t}, {2: t}, {0: t}),
                strict=True,
            ),
        }

        def specs(name):
            return [
                CudaBackend.generate_method_name_compile_spec(name),
                CompileSpec(OFFGRAPH_KV_COMPILE_SPEC, manifest.encode()),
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
                any("executorch_call_delegate" in str(n.target) for n in graph.nodes)
            )
        layer = OFFGRAPH_KV_FQN_PREFIX + "layer_0"
        stores = re.findall(
            r"^\s*call__q4_gs32_zpf16_kv_store_kernel_\d+\((.*)\);$", code, re.M
        )
        self.assertTrue(stores)
        for launch in stores:
            self.assertIn(f"{layer}_k, {layer}_v", launch)
        attention = re.findall(
            r"^\s*call__sdpa_varlen(?:_decode)?_kernel_\d+\((.*)\);$", code, re.M
        )
        # Each reads a view of the storage itself.
        self.assertTrue(any(f"tensor_wrapper({layer}_k," in a for a in attention))
        self.assertNotRegex(
            code, rf"aoti_torch_(copy_|clone)\w*\({OFFGRAPH_KV_FQN_PREFIX}"
        )
