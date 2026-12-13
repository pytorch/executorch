# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tiny-model tests for CUDA batching (--backend cuda --use-offgraph-kv-cache).

The eager checks run the off-graph model against the neutral cache's
references; the export check lowers the forward methods and inspects the
artifact. Requires CUDA for the export.

    python -m pytest examples/models/muse-glimmer/tests/test_cuda_batching_pipeline.py -v
"""

import contextlib
import copy
import io
import json
import os
import re
import sys
import tempfile
import unittest
from dataclasses import replace
from unittest import mock

import executorch.backends.cuda.quantize_op_dispatch as _quantize_op_dispatch  # noqa: F401
import torch
import torch.nn as nn
from executorch.backends.cuda.cuda_backend import CudaBackend
from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
from executorch.backends.cuda.passes.lower_offgraph_kv import (
    batched_sequence_max_segments,
    OFFGRAPH_KV_COMPILE_SPEC,
    OFFGRAPH_KV_FQN_PREFIX,
    OFFGRAPH_KV_SEQ_COLS_FQN,
    OFFGRAPH_KV_SEQ_INFO_FQN,
)
from executorch.backends.cuda.tests.offgraph_kv_test_utils import (
    batched_sequence_plan,
    fused_k_norm_is_exact,
    fused_k_norm_row_budget,
    inductor_rms_norms,
)
from executorch.backends.cuda.triton.kernels.int4_quantized_gemm import (
    SUPPORTED_BUCKETS as INT4_BUCKETS,
)
from executorch.backends.cuda.triton.kernels.quant_kv import (
    q4_gs32_zpf16_kv_dequantize_reference,
    q4_gs32_zpf16_kv_quantize_reference,
)
from executorch.examples.models.muse_glimmer.export.export_solo import (
    batched_sequence_manifest,
    cell_manifest,
    device_residency,
    export_and_lower,
    export_cuda_batching,
    load_prequantized_model,
    MAX_CELLS_METHOD,
    step_forward,
)
from executorch.examples.models.muse_glimmer.model.model import (
    FlatKVCache,
    materialize_runtime_buffers,
    MuseGlimmerModel,
)
from executorch.examples.models.muse_glimmer.source_transformations.cuda import (
    enable_offgraph_kv_cache,
    nvfp4_kv_layer_dtypes,
    q4_gs32_zpf16_kv_layer_dtypes,
)
from executorch.examples.models.muse_glimmer.tests.test_pipeline import (
    build_random_tiny_model,
    save_checkpoint,
    TINY_CONFIG,
)
from executorch.exir import EdgeCompileConfig, to_edge
from executorch.exir.backend.compile_spec_schema import CompileSpec
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.extension.llm.cache.reference_cache import (
    CacheConfig,
    CellReferenceCache,
    LayerPolicy,
    SequenceReferenceCache,
)
from executorch.extension.llm.cache.update_and_attend import REGISTRY


def _cache_config(model, capacity: int) -> CacheConfig:
    attn = model.layers[0].self_attn
    return CacheConfig(
        n_layers=TINY_CONFIG.n_layers,
        n_kv_heads=attn.n_kv_heads,
        head_dim=attn.head_dim,
        capacity=capacity,
        layers=tuple(
            (
                LayerPolicy.ring(layer.self_attn.window_size)
                if layer.self_attn.is_sliding
                else LayerPolicy.flat()
            )
            for layer in model.layers
        ),
    )


def _q4_gs32_zpf16_layers(config) -> list[str]:
    """The q4_gs32_zpf16 KV cache's storage per layer: q4_gs32_zpf16 on the
    layers the config gives no window (full attention), BF16 on the
    sliding-window ones."""
    return [
        "bf16" if config.layer_window_size(i) else "q4_gs32_zpf16"
        for i in range(config.n_layers)
    ]


class BatchingStepForwardTest(unittest.TestCase):
    """The exported step computes what the model does, per packed sequence."""

    def setUp(self) -> None:
        self.model = build_random_tiny_model()
        self.off_graph = copy.deepcopy(self.model)
        enable_offgraph_kv_cache(self.off_graph, 16)

    def _install(self, cache) -> str:
        key = f"muse-batching-{id(self)}-{id(cache)}"
        REGISTRY.install(key, cache)
        self.addCleanup(REGISTRY.uninstall, key)
        return key

    def test_selected_rows_match_the_full_forward(self) -> None:
        key = self._install(
            SequenceReferenceCache(
                _cache_config(self.off_graph, TINY_CONFIG.max_seq_len)
            )
        )
        generator = torch.Generator().manual_seed(0)
        start = 0
        for length, keep in ((12, [3, 11]), (1, [0]), (6, [5])):
            tokens = torch.randint(
                0, TINY_CONFIG.vocab_size, (1, length), generator=generator
            )
            input_pos = torch.arange(start, start + length)
            with torch.no_grad():
                expected = self.model(tokens, input_pos)[0, keep]
                with REGISTRY.active(key):
                    actual = step_forward(
                        self.off_graph, tokens, input_pos, torch.tensor(keep)
                    )
            self.assertEqual(actual.dtype, torch.float32)
            self.assertEqual(tuple(actual.shape), (len(keep), TINY_CONFIG.vocab_size))
            self.assertLess((expected - actual).abs().max().item(), 5e-2)
            start += length

    def test_packed_sequences_match_each_alone(self) -> None:
        # Two prompts prefilled in one step, then decoded together, over the
        # neutral cell cache: each sequence's logits must equal running it on
        # its own -- per-token RoPE, windows and caches all kept apart.
        generator = torch.Generator().manual_seed(1)
        a = torch.randint(0, TINY_CONFIG.vocab_size, (1, 20), generator=generator)
        b = torch.randint(0, TINY_CONFIG.vocab_size, (1, 7), generator=generator)
        a_next = torch.randint(0, TINY_CONFIG.vocab_size, (1, 1), generator=generator)
        b_next = torch.randint(0, TINY_CONFIG.vocab_size, (1, 1), generator=generator)

        def alone(prompt, next_token):
            key = self._install(
                SequenceReferenceCache(
                    _cache_config(self.off_graph, TINY_CONFIG.max_seq_len)
                )
            )
            length = prompt.shape[1]
            with torch.no_grad(), REGISTRY.active(key):
                first = step_forward(
                    self.off_graph,
                    prompt,
                    torch.arange(length),
                    torch.tensor([length - 1]),
                )
                second = step_forward(
                    self.off_graph,
                    next_token,
                    torch.tensor([length]),
                    torch.tensor([0]),
                )
            return first[0], second[0]

        a_first, a_second = alone(a, a_next)
        b_first, b_second = alone(b, b_next)

        cells = CellReferenceCache(_cache_config(self.off_graph, 64))
        key = self._install(cells)
        with torch.no_grad(), REGISTRY.active(key):
            cells.declare_step([0] * 20 + [1] * 7)
            prefill = step_forward(
                self.off_graph,
                torch.cat([a, b], dim=1),
                torch.cat([torch.arange(20), torch.arange(7)]),
                torch.tensor([19, 26]),
            )
            cells.declare_step([1, 0])
            decode = step_forward(
                self.off_graph,
                torch.cat([b_next, a_next], dim=1),
                torch.tensor([7, 20]),
                torch.tensor([0, 1]),
            )
        for actual, expected in (
            (prefill[0], a_first),
            (prefill[1], b_first),
            (decode[1], a_second),
            (decode[0], b_second),
        ):
            self.assertLess((expected - actual).abs().max().item(), 5e-2)
            self.assertEqual(int(expected.argmax()), int(actual.argmax()))

    def test_cell_manifest_keeps_every_layer(self) -> None:
        model = build_random_tiny_model()
        manifest = json.loads(cell_manifest(enable_offgraph_kv_cache(model, 8), 128))
        self.assertEqual(manifest["layout"], "cell")
        self.assertEqual(manifest["max_cells"], 128)
        self.assertEqual(manifest["max_write"], 8)
        self.assertEqual(len(manifest["layers"]), TINY_CONFIG.n_layers)

    def test_cuda_batching_rejects_vision_fp32_mm(self) -> None:
        model = build_random_tiny_model()
        with self.assertRaisesRegex(ValueError, "vision_fp32_mm"):
            export_and_lower(
                model,
                TINY_CONFIG,
                ".",
                backend="cuda",
                use_offgraph_kv_cache=True,
                vision_fp32_mm="triton",
            )

    def test_q4_gs32_zpf16_kv_cache_takes_the_global_layers(self) -> None:
        model = build_random_tiny_model()
        kv_dtypes = q4_gs32_zpf16_kv_layer_dtypes(model)
        self.assertEqual(kv_dtypes, _q4_gs32_zpf16_layers(TINY_CONFIG))
        self.assertEqual({"bf16", "q4_gs32_zpf16"}, set(kv_dtypes))
        manifest = json.loads(enable_offgraph_kv_cache(model, 8, kv_dtypes))
        self.assertEqual(kv_dtypes, [layer["kv_dtype"] for layer in manifest["layers"]])
        # Exactly the layers whose cache keeps the whole history.
        self.assertEqual(
            [dtype == "q4_gs32_zpf16" for dtype in kv_dtypes],
            [layer["policy"] == "flat" for layer in manifest["layers"]],
        )
        # Without names every layer stores BF16, as before.
        manifest = json.loads(enable_offgraph_kv_cache(build_random_tiny_model(), 8))
        self.assertFalse(any("kv_dtype" in layer for layer in manifest["layers"]))

    def test_nvfp4_kv_cache_takes_the_global_layers(self) -> None:
        model = build_random_tiny_model()
        kv_dtypes = nvfp4_kv_layer_dtypes(model)
        self.assertEqual({"bf16", "nvfp4"}, set(kv_dtypes))
        manifest = json.loads(enable_offgraph_kv_cache(model, 8, kv_dtypes))
        self.assertEqual(
            [dtype == "nvfp4" for dtype in kv_dtypes],
            [layer["policy"] == "flat" for layer in manifest["layers"]],
        )

    def test_nvfp4_kv_cache_needs_the_sequence_layout_with_or_without_dflash(
        self,
    ) -> None:
        # The cell layout, also as export_and_lower's default.
        with self.assertRaisesRegex(
            NotImplementedError, "only for kv_layout='sequence'"
        ):
            export_and_lower(
                build_random_tiny_model(),
                TINY_CONFIG,
                ".",
                use_offgraph_kv_cache=True,
                kv_cache_dtype="nvfp4",
            )
        # With or without a DFlash draft, whose own cache stays BF16.
        for dflash_draft in (None, nn.Module()):
            with self.assertRaisesRegex(
                NotImplementedError, "only for kv_layout='sequence'"
            ):
                export_cuda_batching(
                    build_random_tiny_model(),
                    TINY_CONFIG,
                    ".",
                    max_step_tokens=16,
                    max_cells=128,
                    dflash_draft=dflash_draft,
                    kv_layout="cell",
                    kv_cache_dtype="nvfp4",
                )
        # A DFlash target in the sequence layout passes the cache checks and
        # stops at the next one.
        with self.assertRaisesRegex(ValueError, "forward_sizes must include 1"):
            export_cuda_batching(
                build_random_tiny_model(),
                TINY_CONFIG,
                ".",
                max_step_tokens=16,
                max_cells=128,
                forward_sizes=(2,),
                dflash_draft=nn.Module(),
                kv_layout="sequence",
                kv_cache_dtype="nvfp4",
            )

    def test_nvfp4_kv_cache_rejects_unaligned_columns_with_or_without_dflash(
        self,
    ) -> None:
        # head_dim 32 packs 18-byte columns per KV head, which sdpa_varlen
        # cannot read with one KV head; two pass the cache checks.
        for n_kv_heads, message in (
            (1, "into 18 bytes"),
            (2, "forward_sizes must include 1"),
        ):
            config = replace(TINY_CONFIG, head_dim=32, n_kv_heads=n_kv_heads)
            for dflash_draft in (None, nn.Module()):
                with self.subTest(
                    n_kv_heads=n_kv_heads, dflash=dflash_draft is not None
                ), self.assertRaisesRegex(ValueError, message):
                    export_cuda_batching(
                        MuseGlimmerModel(config).to(torch.bfloat16),
                        config,
                        ".",
                        max_step_tokens=16,
                        max_cells=128,
                        forward_sizes=(2,),
                        dflash_draft=dflash_draft,
                        kv_layout="sequence",
                        kv_cache_dtype="nvfp4",
                    )

    def test_q4_gs32_zpf16_kv_cache_rejects_rope_global_layers(self) -> None:
        model = build_random_tiny_model()
        attn = next(
            layer.self_attn for layer in model.layers if not layer.self_attn.is_sliding
        )
        attn.use_rope = True
        with self.assertRaisesRegex(ValueError, "NoPE full-attention layers"):
            q4_gs32_zpf16_kv_layer_dtypes(model)

    def test_q4_gs32_zpf16_kv_cache_rejects_other_exports(self) -> None:
        # Only the CUDA off-graph export in the sequence layout stores
        # q4_gs32_zpf16.
        for options, error in (
            ({"use_offgraph_kv_cache": False}, "CUDA off-graph KV cache"),
            ({"backend": "mlx", "use_offgraph_kv_cache": True}, "off-graph KV"),
            ({"use_offgraph_kv_cache": True, "kv_cache_dtype": "fp8"}, "one of"),
        ):
            with self.assertRaisesRegex(ValueError, error):
                export_and_lower(
                    build_random_tiny_model(),
                    TINY_CONFIG,
                    ".",
                    **{"kv_cache_dtype": "q4_gs32_zpf16", **options},
                )
        for dflash_draft in (None, nn.Module()):
            with self.assertRaisesRegex(ValueError, "kv_layout='sequence'"):
                export_cuda_batching(
                    build_random_tiny_model(),
                    TINY_CONFIG,
                    ".",
                    max_step_tokens=16,
                    max_cells=128,
                    dflash_draft=dflash_draft,
                    kv_layout="cell",
                    kv_cache_dtype="q4_gs32_zpf16",
                )

    def test_cli_rejects_q4_gs32_zpf16_outside_the_offgraph_sequence_layout(
        self,
    ) -> None:
        # Before loading the checkpoint.
        from executorch.examples.models.muse_glimmer.export import export_solo

        base = [
            "export_solo",
            "--gguf",
            "unused.gguf",
            "--kv-cache-dtype",
            "q4_gs32_zpf16",
        ]
        for extra, message in (
            ([], "requires --backend cuda and --use-offgraph-kv-cache"),
            (
                ["--backend", "mlx", "--use-offgraph-kv-cache"],
                "requires --backend cuda and --use-offgraph-kv-cache",
            ),
            (["--use-offgraph-kv-cache"], "requires --kv-layout sequence"),
        ):
            stderr = io.StringIO()
            with (
                mock.patch.object(sys, "argv", base + extra),
                contextlib.redirect_stderr(stderr),
                self.assertRaises(SystemExit),
            ):
                export_solo.main()
            self.assertIn(message, stderr.getvalue())

    def test_cli_rejects_nvfp4_in_the_offgraph_cell_layout(self) -> None:
        # Before loading the checkpoint; the cell layout is the default.
        from executorch.examples.models.muse_glimmer.export import export_solo

        base = [
            "export_solo",
            "--gguf",
            "unused.gguf",
            "--kv-cache-dtype",
            "nvfp4",
            "--use-offgraph-kv-cache",
        ]
        for extra in ([], ["--kv-layout", "cell"]):
            stderr = io.StringIO()
            with (
                mock.patch.object(sys, "argv", base + extra),
                contextlib.redirect_stderr(stderr),
                self.assertRaises(SystemExit),
            ):
                export_solo.main()
            self.assertIn(
                "NVFP4 off-graph KV is implemented only for --kv-layout sequence",
                stderr.getvalue(),
            )
            self.assertIn("pass --kv-layout sequence", stderr.getvalue())


# A one-sequence step's chunks: a prompt, a decode, then chunks that cross the
# sliding window and wrap its ring (window 16).
Q4_GS32_ZPF16_STEPS = ((0, 32), (32, 33), (33, 40), (40, 60))
Q4_GS32_ZPF16_MAX_WRITE = 32
# One sequence, as the solo off-graph export holds.
Q4_GS32_ZPF16_MAX_SEQS = 1


def _backend_program(model, args, dynamic_shapes, manifest):
    """``model`` as CudaBackend compiles it: the edge program after the
    backend's passes, its off-graph storage allocated, so it runs eagerly."""
    with torch.no_grad():
        program = torch.export.export(model, args, dynamic_shapes=dynamic_shapes)
    preserved, _ = CudaPartitioner([]).ops_to_not_decompose(program)
    edge = to_edge(
        program,
        compile_config=EdgeCompileConfig(
            _check_ir_validity=False, preserve_ops=preserved
        ),
    ).exported_program()
    specs = [CompileSpec(OFFGRAPH_KV_COMPILE_SPEC, manifest.encode())]
    for backend_pass in CudaBackend.get_custom_passes(specs):
        if getattr(backend_pass, "requires_exported_program", False):
            backend_pass(edge)
        else:
            backend_pass(edge.graph_module)
    for name, value in list(edge.constants.items()):
        if name.startswith(OFFGRAPH_KV_FQN_PREFIX):
            edge.constants[name] = torch.zeros(
                value.shape, dtype=value.dtype, device="cuda"
            )
    return edge


class _OneLayer(nn.Module):
    """One full-attention layer's attention as the model's only layer, its cache
    holding ``capacity`` positions."""

    def __init__(self, model, index: int, capacity: int):
        super().__init__()
        self.config = replace(model.config, max_seq_len=capacity)
        self.layers = nn.ModuleList([copy.deepcopy(model.layers[index])])
        attn = self.layers[0].self_attn
        attn.layer_idx = 0
        with torch.device("meta"):
            attn.kv_cache = FlatKVCache(1, capacity, attn.n_kv_heads, attn.head_dim)

    def forward(self, x, input_pos):
        return self.layers[0].self_attn(x, input_pos, None)


class _GainlessNormsAs(torch.fx.Interpreter):
    """Runs a program with its graph's gainless RMS norms (the K and Q norms)
    computed by ``norm``; the others stay eager."""

    def __init__(self, module, norm):
        super().__init__(module)
        self.norm = norm

    def call_function(self, target, args, kwargs):
        if target == exir_ops.edge.aten.rms_norm.default and args[2] is None:
            return self.norm(args[0], args[3])
        return super().call_function(target, args, kwargs)


def _relative_error(actual, expected):
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class Q4Gs32Zpf16OffGraphTest(unittest.TestCase):
    """``kv_cache_dtype="q4_gs32_zpf16"``, as the CUDA backend compiles the
    single-sequence export: one column of batched-sequence storage."""

    def setUp(self) -> None:
        self.model = build_random_tiny_model().cuda()
        self.model.set_max_prefill_chunk(Q4_GS32_ZPF16_MAX_WRITE)
        self.global_layer = next(
            i
            for i, layer in enumerate(self.model.layers)
            if not layer.self_attn.is_sliding
        )
        width = torch.export.Dim("t", min=1, max=Q4_GS32_ZPF16_MAX_WRITE)
        self.shapes = ({1: width}, {0: width})

    def _off_graph(self, model, example, kv_dtypes):
        model = copy.deepcopy(model)
        manifest = enable_offgraph_kv_cache(model, Q4_GS32_ZPF16_MAX_WRITE, kv_dtypes)
        manifest = batched_sequence_manifest(manifest, Q4_GS32_ZPF16_MAX_SEQS)
        materialize_runtime_buffers(model, dtype=torch.bfloat16, device="cuda")
        return _backend_program(model, example, self.shapes, manifest)

    def _step(self, program, start, end):
        """The input_pos of one sequence's step over [start, end), with the
        step's runtime buffers set."""
        position = torch.arange(start, end, device="cuda")
        seq_cols, seq_info = batched_sequence_plan(
            [0] * (end - start),
            position,
            Q4_GS32_ZPF16_MAX_WRITE,
            batched_sequence_max_segments(Q4_GS32_ZPF16_MAX_SEQS),
            Q4_GS32_ZPF16_MAX_SEQS,
        )
        program.constants[OFFGRAPH_KV_SEQ_COLS_FQN].copy_(seq_cols)
        program.constants[OFFGRAPH_KV_SEQ_INFO_FQN].copy_(seq_info)
        return position

    def _rows(self, program, kv, layer=0):
        """The sequence's column of a layer's K or V storage, by position."""
        storage = program.constants[f"{OFFGRAPH_KV_FQN_PREFIX}layer_{layer}_{kv}"]
        return storage[0].unflatten(0, (-1, Q4_GS32_ZPF16_MAX_SEQS + 1))[:, 0]

    def test_global_layer_stores_the_q4_gs32_zpf16_rows_of_its_kv(self) -> None:
        # A full-attention layer alone, at a 64- and a 2^20-position capacity
        # (the last 60 positions of it): its q4_gs32_zpf16 storage holds the reference
        # rows of the K and V the BF16 storage holds, the K norm in Inductor's
        # multi-row order (exactly on SM8x; see fused_k_norm_row_budget).
        for capacity in (TINY_CONFIG.max_seq_len, 1 << 20):
            with self.subTest(capacity=capacity):
                self._check_global_layer(capacity)

    def _check_global_layer(self, capacity: int) -> None:
        layer = _OneLayer(self.model, self.global_layer, capacity)
        example = (
            torch.zeros(1, 8, TINY_CONFIG.dim, dtype=torch.bfloat16, device="cuda"),
            torch.arange(8, device="cuda"),
        )
        bf16 = self._off_graph(layer, example, ["bf16"])
        q4_gs32_zpf16 = self._off_graph(layer, example, ["q4_gs32_zpf16"])
        base = capacity - 60
        torch.manual_seed(5)
        x = torch.randn(1, 60, TINY_CONFIG.dim, dtype=torch.bfloat16, device="cuda")
        with torch.no_grad(), inductor_rms_norms() as norm:
            bf16_module = _GainlessNormsAs(bf16.module(), norm)
            q4_gs32_zpf16_module = q4_gs32_zpf16.module()
            for start, end in Q4_GS32_ZPF16_STEPS:
                for program, module in (
                    (bf16, bf16_module.run),
                    (q4_gs32_zpf16, q4_gs32_zpf16_module),
                ):
                    position = self._step(program, base + start, base + end)
                    module(x[:, start:end], position)
        for kv in "kv":
            held = self._rows(bf16, kv)[base:]
            got = self._rows(q4_gs32_zpf16, kv)[base:]
            want = q4_gs32_zpf16_kv_quantize_reference(held)
            self.assertTrue(got.any(-1).all(), kv)
            differing = (got != want).any(-1)
            # Only K's norm sums in an order that may differ off SM8x.
            budget = max(1, fused_k_norm_row_budget(differing.numel()))
            if kv == "v" or fused_k_norm_is_exact():
                budget = 0
            self.assertLessEqual(int(differing.sum()), budget, (kv, capacity))

    def test_offgraph_model_matches_the_eager_model(self) -> None:
        # The whole tiny model off the graph against the eager model whose
        # full-attention layers cache their K and V as q4_gs32_zpf16 holds them.
        # Attention kernels and norms round differently off the graph (BF16
        # storage against the eager BF16 model: 3.0e-3 on A100), which can
        # also move a full-attention layer's K onto other codes: on A100 at
        # most 3.8e-3. The exact check is the single full-attention layer's
        # above.
        example = (
            torch.zeros(1, 8, dtype=torch.long, device="cuda"),
            torch.arange(8, device="cuda"),
        )
        kv_dtypes = q4_gs32_zpf16_kv_layer_dtypes(self.model)
        program = self._off_graph(self.model, example, kv_dtypes)
        for i, layer in enumerate(self.model.layers):
            self.assertEqual(
                self._rows(program, "k", i).dtype,
                torch.bfloat16 if layer.self_attn.is_sliding else torch.uint8,
            )
        module = program.module()
        eager = copy.deepcopy(self.model)
        with contextlib.ExitStack() as stack:
            for layer in eager.layers:
                if not layer.self_attn.is_sliding:
                    cache = layer.self_attn.kv_cache
                    stack.enter_context(
                        mock.patch.object(
                            cache, "update", _q4_gs32_zpf16_update(cache.update)
                        )
                    )
            torch.manual_seed(6)
            prompt = torch.randint(0, TINY_CONFIG.vocab_size, (1, 60), device="cuda")
            with torch.no_grad():
                for start, end in Q4_GS32_ZPF16_STEPS:
                    tokens = prompt[:, start:end]
                    expected = eager(tokens, torch.arange(start, end, device="cuda"))
                    actual = module(tokens, self._step(program, start, end))
                    error = _relative_error(actual, expected)
                    self.assertLess(error, 1e-2, (start, end))


def _q4_gs32_zpf16_update(update):
    """A cache ``update`` that stores K and V as q4_gs32_zpf16 rows hold them."""

    def held(x):
        return q4_gs32_zpf16_kv_dequantize_reference(
            q4_gs32_zpf16_kv_quantize_reference(x)
        )

    return lambda input_pos, k, v: update(input_pos, held(k), held(v))


class DeviceResidencyTest(unittest.TestCase):
    """Device embeddings keep image prompt rows on the device end to end."""

    def test_device_embeddings_skip_the_row_copies(self) -> None:
        forwards = ["forward_1", "forward_others", "forward_from_embeddings"]
        for device_sampling in (False, True):
            with self.subTest(device_sampling=device_sampling):
                host = device_residency(forwards, device_sampling)
                device = device_residency(
                    forwards, device_sampling, device_embeddings=True
                )
                prefill = device["forward_from_embeddings"]
                self.assertTrue(prefill.skip_h2d_for_method_inputs)
                self.assertEqual(prefill.skip_d2h_for_method_outputs, device_sampling)
                self.assertFalse(
                    host["forward_from_embeddings"].skip_h2d_for_method_inputs
                )
                for name in ("embed_text", "vision_encoder"):
                    self.assertNotIn(name, host)
                    self.assertTrue(device[name].skip_d2h_for_method_outputs)
                    self.assertFalse(device[name].skip_h2d_for_method_inputs)
                for name in ("forward_1", "forward_others"):
                    self.assertEqual(device[name], host[name])


class BatchingExportTest(unittest.TestCase):
    MAX_STEP = 16
    FORWARD_SIZES = (1, 2, 4, 8)
    MAX_CELLS = 128

    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")

    def test_vision_adds_embedding_methods_over_the_same_cache(self) -> None:
        """Images add vision, embed_text and one dynamic embeddings forward."""
        try:
            import gguf  # noqa: F401
        except ImportError:
            self.skipTest("gguf package required")
        from executorch.backends.cuda.passes.lower_offgraph_kv import (
            OFFGRAPH_KV_COMPILE_SPEC,
            OFFGRAPH_KV_STEP_WIDTH_COMPILE_SPEC,
        )
        from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import (
            load_mmproj_vision_model,
        )
        from executorch.examples.models.muse_glimmer.tests.test_pipeline import (
            _mmproj_vision_config,
            build_mmproj_gguf,
        )
        from executorch.exir.lowered_backend_module import get_lowered_submodules
        from executorch.exir.schema import DeviceType

        with (
            tempfile.TemporaryDirectory() as ckpt_dir,
            tempfile.TemporaryDirectory() as out_dir,
        ):
            save_checkpoint(ckpt_dir)
            model, config = load_prequantized_model(
                ckpt_dir, max_seq_len=TINY_CONFIG.max_seq_len
            )
            mmproj = os.path.join(ckpt_dir, "mmproj.gguf")
            build_mmproj_gguf(mmproj)
            vision, pos_table, _ = load_mmproj_vision_model(
                mmproj, config=_mmproj_vision_config(), backend="cuda"
            )
            program = export_cuda_batching(
                model,
                config,
                out_dir,
                max_step_tokens=self.MAX_STEP,
                forward_sizes=self.FORWARD_SIZES,
                max_cells=self.MAX_CELLS,
                vision_model=vision,
                pos_embed_table=pos_table,
                max_vision_patches=64,
            )
            self.assertTrue(os.path.exists(os.path.join(out_dir, "pos_embed.bin")))
            methods = set(program.methods)
            self.assertLessEqual(
                {"forward_from_embeddings", "embed_text", "vision_encoder"}, methods
            )
            embeddings = program.exported_program("forward_from_embeddings")
            lowered = get_lowered_submodules(embeddings.graph_module)
            self.assertEqual(len(lowered), 1)
            specs = {spec.key: spec.value for spec in lowered[0][1].compile_specs}
            # Same cache and step-width contract as the token forwards.
            others = get_lowered_submodules(
                program.exported_program("forward_others").graph_module
            )[0][1].compile_specs
            self.assertEqual(
                specs[OFFGRAPH_KV_COMPILE_SPEC],
                {s.key: s.value for s in others}[OFFGRAPH_KV_COMPILE_SPEC],
            )
            self.assertEqual(specs[OFFGRAPH_KV_STEP_WIDTH_COMPILE_SPEC], b"1:0")
            # A GGUF-target Solo export assembles image prompts on the device.
            plans = {p.name: p for p in program.executorch_program.execution_plan}
            for name, values in (
                ("forward_from_embeddings", plans["forward_from_embeddings"].inputs),
                ("embed_text", plans["embed_text"].outputs),
                ("vision_encoder", plans["vision_encoder"].outputs),
            ):
                self.assertEqual(
                    {
                        plans[name].values[i].val.extra_tensor_info.device_type
                        for i in values
                    },
                    {DeviceType.CUDA},
                    name,
                )
            for name in ("embed_text", "vision_encoder"):
                sub = get_lowered_submodules(
                    program.exported_program(name).graph_module
                )
                self.assertEqual(len(sub), 1, name)
                self.assertNotIn(
                    OFFGRAPH_KV_COMPILE_SPEC,
                    {spec.key for spec in sub[0][1].compile_specs},
                    name,
                )

            from executorch.runtime import Runtime, Verification

            loaded = Runtime.get().load_program(
                os.path.join(out_dir, "model.pte"), verification=Verification.Minimal
            )
            meta = loaded.metadata("forward_from_embeddings")
            self.assertEqual(meta.num_inputs(), 3)
            self.assertEqual(
                meta.input_tensor_meta(0).sizes(), (1, self.MAX_STEP, TINY_CONFIG.dim)
            )
            self.assertEqual(
                loaded.load_method("has_vision_encoder").execute([])[0], True
            )
            self.assertEqual(
                loaded.load_method("get_vision_hidden_size").execute([])[0],
                TINY_CONFIG.dim,
            )

    def test_exports_forward_methods_over_a_cell_cache(self) -> None:
        from executorch.backends.cuda.passes.lower_offgraph_kv import (
            OFFGRAPH_KV_COMPILE_SPEC,
            OFFGRAPH_KV_STEP_WIDTH_COMPILE_SPEC,
        )
        from executorch.exir.lowered_backend_module import get_lowered_submodules

        with (
            tempfile.TemporaryDirectory() as ckpt_dir,
            tempfile.TemporaryDirectory() as out_dir,
        ):
            save_checkpoint(ckpt_dir)
            model, config = load_prequantized_model(
                ckpt_dir, max_seq_len=TINY_CONFIG.max_seq_len
            )
            program = export_cuda_batching(
                model,
                config,
                out_dir,
                max_step_tokens=self.MAX_STEP,
                forward_sizes=self.FORWARD_SIZES,
                max_cells=self.MAX_CELLS,
            )
            self.assertTrue(os.path.exists(os.path.join(out_dir, "model.pte")))
            self.assertTrue(any(name.endswith(".ptd") for name in os.listdir(out_dir)))

            methods = set(program.methods)
            forwards = {f"forward_{n}" for n in self.FORWARD_SIZES} | {"forward_others"}
            self.assertEqual(
                forwards,
                methods & (forwards | {m for m in methods if m.startswith("forward_")}),
            )
            # Tokens are sampled on the device by default.
            self.assertLessEqual({"sample", "sample_argmax"}, methods)
            for name in ("sample", "sample_argmax"):
                lowered = get_lowered_submodules(
                    program.exported_program(name).graph_module
                )
                self.assertEqual(len(lowered), 1, name)
                specs = {spec.key for spec in lowered[0][1].compile_specs}
                self.assertNotIn(OFFGRAPH_KV_COMPILE_SPEC, specs, name)
            self.assertFalse(
                {"embed_text", "forward_from_embeddings", "decode_from_embedding"}
                & methods
            )
            for name in sorted(forwards):
                graph = program.exported_program(name).graph_module
                lowered = get_lowered_submodules(graph)
                self.assertEqual(len(lowered), 1, name)
                # Every method traces its INT4 linears through one
                # QuantizedGemmFamily bucket: the smallest that holds its
                # width (forward_others: its widest step, MAX_STEP).
                inner = {
                    str(node.target)
                    for node in lowered[0][1].original_module.graph.nodes
                }
                bucket_ops = {
                    m.group(0)
                    for t in inner
                    for m in [re.search(r"int4_quantized_gemm_m\d+", t)]
                    if m
                }
                width = (
                    self.MAX_STEP
                    if name == "forward_others"
                    else int(name.split("_")[1])
                )
                bucket = min(b for b in INT4_BUCKETS if b >= width)
                self.assertEqual(
                    bucket_ops,
                    {f"int4_quantized_gemm_m{bucket}"},
                    name,
                )
                specs = {spec.key: spec.value for spec in lowered[0][1].compile_specs}
                manifest = json.loads(specs[OFFGRAPH_KV_COMPILE_SPEC])
                self.assertEqual(manifest["layout"], "cell")
                self.assertEqual(manifest["max_cells"], self.MAX_CELLS)
                self.assertEqual(manifest["max_write"], self.MAX_STEP)
                # The delegate preserves (tokens, input_pos, logits_to_keep).
                # Its step-width spec names input_pos, which the backend checks
                # is the cache ops' position and carries the token count T.
                index, dim = map(
                    int, specs[OFFGRAPH_KV_STEP_WIDTH_COMPILE_SPEC].decode().split(":")
                )
                call = next(
                    n
                    for n in graph.graph.nodes
                    if "executorch_call_delegate" in str(n.target)
                )
                tokens = next(
                    n
                    for n in graph.graph.nodes
                    if n.op == "placeholder" and n.name == "tokens"
                )
                self.assertEqual(
                    str(call.args[1 + index].meta["val"].shape[dim]),
                    str(tokens.meta["val"].shape[1]),
                    name,
                )

            from executorch.runtime import Runtime, Verification

            loaded = Runtime.get().load_program(
                os.path.join(out_dir, "model.pte"), verification=Verification.Minimal
            )

            def constant(name):
                return loaded.load_method(name).execute([])[0]

            self.assertEqual(constant(MAX_CELLS_METHOD), self.MAX_CELLS)
            self.assertEqual(constant("get_max_context_len"), TINY_CONFIG.max_seq_len)
            self.assertEqual(constant("get_n_caches"), TINY_CONFIG.n_layers)
            self.assertEqual(constant("get_max_prefill_chunk"), self.MAX_STEP)
            self.assertEqual(constant("get_min_prefill_chunk"), 5)
            # LogitsToKeepMode::Selected.
            self.assertEqual(constant("get_logits_to_keep_mode"), 2)


class Q4Gs32Zpf16ExportTest(unittest.TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")

    def test_nvfp4_sequence_export_publishes_its_layer_formats(self) -> None:
        from executorch.exir.lowered_backend_module import get_lowered_submodules
        from executorch.extension.llm.export.model_metadata import (
            OFFGRAPH_KV_FORMATS,
            OFFGRAPH_KV_FORMATS_METHOD,
        )
        from executorch.runtime import Runtime, Verification

        with (
            tempfile.TemporaryDirectory() as ckpt_dir,
            tempfile.TemporaryDirectory() as out_dir,
        ):
            save_checkpoint(ckpt_dir)
            model, config = load_prequantized_model(
                ckpt_dir, max_seq_len=TINY_CONFIG.max_seq_len
            )
            kv_dtypes = nvfp4_kv_layer_dtypes(model)
            program = export_cuda_batching(
                model,
                config,
                out_dir,
                max_step_tokens=16,
                max_cells=128,
                forward_sizes=(1, 4),
                device_sampling=False,
                kv_layout="sequence",
                max_kv_seqs=1,
                kv_cache_dtype="nvfp4",
            )
            for name in ("forward_1", "forward_4", "forward_others"):
                (lowered,) = get_lowered_submodules(
                    program.exported_program(name).graph_module
                )
                specs = {spec.key: spec.value for spec in lowered[1].compile_specs}
                manifest = json.loads(specs[OFFGRAPH_KV_COMPILE_SPEC])
                self.assertEqual(manifest["layout"], "batched-sequence", name)
                self.assertEqual(
                    kv_dtypes,
                    [layer["kv_dtype"] for layer in manifest["layers"]],
                    name,
                )
            loaded = Runtime.get().load_program(
                os.path.join(out_dir, "model.pte"), verification=Verification.Minimal
            )
            formats = loaded.load_method(OFFGRAPH_KV_FORMATS_METHOD).execute([])[0]
            self.assertEqual(
                formats.tolist(), [OFFGRAPH_KV_FORMATS[d] for d in kv_dtypes]
            )

    def test_single_sequence_export_publishes_its_layer_formats(self) -> None:
        from executorch.exir.lowered_backend_module import get_lowered_submodules
        from executorch.extension.llm.export.model_metadata import (
            OFFGRAPH_KV_FORMATS,
            OFFGRAPH_KV_FORMATS_METHOD,
        )
        from executorch.runtime import Runtime, Verification

        with (
            tempfile.TemporaryDirectory() as ckpt_dir,
            tempfile.TemporaryDirectory() as out_dir,
        ):
            save_checkpoint(ckpt_dir)
            model, config = load_prequantized_model(
                ckpt_dir, max_seq_len=TINY_CONFIG.max_seq_len
            )
            kv_dtypes = _q4_gs32_zpf16_layers(TINY_CONFIG)
            program = export_cuda_batching(
                model,
                config,
                out_dir,
                max_step_tokens=16,
                max_cells=128,
                forward_sizes=(1, 4),
                device_sampling=False,
                kv_layout="sequence",
                max_kv_seqs=1,
                kv_cache_dtype="q4_gs32_zpf16",
            )
            for name in ("forward_1", "forward_4", "forward_others"):
                (lowered,) = get_lowered_submodules(
                    program.exported_program(name).graph_module
                )
                specs = {spec.key: spec.value for spec in lowered[1].compile_specs}
                manifest = json.loads(specs[OFFGRAPH_KV_COMPILE_SPEC])
                self.assertEqual(manifest["layout"], "batched-sequence", name)
                self.assertEqual(
                    kv_dtypes,
                    [layer["kv_dtype"] for layer in manifest["layers"]],
                    name,
                )
            loaded = Runtime.get().load_program(
                os.path.join(out_dir, "model.pte"), verification=Verification.Minimal
            )
            formats = loaded.load_method(OFFGRAPH_KV_FORMATS_METHOD).execute([])[0]
            self.assertEqual(
                formats.tolist(), [OFFGRAPH_KV_FORMATS[d] for d in kv_dtypes]
            )
