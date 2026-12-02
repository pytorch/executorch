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

import copy
import json
import os
import re
import tempfile
import types
import unittest

import executorch.backends.cuda.quantize_op_dispatch as _quantize_op_dispatch  # noqa: F401
import torch
from executorch.backends.cuda.triton.kernels.int4_quantized_gemm import (
    SUPPORTED_BUCKETS as INT4_BUCKETS,
)
from executorch.examples.models.muse_glimmer.export.export_solo import (
    cell_manifest,
    export_cuda_batching,
    load_prequantized_model,
    MAX_CELLS_METHOD,
    paged_kv_constant_methods,
    paged_manifest,
    step_forward,
)
from executorch.examples.models.muse_glimmer.source_transformations.cuda import (
    enable_offgraph_kv_cache,
)
from executorch.examples.models.muse_glimmer.tests.test_pipeline import (
    build_random_tiny_model,
    save_checkpoint,
    TINY_CONFIG,
)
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

    def test_paged_manifest_states_the_contract_geometry(self) -> None:
        from executorch.backends.cuda.passes.lower_offgraph_kv import (
            parse_offgraph_kv_manifest,
        )

        model = build_random_tiny_model()
        single = enable_offgraph_kv_cache(model, 8)
        text = paged_manifest(single, 4)
        manifest = json.loads(text)
        windows = {
            layer.self_attn.window_size
            for layer in model.layers
            if layer.self_attn.is_sliding
        }
        (window,) = windows
        pg = -(-TINY_CONFIG.max_seq_len // 64)
        pr = -(-(window + 8 - 1) // 64) + 1
        self.assertEqual(manifest["layout"], "paged")
        self.assertEqual(manifest["max_seqs"], 4)
        self.assertEqual(manifest["max_segments"], 8)
        self.assertEqual(manifest["page_size"], 64)
        self.assertEqual(manifest["page_table_cols_global"], pg)
        self.assertEqual(manifest["page_table_cols_ring"], pr)
        self.assertEqual(manifest["max_pages_global"], 4 * pg + 1)
        # The default rollback margin is one page: Pr + 1 ring pages each.
        self.assertEqual(manifest["rollback_margin"], 64)
        self.assertEqual(manifest["max_pages_ring"], 4 * (pr + 1) + 1)
        self.assertEqual(manifest["ring_window"], window)
        # The lowering accepts exactly what the export states.
        parsed = parse_offgraph_kv_manifest(text.encode())
        for key in ("page_table_cols_global", "max_pages_ring"):
            self.assertEqual(parsed[key], manifest[key])
        self.assertEqual(
            paged_kv_constant_methods(text),
            {
                "get_offgraph_kv_page_size": 64,
                "get_offgraph_kv_page_table_cols_global": pg,
                "get_offgraph_kv_page_table_cols_ring": pr,
                "get_offgraph_kv_max_pages_global": 4 * pg + 1,
                "get_offgraph_kv_max_pages_ring": 4 * (pr + 1) + 1,
                "get_offgraph_kv_ring_window": window,
                "get_offgraph_kv_rollback_margin": 64,
            },
        )
        # A wider margin is stated and sizes the ring pool for it.
        wide = json.loads(paged_manifest(single, 4, rollback_margin=130))
        self.assertEqual(wide["rollback_margin"], 130)
        self.assertEqual(wide["max_pages_ring"], 4 * (pr + 3) + 1)
        parse_offgraph_kv_manifest(json.dumps(wide).encode())

    def test_paged_flags_are_validated_before_loading(self) -> None:
        import sys
        import warnings
        from unittest.mock import patch

        from executorch.examples.models.muse_glimmer.export import (
            export_dflash,
            export_solo,
        )

        class Loaded(Exception):
            pass

        def run(main, argv):
            with patch.object(sys, "argv", ["export", *argv]), patch.object(
                export_solo, "load_prequantized_model", side_effect=Loaded
            ), patch.object(export_solo, "load_and_quantize", side_effect=Loaded):
                main()

        paged = [
            "--prequantized",
            "ckpt",
            "--output-dir",
            "out",
            "--use-offgraph-kv-cache",
            "--kv-layout",
            "sequence",
            "--paged-kv",
        ]
        # Refused by the parser, before any checkpoint is read.
        for argv in (
            ["--prequantized", "ckpt", "--output-dir", "out", "--paged-kv"],
            [*paged[:4], "--kv-rollback-margin", "64"],
            [*paged, "--kv-rollback-margin", "-1"],
            [*paged, "--kv-rollback-margin", "131073"],
            [*paged, "--mmproj", "mmproj.gguf"],
        ):
            with self.subTest(argv=argv), self.assertRaises(SystemExit):
                run(export_solo.main, argv)
        # Accepted: the checkpoint loads next. A margin off the page grid or
        # past the widest step only warns.
        with self.assertRaises(Loaded):
            run(export_solo.main, [*paged, "--kv-rollback-margin", "128"])
        for margin, warning in (("100", "whole 64-token pages"), ("4096", "column")):
            with self.subTest(margin=margin), warnings.catch_warnings(
                record=True
            ) as caught:
                warnings.simplefilter("always")
                with self.assertRaises(Loaded):
                    run(export_solo.main, [*paged, "--kv-rollback-margin", margin])
            self.assertTrue(
                any(warning in str(w.message) for w in caught),
                [str(w.message) for w in caught],
            )
        # A DFlash export takes the paged flags with the CUDA sequence layout,
        # and passes them on; the parser refuses them otherwise.
        dflash = [
            "--target-gguf",
            "t.gguf",
            "--draft-gguf",
            "d.gguf",
            "--output-dir",
            "out",
        ]
        cuda = ["--backend", "cuda", "--use-offgraph-kv-cache"]
        for argv in (
            [*dflash, "--paged-kv"],
            [*dflash, *cuda, "--paged-kv"],
            [*dflash, *cuda, "--kv-layout", "sequence", "--kv-rollback-margin", "64"],
            [*dflash, *cuda, "--kv-layout", "sequence", "--paged-kv", "--mmproj", "m"],
        ):
            with self.subTest(argv=argv), self.assertRaises(SystemExit):
                run(export_dflash.main, argv)
        if torch.cuda.is_available():
            with patch.object(
                export_dflash, "export_dflash", side_effect=Loaded
            ) as exported, self.assertRaises(Loaded):
                run(
                    export_dflash.main,
                    [
                        *dflash,
                        *cuda,
                        "--kv-layout",
                        "sequence",
                        "--paged-kv",
                        "--kv-rollback-margin",
                        "128",
                    ],
                )
            self.assertTrue(exported.call_args.kwargs["paged_kv"])
            self.assertEqual(exported.call_args.kwargs["kv_rollback_margin"], 128)

    def test_paged_kv_refuses_vision_and_bad_margins(self) -> None:
        model = build_random_tiny_model()
        common = {
            "max_step_tokens": 16,
            "max_cells": 128,
            "forward_sizes": (1, 2, 4, 8),
            "kv_layout": "sequence",
            "paged_kv": True,
        }
        # A draft is served, with a margin of at least one draft block.
        draft = types.SimpleNamespace(config=types.SimpleNamespace(block_size=16))
        with self.assertRaisesRegex(ValueError, "at least the DFlash block size"):
            export_cuda_batching(
                model,
                TINY_CONFIG,
                ".",
                dflash_draft=draft,
                kv_rollback_margin=15,
                **common,
            )
        with self.assertRaisesRegex(ValueError, "vision"):
            export_cuda_batching(
                model,
                TINY_CONFIG,
                ".",
                vision_model=object(),
                pos_embed_table=object(),
                **common,
            )
        for margin in (-1, TINY_CONFIG.max_seq_len + 1):
            with self.subTest(margin=margin), self.assertRaisesRegex(
                ValueError, "kv_rollback_margin"
            ):
                export_cuda_batching(
                    model, TINY_CONFIG, ".", kv_rollback_margin=margin, **common
                )

    def test_rollback_margin_requires_paged_kv(self) -> None:
        # As main() refuses --kv-rollback-margin without --paged-kv.
        model = build_random_tiny_model()
        with self.assertRaisesRegex(ValueError, "requires paged_kv"):
            export_cuda_batching(
                model,
                TINY_CONFIG,
                ".",
                max_step_tokens=16,
                max_cells=128,
                forward_sizes=(1, 2, 4, 8),
                kv_layout="sequence",
                kv_rollback_margin=64,
            )
        from executorch.examples.models.muse_glimmer.export.export_solo import (
            export_and_lower,
        )

        with self.assertRaisesRegex(ValueError, "CUDA off-graph KV cache"):
            export_and_lower(
                model, TINY_CONFIG, ".", backend="cuda", kv_rollback_margin=64
            )

    def test_paged_kv_requires_the_sequence_layout(self) -> None:
        model = build_random_tiny_model()
        with self.assertRaisesRegex(ValueError, "paged_kv requires"):
            export_cuda_batching(
                model,
                TINY_CONFIG,
                ".",
                max_step_tokens=16,
                max_cells=128,
                forward_sizes=(1, 2, 4, 8),
                kv_layout="cell",
                paged_kv=True,
            )

    def test_paged_export_declares_the_paged_lowering(self) -> None:
        from unittest.mock import patch

        from executorch.backends.cuda.passes.lower_offgraph_kv import (
            OFFGRAPH_KV_COMPILE_SPEC,
        )

        class Captured(Exception):
            pass

        captured = {}

        def capture(programs, **kwargs):
            captured.update(kwargs)
            raise Captured

        model = build_random_tiny_model()
        with (
            tempfile.TemporaryDirectory() as out,
            patch("executorch.exir.to_edge_transform_and_lower", side_effect=capture),
            self.assertRaises(Captured),
        ):
            export_cuda_batching(
                model,
                TINY_CONFIG,
                out,
                max_step_tokens=16,
                max_cells=128,
                forward_sizes=(1, 2, 4, 8),
                device_sampling=False,
                kv_layout="sequence",
                max_kv_seqs=4,
                paged_kv=True,
            )
        specs = {
            spec.key: spec.value
            for spec in captured["partitioner"]["forward_1"][
                0
            ].delegation_spec.compile_specs
        }
        manifest = json.loads(specs[OFFGRAPH_KV_COMPILE_SPEC])
        self.assertEqual(manifest["layout"], "paged")
        constants = captured["constant_methods"]
        self.assertEqual(constants["get_offgraph_kv_max_seqs"], 4)
        self.assertEqual(constants["get_offgraph_kv_page_size"], 64)
        self.assertEqual(
            constants["get_offgraph_kv_max_pages_global"], manifest["max_pages_global"]
        )

    def test_sequence_export_publishes_only_its_layout_constants(self) -> None:
        from unittest.mock import patch

        class Captured(Exception):
            pass

        captured = {}

        def capture(programs, **kwargs):
            captured.update(kwargs)
            raise Captured

        for paged_kv in (False, True):
            captured.clear()
            with (
                tempfile.TemporaryDirectory() as out,
                patch(
                    "executorch.exir.to_edge_transform_and_lower",
                    side_effect=capture,
                ),
                self.assertRaises(Captured),
            ):
                export_cuda_batching(
                    build_random_tiny_model(),
                    TINY_CONFIG,
                    out,
                    max_step_tokens=16,
                    max_cells=128,
                    forward_sizes=(1, 2, 4, 8),
                    device_sampling=False,
                    kv_layout="sequence",
                    max_kv_seqs=4,
                    paged_kv=paged_kv,
                )
            constants = captured["constant_methods"]
            self.assertEqual(constants["get_offgraph_kv_max_seqs"], 4, paged_kv)
            self.assertNotIn(MAX_CELLS_METHOD, constants, paged_kv)
            self.assertEqual("get_offgraph_kv_page_size" in constants, paged_kv)

    def test_cuda_batching_rejects_vision_fp32_mm(self) -> None:
        from executorch.examples.models.muse_glimmer.export.export_solo import (
            export_and_lower,
        )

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

    def test_exports_forward_methods_over_a_paged_cache(self) -> None:
        from executorch.backends.cuda.passes.lower_offgraph_kv import (
            OFFGRAPH_KV_COMPILE_SPEC,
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
                kv_layout="sequence",
                max_kv_seqs=4,
                paged_kv=True,
            )
            self.assertTrue(os.path.exists(os.path.join(out_dir, "model.pte")))
            forwards = {f"forward_{n}" for n in self.FORWARD_SIZES} | {"forward_others"}
            self.assertLessEqual(forwards, set(program.methods))
            for name in sorted(forwards):
                lowered = get_lowered_submodules(
                    program.exported_program(name).graph_module
                )
                self.assertEqual(len(lowered), 1, name)
                specs = {spec.key: spec.value for spec in lowered[0][1].compile_specs}
                manifest = json.loads(specs[OFFGRAPH_KV_COMPILE_SPEC])
                self.assertEqual(manifest["layout"], "paged", name)
                self.assertEqual(manifest["max_seqs"], 4, name)
                self.assertEqual(manifest["page_size"], 64, name)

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
