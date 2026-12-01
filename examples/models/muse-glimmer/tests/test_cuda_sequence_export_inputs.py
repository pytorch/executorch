# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Small export exemplars must preserve the full selected-logit API."""

import copy
import importlib.util
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch
from executorch.examples.models.muse_glimmer.export import common, export_solo
from executorch.examples.models.muse_glimmer.export.export_solo import (
    export_cuda_batching,
)
from executorch.examples.models.muse_glimmer.model.model import MuseGlimmerModel
from executorch.examples.models.muse_glimmer.tests.test_pipeline import TINY_CONFIG
from executorch.extension.llm.cache.reference_cache import (
    CacheConfig,
    LayerPolicy,
    SequenceReferenceCache,
)
from executorch.extension.llm.cache.update_and_attend import REGISTRY


class CapturedPrograms(Exception):
    pass


CONFIG = replace(
    TINY_CONFIG,
    dim=32,
    n_layers=2,
    head_dim=8,
    max_seq_len=128,
    global_attn_cfg="[16,0]",
)


def capture_programs(target, test, max_kv_seqs=4, **kwargs):
    """The programs and constant methods export_cuda_batching hands to
    lowering."""
    captured = {}
    constants = {}

    def capture(programs, **lowering):
        captured.update(programs)
        constants.update(lowering["constant_methods"])
        raise CapturedPrograms

    stub = torch.export.export(torch.nn.Identity(), (torch.ones(2, 2),))
    with (
        tempfile.TemporaryDirectory() as out,
        patch("executorch.exir.to_edge_transform_and_lower", side_effect=capture),
        patch.object(common, "export_vision_encoder", return_value=stub),
        test.assertRaises(CapturedPrograms),
    ):
        export_cuda_batching(
            target,
            CONFIG,
            out,
            **{
                "max_step_tokens": 32,
                "max_cells": 128,
                "forward_sizes": (1, 2, 4, 8),
                "kv_layout": "sequence",
                "max_kv_seqs": max_kv_seqs,
                "vision_model": torch.nn.Identity(),
                "pos_embed_table": torch.ones(4, 32),
                "max_vision_patches": 4,
                **kwargs,
            },
        )
    return captured, constants


def dim_range(program, input_index, dim):
    """The exported range of one user input's dimension."""
    names = program.graph_signature.user_inputs
    node = next(
        n
        for n in program.graph.nodes
        if n.op == "placeholder" and n.name == names[input_index]
    )
    size = node.meta["val"].shape[dim]
    if isinstance(size, int):
        return size, size
    bounds = program.range_constraints[size.node.expr]
    return int(bounds.lower), int(bounds.upper)


def tiny_target():
    torch.manual_seed(42)
    target = MuseGlimmerModel(CONFIG).to(torch.bfloat16).eval()
    target.activation_dtype = torch.bfloat16
    return target


@unittest.skipUnless(
    importlib.util.find_spec("triton"), "export_cuda_batching needs Triton"
)
class SequenceExportInputsTest(unittest.TestCase):
    def test_small_logits_example_preserves_token_and_embedding_capacity(self):
        config = CONFIG
        target = tiny_target()
        reference = copy.deepcopy(target)
        reference.set_max_prefill_chunk(32)
        # 32 sequences let a step select every row of its widest width, and
        # tuning at 12 tokens runs the 32-token call away from the traced
        # width.
        captured, _ = capture_programs(
            target, self, max_kv_seqs=32, tune_step_tokens=12
        )

        cache_config = CacheConfig(
            n_layers=config.n_layers,
            n_kv_heads=config.n_kv_heads,
            head_dim=config.head_dim,
            capacity=config.max_seq_len,
            layers=tuple(
                (
                    LayerPolicy.ring(config.layer_window_size(i))
                    if config.layer_window_size(i)
                    else LayerPolicy.flat()
                )
                for i in range(config.n_layers)
            ),
        )
        tokens = torch.randint(config.vocab_size, (1, 32))
        positions = torch.arange(32)
        with torch.no_grad():
            expected = reference(tokens, positions)[0]
            embeddings = reference.embed_text(tokens)
        for name in ("forward_others", "forward_from_embeddings"):
            program = captured[name]
            self.assertLessEqual(program.example_inputs[0][2].numel(), 5)
            call = program.module()
            for count in (5, 9, 32):
                with self.subTest(method=name, selected_rows=count):
                    key = f"export-inputs-{name}-{count}"
                    REGISTRY.install(key, SequenceReferenceCache(cache_config))
                    try:
                        with torch.no_grad(), REGISTRY.active(key):
                            actual = call(
                                tokens if name == "forward_others" else embeddings,
                                positions,
                                torch.arange(count),
                            )
                    finally:
                        REGISTRY.uninstall(key)
                    self.assertEqual(tuple(actual.shape), (count, config.vocab_size))
                    torch.testing.assert_close(
                        actual, expected[:count], atol=5e-2, rtol=0
                    )

    def test_dynamic_bounds_follow_the_widest_forward_and_the_sequences(self):
        # forward_others takes any width from five tokens, below the widest
        # static method, and it and sample_argmax take a row per resident
        # sequence, but never fewer than the widest static method's rows or
        # six; sample takes at most SAMPLE_CALL_ROWS of them per call.
        for sizes, max_kv_seqs, rows in (
            ((1, 2, 4), 1, 6),
            ((1, 2, 4), 4, 6),
            ((1, 2, 4, 8), 4, 8),
            ((1, 2, 4, 8), 16, 16),
            ((1, 2, 4, 8), 64, 32),
        ):
            with (
                self.subTest(forward_sizes=sizes, max_kv_seqs=max_kv_seqs),
                patch.object(export_solo, "SAMPLE_CALL_ROWS", 6),
            ):
                captured, constants = capture_programs(
                    tiny_target(), self, forward_sizes=sizes, max_kv_seqs=max_kv_seqs
                )
                others = captured["forward_others"]
                self.assertEqual(dim_range(others, 0, 1), (5, 32))
                self.assertEqual(
                    constants["get_forward_others_min_tokens"],
                    dim_range(others, 0, 1)[0],
                )
                self.assertEqual(dim_range(others, 2, 0), (5, rows))
                self.assertEqual(
                    dim_range(captured["forward_from_embeddings"], 2, 0), (5, rows)
                )
                self.assertEqual(dim_range(captured["sample_argmax"], 0, 0), (1, rows))
                self.assertEqual(dim_range(captured["sample"], 0, 0), (1, min(rows, 6)))
        # The cell layout bounds the rows by CELL_MAX_SEQS, capped by the
        # widest step, traces the selector at that bound, and tunes no
        # narrower than it.
        captured, _ = capture_programs(tiny_target(), self, kv_layout="cell")
        others = captured["forward_others"]
        self.assertEqual(dim_range(others, 2, 0), (5, 32))
        self.assertEqual(others.example_inputs[0][2].numel(), 32)
        self.assertEqual(dim_range(captured["sample_argmax"], 0, 0), (1, 32))
        with self.assertRaisesRegex(ValueError, "tune_step_tokens"):
            capture_programs(tiny_target(), self, kv_layout="cell", tune_step_tokens=31)

    def test_dynamic_methods_tune_at_the_requested_width(self):
        target = tiny_target()
        captured, _ = capture_programs(target, self, tune_step_tokens=12)
        for name in ("forward_others", "forward_from_embeddings"):
            with self.subTest(method=name):
                tokens, positions, _ = captured[name].example_inputs[0]
                self.assertEqual(tokens.shape[1], 12)
                self.assertEqual(positions.numel(), 12)
        # By default batched steps tune at a prompt chunk beside the widest
        # static step, and a single sequence's prompt chunks at their full width.
        with patch.object(export_solo, "DEFAULT_TUNE_PREFILL_CHUNK", 4):
            for max_kv_seqs, width in ((4, 12), (1, 32)):
                captured, _ = capture_programs(
                    tiny_target(), self, max_kv_seqs=max_kv_seqs
                )
                tokens, _, _ = captured["forward_others"].example_inputs[0]
                self.assertEqual(tokens.shape[1], width)
        for width in (7, 33):
            with self.subTest(tune_step_tokens=width), self.assertRaisesRegex(
                ValueError, "tune_step_tokens"
            ):
                capture_programs(target, self, tune_step_tokens=width)
