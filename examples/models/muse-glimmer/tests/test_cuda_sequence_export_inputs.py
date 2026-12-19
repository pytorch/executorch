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
from executorch.examples.models.muse_glimmer.export import common
from executorch.examples.models.muse_glimmer.export.export_solo import (
    ARGMAX_METHOD,
    export_cuda_batching,
    MAX_SAMPLE_ROWS,
    sampler_programs,
)
from executorch.examples.models.muse_glimmer.model.model import MuseGlimmerModel
from executorch.examples.models.muse_glimmer.tests.test_pipeline import TINY_CONFIG
from executorch.examples.models.muse_glimmer.vision.precompute import (
    MuseGlimmerVisionConfig,
)
from executorch.extension.llm.batching.sampler import NUM_PARAMS
from executorch.extension.llm.cache.reference_cache import (
    CacheConfig,
    LayerPolicy,
    SequenceReferenceCache,
)
from executorch.extension.llm.cache.update_and_attend import REGISTRY


class CapturedPrograms(Exception):
    pass


class SamplerTuneWidthTest(unittest.TestCase):
    def test_samplers_trace_at_decode_width_and_take_every_row_count(self):
        vocab = 300
        logits = torch.randn(MAX_SAMPLE_ROWS, vocab)
        logits[:, [7, 250]] = 100.0
        params = torch.zeros(MAX_SAMPLE_ROWS, NUM_PARAMS)
        keys = torch.zeros(MAX_SAMPLE_ROWS, 2, dtype=torch.long)
        for name, program in sampler_programs(vocab).items():
            self.assertEqual(program.example_inputs[0][0].shape[0], 2)
            call = program.module()
            for rows in (1, 2, 3, MAX_SAMPLE_ROWS):
                with self.subTest(method=name, rows=rows):
                    args = (logits[:rows],)
                    if name != ARGMAX_METHOD:
                        args += (params[:rows], keys[:rows])
                    self.assertEqual(call(*args).tolist(), [7] * rows)


@unittest.skipUnless(
    importlib.util.find_spec("triton"), "export_cuda_batching needs Triton"
)
class SequenceExportInputsTest(unittest.TestCase):
    def test_small_logits_example_preserves_token_and_embedding_capacity(self):
        torch.manual_seed(42)
        config = replace(
            TINY_CONFIG,
            dim=32,
            n_layers=2,
            head_dim=8,
            max_seq_len=128,
            global_attn_cfg="[16,0]",
        )
        target = MuseGlimmerModel(config).to(torch.bfloat16).eval()
        target.activation_dtype = torch.bfloat16
        reference = copy.deepcopy(target)
        reference.set_max_prefill_chunk(32)
        captured = {}

        def capture(programs, **kwargs):
            captured.update(programs)
            raise CapturedPrograms

        stub = torch.export.export(torch.nn.Identity(), (torch.ones(2, 2),))
        vision = torch.nn.Identity()
        # The export reads the encoder's position grid convention.
        vision.config = MuseGlimmerVisionConfig()
        with (
            tempfile.TemporaryDirectory() as out,
            patch("executorch.exir.to_edge_transform_and_lower", side_effect=capture),
            patch.object(common, "export_vision_encoder", return_value=stub),
            self.assertRaises(CapturedPrograms),
        ):
            export_cuda_batching(
                target,
                config,
                out,
                max_step_tokens=32,
                max_cells=128,
                forward_sizes=(1, 2, 4, 8),
                kv_layout="sequence",
                max_kv_seqs=4,
                vision_model=vision,
                pos_embed_table=torch.ones(4, 32),
                max_vision_patches=4,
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
