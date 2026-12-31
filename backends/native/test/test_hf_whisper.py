# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import json
import operator
import os
import tempfile
import unittest
from pathlib import Path

import torch
from executorch.backends.native import get_default_compile_config
from executorch.backends.native.partitioner import NativePartitioner
from executorch.backends.native.passes import get_default_passes
from executorch.exir import to_edge_transform_and_lower
from executorch.exir.lowered_backend_module import (
    executorch_call_delegate,
    get_lowered_submodules,
)
from executorch.extension.audio.export.adapter import TargetProfile
from executorch.extension.audio.export.lowering import capture, lower
from executorch.extension.audio.export.whisper.adapter import Adapter, prompt_ids
from executorch.extension.audio.export.whisper.spec import WhisperOptions
from transformers import (
    GenerationConfig,
    WhisperConfig,
    WhisperForConditionalGeneration,
)


class WhisperNativeExportTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        config = WhisperConfig(
            vocab_size=256,
            num_mel_bins=80,
            d_model=64,
            encoder_layers=1,
            encoder_attention_heads=4,
            encoder_ffn_dim=128,
            decoder_layers=2,
            decoder_attention_heads=4,
            decoder_ffn_dim=128,
            max_source_positions=50,
            max_target_positions=16,
            decoder_start_token_id=2,
            pad_token_id=0,
            eos_token_id=2,
            bos_token_id=1,
        )
        self.model = WhisperForConditionalGeneration(config).eval()
        self.model.generation_config.forced_decoder_ids = [(1, 10)]
        self.bundle = Adapter().prepare(self.model, TargetProfile.for_backend("native"))
        self.encoder = self.bundle.modules["encoder"]
        self.features = self.bundle.methods["encoder"].example_inputs[0]
        self.captured = capture(self.bundle)
        self.programs = self.captured.programs

    def test_random_weights_loads_checkpoint_generation_config(self):
        with tempfile.TemporaryDirectory() as path:
            self.model.config.save_pretrained(path)
            GenerationConfig(forced_decoder_ids=[(1, 10)]).save_pretrained(path)

            loaded = Adapter().load(Path(path), WhisperOptions(random_weights=True))

        self.assertEqual(prompt_ids(loaded), [2, 10])

    def test_random_weights_defaults_to_start_token_without_generation_config(self):
        with tempfile.TemporaryDirectory() as path:
            self.model.config.save_pretrained(path)
            loaded = Adapter().load(Path(path), WhisperOptions(random_weights=True))
        self.assertEqual(prompt_ids(loaded), [2])

    def test_random_weights_rejects_malformed_generation_config(self):
        with tempfile.TemporaryDirectory() as path:
            self.model.config.save_pretrained(path)
            with open(os.path.join(path, "generation_config.json"), "w") as f:
                f.write("{invalid json")

            with self.assertRaises(OSError):
                Adapter().load(Path(path), WhisperOptions(random_weights=True))

    def test_prompt_ids_from_generation_config(self):
        self.assertEqual(prompt_ids(self.model), [2, 10])

    def test_prompt_ids_detects_language_without_shifting_forced_tokens(self):
        self.model.generation_config.forced_decoder_ids = [(1, None), (2, 10)]
        self.model.generation_config.lang_to_id = {"<|en|>": 11, "<|fr|>": 12}
        language = int(self.model.detect_language(input_features=self.features).item())

        self.assertEqual(prompt_ids(self.model, self.features), [2, language, 10])

    def test_prompt_ids_from_language_and_task(self):
        config = self.model.generation_config
        config.lang_to_id = {"<|en|>": 11, "<|fr|>": 12}
        config.task_to_id = {"translate": 20, "transcribe": 21}
        config.no_timestamps_token_id = 30
        for start, forced, language, task in (
            (3, [(1, 10)], None, None),
            (2, [(1, 11), (2, 21), (3, 30)], None, None),
            (2, [(1, None), (2, 21)], "<|fr|>", "translate"),
            (2, [(1, 11), (2, 21)], "French", None),
            (2, None, "fr", "transcribe"),
            (2, None, None, "translate"),
        ):
            with self.subTest(forced=forced, language=language, task=task):
                config.decoder_start_token_id = start
                config.forced_decoder_ids = forced
                config.language = language
                config.task = task
                prefix = prompt_ids(self.model, self.features)
                self.assertEqual(30, prefix[-1])
                generated = self.model.generate(
                    self.features, max_new_tokens=1, force_unique_generate_call=True
                )
                self.assertEqual(generated[0, :-1].tolist(), prefix)

    def test_prompt_ids_defaults_to_transcribing(self):
        config = self.model.generation_config
        config.lang_to_id = {"<|en|>": 11}
        config.task_to_id = {"translate": 20, "transcribe": 21}
        config.no_timestamps_token_id = 30
        for forced in (None, [(1, None)], [(1, 11)], [(1, 11), (2, 30)]):
            with self.subTest(forced=forced):
                config.forced_decoder_ids = forced
                prefix = prompt_ids(self.model, self.features)
                self.assertEqual(prefix, [2, 11, 21, 30])

    def test_prompt_ids_rejects_timestamps(self):
        self.model.generation_config.return_timestamps = True
        with self.assertRaisesRegex(ValueError, "return_timestamps"):
            prompt_ids(self.model)

    def test_prompt_ids_falls_back_to_the_model_config(self):
        self.model.generation_config.forced_decoder_ids = None
        self.model.config.forced_decoder_ids = [(1, 10)]
        self.assertEqual(prompt_ids(self.model), [2, 10])

    def test_prompt_ids_rejects_unknown_language_and_task(self):
        config = self.model.generation_config
        config.lang_to_id = {"<|en|>": 11}
        for language, task, message in (
            ("de", None, "no language 'de'"),
            ("en", "summarize", "no task 'summarize'"),
        ):
            with self.subTest(language=language, task=task):
                config.language = language
                config.task = task
                with self.assertRaisesRegex(ValueError, message):
                    prompt_ids(self.model)

    def exported_generation_config(self):
        bundle = Adapter().prepare(self.model, TargetProfile.for_backend("native"))
        [asset] = [a for a in bundle.assets if a.role == "generation_config"]
        return json.loads(asset.content)

    def test_export_keeps_checkpoint_end_tokens(self):
        for configured, expected in (([5, 6], [5, 6]), (None, 2)):
            with self.subTest(configured=configured):
                self.model.generation_config.eos_token_id = configured
                generation = self.exported_generation_config()
                self.assertEqual(generation["eos_token_id"], expected)
        self.model.generation_config.eos_token_id = None
        self.model.config.eos_token_id = None
        with self.assertRaisesRegex(ValueError, "requires eos_token_id"):
            self.exported_generation_config()

    def test_export_writes_resolved_prefix_and_languages(self):
        self.model.generation_config.forced_decoder_ids = [(1, None), (2, 10)]
        self.model.generation_config.lang_to_id = {"<|en|>": 11, "<|fr|>": 12}
        generation = self.exported_generation_config()
        self.assertEqual(generation["prefix"], [2, None, 10])
        self.assertEqual(generation["languages"], {"en": 11, "fr": 12})

    def test_export_drops_suppressed_tokens_outside_the_vocabulary(self):
        self.model.generation_config.suppress_tokens = [7, 50258]
        self.model.generation_config.begin_suppress_tokens = [220, 50256]
        generation = self.exported_generation_config()
        self.assertEqual(generation["suppress_tokens"], [7])
        self.assertEqual(generation["begin_suppress_tokens"], [220])

    def test_prompt_ids_requires_features_for_language_detection(self):
        self.model.generation_config.forced_decoder_ids = [(1, None), (2, 10)]

        with self.assertRaisesRegex(ValueError, "input_features required"):
            prompt_ids(self.model)

    def test_prompt_ids_rejects_gaps(self):
        self.model.generation_config.forced_decoder_ids = [(2, 10)]

        with self.assertRaisesRegex(ValueError, "contiguous prefix"):
            prompt_ids(self.model, self.features)

    def test_all_methods_wholly_delegate(self):
        for name, ep in self.programs.items():
            with self.subTest(method=name):
                edge = to_edge_transform_and_lower(
                    ep,
                    transform_passes=get_default_passes(),
                    partitioner=[
                        NativePartitioner(
                            external_constants_tag=None, _serialize_as_ptn=True
                        )
                    ],
                    compile_config=get_default_compile_config(),
                )
                gm = edge.exported_program().graph_module
                self.assertEqual(len(get_lowered_submodules(gm)), 1)
                residual = [
                    node.target
                    for node in gm.graph.nodes
                    if node.op == "call_function"
                    and node.target not in (executorch_call_delegate, operator.getitem)
                ]
                self.assertEqual(residual, [])

    def test_exported_decoder_cache_is_zero_initialized(self):
        buffers = list(self.programs["decoder"].buffers())
        self.assertEqual(len(buffers), 4 * self.model.config.decoder_layers)
        for buffer in buffers:
            self.assertEqual(torch.count_nonzero(buffer).item(), 0)

    def test_exported_programs_match_eager(self):
        with torch.no_grad():
            expected_hidden = self.encoder(self.features)
            actual_hidden = self.programs["encoder"].module()(self.features)
            if isinstance(actual_hidden, (tuple, list)):
                actual_hidden = actual_hidden[0]
            torch.testing.assert_close(actual_hidden, expected_hidden)

            self.assertEqual(self.programs["cross_kv"].module()(actual_hidden), ())
            prefix = []
            steps = [
                (torch.tensor([[3, 4]]), torch.tensor([0, 1])),
                (torch.tensor([[5]]), torch.tensor([2])),
                (torch.tensor([[6]]), torch.tensor([3])),
            ]
            exported_decoder = self.programs["decoder"].module()
            for ids, positions in steps:
                prefix.extend(ids[0].tolist())
                expected = self.model(
                    input_features=self.features,
                    decoder_input_ids=torch.tensor([prefix]),
                    use_cache=False,
                ).logits[:, -ids.shape[1] :]
                actual = exported_decoder(ids, positions)
                if isinstance(actual, (tuple, list)):
                    actual = actual[0]
                torch.testing.assert_close(actual, expected)

    def test_three_method_package_saves(self):
        # Methods can lift different scalar constants under the same generated name.
        program = lower(self.captured).program
        self.assertEqual(program.methods, {"encoder", "cross_kv", "decoder"})
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "whisper.ptn")
            program.save(path)
            self.assertGreater(os.path.getsize(path), 0)


if __name__ == "__main__":
    unittest.main()
