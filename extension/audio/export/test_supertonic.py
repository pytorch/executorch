# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import struct
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from executorch.examples.models.supertonic.model.config import (
    AutoencoderConfig,
    LatentConfig,
    TTSConfig,
)
from executorch.examples.models.supertonic.model.duration_predictor import (
    DurationPredictor,
)
from executorch.examples.models.supertonic.model.text_encoder import (
    RelativeMultiHeadAttention,
    TextEncoder,
)
from executorch.examples.models.supertonic.model.vector_estimator import VectorEstimator
from executorch.examples.models.supertonic.model.vocoder import Vocoder

from executorch.extension.audio.export.adapter import TargetProfile
from executorch.extension.audio.export.lowering import capture
from executorch.extension.audio.export.registry import model_family
from executorch.extension.audio.export.supertonic.adapter import (
    Adapter,
    load_voices,
    Supertonic,
)
from executorch.extension.audio.export.supertonic.rewrites import (
    _RelativeAttentionWithPaddedTable,
)
from executorch.extension.audio.export.supertonic.spec import (
    SPEC,
    SupertonicOptions,
    VOICES,
)
from executorch.extension.audio.export.supertonic.unicode_table import (
    encode_unicode_table,
    HEADER,
    MAGIC,
    RECORD,
)
from executorch.extension.audio.export.transforms import ReplicatePad1d


def _tiny_model():
    cfg = TTSConfig(
        "test",
        "test",
        LatentConfig(2, 2),
        AutoencoderConfig(16000, 4, 1, 2),
        LatentConfig(2, 2),
    )
    layers = {"vocab_size": 256, "convnext_dilations": (1,), "attention_layers": 1}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        models = {
            "duration_predictor": DurationPredictor(cfg, channels=8, **layers),
            "text_encoder": TextEncoder(cfg, **layers),
            "vector_estimator": VectorEstimator(
                cfg,
                hidden_channels=8,
                num_main_blocks=1,
                main_convnext_dilations=(1,),
                final_dilations=(1,),
                attention_heads=1,
            ),
            "vocoder": Vocoder(cfg, decoder_channels=8, decoder_dilations=(1,)),
        }
    voices = {"F1": {"style_dp": torch.zeros(1), "style_ttl": torch.zeros(1)}}
    return Supertonic(cfg, models, voices, b"").eval()


class SupertonicExportTest(unittest.TestCase):
    def test_detects_supertonic_and_loads_local_styles(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / "config.json").write_text(
                json.dumps({"model_type": "onnx", "model_name": "Supertonic 3"})
            )
            self.assertEqual(model_family(directory), "supertonic")
            (directory / "voice_styles").mkdir()
            for index, voice in enumerate(VOICES):
                style = {
                    "style_dp": {"dims": [1, 8, 16], "data": [float(index)] * 128},
                    "style_ttl": {"dims": [1, 50, 256], "data": [float(index)] * 12800},
                }
                (directory / "voice_styles" / f"{voice}.json").write_text(
                    json.dumps(style)
                )
            voices = load_voices(directory)
            self.assertEqual(tuple(voices), VOICES)
            torch.testing.assert_close(
                voices["M5"]["style_ttl"], torch.full((1, 50, 256), 9.0)
            )
            torch.testing.assert_close(voices["F1"]["style_dp"], torch.zeros(1, 8, 16))
            (directory / "voice_styles" / "F1.json").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "F1.json"):
                load_voices(directory)

    def test_padded_relative_table_matches_eager_at_short_and_long_lengths(self):
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(0)
            attention = RelativeMultiHeadAttention(8, 2).eval()
            rewritten = _RelativeAttentionWithPaddedTable.from_attention(attention, 12)
            for length in (1, 4, 9):
                x = torch.randn(1, 8, length)
                mask = torch.ones(1, 1, length, length)
                mask[..., -1] = 1 if length == 1 else 0
                torch.testing.assert_close(rewritten(x, mask), attention(x, mask))

    def test_exported_methods_match_eager_at_a_shorter_length(self):
        model = _tiny_model()
        options = SupertonicOptions(max_text_length=12, max_latent_length=6)
        for backend in SPEC.backends:
            bundle = Adapter().prepare(
                model, TargetProfile.for_backend(backend), options
            )
            for name, program in capture(bundle).programs.items():
                method = bundle.methods[name]
                inputs = tuple(
                    value.narrow(next(iter(dynamic)), 0, 5) if dynamic else value
                    for value, dynamic in zip(
                        method.example_inputs, method.dynamic_shapes, strict=True
                    )
                )
                with self.subTest(backend=backend, method=name), torch.no_grad():
                    torch.testing.assert_close(
                        program.module()(*inputs),
                        model.models[name](*inputs),
                        rtol=1e-4,
                        atol=1e-4,
                    )

    def test_unicode_table_records_cover_normalization_and_token_lookup(self):
        text = "Aá가éﬁＡ"
        indexer = {str(ord(char)): index for index, char in enumerate(text)}
        payload = encode_unicode_table(indexer, len(indexer))
        magic, count = HEADER.unpack_from(payload)
        self.assertEqual(magic, MAGIC)
        wanted = set(map(ord, "Aá가éﬁＡ가\u0301\u0323\u2003_"))
        records = {}
        offset = HEADER.size
        previous = -1
        for _ in range(count):
            codepoint, token, flags, combining, size = RECORD.unpack_from(
                payload, offset
            )
            self.assertGreater(codepoint, previous)
            previous = codepoint
            offset += RECORD.size
            if codepoint in wanted:
                expansion = struct.unpack_from(f"<{size}I", payload, offset)
                records[chr(codepoint)] = (
                    token,
                    flags,
                    combining,
                    "".join(map(chr, expansion)),
                )
            offset += size * 4
        self.assertEqual(offset, len(payload))
        self.assertEqual(records["A"], (0, 2, 0, ""))
        self.assertEqual(records["가"], (-1, 2, 0, "가"))
        self.assertEqual(records["á"], (1, 2, 0, "a\u0301"))
        self.assertEqual(records["ﬁ"][3], "fi")
        self.assertEqual(records["Ａ"][3], "A")
        self.assertEqual(records["\u2003"], (-1, 1, 0, " "))
        self.assertEqual(records["_"], (-1, 2, 0, ""))
        self.assertEqual(records["\u0301"][2], 230)
        self.assertEqual(records["\u0323"][2], 220)
        with self.assertRaisesRegex(ValueError, "Invalid Unicode indexer token"):
            encode_unicode_table([False], 1)

    def test_download_patterns_include_assets(self):
        files = {"onnx/vector_estimator.onnx"}
        patterns = SPEC.download_patterns(files, "pte", weights=True)
        self.assertIn("onnx/tts.json", patterns)
        self.assertIn("onnx/unicode_indexer.json", patterns)
        self.assertIn("onnx/vocoder.onnx", patterns)
        self.assertIn("voice_styles/M5.json", patterns)
        with self.assertRaisesRegex(ValueError, "max_latent_length"):
            SupertonicOptions(max_latent_length=1).validate("xnnpack")


class ExportTransformTest(unittest.TestCase):
    def test_replicate_padding_matches_eager(self):
        for length, padding in ((1, (0, 2)), (5, (2, 3)), (5, (0, 0))):
            with self.subTest(length=length, padding=padding):
                inputs = torch.arange(2 * length, dtype=torch.float32).reshape(
                    1, 2, length
                )
                torch.testing.assert_close(
                    ReplicatePad1d(padding)(inputs),
                    F.pad(inputs, padding, mode="replicate"),
                )
