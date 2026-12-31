# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import tempfile
import unittest
from pathlib import Path

import torch

from executorch.extension.audio.export.adapter import AudioExportBundle, TargetProfile
from executorch.extension.audio.export.lowering import lower
from executorch.extension.audio.export.package import publish
from executorch.extension.audio.export.qwen3_tts.adapter import prepare_codec_decode
from executorch.extension.audio.export.qwen3_tts.codec import load_codec_decoder
from executorch.extension.audio.export.qwen3_tts.codec_model import (
    CodecConfig,
    CodecDecoder,
    SnakeBeta,
)
from executorch.extension.pybindings.portable_lib import _load_for_executorch


class CodecTest(unittest.TestCase):
    def test_snake_beta_uses_separate_learned_frequency_and_amplitude(self):
        activation = SnakeBeta(2)
        with torch.no_grad():
            activation.alpha.copy_(torch.log(torch.tensor([1.0, 2.0])))
            activation.beta.copy_(torch.log(torch.tensor([2.0, 4.0])))
        x = torch.tensor([[[torch.pi / 2], [torch.pi / 4]]])
        torch.testing.assert_close(activation(x), x + torch.tensor([[[0.5], [0.25]]]))

    def test_codec_exports_dynamic_decode_without_mutating_source(self):
        config = CodecConfig(
            latent_dim=8,
            codebook_dim=8,
            codebook_size=8,
            decoder_dim=16,
            hidden_size=8,
            intermediate_size=16,
            head_dim=4,
            num_attention_heads=2,
            num_hidden_layers=1,
            sliding_window=2,
        )
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(0)
            decoder = CodecDecoder(config).eval()
            for name, param in decoder.named_parameters():
                if name.endswith("embedding_sum"):
                    param.normal_(std=0.1)
            for backend in ("native", "xnnpack"):
                with self.subTest(backend=backend):
                    method = prepare_codec_decode(
                        decoder, TargetProfile.for_backend(backend), max_frames=5
                    )
                    self.assertTrue(method.is_dynamic)
                    exported = torch.export.export(
                        method.module,
                        method.example_inputs,
                        dynamic_shapes=method.dynamic_shapes,
                        strict=False,
                    ).module()
                    for n in (1, 2, 5):
                        codes = torch.randint(config.codebook_size, (1, 16, n))
                        result = exported(codes)
                        self.assertEqual(result.shape, (1, 1, n * 1920))
                        self.assertEqual(result.dtype, torch.float32)
                        torch.testing.assert_close(
                            result, decoder(codes), atol=2e-5, rtol=2e-5
                        )
            self.assertIsInstance(decoder.pre_conv.conv, torch.nn.Conv1d)
            self.assertIn("decoder.1.block.0.alpha", decoder.state_dict())

    def test_lowered_pte_decodes_the_325_frame_bound(self):
        config = CodecConfig(
            latent_dim=8,
            codebook_dim=8,
            codebook_size=8,
            decoder_dim=128,
            hidden_size=64,
            intermediate_size=64,
            head_dim=16,
            num_attention_heads=4,
            num_hidden_layers=1,
            sliding_window=2,
        )
        target = TargetProfile.for_backend("xnnpack")
        with tempfile.TemporaryDirectory() as directory, torch.no_grad():
            method = prepare_codec_decode(CodecDecoder(config).eval(), target)
            bundle = AudioExportBundle(
                "qwen3_tts",
                target,
                {"decode": method},
                {},
                skip_dim_order=True,
            )
            old_setting = torch.backends.mkldnn.enabled
            path = publish(lower(bundle), out_dir=Path(directory) / "model")
            self.assertEqual(torch.backends.mkldnn.enabled, old_setting)
            model = _load_for_executorch(str(path))
            (pcm,) = model.run_method(
                "decode", (torch.zeros(1, 16, 325, dtype=torch.long),)
            )
            self.assertEqual(pcm.shape, (1, 1, 624000))

    def test_loader_rejects_wrong_tokenizer_family(self):
        with tempfile.TemporaryDirectory() as root:
            checkpoint = Path(root)
            tokenizer = checkpoint / "speech_tokenizer"
            tokenizer.mkdir()
            (tokenizer / "config.json").write_text(
                '{"model_type":"qwen3_tts_tokenizer_25hz"}', encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "12 Hz speech tokenizer"):
                load_codec_decoder(checkpoint)
