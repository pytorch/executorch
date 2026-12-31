# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import tempfile
import unittest
from pathlib import Path

import torch
from executorch.extension.audio.export.adapter import TargetProfile
from executorch.extension.audio.export.lowering import lower
from executorch.extension.audio.export.package import publish
from executorch.extension.audio.export.qwen3_tts.adapter import (
    _config_file,
    Adapter,
    CustomVoice,
    load_tokenizer_json,
)
from executorch.extension.audio.export.qwen3_tts.codec_model import (
    CodecConfig,
    CodecDecoder,
)
from executorch.extension.audio.export.qwen3_tts.config import parse_custom_voice_config
from executorch.extension.audio.export.qwen3_tts.spec import detect, Qwen3TTSOptions
from executorch.extension.audio.export.qwen3_tts.talker import Talker
from tokenizers import Tokenizer
from tokenizers.pre_tokenizers import ByteLevel


def _config():
    return {
        "model_type": "qwen3_tts",
        "tts_model_type": "custom_voice",
        "tokenizer_type": "qwen3_tts_tokenizer_12hz",
        "talker_config": {
            "vocab_size": 3072,
            "codec_language_id": {
                "chinese": 2090,
                "english": 2091,
                "german": 2092,
                "italian": 2093,
                "portuguese": 2094,
                "spanish": 2095,
                "japanese": 2096,
                "korean": 2097,
                "french": 2098,
                "russian": 2099,
                "sichuan_dialect": 2100,
                "beijing_dialect": 2101,
            },
            "spk_id": {
                "serena": 3000,
                "vivian": 3001,
                "uncle_fu": 3002,
                "ryan": 3003,
                "aiden": 3004,
                "ono_anna": 3005,
                "sohee": 3006,
                "eric": 3007,
                "dylan": 3008,
            },
            "spk_is_dialect": {"eric": "sichuan_dialect", "dylan": "beijing_dialect"},
        },
    }


def _write_tokenizer_fixture(directory: Path, *, add_bos_token: bool = False) -> dict:
    vocab = {symbol: index for index, symbol in enumerate(sorted(ByteLevel.alphabet()))}
    vocab.update({"Hi": 256, "12": 257})
    token = {
        "single_word": False,
        "lstrip": False,
        "rstrip": False,
        "normalized": False,
    }
    (directory / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (directory / "merges.txt").write_text("#version: 0.2\nH i\n1 2\n", encoding="utf-8")
    (directory / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "Qwen2Tokenizer",
                "add_bos_token": add_bos_token,
                "eos_token": "<|endoftext|>",
                "pad_token": "<|endoftext|>",
                "added_tokens_decoder": {
                    "259": dict(token, content="<tool>", special=False),
                    "258": dict(token, content="<|im_start|>", special=True),
                    "260": dict(token, content="<|endoftext|>", special=True),
                },
            }
        ),
        encoding="utf-8",
    )
    return vocab


def _fixture_tokenizer_bytes() -> bytes:
    with tempfile.TemporaryDirectory() as directory:
        _write_tokenizer_fixture(Path(directory))
        return load_tokenizer_json(Path(directory))


class CustomVoiceConfigTest(unittest.TestCase):
    def test_detects_only_custom_voice_12hz(self):
        config = _config()
        self.assertTrue(detect(config, ()))
        self.assertFalse(detect(dict(config, model_type="qwen3"), ()))
        self.assertFalse(detect(dict(config, tts_model_type="base"), ()))
        self.assertFalse(detect(dict(config, tts_model_type="voice_design"), ()))
        self.assertFalse(
            detect(dict(config, tokenizer_type="qwen3_tts_tokenizer_25hz"), ())
        )

    def test_export_rejects_bounds_that_cannot_fit_a_prompt(self):
        with self.assertRaisesRegex(ValueError, "at least 12"):
            Qwen3TTSOptions(max_text_length=11).validate("native")
        Qwen3TTSOptions(max_text_length=12).validate("native")

    def test_voices_and_dialects_come_from_checkpoint_with_ryan_first(self):
        config = _config()
        config["talker_config"]["spk_id"] = {"maya": 3010, "ryan": 3003}
        config["talker_config"]["spk_is_dialect"] = {"maya": "sichuan_dialect"}
        parsed = parse_custom_voice_config(config)
        self.assertEqual(list(parsed.voice_ids), ["ryan", "maya"])
        self.assertEqual(dict(parsed.voice_dialects), {"maya": "sichuan_dialect"})
        self.assertEqual(dict(parsed.dialect_ids), {"sichuan_dialect": 2100})

    def test_dialect_overrides_are_optional(self):
        config = _config()
        del config["talker_config"]["spk_is_dialect"]
        self.assertEqual(parse_custom_voice_config(config).voice_dialects, {})

    def test_rejects_unsupported_mode_and_malformed_map(self):
        for mode in ("base", "voice_design"):
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(ValueError, "12 Hz CustomVoice"):
                    parse_custom_voice_config(dict(_config(), tts_model_type=mode))
        config = _config()
        config["talker_config"]["spk_id"]["ryan"] = True
        with self.assertRaisesRegex(ValueError, "spk_id.ryan"):
            parse_custom_voice_config(config)
        config = _config()
        del config["talker_config"]["codec_language_id"]["sichuan_dialect"]
        with self.assertRaisesRegex(ValueError, "Invalid Qwen3-TTS dialect"):
            parse_custom_voice_config(config)


def _tiny_model():
    config = dict(_config(), tts_model_size="0b6")
    config.update(tts_pad_token_id=0, tts_bos_token_id=1, tts_eos_token_id=2)
    transformer = {
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1e6,
        "attention_bias": False,
        "hidden_act": "silu",
        "num_code_groups": 16,
    }
    talker = config["talker_config"]
    talker.update(
        transformer,
        text_vocab_size=260,
        text_hidden_size=8,
        code_predictor_config=dict(transformer, vocab_size=2048),
        codec_pad_id=2048,
        codec_bos_id=2049,
        codec_eos_token_id=2050,
        codec_think_id=2051,
        codec_nothink_id=2052,
        codec_think_bos_id=2053,
        codec_think_eos_id=2054,
    )
    generation = {
        prefix + key: value
        for prefix in ("", "subtalker_")
        for key, value in {"temperature": 0.9, "top_k": 50, "top_p": 1.0}.items()
    }
    generation["repetition_penalty"] = 1.05
    codec = CodecConfig(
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
    voice_config, voices = _config_file(config, generation)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        return CustomVoice(
            Talker(talker),
            CodecDecoder(codec),
            _fixture_tokenizer_bytes(),
            voice_config,
            voices,
        ).eval()


class CustomVoicePackageTest(unittest.TestCase):
    def test_pte_catalog_assets_and_stateful_vectors(self):
        with tempfile.TemporaryDirectory() as directory, torch.no_grad():
            target = TargetProfile.for_backend("xnnpack")
            options = Qwen3TTSOptions(
                max_context=16, max_text_length=12, max_new_tokens=4
            )
            bundle = Adapter().prepare(_tiny_model(), target, options)
            lowered = lower(bundle, with_test_vectors=True)
            program = publish(lowered, out_dir=Path(directory) / "model")
            manifest = json.loads(program.with_suffix(".json").read_bytes())
            catalog = json.loads((program.parent / "voices.json").read_bytes())
            config = json.loads((program.parent / "custom_voice.json").read_bytes())
            self.assertEqual(
                catalog["languages"], "und zh en de it pt es ja ko fr ru".split()
            )
            voices = (
                "ryan serena vivian uncle_fu aiden ono_anna sohee eric dylan".split()
            )
            self.assertEqual([voice["name"] for voice in catalog["voices"]], voices)
            self.assertNotIn("voices", config)
            self.assertIsNone(config["languages"]["und"])
            self.assertEqual(config["languages"]["ja"], 2096)
            self.assertEqual(config["dialects"], {"eric": 2100, "dylan": 2101})
            files = manifest["files"]
            expected = {
                "program": "qwen3_tts.pte",
                "tokenizer": "tokenizer.json",
                "custom_voice": "custom_voice.json",
                "voice_catalog": "voices.json",
                "codec_embeddings": "codec_embeddings.safetensors",
                "test_vectors": "qwen3_tts.bpte",
                **{f"voice-{voice}": f"voice-{voice}.safetensors" for voice in voices},
            }
            self.assertEqual(
                {key: value for key, value in files.items() if key != "data"}, expected
            )
            for filename in expected.values():
                self.assertTrue((program.parent / filename).is_file(), filename)
            replay = manifest["test_vectors"]["examples"]["sequences"]
            for method in ("talker", "predictor"):
                self.assertIn(
                    [{"method": method, "case": 0}, {"method": method, "case": 1}],
                    replay,
                )
                calls = next(
                    sample.calls
                    for sample in lowered.test_vectors["examples"].samples
                    if sample.calls[0].method == method
                )
                for call, positions in zip(calls, ([0, 1], [2]), strict=True):
                    self.assertEqual(call.inputs[1].tolist(), positions)
                    self.assertTrue(call.outputs[-1].count_nonzero().item())


class CustomVoiceTokenizerTest(unittest.TestCase):
    def test_portable_qwen2_tokenizer_preserves_ids_nfc_and_non_latin(self):
        with tempfile.TemporaryDirectory() as directory:
            vocab = _write_tokenizer_fixture(Path(directory))
            data = load_tokenizer_json(Path(directory))
        tokenizer = Tokenizer.from_str(data.decode("utf-8"))
        expected = [258, 256, vocab["Ġ"], vocab["1"], vocab["2"], 259, 260]
        self.assertEqual(
            tokenizer.encode("<|im_start|>Hi 12<tool><|endoftext|>").ids, expected
        )
        self.assertEqual(tokenizer.encode("e\u0301\t").ids, tokenizer.encode("é\t").ids)
        for text in ("こんにちは、世界！", "你好，世界！", "안녕하세요"):
            self.assertEqual(tokenizer.decode(tokenizer.encode(text).ids), text)
        records = json.loads(data)["added_tokens"]
        self.assertEqual(
            [(record["id"], record["special"]) for record in records],
            [(258, True), (259, False), (260, True)],
        )

    def test_rejects_automatic_bos_token(self):
        with tempfile.TemporaryDirectory() as directory:
            _write_tokenizer_fixture(Path(directory), add_bos_token=True)
            with self.assertRaisesRegex(ValueError, "automatic BOS"):
                load_tokenizer_json(Path(directory))
