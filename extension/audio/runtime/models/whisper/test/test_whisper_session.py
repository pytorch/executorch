# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import torch
from executorch.extension.audio.export.export import export_audio
from tokenizers import decoders, models, Tokenizer
from transformers import (
    GenerationConfig,
    WhisperConfig,
    WhisperForConditionalGeneration,
)

NO_TIMESTAMPS = 50


class WhisperSessionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        checkpoint = Path(temp.name)
        config = WhisperConfig(
            vocab_size=64,
            d_model=32,
            encoder_layers=1,
            decoder_layers=2,
            encoder_attention_heads=2,
            decoder_attention_heads=2,
            encoder_ffn_dim=64,
            decoder_ffn_dim=64,
            max_source_positions=16,
            max_target_positions=48,
            decoder_start_token_id=2,
            pad_token_id=0,
            eos_token_id=1,
            bos_token_id=2,
            init_std=0.2,
        )
        cls.context_length = config.max_target_positions
        config.save_pretrained(checkpoint)
        generation = GenerationConfig.from_model_config(config)
        generation.forced_decoder_ids = [[1, None], [2, 6]]
        generation.lang_to_id = {"<|en|>": 3, "<|fr|>": 4}
        generation.task_to_id = {"transcribe": 6}
        generation.no_timestamps_token_id = NO_TIMESTAMPS
        generation.save_pretrained(checkpoint)
        cls.tokenizer = Tokenizer(models.BPE({chr(65 + i): i for i in range(64)}, []))
        cls.tokenizer.decoder = decoders.ByteLevel()
        cls.tokenizer.save(str(checkpoint / "tokenizer.json"))
        cls.directories = {}
        torch.manual_seed(12)
        model = WhisperForConditionalGeneration(config).eval()
        model.set_attn_implementation("sdpa")
        model.generation_config = generation
        features = torch.randn(
            1,
            config.num_mel_bins,
            2 * config.max_source_positions,
            generator=torch.Generator().manual_seed(42),
        )
        cls.vectors = checkpoint
        cls.mel = checkpoint / "input_features.bin"
        cls.mel.write_bytes(features.numpy().tobytes())
        cls.model = model
        cls.features = features
        language = model.detect_language(
            input_features=features, num_segment_frames=features.shape[-1]
        ).item()
        cls.prefix = [config.decoder_start_token_id, language, 6, NO_TIMESTAMPS]
        generation.suppress_tokens = [cls.generate(model)[len(cls.prefix)]]
        generation.begin_suppress_tokens = [cls.generate(model)[len(cls.prefix)]]
        cls.expected_ids = cls.generate(model)
        for backend in ("native", "portable", "xnnpack"):
            directory = checkpoint / backend
            export_audio(
                model,
                family="whisper",
                backend=backend,
                assets_dir=checkpoint,
                out_dir=directory,
            )
            cls.directories[backend] = directory

    @classmethod
    def generate(cls, model, **options):
        return model.generate(
            cls.features,
            max_new_tokens=cls.context_length - len(cls.prefix),
            force_unique_generate_call=True,
            **options,
        )[0].tolist()

    def decode(self, ids):
        eos = self.model.generation_config.eos_token_id
        return self.tokenizer.decode(
            [t for t in ids[len(self.prefix) :] if t <= NO_TIMESTAMPS and t != eos]
        ).strip()

    def configured(self, directory, **changes):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        copy = Path(temp.name) / "model"
        shutil.copytree(directory, copy)
        path = copy / "generation_config.json"
        path.write_text(json.dumps(json.loads(path.read_text()) | changes))
        return copy

    def run_asr(self, directory, *args):
        return subprocess.run(
            [os.environ["ET_AUDIO"], "asr", f"--model_dir={directory}", *args],
            capture_output=True,
            text=True,
            timeout=60,
        )

    def test_names_a_missing_method(self):
        with tempfile.TemporaryDirectory() as directory:
            for path in self.directories["portable"].iterdir():
                data = path.read_bytes()
                if path.suffix == ".pte":
                    data = data.replace(b"encoder", b"encodex")
                (Path(directory) / path.name).write_bytes(data)
            result = self.run_asr(directory, f"--mel={self.mel}")
        self.assertNotEqual(0, result.returncode)
        self.assertIn("Package lacks the method encoder", result.stderr)

    def test_transcribes_mel_with_detected_or_explicit_prefix(self):
        prompt = self.vectors / "prompt_ids.txt"
        prompt.write_text("".join(f"{token}\n" for token in self.prefix))
        prefix_len = len(self.prefix)
        full_ids = self.expected_ids
        self.assertEqual(self.context_length, len(full_ids))
        self.assertNotEqual(1, full_ids[-1])
        for limit in (["--max_new_tokens=1"], []):
            ids = full_ids[: prefix_len + 1] if limit else full_ids
            expected = self.vectors / f"expected_{len(ids)}.txt"
            expected.write_text("".join(f"{token}\n" for token in ids))
            text = self.decode(ids)
            for options in ([], [f"--prompt={prompt}"]):
                for backend, directory in self.directories.items():
                    with self.subTest(backend=backend, limit=limit, options=options):
                        result = self.run_asr(
                            directory,
                            f"--mel={self.mel}",
                            f"--expected={expected}",
                            *limit,
                            *options,
                        )
                        self.assertEqual(0, result.returncode, result.stderr)
                        self.assertEqual(text + "\n", result.stdout)
                        self.assertEqual(ids[-1] != 1, "truncated" in result.stderr)

    def test_strips_leading_and_trailing_whitespace(self):
        first = self.expected_ids[len(self.prefix)]
        directory = self.configured(self.directories["native"])
        vocab = {chr(65 + i): i for i in range(64)}
        vocab[f"\u0120{chr(65 + first)}\u0120"] = vocab.pop(chr(65 + first))
        tokenizer = Tokenizer(models.BPE(vocab, []))
        tokenizer.decoder = decoders.ByteLevel()
        tokenizer.save(str(directory / "tokenizer.json"))
        result = self.run_asr(directory, f"--mel={self.mel}", "--max_new_tokens=1")
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual(f"{chr(65 + first)}\n", result.stdout)

    def test_reports_missing_asset(self):
        directory = self.configured(self.directories["native"])
        (directory / "generation_config.json").unlink()
        result = self.run_asr(directory, f"--mel={self.mel}")
        self.assertNotEqual(0, result.returncode)
        self.assertIn("Missing model asset generation_config.json", result.stderr)

    def test_explicit_prefix_replaces_language_detection(self):
        language, token = ("fr", 4) if self.prefix[1] == 3 else ("en", 3)
        ids = self.generate(self.model, language=language, task="transcribe")
        self.assertEqual(token, ids[1])
        self.assertNotEqual(self.expected_ids[4:], ids[4:])
        prompt = self.vectors / "other_prompt_ids.txt"
        prompt.write_text("".join(f"{token}\n" for token in ids[:4]))
        expected = self.vectors / "other_expected_ids.txt"
        expected.write_text("".join(f"{token}\n" for token in ids))
        for backend, directory in self.directories.items():
            with self.subTest(backend=backend):
                result = self.run_asr(
                    directory,
                    f"--mel={self.mel}",
                    f"--prompt={prompt}",
                    f"--expected={expected}",
                )
                self.assertEqual(0, result.returncode, result.stderr)

    def test_reference_depends_on_cross_attention(self):
        model = deepcopy(self.model)
        for layer in model.get_decoder().layers:
            torch.nn.init.zeros_(layer.encoder_attn.v_proj.weight)
            torch.nn.init.zeros_(layer.encoder_attn.v_proj.bias)
        self.assertNotEqual(self.expected_ids, self.generate(model))

    def test_stops_at_end_of_sequence(self):
        ids = self.expected_ids
        eos = ids[-1]
        stop = ids.index(eos, len(self.prefix)) + 1
        self.assertLess(stop, len(ids))
        expected = self.vectors / "expected_eos.txt"
        expected.write_text("".join(f"{token}\n" for token in ids[:stop]))
        for backend, directory in self.directories.items():
            with self.subTest(backend=backend):
                result = self.run_asr(
                    self.configured(directory, eos_token_id=[1, eos]),
                    f"--mel={self.mel}",
                    f"--expected={expected}",
                )
                self.assertEqual(0, result.returncode, result.stderr)
                self.assertEqual(self.decode(ids[: stop - 1]) + "\n", result.stdout)
                self.assertNotIn("truncated", result.stderr)

    def test_transcribes_in_the_chosen_language(self):
        for language, token in (("en", 3), ("fr", 4)):
            prefix = [*self.prefix]
            prefix[1] = token
            ids = self.generate(self.model, language=language, task="transcribe")
            self.assertEqual(prefix, ids[: len(prefix)])
            expected = self.vectors / f"expected_{language}.txt"
            expected.write_text("".join(f"{token}\n" for token in ids))
            for backend, directory in self.directories.items():
                with self.subTest(backend=backend, language=language):
                    result = self.run_asr(
                        directory,
                        f"--mel={self.mel}",
                        f"--language={language}",
                        f"--expected={expected}",
                    )
                    self.assertEqual(0, result.returncode, result.stderr)

    def test_uses_and_overrides_a_fixed_language(self):
        directory = self.configured(
            self.directories["native"],
            prefix=[2, 4, 6, NO_TIMESTAMPS],
        )
        for language, options in (("fr", []), ("en", ["--language=en"])):
            with self.subTest(language=language):
                ids = self.generate(self.model, language=language, task="transcribe")
                expected = self.vectors / f"expected_fixed_{language}.txt"
                expected.write_text("".join(f"{token}\n" for token in ids))
                result = self.run_asr(
                    directory, f"--mel={self.mel}", f"--expected={expected}", *options
                )
                self.assertEqual(0, result.returncode, result.stderr)
        result = self.run_asr(directory, f"--mel={self.mel}", "--language=de")
        self.assertNotEqual(0, result.returncode)
        self.assertIn('Unknown language "de"; choose from fr, en', result.stderr)

    def test_rejects_a_language_without_a_language_token(self):
        directory = self.configured(
            self.directories["native"], prefix=[2, NO_TIMESTAMPS], languages={}
        )
        result = self.run_asr(directory, f"--mel={self.mel}", "--language=en")
        self.assertNotEqual(0, result.returncode)
        self.assertIn("no language choice", result.stderr)

    def test_rejects_a_prefix_that_fills_the_context(self):
        prompt = self.vectors / "full_prompt_ids.txt"
        prompt.write_text("6\n" * self.context_length)
        result = self.run_asr(
            self.directories["native"], f"--mel={self.mel}", f"--prompt={prompt}"
        )
        self.assertNotEqual(0, result.returncode)
        self.assertIn("leaves no room in the context of 48", result.stderr)

    def test_rejects_unusable_generation_config(self):
        for changes, message in (
            ({"eos_token_id": None}, "no eos_token_id"),
            ({"do_sample": True}, "do_sample=true"),
            ({"num_beams": 2}, "num_beams"),
            ({"repetition_penalty": 1.2}, "repetition_penalty"),
            ({"suppress_tokens": [64]}, "suppress_tokens must be a token ID below 64"),
            ({"suppress_tokens": "a"}, "suppress_tokens must be a token ID below 64"),
            ({"prefix": []}, "prefix must have 1 to 47 tokens"),
            ({"prefix": [2, 6, None]}, "null only at position 1"),
            ({"languages": None}, "languages must map languages"),
            ({"prefix": [6] * 48}, "prefix must have 1 to 47 tokens"),
        ):
            with self.subTest(changes=changes):
                directory = self.configured(self.directories["native"], **changes)
                result = self.run_asr(directory, f"--mel={self.mel}")
                self.assertNotEqual(0, result.returncode)
                self.assertIn(message, result.stderr)

    def test_rejects_pte_without_shared_state(self):
        directory = self.configured(self.directories["portable"])
        [program] = directory.glob("*.pte")
        program.write_bytes(
            program.read_bytes().replace(b"methods_share_state", b"methods_share_other")
        )
        result = self.run_asr(directory, f"--mel={self.mel}")
        self.assertNotEqual(0, result.returncode)
        self.assertIn("methods_share_state", result.stderr)

    def test_rejects_wrong_mel_size(self):
        path = self.vectors / "short.bin"
        path.write_bytes(bytes(4))
        for backend, directory in self.directories.items():
            with self.subTest(backend=backend):
                result = self.run_asr(directory, f"--mel={path}")
                self.assertNotEqual(0, result.returncode)
                self.assertIn("80 mel bins by 32 frames, got 1", result.stderr)

    def test_describes_the_package(self):
        fixed = self.configured(
            self.directories["native"],
            prefix=[2, 4, 6, NO_TIMESTAMPS],
        )
        cases = [(d, "detected", "en, fr") for d in self.directories.values()]
        for directory, default, languages in (*cases, (fixed, "fr", "fr, en")):
            with self.subTest(directory=directory.name, default=default):
                result = subprocess.run(
                    [os.environ["ET_AUDIO"], "info", f"--model_dir={directory}"],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertEqual(
                    "model: whisper\nsample rate: 16000 Hz\ntask: asr\n"
                    "mel bins: 80\nmel frames: 32 to 32\ndecoder prefix: yes\n"
                    f"default language: {default}\nlanguages: {languages}\n",
                    result.stdout,
                )

    def test_tts_task_names_the_asr_model(self):
        result = subprocess.run(
            [
                os.environ["ET_AUDIO"],
                "tts",
                f"--model_dir={self.directories['native']}",
                "--text=Hi",
                "--output=/dev/null",
            ],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(0, result.returncode)
        self.assertIn(
            "contains the ASR model whisper; use `et_audio asr`", result.stderr
        )

    def test_rejects_tts_flags(self):
        directory = self.directories["native"]
        for flag in (
            "--text=Hi",
            "--phonemes_stdin",
            "--voice=alba",
            "--speed=1.5",
            "--normalize_text=false",
            "--temperature=0",
            "--seed=0",
        ):
            with self.subTest(flag=flag):
                result = self.run_asr(directory, f"--mel={self.mel}", flag)
                self.assertNotEqual(0, result.returncode)
                name = flag.partition("=")[0]
                self.assertIn(f"{name} doesn't apply to asr", result.stderr)

    def test_tts_rejects_asr_flags(self):
        for flag in ("--mel=", "--prompt=", "--expected=", "--max_new_tokens=-1"):
            with self.subTest(flag=flag):
                result = subprocess.run(
                    [os.environ["ET_AUDIO"], "tts", "--model_dir=unused", flag],
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(0, result.returncode)
                name = flag.partition("=")[0]
                self.assertIn(f"{name} doesn't apply to tts", result.stderr)

    def test_writes_the_transcript_and_reports_a_mismatch(self):
        output = self.vectors / "transcript.txt"
        output.write_text("old transcript" * 100)
        expected = self.vectors / "mismatch_ids.txt"
        expected.write_text("2\n3\n")
        result = self.run_asr(
            self.directories["native"],
            f"--mel={self.mel}",
            f"--output={output}",
            f"--expected={expected}",
        )
        self.assertEqual(3, result.returncode, result.stderr)
        self.assertEqual("", result.stdout)
        self.assertEqual(self.decode(self.expected_ids) + "\n", output.read_text())
        self.assertIn("expected: 2 3\n", result.stderr)
        actual = " ".join(map(str, self.expected_ids))
        self.assertIn(f"  actual: {actual}\n", result.stderr)
        self.assertIn("total_latency_ms=", result.stderr)

    def test_keeps_the_output_file_when_input_is_rejected(self):
        output = self.vectors / "kept.txt"
        output.write_text("kept")
        prompt = self.vectors / "unknown_ids.txt"
        prompt.write_text("64\n")
        for flag in ("--language=de", f"--prompt={prompt}"):
            with self.subTest(flag=flag):
                result = self.run_asr(
                    self.directories["native"],
                    f"--mel={self.mel}",
                    f"--output={output}",
                    flag,
                )
                self.assertNotEqual(0, result.returncode)
                self.assertEqual("kept", output.read_text())

    def test_writes_the_transcript_to_a_named_pipe(self):
        pipe = self.vectors / "transcript.pipe"
        os.mkfifo(pipe)
        reader = subprocess.Popen(["cat", pipe], stdout=subprocess.PIPE, text=True)
        self.addCleanup(reader.kill)
        result = self.run_asr(
            self.directories["native"], f"--mel={self.mel}", f"--output={pipe}"
        )
        self.assertEqual(0, result.returncode, result.stderr)
        transcript, _ = reader.communicate(timeout=60)
        self.assertEqual(self.decode(self.expected_ids) + "\n", transcript)

    @unittest.skipUnless(Path("/dev/full").exists(), "needs /dev/full")
    def test_fails_if_the_transcript_cannot_be_written(self):
        command = [
            os.environ["ET_AUDIO"],
            "asr",
            f"--model_dir={self.directories['native']}",
            f"--mel={self.mel}",
        ]
        with open("/dev/full", "w") as full:
            for options, message in (
                (["--output=/dev/full"], "Cannot write /dev/full: No space left"),
                ([], "Cannot write to standard output: No space left"),
            ):
                with self.subTest(options=options):
                    result = subprocess.run(
                        [*command, *options],
                        stdout=full,
                        stderr=subprocess.PIPE,
                        text=True,
                    )
                    self.assertEqual(1, result.returncode)
                    self.assertIn(message, result.stderr)
