# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import stat
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

from executorch.backends.native.examples.audio.export_audio import (
    _publish_directory,
    export_audio,
    main,
    model_family,
)
from executorch.exir.native import read_metadata
from huggingface_hub.errors import EntryNotFoundError
from transformers import WhisperConfig


class AudioExportTest(unittest.TestCase):
    def test_local_family_and_conflicting_layouts(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp)
            (checkpoint / "config.json").write_text('{"flow_lm": {}, "mimi": {}}')
            self.assertEqual(model_family(temp, None), "phonon")
            with self.assertRaisesRegex(ValueError, "conflicts"):
                model_family(temp, "whisper")
            (checkpoint / "tts_b6369a24.safetensors").touch()
            with self.assertRaisesRegex(ValueError, "--family"):
                model_family(temp, None)
            self.assertEqual(model_family(temp, "pocket_tts"), "pocket_tts")

    def test_hub_pocket_checkpoint_without_config(self):
        source = "example/pocket-mirror"
        module = "executorch.backends.native.examples.audio.export_audio"
        with (
            patch(
                f"{module}.hf_hub_download",
                side_effect=EntryNotFoundError("config.json"),
            ),
            patch(f"{module}.file_exists", return_value=True) as file_exists,
        ):
            self.assertEqual(model_family(source, None), "pocket_tts")
            file_exists.assert_called_once_with(source, "tts_b6369a24.safetensors")
            self.assertEqual(model_family(source, "pocket_tts"), "pocket_tts")

    def test_tts_requires_directory_and_sidecars(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp)
            (checkpoint / "config.json").write_text('{"flow_lm": {}, "mimi": {}}')
            dest = checkpoint / "out"
            with self.assertRaisesRegex(ValueError, "--out-dir"):
                export_audio(temp, out=dest)
            with self.assertRaisesRegex(ValueError, "--random-weights"):
                export_audio(temp, out_dir=dest, random_weights=True)
            with self.assertRaisesRegex(FileNotFoundError, "tokenizer.model"):
                export_audio(temp, out_dir=dest)
            self.assertFalse(dest.exists())

    def test_hub_model_uses_pinned_revision_only_for_official_checkpoint(self):
        module = "executorch.backends.native.examples.audio.export_audio"
        for model, pinned in (
            ("kyutai/pocket-tts-without-voice-cloning", True),
            ("example/pocket-mirror", False),
        ):
            with self.subTest(model=model), tempfile.TemporaryDirectory() as temp:
                with (
                    patch(
                        f"{module}.hf_hub_download",
                        side_effect=EntryNotFoundError("config.json"),
                    ),
                    patch(
                        f"{module}.snapshot_download",
                        side_effect=FileNotFoundError("offline"),
                    ) as download,
                    self.assertRaisesRegex(FileNotFoundError, "offline"),
                ):
                    export_audio(model, family="pocket_tts", out_dir=Path(temp))
                self.assertEqual(download.call_args.args, (model,))
                self.assertEqual(bool(download.call_args.kwargs["revision"]), pinned)
                self.assertIn(
                    "embeddings/alba.safetensors",
                    download.call_args.kwargs["allow_patterns"],
                )

    def test_reexport_preserves_existing_model_on_asset_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            stage = Path(temp) / "stage"
            destination = Path(temp) / "export"
            for directory in (stage, destination):
                directory.mkdir()
                (directory / "tokenizer.model").write_bytes(b"same tokenizer")
            package = stage / "pocket_tts.ptn"
            published = destination / package.name
            package.write_bytes(b"updated")
            published.write_bytes(b"original")
            (destination / "notes.txt").write_text("keep")
            self.assertEqual(_publish_directory(package, destination), published)
            self.assertEqual(published.read_bytes(), b"updated")
            self.assertEqual((destination / "notes.txt").read_text(), "keep")
            package.write_bytes(b"different model")
            (stage / "tokenizer.model").write_bytes(b"new tokenizer")
            with self.assertRaisesRegex(ValueError, "tokenizer.model"):
                _publish_directory(package, destination)
            self.assertEqual(published.read_bytes(), b"updated")
            self.assertEqual(
                (destination / "tokenizer.model").read_bytes(), b"same tokenizer"
            )

    def test_reexport_preserves_existing_model_on_omitted_asset(self):
        for model, asset in (
            ("whisper", "expected_ids.txt"),
            ("whisper", "vectors/input_features.bin"),
            ("phonon", "tokenizer.json"),
        ):
            with self.subTest(asset=asset), tempfile.TemporaryDirectory() as temp:
                destination = Path(temp)
                stage = destination / "stage"
                stage.mkdir()
                old_asset = destination / asset
                old_asset.parent.mkdir(exist_ok=True)
                old_asset.write_bytes(b"old asset")
                published = destination / f"{model}.ptn"
                published.write_bytes(b"old model")
                package = stage / published.name
                package.write_bytes(b"new model")
                with self.assertRaisesRegex(ValueError, asset):
                    _publish_directory(package, destination)
                self.assertEqual(published.read_bytes(), b"old model")
                self.assertEqual(old_asset.read_bytes(), b"old asset")

    def test_whisper_directory_from_local_config(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp)
            config = WhisperConfig(
                vocab_size=64,
                d_model=32,
                encoder_layers=1,
                decoder_layers=1,
                encoder_attention_heads=2,
                decoder_attention_heads=2,
                encoder_ffn_dim=64,
                decoder_ffn_dim=64,
                max_source_positions=16,
                max_target_positions=12,
                decoder_start_token_id=2,
                pad_token_id=0,
                eos_token_id=2,
                bos_token_id=1,
            )
            config.save_pretrained(checkpoint)
            (checkpoint / "tokenizer.json").write_text('{"added_tokens": []}')
            dest = checkpoint / "export"
            with self.assertRaisesRegex(ValueError, "--quantize"):
                export_audio(temp, out_dir=dest, quantize="4bit")
            main(["--model", temp, "--out-dir", str(dest), "--random-weights"])
            current = checkpoint / "current"
            current.mkdir()
            self.assertEqual(
                stat.S_IMODE(dest.stat().st_mode), stat.S_IMODE(current.stat().st_mode)
            )
            with chdir(current):
                main(["--model", temp, "--out-dir", ".", "--random-weights"])
                self.assertTrue(Path("whisper.ptn").is_file())
            self.assertEqual(
                read_metadata(str(dest / "whisper.ptn")),
                {"model": "whisper", "sample_rate": 16000, "format_version": 1},
            )
            self.assertEqual(
                (dest / "tokenizer.json").read_bytes(),
                (checkpoint / "tokenizer.json").read_bytes(),
            )
            generation = json.loads((dest / "generation_config.json").read_text())
            self.assertEqual(generation["decoder_start_token_id"], 2)
