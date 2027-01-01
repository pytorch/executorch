# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pathlib
import subprocess
import sys
import tempfile
import wave


def run(runner, *args):
    return subprocess.run([runner, *args], capture_output=True, text=True)


def main(runner):
    with tempfile.TemporaryDirectory() as directory:
        root = pathlib.Path(directory)
        for name, rate, channels, frames, expected in (
            ("stereo", 16000, 2, 16000, "Expected mono audio"),
            ("rate", 48000, 1, 48000, "Expected 16 kHz audio"),
            ("empty", 16000, 1, 0, "contains no audio samples"),
            ("mono", 16000, 1, 16000, "Failed to load preprocessor module"),
            ("one_sample", 16000, 1, 1, "Failed to load preprocessor module"),
        ):
            path = root / f"{name}.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setparams((channels, 2, rate, 0, "NONE", ""))
                wav.writeframes(bytes(frames * channels * 2))
            result = run(
                runner,
                f"--audio_path={path}",
                f"--processor_path={root / 'missing.pte'}",
            )
            assert result.returncode == 1, (name, result.returncode, result.stderr)
            assert expected in result.stderr, (name, result.stderr)

        raw = root / "audio.bin"
        raw.write_bytes(bytes(64))
        for args, expected in (
            ((), "audio_path flag must be provided"),
            ((f"--audio_path={root / 'missing.wav'}",), "Failed to load WAV file"),
            ((f"--audio_path={raw}",), "Failed to load WAV file"),
        ):
            result = run(runner, *args)
            assert result.returncode == 1, (args, result.returncode, result.stderr)
            assert expected in result.stderr, (args, result.stderr)

        result = run(runner, "--help")
        assert "16 kHz, mono" in result.stdout
        assert "raw float .bin" not in result.stdout


if __name__ == "__main__":
    main(sys.argv[1])
