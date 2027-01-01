# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import errno
import os
import pathlib
import subprocess
import sys
import tempfile
import time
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
        assert run(runner).returncode == 1
        for args, expected in (
            ((f"--audio_path={root / 'missing.wav'}",), "Failed to load WAV file"),
            ((f"--audio_path={raw}",), "Failed to load WAV file"),
        ):
            result = run(runner, *args)
            assert result.returncode == 1, (args, result.returncode, result.stderr)
            assert expected in result.stderr, (args, result.stderr)

        if hasattr(os, "mkfifo"):
            fifo = root / "processor.pte"
            os.mkfifo(fifo)
            for frames in (16000, 1):
                path = root / f"mono_{frames}.wav"
                with wave.open(str(path), "wb") as wav:
                    wav.setparams((1, 2, 16000, 0, "NONE", ""))
                    wav.writeframes(bytes(frames * 2))
                with subprocess.Popen(
                    [runner, f"--audio_path={path}", f"--processor_path={fifo}"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                ) as process:
                    try:
                        deadline = time.monotonic() + 5
                        while True:
                            try:
                                fd = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
                                os.close(fd)
                                break
                            except OSError as error:
                                if (
                                    error.errno != errno.ENXIO
                                    or process.poll() is not None
                                    or time.monotonic() >= deadline
                                ):
                                    raise AssertionError(
                                        f"Processor was not opened for {frames} samples"
                                    ) from error
                                time.sleep(0.01)
                    finally:
                        process.kill()
                        process.wait()

        result = run(runner, "--help")
        assert "16 kHz, mono" in result.stdout
        assert "raw float .bin" not in result.stdout


if __name__ == "__main__":
    main(sys.argv[1])
