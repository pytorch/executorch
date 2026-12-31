# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import wave
from operator import index
from os import fspath, PathLike

import numpy as np
from numpy.typing import ArrayLike


def write_wav(path: str | PathLike[str], pcm: ArrayLike, sample_rate: int) -> None:
    sample_rate = index(sample_rate)
    if not 0 < sample_rate <= 0x7FFFFFFF:
        raise ValueError("sample_rate must be a positive WAV rate")
    samples = np.asarray(pcm)
    if samples.ndim != 1 or samples.dtype.kind != "f" or not np.isfinite(samples).all():
        raise ValueError("Expected finite, mono floating-point PCM")
    clipped = np.clip(samples.astype(np.float64), -1, 1)
    samples = np.rint(clipped * 32767).astype("<i2")
    with wave.open(fspath(path), "wb") as output:
        output.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        output.writeframes(samples.tobytes())
