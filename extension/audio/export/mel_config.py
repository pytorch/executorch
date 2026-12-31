# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Literal


@dataclass(frozen=True)
class MelConfig:
    """Log-mel recipe serialized to `mel_config.json` for ASR exports.

    Pipeline: optional pre-emphasis (`y[0] = x[0]`,
    `y[i] = x[i] - preemphasis * x[i - 1]`) on the unpadded waveform, optional
    right zero-padding to `frames * hop_length`, centered Hann STFT
    (`pad = n_fft // 2`, shorter window centered in `n_fft`) dropping the final
    frame, power 2, Slaney filters with area norm over `[0, sample_rate / 2]`,
    flooring via `clamp` (`max(e, log_floor)`) or `add` (`e + log_floor`), and
    `log10` or `natural` log. `dynamic_range_affine` clamps to
    `[max - dynamic_range, max]` then applies `(x + affine_offset) * affine_scale`;
    `per_feature` normalizes unpadded frames per mel bin via
    `(x - mean) / (sample_std + per_feature_eps)` (`ddof = 1`) and zeros any
    padded tail frames.
    """

    sample_rate: int
    n_mels: int
    n_fft: int
    win_length: int
    hop_length: int
    preemphasis: float
    periodic_window: bool
    pad_mode: Literal["reflect", "constant"]
    log_base: Literal["log10", "natural"]
    log_floor_mode: Literal["clamp", "add"]
    log_floor: float
    normalization: Literal["none", "dynamic_range_affine", "per_feature"]
    dynamic_range: float | None = None
    affine_offset: float | None = None
    affine_scale: float | None = None
    per_feature_eps: float | None = None

    def to_json(self) -> str:
        fields = {k: v for k, v in asdict(self).items() if v is not None}
        return json.dumps(fields, indent=2) + "\n"
