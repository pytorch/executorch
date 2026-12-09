# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) 2026 Samsung Electronics Co. LTD
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn.functional as F
from executorch.examples.models.gemma4.speech_transform import (
    Gemma4SpeechTransformModel as _Gemma4SpeechTransformModel,
)


class Gemma4SpeechTransformModel(_Gemma4SpeechTransformModel):
    """Gemma 4 speech transform that takes the STFT magnitude from its real and
    imaginary parts: torch.abs on the complex STFT fails the edge dialect
    verifier with mixed complex and float dtypes."""

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if self.input_scale_factor != 1.0:
            waveform = waveform * self.input_scale_factor
        waveform = F.pad(waveform, (self.frame_length // 2, 0))
        frames = waveform.unfold(0, self.frame_length + 1, self.hop_length)
        frames = frames[..., :-1] * self.window
        stft = torch.fft.rfft(frames, n=self.fft_length, dim=-1)
        magnitude = torch.sqrt(stft.real**2 + stft.imag**2)
        mel_spec = torch.matmul(magnitude, self.mel_filters)
        return torch.log(mel_spec + self.mel_floor)
