# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

import torch
from safetensors.torch import load_file


def load_voice(path: str | Path, dim: int) -> torch.Tensor:
    tensors = load_file(str(path))
    if set(tensors) != {"audio_prompt"}:
        raise ValueError("Expected a Pocket catalog voice with one audio_prompt tensor")
    voice = tensors["audio_prompt"].float().contiguous()
    if voice.ndim != 3 or voice.shape[0] != 1 or voice.shape[2] != dim:
        raise ValueError(f"Expected audio_prompt shape [1, T, {dim}]")
    if voice.shape[1] == 0 or not torch.isfinite(voice).all():
        raise ValueError("audio_prompt must be nonempty and finite")
    return voice
