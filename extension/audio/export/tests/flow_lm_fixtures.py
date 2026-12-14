# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
from executorch.extension.audio.export.phonon import model as phonon
from executorch.extension.audio.export.pocket_tts import model as pocket


def tiny_config(family: str) -> phonon.PhononConfig | pocket.PocketConfig:
    shared = dict(
        dim=64,
        num_heads=2,
        num_layers=2,
        ffn_dim=128,
        flow_depth=2,
        latent_dim=8,
        text_bins=50,
        sample_rate=1600,
        frame_rate=50.0,
        mimi_dim=32,
        n_filters=8,
        ratios=(2, 2),
        mimi_heads=2,
        mimi_layers=2,
        mimi_ffn_dim=64,
        mimi_context=12,
        max_context=64,
        max_prefill=16,
    )
    if family == "phonon":
        return phonon.PhononConfig(**shared, duration_dim=16)
    if family == "pocket_tts":
        return pocket.PocketConfig(**shared, flow_dim=32)
    raise ValueError(f"Unknown test model {family!r}")


def random_model(config: phonon.PhononConfig | pocket.PocketConfig, *, seed: int = 7):
    torch.manual_seed(seed)
    model = (
        phonon.Phonon(config)
        if isinstance(config, phonon.PhononConfig)
        else pocket.PocketTTS(config)
    )
    model.eval().requires_grad_(False)
    for parameter in model.parameters():
        parameter.copy_(torch.randn_like(parameter) * 0.2)
    return model
