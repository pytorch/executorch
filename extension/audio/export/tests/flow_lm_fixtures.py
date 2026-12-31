# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from importlib.util import find_spec

import torch

AVAILABLE_FAMILIES = []
if find_spec("transformers.models.pocket_tts") is not None:
    from executorch.extension.audio.export.pocket_tts import model as pocket

    # Transformers' Phonon generation mixin inherits from Pocket TTS.
    if find_spec("transformers.models.gradium_phonon_tts") is not None:
        from executorch.extension.audio.export.phonon import model as phonon

        AVAILABLE_FAMILIES.append("phonon")
    AVAILABLE_FAMILIES.append("pocket_tts")


def tiny_config(family: str) -> phonon.PhononConfig | pocket.PocketConfig:
    shared = {
        "dim": 64,
        "num_heads": 2,
        "num_layers": 2,
        "ffn_dim": 128,
        "flow_depth": 2,
        "latent_dim": 8,
        "text_bins": 50,
        "sample_rate": 1600,
        "frame_rate": 50.0,
        "mimi_dim": 32,
        "n_filters": 8,
        "ratios": (2, 2),
        "mimi_heads": 2,
        "mimi_layers": 2,
        "mimi_ffn_dim": 64,
        "mimi_context": 12,
        "max_context": 64,
        "max_prefill": 16,
    }
    if family not in AVAILABLE_FAMILIES:
        raise ValueError(f"Unavailable test model {family!r}")
    if family == "phonon":
        return phonon.PhononConfig(**shared, duration_dim=16)
    return pocket.PocketConfig(**shared, flow_dim=32)


def random_model(config: phonon.PhononConfig | pocket.PocketConfig, *, seed: int = 7):
    torch.manual_seed(seed)
    if "phonon" in AVAILABLE_FAMILIES and isinstance(config, phonon.PhononConfig):
        model = phonon.Phonon(config)
    elif "pocket_tts" in AVAILABLE_FAMILIES and isinstance(config, pocket.PocketConfig):
        model = pocket.PocketTTS(config)
    else:
        raise ValueError(f"Unsupported test config {type(config).__name__}")
    model.eval().requires_grad_(False)
    for parameter in model.parameters():
        parameter.copy_(torch.randn_like(parameter) * 0.2)
    return model


def no_kv(model, length: int) -> tuple[torch.Tensor, ...]:
    if model.family != "pocket_tts":
        return ()
    cfg = model.cfg
    return torch.zeros(2 * cfg.num_layers, length, cfg.dim), torch.ones(1)
