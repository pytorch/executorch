# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


@pytest.fixture
def mediatek_modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from aot_utils.llm_utils.utils import get_master_rot_emb
    from models.llm_models.configuration_llama import LlamaConfig

    return LlamaConfig, get_master_rot_emb


@pytest.mark.parametrize("theta", [None, 500000.0])
def test_llama_config_preserves_theta(mediatek_modules, theta):
    LlamaConfig, _ = mediatek_modules
    kwargs = {} if theta is None else {"rope_theta": theta}
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=32,
        verbose=False,
        **kwargs,
    )
    assert config.rope_theta == (10000.0 if theta is None else theta)


@pytest.mark.parametrize("theta", [None, 10000.0, 500000.0])
@pytest.mark.parametrize("ntk_factor", [1.0, 2.0])
@pytest.mark.parametrize("linear_factor", [None, 2.0])
@pytest.mark.parametrize("dtype", [np.float32, torch.float32])
def test_rotary_tables(mediatek_modules, theta, ntk_factor, linear_factor, dtype):
    _, get_master_rot_emb = mediatek_modules
    values = {
        "model_type": "llama",
        "head_dim": 8,
        "max_position_embeddings": 32,
        "ntk_scaling_factor": ntk_factor,
    }
    if theta is not None:
        values["rope_theta"] = theta
    if linear_factor is not None:
        values["rope_scaling"] = {"type": "linear", "factor": linear_factor}
    actual = get_master_rot_emb(SimpleNamespace(**values), dtype)
    base = 10000.0 if theta is None else theta
    if ntk_factor != 1.0:
        base = (base * ntk_factor) ** (8.0 / 6.0)
    positions = torch.arange(int(32 * ntk_factor), dtype=torch.float64)
    frequencies = torch.tensor(
        [base ** (-2.0 * i / 8) for i in range(4)], dtype=torch.float64
    )
    if linear_factor is not None:
        frequencies /= linear_factor
    angles = positions[:, None] * frequencies[None, :]
    angles = torch.cat((angles, angles), dim=-1)
    expected = torch.stack((angles.cos(), angles.sin()), dim=0).unsqueeze(0).float()
    if dtype is np.float32:
        assert isinstance(actual, np.ndarray)
        assert actual.dtype == np.float32
        actual = torch.from_numpy(actual)
    else:
        assert isinstance(actual, torch.Tensor)
        assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=3e-6)
