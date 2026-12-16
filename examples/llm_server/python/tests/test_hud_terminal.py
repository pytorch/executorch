# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The HUD's headline averages must use busy (phase) time, not uptime."""

import time
from types import SimpleNamespace

from executorch.examples.llm_server.python.hud.metrics import Metrics
from executorch.examples.llm_server.python.hud.terminal import render


def _stats(**overrides):
    values = {
        "prompt_tokens": 100,
        "completion_tokens": 100,
        "prefilled_prompt_tokens": 100,
        "reused_prompt_tokens": 0,
        "prefill_ms": 1000.0,
        "decode_ms": 2000.0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_headline_rates_exclude_idle_time():
    metrics = Metrics()
    # An hour of idleness after one turn: uptime-based rates would be ~0.
    metrics.started = time.monotonic() - 3600
    metrics.totals.record(_stats())
    frame = render(metrics, "model", 1024, 1)
    assert "Avg while busy: Decode 50.0 tok/s | Prefill 100.0 tok/s" in frame


def test_headline_rates_unavailable_before_any_timed_turn():
    metrics = Metrics()
    frame = render(metrics, "model", 1024, 1)
    assert "Avg while busy: Decode -- tok/s | Prefill -- tok/s" in frame
