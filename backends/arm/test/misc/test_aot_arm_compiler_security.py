# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import importlib.util
import os
import sys

from pathlib import Path

import pytest
import torch


ARM_ROOT = Path(__file__).resolve().parents[2]
COMPILER_PATH = ARM_ROOT / "scripts" / "aot_arm_compiler_backend.py"


def _load_compiler():
    spec = importlib.util.spec_from_file_location(
        "_test_arm_aot_arm_compiler",
        COMPILER_PATH,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


compiler = _load_compiler()


class _UnsafePayload:
    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self):
        return (os.system, (f"/usr/bin/touch {self.marker}",))


class _ToyModule(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def test_load_example_inputs_rejects_unsafe_pickle(tmp_path: Path) -> None:
    payload_path = tmp_path / "input.pt"
    marker = tmp_path / "marker"
    torch.save(_UnsafePayload(marker), payload_path)

    with pytest.raises(RuntimeError, match="weights_only=True"):
        compiler._load_example_inputs(str(payload_path))

    assert not marker.exists()


def test_load_calibration_sample_rejects_unsafe_pickle(tmp_path: Path) -> None:
    payload_path = tmp_path / "sample.pt"
    marker = tmp_path / "marker"
    torch.save(_UnsafePayload(marker), payload_path)

    with pytest.raises(RuntimeError, match="weights_only=True"):
        compiler.load_calibration_sample(str(payload_path), (torch.randn(1),))

    assert not marker.exists()


def test_serialized_model_loading_requires_explicit_opt_in(tmp_path: Path) -> None:
    model_path = tmp_path / "model.pt"
    model_input_path = tmp_path / "input.pt"
    example_input = torch.randn(1, 4)
    torch.save(_ToyModule(), model_path)
    torch.save(example_input, model_input_path)

    with pytest.raises(RuntimeError, match="--unsafe-load-serialized-model"):
        compiler.get_model_and_inputs_from_name(str(model_path), str(model_input_path))

    model, example_inputs = compiler.get_model_and_inputs_from_name(
        str(model_path),
        str(model_input_path),
        allow_unsafe_serialized_model=True,
    )

    assert isinstance(model, _ToyModule)
    assert isinstance(example_inputs, torch.Tensor)
    assert torch.equal(example_inputs, example_input)
