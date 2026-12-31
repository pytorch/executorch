# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
from argparse import Namespace
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

from executorch.examples.models.llama.runner.native import NativeLlamaRunner
from executorch.exir.scalar_type import ScalarType


class _FakeModel:
    def __init__(self, method_names, inputs=1):
        meta = MagicMock()
        meta.num_inputs.return_value = inputs
        meta.num_outputs.return_value = 1
        tensors = [MagicMock(), MagicMock()]
        for tensor, shape in zip(tensors, ([1, 2], [1])):
            tensor.sizes.return_value = shape
            tensor.dtype.return_value = ScalarType.LONG
        meta.input_tensor_meta.side_effect = tensors.__getitem__
        meta.output_tensor_meta.return_value.dtype.return_value = ScalarType.FLOAT
        meta.output_tensor_meta.return_value.sizes.return_value = [1, 2, 8]
        self.method_meta = MagicMock(return_value=meta)
        self._method_names = set(method_names)
        self.calls = []

    def method_names(self):
        return self._method_names

    def run_method(self, method_name, inputs=()):
        self.calls.append((method_name, inputs))
        if method_name == "enable_dynamic_shape":
            return [False]
        return [torch.tensor([1])]


def _args(
    params_path: Path,
    *,
    kv_cache: bool = False,
) -> Namespace:
    args = Namespace(
        params=str(params_path),
        pte="/tmp/model.pte",
        tokenizer=None,
        tokenizer_config=None,
        max_len=16,
        kv_cache=kv_cache,
    )
    return args


def test_method_uses_exported_metadata(tmp_path):
    params = tmp_path / "params.json"
    params.write_text(json.dumps({"vocab_size": 9}))
    metadata = {
        "use_kv_cache": True,
        "get_vocab_size": 8,
        "get_max_seq_len": 16,
        "get_max_context_len": 128,
    }
    model = _FakeModel({"base_forward", *metadata}, inputs=2)
    model.run_method = MagicMock(side_effect=lambda name: [metadata[name]])
    with (
        patch(
            "executorch.examples.models.llama.runner.native._load_for_executorch",
            return_value=model,
        ),
        patch(
            "executorch.examples.models.llama.runner.native.LlamaRunner.__init__",
            return_value=None,
        ) as init,
    ):
        runner = NativeLlamaRunner(_args(params), method_name="base_forward")
    assert init.call_args.kwargs["use_kv_cache"] is True
    assert init.call_args.kwargs["vocab_size"] == 8
    assert runner.step_limit == 16
    assert runner.context_limit == 128


def test_native_runner_uses_requested_method_name(tmp_path: Path) -> None:
    params_path = tmp_path / "params.json"
    params_path.write_text(json.dumps({"vocab_size": 8}))
    fake_model = _FakeModel({"forward", "base_forward"}, inputs=2)

    with (
        patch(
            "executorch.examples.models.llama.runner.native._load_for_executorch",
            return_value=fake_model,
        ),
        patch(
            "executorch.examples.models.llama.runner.native.LlamaRunner.__init__",
            return_value=None,
        ),
    ):
        runner = NativeLlamaRunner(
            _args(params_path, kv_cache=True), method_name="base_forward"
        )

    tokens = torch.tensor([[1, 2]])
    input_pos = torch.tensor([0])
    runner.forward(tokens, input_pos)

    assert fake_model.calls == [("base_forward", (tokens, input_pos))]


def test_native_runner_default_method_name_uses_forward(tmp_path: Path) -> None:
    params_path = tmp_path / "params.json"
    params_path.write_text(json.dumps({"vocab_size": 8}))
    fake_model = _FakeModel({"forward", "base_forward"})

    with (
        patch(
            "executorch.examples.models.llama.runner.native._load_for_executorch",
            return_value=fake_model,
        ),
        patch(
            "executorch.examples.models.llama.runner.native.LlamaRunner.__init__",
            return_value=None,
        ),
    ):
        runner = NativeLlamaRunner(_args(params_path))

    tokens = torch.tensor([[1, 2]])
    runner.forward(tokens)

    assert fake_model.calls == [("forward", (tokens,))]
    fake_model.method_meta.assert_not_called()


@pytest.mark.parametrize(
    "index,shape,dtype",
    [
        (0, [1], ScalarType.LONG),
        (1, [1, 2], ScalarType.LONG),
        (0, [1, 2], ScalarType.FLOAT),
        (1, [1], ScalarType.INT),
        (None, [8], ScalarType.FLOAT),
        (None, [2, 8], ScalarType.FLOAT),
        (None, [2, 3, 8], ScalarType.FLOAT),
        (None, [1, 7], ScalarType.FLOAT),
        (None, [1, 8], ScalarType.LONG),
    ],
)
def test_invalid_signature(index, shape, dtype):
    runner = NativeLlamaRunner.__new__(NativeLlamaRunner)
    runner.model = _FakeModel({"base_forward"}, inputs=2)
    runner.method_name = "base_forward"
    meta = runner.model.method_meta("base_forward")
    tensor = (
        meta.output_tensor_meta(0) if index is None else meta.input_tensor_meta(index)
    )
    tensor.sizes.return_value = shape
    tensor.dtype.return_value = dtype
    expected = (
        f"input {index}"
        if index is not None
        else (
            "batch size"
            if len(shape) > 1 and shape[0] != 1
            else "floating-point logits"
        )
    )
    with pytest.raises(ValueError, match=expected):
        runner._validate_method(True, 8)


def test_missing_or_scalar_output():
    runner = NativeLlamaRunner.__new__(NativeLlamaRunner)
    runner.model = _FakeModel({"base_forward"})
    runner.method_name = "base_forward"
    meta = runner.model.method_meta("base_forward")
    meta.num_outputs.return_value = 0
    with pytest.raises(ValueError, match="no outputs"):
        runner._validate_method(False, 8)
    meta.num_outputs.return_value = 1
    meta.output_tensor_meta.side_effect = IndexError("scalar")
    with pytest.raises(ValueError, match="tensor output"):
        runner._validate_method(False, 8)


def test_native_runner_rejects_unknown_method_name(tmp_path: Path) -> None:
    params_path = tmp_path / "params.json"
    params_path.write_text(json.dumps({"vocab_size": 8}))
    fake_model = _FakeModel({"forward", "base_forward"})

    with (
        patch(
            "executorch.examples.models.llama.runner.native._load_for_executorch",
            return_value=fake_model,
        ),
        patch(
            "executorch.examples.models.llama.runner.native.LlamaRunner.__init__",
            return_value=None,
        ),
    ):
        try:
            NativeLlamaRunner(_args(params_path), method_name="missing")
        except ValueError as error:
            assert "missing" in str(error)
            assert "base_forward" in str(error)
        else:
            raise AssertionError("expected ValueError for unknown method_name")
