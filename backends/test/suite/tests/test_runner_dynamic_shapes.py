# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from executorch.backends.test.harness.stages import Quantize, StageType
from executorch.backends.test.suite.flow import TestFlow as SuiteFlow
from executorch.backends.test.suite.flows.xnnpack import (
    XNNPACK_STATIC_INT8_PER_TENSOR_TEST_FLOW,
)
from executorch.backends.test.suite.reporting import TestResult
from executorch.backends.test.suite.runner import run_test
from executorch.backends.xnnpack.test.tester import Tester as XnnpackTester
from torch.export import Dim


class _RecordingTester:
    dynamic_shapes = None
    quantize_stage = None
    quantize_shapes = None

    def _get_default_stage(self, stage_type, **kwargs):
        if stage_type == StageType.QUANTIZE:
            return Quantize()
        return object()

    def quantize(self, stage):
        self.quantize_stage = stage
        self.quantize_shapes = self.dynamic_shapes

    def export(self, stage):
        raise RuntimeError("stop after export")


class _StaticQuantize(Quantize):
    def run(self, artifact, inputs):
        raise AssertionError("unsupported stage must not run")


def test_runner_propagates_dynamic_shapes_to_tester_and_quantizer() -> None:
    tester = _RecordingTester()
    dynamic_shapes = ({0: Dim("batch", min=2, max=4)},)
    flow = SuiteFlow("test", "test", lambda model, inputs: tester, quantize=True)

    result = run_test(
        torch.nn.Identity(),
        (torch.randn(2),),
        flow,
        "test_dynamic",
        "test_dynamic",
        0,
        None,
        dynamic_shapes=dynamic_shapes,
    )

    assert result.result == TestResult.SKIPPED
    assert tester.dynamic_shapes == dynamic_shapes
    assert tester.quantize_shapes == dynamic_shapes


def test_runner_accepts_named_dynamic_shapes() -> None:
    class Model(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    tester = _RecordingTester()
    dynamic_shapes = {"x": {0: Dim("batch", min=2, max=4)}}
    flow = SuiteFlow("test", "test", lambda model, inputs: tester, quantize=True)

    result = run_test(
        Model(),
        (torch.randn(2),),
        flow,
        "test_dynamic",
        "test_dynamic",
        0,
        None,
        dynamic_shapes=dynamic_shapes,
    )

    assert result.result == TestResult.SKIPPED
    assert tester.dynamic_shapes == dynamic_shapes
    assert tester.quantize_shapes == dynamic_shapes


@pytest.mark.parametrize("spec_format", ["named", "tuple", "list"])
def test_runner_quantizes_and_compares_dynamic_shapes(spec_format) -> None:
    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(1, 1, 1, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(x)

    compared_shapes = []

    class RecordingTester(XnnpackTester):
        def generate_random_inputs(self):
            for generated in super().generate_random_inputs():
                compared_shapes.append(generated[0].shape)
                yield generated

    flow = SuiteFlow(
        "xnnpack_dynamic_shapes",
        "xnnpack",
        RecordingTester,
        quantize=True,
        quantize_stage_factory=XNNPACK_STATIC_INT8_PER_TENSOR_TEST_FLOW.quantize_stage_factory,
    )
    input_spec = {0: Dim("batch", min=2, max=4)}
    dynamic_shapes = {
        "named": {"x": input_spec},
        "tuple": (input_spec,),
        "list": [input_spec],
    }[spec_format]
    result = run_test(
        Model().eval(),
        (torch.randn(2, 1, 4, 4),),
        flow,
        "test_dynamic_conv",
        "test_dynamic_conv",
        0,
        None,
        dynamic_shapes=dynamic_shapes,
    )

    assert result.result == TestResult.SUCCESS, result.error
    assert compared_shapes == [torch.Size((3, 1, 4, 4))]


@pytest.mark.parametrize("quantize_stage_factory", [_StaticQuantize, object])
@pytest.mark.parametrize("use_dynamic_shapes", [True, False])
def test_runner_skips_unsupported_dynamic_quantizer(
    quantize_stage_factory, use_dynamic_shapes
) -> None:
    tester = _RecordingTester()
    flow = SuiteFlow(
        "test",
        "test",
        lambda model, inputs: tester,
        quantize=True,
        quantize_stage_factory=quantize_stage_factory,
    )

    result = run_test(
        torch.nn.Identity(),
        (torch.randn(2),),
        flow,
        "test_dynamic",
        "test_dynamic",
        0,
        None,
        dynamic_shapes=(
            ({0: Dim("batch", min=2, max=4)},) if use_dynamic_shapes else None
        ),
    )

    assert result.result == TestResult.SKIPPED
    if use_dynamic_shapes:
        assert "does not support dynamic quantization" in str(result.error)
        assert tester.quantize_stage is None
    else:
        assert str(result.error) == "stop after export"
        assert isinstance(tester.quantize_stage, quantize_stage_factory)


def test_runner_reports_failure_from_supported_dynamic_quantizer() -> None:
    class FailingTester(_RecordingTester):
        def quantize(self, stage):
            raise ValueError("quantization failed")

    flow = SuiteFlow(
        "test", "test", lambda model, inputs: FailingTester(), quantize=True
    )

    result = run_test(
        torch.nn.Identity(),
        (torch.randn(2),),
        flow,
        "test_dynamic",
        "test_dynamic",
        0,
        None,
        dynamic_shapes=({0: Dim("batch", min=2, max=4)},),
    )

    assert result.result == TestResult.QUANTIZE_FAIL
    assert str(result.error) == "quantization failed"
