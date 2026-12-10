# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math
import os
from pathlib import Path

import pytest
import torch
from executorch.backends.espressif.passes import lower_to_esp
from executorch.backends.espressif.scratch import get_scratch_queries
from executorch.backends.espressif.target import EspTarget
from executorch.backends.espressif.test.ops.test_conv2d import EspConv2d
from executorch.backends.espressif.test.ops.test_depthwise_conv2d import (
    EspDepthwiseConv2d,
)
from executorch.backends.espressif.test.tester import (
    EspTestCase,
    EspTester,
    ramp_tensor,
)
from executorch.backends.transforms.permute_pass_utils import get_arg
from executorch.devtools.bundled_program.core import BundledProgram
from executorch.exir._serialize._program import (
    deserialize_pte_binary,
    serialize_pte_binary,
)
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.schema import EValue, Int, IntList, KernelCall
from torch._subclasses.fake_tensor import FakeTensorMode

_FQ_CONV = exir_ops.edge.fused_quant.convolution.default
_PAD = exir_ops.edge.aten.constant_pad_nd.default
_ESP_CONV = exir_ops.edge.esp_nn.quantized_conv2d_int8.default
_ESP_DW = exir_ops.edge.esp_nn.quantized_depthwise_conv2d_int8.default


class EspPadConv(torch.nn.Module):
    def __init__(self, conv, pad=(0, 1, 0, 1), *, padding=(0, 0, 1, 1), value=0):
        super().__init__()
        self.conv = conv
        self.pad = pad
        self.padding = padding
        self.value = value
        self.ops_before_transforms = conv.ops_before_transforms.copy()
        self.ops_after_transforms = {
            **conv.ops_after_transforms,
            _PAD: int(padding is None),
        }

    def forward(self, x):
        return self.conv(torch.nn.functional.pad(x, self.pad, value=self.value))


class EspPadConvInputUsers(EspPadConv):
    def forward(self, x):
        return super().forward(x), torch.sin(x)


class EspPadConvOutputUsers(EspPadConv):
    def forward(self, x):
        padded = torch.nn.functional.pad(x, self.pad)
        return self.conv(padded), torch.sin(padded)


class EspPadConvChannelsLast(EspPadConv):
    def __init__(self, conv):
        super().__init__(conv)
        channels = conv.conv.in_channels
        self.prefix = EspConv2d(channels, channels, 1)
        self.ops_before_transforms[_FQ_CONV] += 1
        self.ops_after_transforms[_ESP_CONV] = (
            self.ops_after_transforms.get(_ESP_CONV, 0) + 1
        )

    def forward(self, x):
        return super().forward(torch.relu(self.prefix(x)))


test_cases = {
    "conv_input": EspTestCase(
        EspPadConv(EspConv2d(stride=2)), (ramp_tensor(-3, 5, (1, 3, 8, 8)),)
    ),
    "conv_single_channel": EspTestCase(
        EspPadConv(
            EspConv2d(1, 8, (10, 4), stride=2),
            (1, 1, 4, 5),
            padding=(4, 1, 5, 1),
        ),
        (ramp_tensor(-3, 5, (1, 1, 49, 10)),),
    ),
    "conv_odd_batch": EspTestCase(
        EspPadConv(EspConv2d(stride=2), (1, 1, 1, 1), padding=(1, 1)),
        (ramp_tensor(-3, 5, (2, 3, 7, 9)),),
    ),
    "conv_internal_padding": EspTestCase(
        EspPadConv(EspConv2d(kernel=5, stride=2, padding=1), padding=(1, 1, 2, 2)),
        (ramp_tensor(-3, 5, (1, 3, 8, 8)),),
    ),
    "conv_rectangular": EspTestCase(
        EspPadConv(
            EspConv2d(kernel=(4, 6), stride=(2, 3), bias=False),
            (1, 2, 1, 1),
            padding=(1, 1, 1, 2),
        ),
        (ramp_tensor(1, 5, (2, 3, 8, 9)),),
    ),
    "conv_channels_last": EspTestCase(
        EspPadConvChannelsLast(EspConv2d(16, 8, stride=2)),
        (ramp_tensor(-3, 5, (1, 16, 8, 8)),),
    ),
    "input_users": EspTestCase(
        EspPadConvInputUsers(EspConv2d(stride=2)),
        (ramp_tensor(-3, 5, (1, 3, 8, 8)),),
    ),
    "pad_users": EspTestCase(
        EspPadConvOutputUsers(EspConv2d(stride=2), padding=None),
        (ramp_tensor(-3, 5, (1, 3, 8, 8)),),
    ),
    "leading_pad_fallback": EspTestCase(
        EspPadConv(EspConv2d(stride=2), (1, 0, 1, 0), padding=None),
        (ramp_tensor(-3, 5, (1, 3, 8, 8)),),
    ),
    "excess_pad_fallback": EspTestCase(
        EspPadConv(EspConv2d(stride=2), (0, 2, 0, 2), padding=None),
        (ramp_tensor(-3, 5, (1, 3, 8, 8)),),
    ),
    "fill_fallback": EspTestCase(
        EspPadConv(EspConv2d(stride=2), padding=None, value=1.25),
        (ramp_tensor(-3, 5, (1, 3, 8, 8)),),
    ),
    "dilation_fallback": EspTestCase(
        EspPadConv(EspConv2d(stride=2, dilation=2, supported=False), padding=None),
        (ramp_tensor(-3, 5, (1, 3, 8, 8)),),
    ),
    "depthwise_s8": EspTestCase(
        EspPadConv(EspDepthwiseConv2d(16, stride=2)),
        (ramp_tensor(-3, 5, (1, 16, 8, 8)),),
    ),
    "depthwise_s16": EspTestCase(
        EspPadConv(EspDepthwiseConv2d(8, stride=2)),
        (ramp_tensor(-5, -1, (2, 8, 8, 8)),),
    ),
    "depthwise_multiplier": EspTestCase(
        EspPadConv(EspDepthwiseConv2d(3, multiplier=3, stride=2)),
        (ramp_tensor(-3, 5, (2, 3, 8, 8)),),
    ),
    "depthwise_channels_last": EspTestCase(
        EspPadConvChannelsLast(EspDepthwiseConv2d(16, stride=2)),
        (ramp_tensor(-3, 5, (1, 16, 8, 8)),),
    ),
}


@pytest.fixture(params=test_cases.values(), ids=test_cases.keys())
def padding_case(request):
    case = request.param
    tester = EspTester(case.model, case.example_inputs).test_dialect(
        case.model.ops_before_transforms,
        case.model.ops_after_transforms,
        qtol=1,
        atol=0,
        rtol=torch.finfo(torch.float32).eps,
    )
    return case, tester


def test_dialect_conv_padding(padding_case):
    case, tester = padding_case
    if case.model.padding is not None:
        convolutions = [
            node
            for node in tester.get_artifact().exported_program().graph.nodes
            if node.target in (_ESP_CONV, _ESP_DW)
        ]
        node = convolutions[-1]
        assert get_arg(node, "padding") == list(case.model.padding)
        assert get_arg(node, "input").meta["val"].shape == tuple(
            case.example_inputs[0].shape[i] for i in (0, 2, 3, 1)
        )
    tester.to_executorch().serialize()


def test_implementation_conv_padding(padding_case, pytestconfig):
    _, tester = padding_case
    tester.test_implementation(
        pytestconfig.rootpath, rtol=torch.finfo(torch.float32).eps, num_inferences=2
    )


@pytest.mark.parametrize("depthwise", [False, True], ids=["conv", "depthwise"])
@pytest.mark.parametrize("padding", [(1, 1), (0, 0, 1, 1), (1, 2, 2, 2)])
@pytest.mark.parametrize("zero_point", [-128, -37, 0, 127])
def test_reference_conv_padding(depthwise, padding, zero_point):
    channels, outputs = (3, 6) if depthwise else (3, 8)
    inp = torch.arange(2 * 8 * 10 * channels).to(torch.int8).reshape(2, 8, 10, channels)
    shape = (1, 3, 3, outputs) if depthwise else (outputs, 3, 3, channels)
    weight = (torch.arange(math.prod(shape)).remainder(15) - 7).to(torch.int8)
    kwargs = {
        "weight": weight.reshape(shape),
        "bias": torch.arange(outputs, dtype=torch.int32) * 100,
        "stride": [2, 2],
        "output_multiplier": torch.full((outputs,), 1 << 30, dtype=torch.int32),
        "output_shift": torch.arange(outputs, dtype=torch.int32).remainder(4) - 8,
        "input_offset": -zero_point,
        "output_offset": -23,
        "activation_min": -101,
        "activation_max": 97,
        "scratch": torch.empty(0, dtype=torch.uint8),
    }
    op = torch.ops.esp_nn.quantized_conv2d_int8.default
    if depthwise:
        op = torch.ops.esp_nn.quantized_depthwise_conv2d_int8.default
        kwargs["channel_multiplier"] = 2
    top, left, bottom, right = padding * 2 if len(padding) == 2 else padding
    padded = torch.nn.functional.pad(
        inp, (0, 0, left, right, top, bottom), value=zero_point
    )
    expected = op(padded, padding=[0, 0], **kwargs)
    result = op(inp, padding=padding, **kwargs)
    torch.testing.assert_close(result, expected, atol=0, rtol=0)
    with FakeTensorMode(allow_non_fake_inputs=True):
        fake = op(inp, padding=padding, **kwargs)
    assert fake.shape == result.shape


def test_conv_padding_scratch_fallback(monkeypatch):
    case = test_cases["depthwise_s8"]
    tester = EspTester(case.model, case.example_inputs)
    queries = get_scratch_queries(tester.target, tester.kernel_mode)
    assert queries is not None
    size_query = queries.depthwise_conv2d_scratch_size
    calls = []

    def query(**kwargs):
        calls.append(kwargs)
        if kwargs["input_dims"] == (8, 8, 16):
            raise ValueError("Unsupported fused geometry")
        return size_query(**kwargs)

    monkeypatch.setattr(queries, "depthwise_conv2d_scratch_size", query)
    tester.test_dialect(
        case.model.ops_before_transforms,
        {**case.model.ops_after_transforms, _PAD: 1},
        qtol=1,
        atol=0,
        rtol=torch.finfo(torch.float32).eps,
    ).to_executorch().serialize()
    assert [call["input_dims"] for call in calls] == [(8, 8, 16), (9, 9, 16)]


def test_conv_padding_refreshes_scratch():
    case = test_cases["depthwise_s8"]
    tester = EspTester(case.model, case.example_inputs, target=EspTarget.ESP32S3)
    queries = get_scratch_queries(tester.target, tester.kernel_mode)
    assert queries is not None
    tester.export_fused_quant().to_edge().run_passes()
    (node,) = (
        tester.get_artifact()
        .exported_program()
        .graph.find_nodes(op="call_function", target=_ESP_DW)
    )
    args = {
        "filter_dims": (3, 3, 16),
        "output_dims": (4, 4, 16),
        "stride": (2, 2),
        "padding": (0, 0),
        "channel_multiplier": 1,
    }
    size = queries.depthwise_conv2d_scratch_size(input_dims=(8, 8, 16), **args)
    assert get_arg(node, "scratch").meta["val"].numel() == size
    assert size != queries.depthwise_conv2d_scratch_size(input_dims=(9, 9, 16), **args)


@pytest.mark.parametrize(
    "axis, kernel, pad, padding",
    [(0, (3, 1), (0, 0, 1, 1), (1, 0)), (1, (1, 3), (1, 1, 0, 0), (0, 1))],
    ids=["height", "width"],
)
@pytest.mark.parametrize("size", [65533, 65534], ids=["at_bound", "overflow"])
def test_conv_padding_padded_dimension_bound(
    monkeypatch, axis, kernel, pad, padding, size
):
    supported = size == 65533
    shape = [1, 1, 3, 3]
    shape[axis + 2] = size
    model = EspPadConv(
        EspConv2d(1, 1, kernel, bias=False, supported=supported),
        pad,
        padding=padding if supported else None,
    )
    tester = EspTester(model, (ramp_tensor(-3, 5, tuple(shape)),))
    queries = get_scratch_queries(tester.target, tester.kernel_mode)
    assert queries is not None

    def unexpected_query(**kwargs):
        pytest.fail("Padded dimensions must be bounded before scratch sizing")

    if not supported:
        monkeypatch.setattr(queries, "conv2d_scratch_size", unexpected_query)
    tester.test_dialect(
        model.ops_before_transforms,
        model.ops_after_transforms,
        qtol=int(supported),
        atol=0,
        rtol=torch.finfo(torch.float32).eps,
    ).to_executorch().serialize()


@pytest.mark.parametrize("case_name", ["conv_input", "depthwise_s8"])
@pytest.mark.parametrize("axis", [0, 1], ids=["height", "width"])
def test_conv_padding_checks_geometry_aot(monkeypatch, case_name, axis):
    case = test_cases[case_name]
    tester = EspTester(case.model, case.example_inputs)
    queries = get_scratch_queries(tester.target, tester.kernel_mode)
    assert queries is not None
    depthwise = case_name == "depthwise_s8"
    size_query = (
        queries.depthwise_conv2d_scratch_size
        if depthwise
        else queries.conv2d_scratch_size
    )
    fold_padding = lower_to_esp._fold_conv_padding
    calls = []

    def invalid_fold(*args):
        source, padding = fold_padding(*args)
        padding[axis + 2] = 0
        return source, padding

    def checked_query(**kwargs):
        calls.append(kwargs["input_dims"])
        assert kwargs["input_dims"] == (9, 9, case.example_inputs[0].shape[1])
        return size_query(**kwargs)

    monkeypatch.setattr(lower_to_esp, "_fold_conv_padding", invalid_fold)
    monkeypatch.setattr(
        queries,
        "depthwise_conv2d_scratch_size" if depthwise else "conv2d_scratch_size",
        checked_query,
    )
    tester.test_dialect(
        case.model.ops_before_transforms,
        {**case.model.ops_after_transforms, _PAD: 1},
        qtol=1,
        atol=0,
        rtol=torch.finfo(torch.float32).eps,
    ).to_executorch().serialize()
    assert len(calls) == 1


@pytest.mark.parametrize("case_name", ["conv_input", "depthwise_s8"])
def test_implementation_invalid_padding_length(pytestconfig, monkeypatch, case_name):
    if not os.environ.get("ESPRESSIF_BUILD_DIR"):
        pytest.skip("Set ESPRESSIF_BUILD_DIR to the ESP32 build directory")
    case = test_cases[case_name]
    target = _ESP_DW if case_name == "depthwise_s8" else _ESP_CONV
    serialize_to_schema = BundledProgram.serialize_to_schema

    def invalid_padding(bundle):
        schema = serialize_to_schema(bundle)
        pte = deserialize_pte_binary(schema.program)
        plan = pte.program.execution_plan[0]
        (call,) = (
            instruction.instr_args
            for chain in plan.chains
            for instruction in chain.instructions
            if isinstance(instruction.instr_args, KernelCall)
            and plan.operators[instruction.instr_args.op_index].name == target.name()
        )
        padding_index = next(
            i for i, arg in enumerate(target._schema.arguments) if arg.name == "padding"
        )
        items = list(range(len(plan.values), len(plan.values) + 3))
        plan.values.extend(EValue(Int(value)) for value in (0, 0, 1))
        call.args[padding_index] = len(plan.values)
        plan.values.append(EValue(IntList(items)))
        schema.program = bytes(serialize_pte_binary(pte))
        return schema

    monkeypatch.setattr(BundledProgram, "serialize_to_schema", invalid_padding)
    tester = EspTester(case.model, case.example_inputs)
    with pytest.raises(AssertionError):
        tester.test_implementation(pytestconfig.rootpath)
    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    log = (
        Path(os.environ["ESPRESSIF_BUILD_DIR"])
        / f"operator-library-{worker}-{tester.target.value}-{tester.kernel_mode.value}"
        / "emulator.log"
    )
    text = log.read_text()
    kernel = "depthwise_conv2d" if target == _ESP_DW else "conv2d"
    assert f"op_quantized_{kernel}.cpp" in text
    assert "padding.size()" in text


@pytest.mark.parametrize("case_name", ["conv_input", "depthwise_s8"])
def test_implementation_fused_padding_short_scratch(pytestconfig, case_name):
    if not os.environ.get("ESPRESSIF_BUILD_DIR"):
        pytest.skip("Set ESPRESSIF_BUILD_DIR to the ESP32 build directory")
    case = test_cases[case_name]
    target = _ESP_DW if case_name == "depthwise_s8" else _ESP_CONV
    tester = (
        EspTester(case.model, case.example_inputs)
        .export_fused_quant()
        .to_edge()
        .run_passes()
    )
    module = tester.get_artifact().exported_program().graph_module
    (node,) = module.graph.find_nodes(op="call_function", target=target)
    assert get_arg(node, "padding") == [0, 0, 1, 1]
    scratch = get_arg(node, "scratch")
    required = scratch.meta["val"].numel()
    if required == 0:
        pytest.skip("The selected kernel does not require scratch")
    scratch.args = (((required - 1,), torch.uint8),)
    scratch.meta["val"] = scratch.meta["val"].new_empty((required - 1,))
    module.recompile()
    with pytest.raises(AssertionError):
        tester.test_implementation(pytestconfig.rootpath)
    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    log = (
        Path(os.environ["ESPRESSIF_BUILD_DIR"])
        / f"operator-library-{worker}-{tester.target.value}-{tester.kernel_mode.value}"
        / "emulator.log"
    )
    assert "scratch.nbytes()" in log.read_text()
