# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from executorch.backends.espressif.passes import EspPassManager
from executorch.backends.espressif.test.tester import EspTestCase, EspTester
from executorch.backends.test.program_builder import ProgramBuilder
from executorch.backends.transforms.fused_quant.graph_utils import (
    get_qparams_from_node,
    get_scale,
    get_zero_point,
)
from executorch.backends.transforms.fused_quant.test.helpers import (
    create_per_tensor_qparams,
)
from executorch.backends.transforms.permute_pass_utils import get_arg
from executorch.exir.dialects._ops import ops as exir_ops

_PAD = exir_ops.edge.aten.constant_pad_nd.default
_FQ_PAD = exir_ops.edge.fused_quant.constant_pad_nd.default
_PERMUTE = exir_ops.edge.aten.permute_copy.default
_QUANTIZE = exir_ops.edge.quantized_decomposed.quantize_per_tensor.default
_DEQUANTIZE = exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default


class EspPad(torch.nn.Module):
    def __init__(self, pad=(0, 1, 0, 1), *, value=0.0, supported=True):
        super().__init__()
        self.pad = pad
        self.value = value
        self.supported = supported
        self.ops_before_transforms = {_FQ_PAD: int(supported)}
        self.ops_after_transforms = {_FQ_PAD: 0, _PAD: 1}

    def forward(self, x):
        return torch.relu(torch.nn.functional.pad(x, self.pad, value=self.value))


class EspPadWithInputUsers(EspPad):
    def forward(self, x):
        return super().forward(x), torch.sin(x)


class EspPadWithOutputUsers(EspPad):
    def forward(self, x):
        padded = torch.nn.functional.pad(x, self.pad)
        return torch.relu(padded), padded


class EspPadBetweenConvolutions(EspPad):
    def __init__(self):
        super().__init__()
        self.register_buffer(
            "weight", (torch.arange(16).reshape(4, 4, 1, 1).float() - 8) / 16
        )
        self.ops_after_transforms[
            exir_ops.edge.esp_nn.quantized_conv2d_int8.default
        ] = 2

    def forward(self, x):
        x = torch.relu(torch.nn.functional.conv2d(x, self.weight))
        return torch.nn.functional.conv2d(
            torch.nn.functional.pad(x, self.pad), self.weight
        )


_INPUT = torch.linspace(-1, 5, 120).reshape(2, 3, 4, 5)
test_cases = {
    "model_input": EspTestCase(EspPad(), (_INPUT,)),
    "leading_and_trailing": EspTestCase(EspPad((2, 1, 3, 1)), (_INPUT,)),
    "input_users": EspTestCase(EspPadWithInputUsers(), (_INPUT,)),
    "channels_last": EspTestCase(
        EspPadBetweenConvolutions(), (torch.linspace(-2, 3, 280).reshape(2, 4, 5, 7),)
    ),
    "output_users": EspTestCase(EspPadWithOutputUsers(), (_INPUT,)),
    "crop_fallback": EspTestCase(EspPad((-1, 2, 0, 1), supported=False), (_INPUT,)),
    "fill_fallback": EspTestCase(EspPad(value=1.25, supported=False), (_INPUT,)),
    "channel_pad_fallback": EspTestCase(
        EspPad((0, 0, 0, 0, 1, 1), supported=False), (_INPUT,)
    ),
    "rank3_fallback": EspTestCase(EspPad(supported=False), (_INPUT[0],)),
}


@pytest.fixture(params=test_cases.values(), ids=test_cases.keys())
def pad_case(request):
    case = request.param
    tester = EspTester(case.model, case.example_inputs).test_dialect(
        case.model.ops_before_transforms,
        case.model.ops_after_transforms,
        qtol=int(isinstance(case.model, EspPadBetweenConvolutions)),
        atol=0,
        rtol=torch.finfo(torch.float32).eps,
    )
    return case, tester


def test_dialect_pad(pad_case):
    case, tester = pad_case
    program = tester.get_artifact().exported_program()
    (pad,) = program.graph.find_nodes(op="call_function", target=_PAD)
    assert pad.meta["val"].dtype == pad.args[0].meta["val"].dtype == torch.int8
    if isinstance(case.model, EspPadBetweenConvolutions):
        assert get_arg(pad, "pad") == [0, 0, 0, 1, 0, 1]
    tester.to_executorch().serialize()


def test_implementation_pad(pad_case, pytestconfig):
    _, tester = pad_case
    tester.test_implementation(
        pytestconfig.rootpath, rtol=torch.finfo(torch.float32).eps
    )


def test_pad_shares_input_output_qparams():
    model = EspPad((2, 3, 1, 4))
    calibration = [(_INPUT,), (_INPUT * 0.3,)]
    program = (
        EspTester(model, (_INPUT,), calibration)
        .export_fused_quant()
        .to_edge()
        .get_artifact()
        .exported_program()
    )
    (pad,) = program.graph.find_nodes(op="call_function", target=_FQ_PAD)
    input_params = get_qparams_from_node(pad, "inp")
    output_params = get_qparams_from_node(pad, "out")
    assert input_params is not None and output_params is not None
    assert get_scale(program, input_params) == get_scale(program, output_params)
    assert get_zero_point(program, input_params) == get_zero_point(
        program, output_params
    )


@pytest.mark.parametrize(
    "input_grid,output_grid,identity",
    [
        ((0.125, -128), (0.125, -128), True),
        ((0.125, 17), (0.125, 17), True),
        ((0.125, 127), (0.125, 127), True),
        ((0.0008735440205782652, -128), (0.0008731172420084476, -128), True),
        ((0.0014070388861000538, -128), (0.0013915851013734937, -128), False),
        ((0.25, -3), (0.5, 7), False),
        ((0.5, 127), (0.03125, -128), False),
    ],
    ids=[
        "min_zero_point",
        "nonzero_zero_point",
        "max_zero_point",
        "nearby_scales",
        "mobilenet",
        "ties",
        "saturation",
    ],
)
def test_pad_preserves_all_int8_codes(input_grid, output_grid, identity):
    codes = torch.arange(-128, 128, dtype=torch.int8).reshape(2, 4, 4, 8)
    builder = ProgramBuilder()
    inp = builder.placeholder("inp", codes)
    result = builder.call_operator(
        _FQ_PAD,
        (
            inp,
            *create_per_tensor_qparams(builder, *input_grid, dtype=torch.float32),
            *create_per_tensor_qparams(builder, *output_grid),
            [1, 2, 3, 1],
        ),
    )
    builder.output([result, inp])
    program = builder.get_program()
    expected = program.module()(codes)
    lowered = EspPassManager()(program).exported_program
    torch.testing.assert_close(lowered.module()(codes), expected, atol=0, rtol=0)
    (pad,) = lowered.graph.find_nodes(op="call_function", target=_PAD)
    assert pad.meta["val"].dtype == torch.int8
    assert get_arg(pad, "value") == output_grid[1]
    for target in (_QUANTIZE, _DEQUANTIZE):
        assert not lowered.graph.find_nodes(op="call_function", target=target)
    assert len(
        lowered.graph.find_nodes(
            op="call_function", target=exir_ops.edge.esp_nn.quantized_lut_int8.default
        )
    ) == int(not identity)


def test_pad_preserves_intermediate_rounding():
    inputs = torch.full((1, 1, 2, 2), 0.4)
    builder = ProgramBuilder()
    inp = builder.placeholder("inp", inputs)
    rounded = builder.call_operator(
        exir_ops.edge.fused_quant.relu.default,
        (inp, None, None, torch.uint8, 0, 0, *create_per_tensor_qparams(builder, 0.25)),
    )
    padded = builder.call_operator(
        _FQ_PAD,
        (
            rounded,
            *create_per_tensor_qparams(builder, 0.25, dtype=torch.float32),
            *create_per_tensor_qparams(builder, 0.3),
            [0, 1, 0, 1],
        ),
    )
    builder.output([padded])
    program = builder.get_program()
    expected = program.module()(inputs)
    assert expected[0][0, 0, 0, 0] == 2
    lowered = EspPassManager()(program).exported_program
    torch.testing.assert_close(lowered.module()(inputs), expected, atol=0, rtol=0)


@pytest.mark.parametrize("quant_min", [-128, -127], ids=["int8_pad", "fallback"])
def test_pad_with_float_input(quant_min):
    inputs = torch.linspace(-1, 2, 24).reshape(1, 2, 3, 4)
    builder = ProgramBuilder()
    inp = builder.placeholder("inp", inputs)
    output_qparams = create_per_tensor_qparams(builder, 0.25, 7)
    padded = builder.call_operator(
        _FQ_PAD,
        (
            inp,
            None,
            None,
            torch.uint8,
            0,
            0,
            *output_qparams[:3],
            quant_min,
            127,
            [0, 1, 0, 1],
        ),
    )
    builder.output([padded])
    program = builder.get_program()
    expected = program.module()(inputs)
    lowered = EspPassManager()(program).exported_program
    torch.testing.assert_close(lowered.module()(inputs), expected, atol=0, rtol=0)
    (pad,) = lowered.graph.find_nodes(op="call_function", target=_PAD)
    assert not lowered.graph.find_nodes(op="call_function", target=_FQ_PAD)
    if quant_min == -128:
        assert pad.meta["val"].dtype == torch.int8
        assert pad.args[0].target == _QUANTIZE
        assert get_arg(pad, "value") == 7
    else:
        assert pad.meta["val"].dtype == torch.float32
        assert get_arg(pad, "value") == 0


def test_pad_remaps_spatial_axes():
    inputs = torch.arange(-128, 128, dtype=torch.int8).reshape(2, 4, 8, 4)
    builder = ProgramBuilder()
    inp = builder.placeholder("inp", inputs)
    nchw = builder.call_operator(_PERMUTE, (inp, [0, 3, 1, 2]))
    padded = builder.call_operator(
        _FQ_PAD,
        (
            nchw,
            *create_per_tensor_qparams(builder, 0.25, -7, dtype=torch.float32),
            *create_per_tensor_qparams(builder, 0.25, -7),
            [1, 2, 3, 4],
        ),
    )
    nhwc = builder.call_operator(_PERMUTE, (padded, [0, 2, 3, 1]))
    builder.output([nhwc])
    program = builder.get_program()
    expected = program.module()(inputs)
    lowered = EspPassManager()(program).exported_program
    assert not lowered.graph.find_nodes(op="call_function", target=_PERMUTE)
    (pad,) = lowered.graph.find_nodes(op="call_function", target=_PAD)
    assert get_arg(pad, "pad") == [0, 0, 1, 2, 3, 4]
    torch.testing.assert_close(lowered.module()(inputs), expected, atol=0, rtol=0)
