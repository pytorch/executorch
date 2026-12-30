# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math

import pytest
import torch
from executorch.backends.espressif.passes import EspPassManager
from executorch.backends.espressif.passes.lower_to_esp import LowerToEsp
from executorch.backends.espressif.test.tester import EspTester
from executorch.backends.test.program_builder import ProgramBuilder
from executorch.backends.transforms.fused_quant.test.helpers import (
    create_per_axis_qparams,
    create_per_tensor_qparams,
)
from executorch.backends.transforms.permute_pass_utils import get_arg
from executorch.backends.transforms.utils import get_constant
from executorch.exir import ExecutorchBackendConfig
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.passes.init_mutable_pass import InitializedMutableBufferPass
from executorch.exir.passes.memory_planning_pass import MemoryPlanningPass
from executorch.exir.schema import KernelCall, Tensor

_REQUANTIZE = exir_ops.edge.fused_quant.requantize.default
_LUT = exir_ops.edge.esp_nn.quantized_lut_int8.default
_QUANTIZE = exir_ops.edge.quantized_decomposed.quantize_per_tensor.default
_DEQUANTIZE = exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default
_CODES = torch.arange(-128, 128, dtype=torch.int8).reshape(2, 4, 4, 8)


class Requantize(torch.nn.Module):
    def __init__(self, input_grid=(0.25, -3), output_grid=(0.5, 7)):
        super().__init__()
        self.register_buffer("input_scale", torch.tensor(input_grid[0]))
        self.register_buffer("input_zero_point", torch.tensor(input_grid[1]))
        self.register_buffer("output_scale", torch.tensor(output_grid[0]))
        self.register_buffer("output_zero_point", torch.tensor(output_grid[1]))

    def requantize(self, x):
        return torch.ops.fused_quant.requantize.default(
            x,
            self.input_scale,
            self.input_zero_point,
            torch.float32,
            -128,
            127,
            self.output_scale,
            self.output_zero_point,
            torch.int8,
            -128,
            127,
        )

    def forward(self, x):
        return self.requantize(x), x


_GRIDS = {
    "identity": ((0.125, 17), (0.125, 17)),
    "nearby_scales": (
        (0.0008735440205782652, -128),
        (0.0008731172420084476, -128),
    ),
    "min_zero_point": ((0.125, -128), (0.25, -128)),
    "max_zero_point": ((0.5, 127), (0.03125, -128)),
    "ties": ((0.25, -3), (0.5, 7)),
    "mobilenet": (
        (0.0014070388861000538, -128),
        (0.0013915851013734937, -128),
    ),
}


@pytest.fixture(params=_GRIDS)
def requantize_case(request):
    return Requantize(*_GRIDS[request.param])


def test_dialect_requantize(requantize_case):
    model = requantize_case
    tester = EspTester(
        model,
        (_CODES,),
        executorch_backend_config=ExecutorchBackendConfig(
            memory_planning_pass=MemoryPlanningPass(
                alloc_graph_input=False, alloc_graph_output=False
            ),
        ),
    )
    tester.test_dialect(
        {_REQUANTIZE: 1},
        {_REQUANTIZE: 0, _LUT: 1, _QUANTIZE: 0, _DEQUANTIZE: 0},
        atol=0,
        rtol=0,
    )
    program = tester.get_artifact().exported_program()
    dequantized = torch.ops.quantized_decomposed.dequantize_per_tensor.default(
        _CODES,
        model.input_scale.item(),
        model.input_zero_point.item(),
        -128,
        127,
        torch.int8,
    )
    expected = torch.ops.quantized_decomposed.quantize_per_tensor.default(
        dequantized,
        model.output_scale.item(),
        model.output_zero_point.item(),
        -128,
        127,
        torch.int8,
    )
    actual, original = program.module()(_CODES)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(original, _CODES, atol=0, rtol=0)
    (lut,) = program.graph.find_nodes(op="call_function", target=_LUT)
    table = get_constant(program, get_arg(lut, "table"))
    assert table.dtype == torch.int8 and table.shape == (256,)
    torch.testing.assert_close(
        table[_CODES.to(torch.uint8).long()], expected, atol=0, rtol=0
    )
    again = EspPassManager()(program).exported_program
    assert str(again.graph) == str(program.graph)
    tester.to_executorch()
    plan = tester.get_artifact().executorch_program.execution_plan[0]
    assert plan.outputs[0] not in plan.inputs + plan.outputs[1:]
    output = plan.values[plan.outputs[0]].val
    assert isinstance(output, Tensor) and output.allocation_info is None
    tester.serialize()


def test_implementation_requantize(requantize_case, pytestconfig):
    EspTester(requantize_case, (_CODES,)).test_implementation(
        pytestconfig.rootpath, atol=0, rtol=0, num_inferences=2
    )


@pytest.mark.parametrize("shape", [(), (17,), (16, 16), (2, 4, 4, 8), (2, 4, 8, 4)])
def test_requantize_shapes(shape):
    inputs = (
        torch.arange(math.prod(shape), dtype=torch.int32).to(torch.int8).reshape(shape)
    )
    EspTester(Requantize(), (inputs,)).test_dialect(
        {_REQUANTIZE: 1}, {_LUT: 1, _QUANTIZE: 0, _DEQUANTIZE: 0}, atol=0, rtol=0
    )


def test_requantize_preserves_float_reader_and_distinct_domains():
    builder = ProgramBuilder()
    inp = builder.placeholder("inp", _CODES)
    dequantized = builder.call_operator(
        _DEQUANTIZE, (inp, 0.25, -3, -128, 127, torch.int8)
    )
    first = builder.call_operator(
        _QUANTIZE, (dequantized, 0.5, 7, -128, 127, torch.int8)
    )
    second = builder.call_operator(
        _QUANTIZE, (dequantized, 0.125, -10, -128, 127, torch.int8)
    )
    builder.output([first, second, dequantized, inp])
    program = builder.get_program()
    expected = program.module()(_CODES)
    lowered = EspPassManager()(program).exported_program
    torch.testing.assert_close(lowered.module()(_CODES), expected, atol=0, rtol=0)
    assert len(lowered.graph.find_nodes(op="call_function", target=_LUT)) == 2
    assert len(lowered.graph.find_nodes(op="call_function", target=_DEQUANTIZE)) == 1
    assert not lowered.graph.find_nodes(op="call_function", target=_QUANTIZE)


@pytest.mark.parametrize("scale_dtype", [torch.float16, torch.float64])
def test_requantize_leaves_other_scale_precision_portable(scale_dtype):
    builder = ProgramBuilder()
    inp = builder.placeholder("inp", _CODES)
    input_params = create_per_tensor_qparams(builder, 0.5, dtype=torch.float32)
    output_params = create_per_tensor_qparams(builder, 1.0)
    result = builder.call_operator(_REQUANTIZE, (inp, *input_params, *output_params))
    builder.output([result])
    program = builder.get_program()
    program.constants[output_params[0].node.name] = torch.tensor(
        1 - 2**-26, dtype=scale_dtype
    )
    # Update the metadata to describe the frozen scale's actual storage.
    output_params[0].node.meta["val"] = (
        output_params[0].node.meta["val"].to(scale_dtype)
    )
    assert not LowerToEsp()(program).modified
    assert len(program.graph.find_nodes(op="call_function", target=_REQUANTIZE)) == 1


@pytest.mark.parametrize(
    "input_grid,output_grid",
    [((1e38, 0), (1.0, 0)), ((1.0, 0), (1e-40, 0)), ((1e30, 0), (1e-10, 0))],
    ids=["dequant_overflow", "inverse_scale_overflow", "rescale_overflow"],
)
def test_requantize_retains_nonfinite_reference_arithmetic(input_grid, output_grid):
    tester = EspTester(Requantize(input_grid, output_grid), (_CODES,))
    program = tester.export_fused_quant().to_edge().get_artifact().exported_program()
    assert not LowerToEsp()(program).modified
    assert len(program.graph.find_nodes(op="call_function", target=_REQUANTIZE)) == 1


@pytest.mark.parametrize(
    "inputs",
    [_CODES[:, :, :, :0], _CODES.transpose(2, 3)],
    ids=["empty", "noncontiguous"],
)
def test_requantize_retains_unsupported_inputs(inputs):
    builder = ProgramBuilder()
    inp = builder.placeholder("inp", inputs)
    result = builder.call_operator(
        _REQUANTIZE,
        (
            inp,
            *create_per_tensor_qparams(builder, 0.25, dtype=torch.float32),
            *create_per_tensor_qparams(builder, 0.5),
        ),
    )
    builder.output([result])
    program = builder.get_program()
    assert not LowerToEsp()(program).modified
    assert len(program.graph.find_nodes(op="call_function", target=_REQUANTIZE)) == 1


def test_requantize_per_channel_falls_back():
    builder = ProgramBuilder()
    inp = builder.placeholder("inp", _CODES)
    input_params = create_per_axis_qparams(
        builder,
        4,
        ndim=4,
        axis=1,
        dtype=torch.float32,
        vary_values=True,
    )
    result = builder.call_operator(
        _REQUANTIZE,
        (
            inp,
            *input_params,
            *create_per_tensor_qparams(builder, 0.5),
        ),
    )
    builder.output([result])
    program = builder.get_program()
    expected = program.module()(_CODES)
    lowered = EspPassManager()(program).exported_program
    assert not lowered.graph.find_nodes(op="call_function", target=_LUT)
    assert not lowered.graph.find_nodes(op="call_function", target=_REQUANTIZE)
    torch.testing.assert_close(lowered.module()(_CODES), expected, atol=0, rtol=0)


class TwoRequantizes(Requantize):
    def forward(self, x, y):
        return self.requantize(x), self.requantize(y)


def test_requantize_tables_share_serialized_storage():
    tester = EspTester(TwoRequantizes(), (_CODES, _CODES.flip(-1)))
    tester.test_dialect({_REQUANTIZE: 2}, {_LUT: 2}, atol=0, rtol=0)
    program = tester.get_artifact().to_executorch().executorch_program
    plan = program.execution_plan[0]
    table_indices = []
    for instruction in plan.chains[0].instructions:
        call = instruction.instr_args
        if (
            isinstance(call, KernelCall)
            and plan.operators[call.op_index].name == "esp_nn::quantized_lut_int8"
        ):
            table = plan.values[call.args[1]].val
            assert isinstance(table, Tensor)
            table_indices.append(table.data_buffer_idx)
    assert len(table_indices) == 2 and table_indices[0] == table_indices[1] > 0
    assert len(program.constant_buffer[table_indices[0]].storage) == 256


class StatefulRequantize(Requantize):
    def __init__(self):
        super().__init__((0.125, 17), (0.125, 17))
        self.register_buffer("source", _CODES.clone())
        self.register_buffer("destination", torch.full_like(_CODES, 42))

    def forward(self, x):
        previous = self.requantize(self.source)
        self.destination.copy_(previous)
        self.source.copy_(x)
        return self.source.clone(), self.destination.clone()


def test_requantize_preserves_mutation_destinations():
    model = StatefulRequantize()
    frames = [(_CODES.flip(-1),), (torch.zeros_like(_CODES),), (_CODES,)]
    tester = EspTester(model, frames[0])
    tester.test_dialect(
        {_REQUANTIZE: 1},
        {_LUT: 1, _QUANTIZE: 0, _DEQUANTIZE: 0},
        inputs=frames,
        atol=0,
        rtol=0,
    )


def test_implementation_requantize_mutable_buffers(pytestconfig):
    frames = [(_CODES.flip(-1),), (torch.zeros_like(_CODES),), (_CODES,)]
    tester = EspTester(
        StatefulRequantize(),
        frames[0],
        executorch_backend_config=ExecutorchBackendConfig(
            passes=[InitializedMutableBufferPass(["source", "destination"])],
        ),
    )
    tester.test_implementation(pytestconfig.rootpath, inputs=frames, atol=0, rtol=0)
