# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from copy import deepcopy

import pytest
import torch
from executorch.backends.arm.test.runner_utils import run_tosa_graph
from executorch.backends.arm.tosa.backend import TOSABackend
from executorch.backends.arm.tosa.compile_spec import TosaCompileSpec
from executorch.backends.arm.vgf import VgfCompileSpec
from executorch.backends.arm.vgf._passes.decompose_depthwise_conv1d_pass import (
    DecomposeVgfDepthwiseConv1dPass,
)
from executorch.backends.arm.vgf.backend import VgfBackend
from executorch.backends.arm.vgf.partitioner import VgfPartitioner
from executorch.exir import EdgeCompileConfig, to_edge
from executorch.exir.dialects._ops import ops as exir_ops
from tosa_tools import tosa_serializer as ts


class _Conv1d(torch.nn.Module):
    def __init__(self, kernel=4, groups=16, bias=True, dtype=torch.float32):
        super().__init__()
        self.conv = torch.nn.Conv1d(
            16, 16, kernel, groups=groups, bias=bias, dtype=dtype
        )

    def forward(self, value):
        return self.conv(value)


def _export(module, inputs, dynamic_shapes=None):
    return to_edge(
        torch.export.export(module.eval(), inputs, dynamic_shapes=dynamic_shapes),
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    )


def _transform(module, inputs, dynamic_shapes=None):
    return _export(module, inputs, dynamic_shapes).transform(
        [DecomposeVgfDepthwiseConv1dPass()]
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("kernel", [3, 4])
@pytest.mark.parametrize("bias", [False, True])
def test_depthwise_conv1d_equivalence(dtype, kernel, bias):
    torch.manual_seed(0)
    module = torch.nn.Conv1d(16, 16, kernel, groups=16, bias=bias).to(dtype)
    inputs = (torch.randn(2, 16, kernel + 3, dtype=dtype),)
    expected = module(*inputs)
    program = _transform(module, inputs).exported_program()
    targets = {n.target for n in program.graph.nodes if n.op == "call_function"}
    assert exir_ops.edge.aten.convolution.default not in targets
    assert exir_ops.edge.aten.mul.Tensor in targets
    torch.testing.assert_close(
        program.module()(*inputs),
        expected,
        rtol=1e-3 if dtype == torch.float16 else 1e-5,
        atol=1e-3 if dtype == torch.float16 else 1e-6,
    )


@pytest.mark.parametrize(
    "module_cls,args,kwargs,shape",
    [
        (torch.nn.Conv1d, (16, 16, 1), {"groups": 16}, (1, 16, 9)),
        (torch.nn.Conv1d, (16, 16, 3), {}, (1, 16, 9)),
        (torch.nn.Conv1d, (16, 16, 3), {"groups": 16, "stride": 2}, (1, 16, 9)),
        (torch.nn.Conv1d, (16, 16, 3), {"groups": 16, "padding": 1}, (1, 16, 9)),
        (torch.nn.Conv1d, (16, 16, 3), {"groups": 16, "dilation": 2}, (1, 16, 9)),
        (torch.nn.Conv1d, (16, 32, 3), {"groups": 16}, (1, 16, 9)),
        (torch.nn.Conv2d, (4, 4, 3), {"groups": 4}, (1, 4, 7, 7)),
        (torch.nn.ConvTranspose1d, (4, 4, 3), {"groups": 4}, (1, 4, 7)),
    ],
)
def test_other_convolutions_unchanged(module_cls, args, kwargs, shape):
    module = module_cls(*args, **kwargs)
    inputs = (torch.randn(shape),)
    program = _transform(module, inputs).exported_program()
    assert any(
        n.target == exir_ops.edge.aten.convolution.default for n in program.graph.nodes
    )
    torch.testing.assert_close(program.module()(*inputs), module(*inputs))


def test_rewrite_is_scoped_to_vgf_preprocess(monkeypatch):
    monkeypatch.setattr(
        VgfBackend,
        "_compile_tosa_flatbuffer",
        staticmethod(lambda tosa_flatbuffer, compile_spec, tag_name: tosa_flatbuffer),
    )

    module = _Conv1d().eval()
    inputs = (torch.randn(1, 16, 5),)
    for backend, spec, expected_depthwise in [
        (VgfBackend, VgfCompileSpec("TOSA-1.0+FP"), False),
        (TOSABackend, TosaCompileSpec("TOSA-1.0+FP"), True),
    ]:
        program = _export(module, inputs).exported_program()
        result = backend.preprocess(program, spec._to_list())
        graph = ts.TosaSerializer()
        assert graph.deserializeFlatbuffer(bytes(result.processed_bytes))
        operators = [op.op for op in graph.regions[0].basicBlocks[0].operators]
        assert (ts.Op.DEPTHWISE_CONV2D in operators) == expected_depthwise


@pytest.mark.parametrize(
    "values,weights",
    [([300, 300, 0], [300, -300, 0]), ([2048, 1, -2048], [1, 1, 1])],
)
@pytest.mark.parametrize("bias", [False, True])
def test_fp16_accumulation(values, weights, bias):
    module = _Conv1d(kernel=3, bias=bias, dtype=torch.float16).eval()
    with torch.no_grad():
        module.conv.weight.copy_(torch.tensor(weights).repeat(16, 1, 1))
        if bias:
            module.conv.bias.fill_(1)
    value = torch.tensor(values, dtype=torch.float16).repeat(1, 16, 1)
    expected = deepcopy(module).float()(value.float()).to(value.dtype)
    program = _transform(module, (value,)).exported_program()
    torch.testing.assert_close(program.module()(value), expected, rtol=0, atol=0)
    spec = TosaCompileSpec("TOSA-1.0+FP")
    result = TOSABackend.preprocess(program, spec._to_list())
    actual = run_tosa_graph(
        result.processed_bytes, spec.tosa_spec, [value], program.graph.output_node()
    )[0]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dynamic_dim", [0, 2])
@pytest.mark.parametrize(
    "groups,kernel,dtype",
    [
        (16, 4, torch.float16),
        (16, 4, torch.float32),
        (1, 4, torch.float32),
        (16, 1, torch.float32),
    ],
)
def test_dynamic_vgf_partitioning(dynamic_dim, dtype, groups, kernel):
    from executorch.extension.pybindings.portable_lib import (
        _load_for_executorch_from_buffer,
    )

    module = _Conv1d(kernel=kernel, groups=groups, dtype=dtype).eval()
    inputs = (torch.randn(2, 16, 9, dtype=dtype),)
    dim = torch.export.Dim("size", min=2 if dynamic_dim == 0 else 5, max=16)
    program = _transform(module, inputs, ({dynamic_dim: dim},))
    partitioner = VgfPartitioner(VgfCompileSpec("TOSA-1.1+FP+shape"))
    expect_fallback = groups == 16 and kernel > 1
    result = partitioner.partition(program.exported_program())
    assert bool(result.partition_tags) == (not expect_fallback)
    if not expect_fallback:
        return
    executorch_program = program.to_backend(partitioner).to_executorch()
    runtime = _load_for_executorch_from_buffer(executorch_program.buffer)
    reference = deepcopy(module).float()
    for size in (5, 12):
        shape = list(inputs[0].shape)
        shape[dynamic_dim] = size
        value = torch.randn(shape, dtype=dtype)
        expected = reference(value.float()).to(dtype)
        torch.testing.assert_close(runtime.forward((value,))[0], expected)


def test_skip_conv2d_retracing():
    """Skip depthwise Conv1d decomposition on a Conv2d graph."""
    module = torch.nn.Conv2d(4, 4, 3, groups=4)
    program = _export(module, (torch.randn(1, 4, 7, 7),)).exported_program()
    result = DecomposeVgfDepthwiseConv1dPass()(program.graph_module)
    assert result.graph_module is program.graph_module
    assert not result.modified
