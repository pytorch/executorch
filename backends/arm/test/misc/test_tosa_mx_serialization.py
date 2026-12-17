# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from unittest.mock import patch

import pytest
import torch
import tosa_reference_model as reference_model  # type: ignore[import-untyped]
import tosa_serializer as ts
from executorch.backends.arm.ao_ext.mxfp import (
    _quantize_tosa_reference,
    mxfp_str_to_dtype,
)
from executorch.backends.arm.operators.node_visitor import get_node_visitors
from executorch.backends.arm.process_node import (
    _add_const,
    _tensor_to_numpy,
    process_call_function,
    process_inputs,
    process_inputs_to_buffers,
    process_inputs_to_lifted_tensor_constants,
    process_inputs_to_parameters,
)
from executorch.backends.arm.tosa.constant_pool import TosaSerializerWithConstantPool
from executorch.backends.arm.tosa.dialect.real_impl import _numpy_to_torch_tensor
from executorch.backends.arm.tosa.mapping import map_dtype, TosaArg, TosaSpecialDtype
from executorch.backends.arm.tosa.specification import (
    TosaLoweringContext,
    TosaSpecification,
)
from executorch.backends.arm.tosa.tosa_mx_tensor import TosaMxTensor, TosaMxType
from executorch.exir.dialects._ops import ops as exir_ops
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.node import map_arg
from torchao.prototype.mx_formats.mx_tensor import to_dtype
from tosa_tools.tosa_serializer.numpy_utils import unpack_4bit_array, unpack_6bit_array

_FORMATS = ["f4e2m1", "fp6e2m3", "fp6e3m2", "f8e4m3", "f8e5m2"]
_SPEC = TosaSpecification.create_from_string(
    "TOSA-1.1+FP+bf16+mx_common+mx_fp4e2m1fn+mx_fp6e2m3fn"
    "+mx_fp6e3m2fn+mx_fp8e4m3fn+mx_fp8e5m2+matmul_t"
)


def _quantize(x, fmt):
    payload, scales = _quantize_tosa_reference(x, mxfp_str_to_dtype(fmt), 32)
    return TosaMxTensor(payload, scales, TosaMxType.from_payload_format(fmt))


def _dequantize(value):
    fmt = next(
        fmt for fmt in _FORMATS if TosaMxType.from_payload_format(fmt) == value.mx_type
    )
    return to_dtype(
        value.payload, value.scales, mxfp_str_to_dtype(fmt), 32, torch.float32
    )


class _Graph:
    def __init__(self):
        self.fx = torch.fx.Graph()
        self.mode = FakeTensorMode()
        self.constants = {}
        self.inputs = []

    def input(self, name, value, *, constant=False):
        node = self.fx.placeholder(name)
        if isinstance(value, TosaMxTensor):
            node.meta["val"] = TosaMxTensor(
                self.mode.from_tensor(value.payload),
                self.mode.from_tensor(value.scales),
                value.mx_type,
            )
        else:
            node.meta["val"] = self.mode.from_tensor(value)
        if constant:
            self.constants[node] = value
        else:
            self.inputs.append(value)
        return node

    def op(self, target, *args, **kwargs):
        node = self.fx.call_function(target, args, kwargs)
        with TosaLoweringContext(_SPEC), self.mode:
            node.meta["val"] = target(
                *map_arg(args, lambda arg: arg.meta["val"]), **kwargs
            )
        return node

    def cast(self, node, fmt):
        return self.op(
            exir_ops.backend.tosa.CAST.default,
            node,
            mx_format=TosaMxType.from_payload_format(fmt).type_id,
        )

    def serialize(self, output):
        serializer = TosaSerializerWithConstantPool(
            "", targetMajor=1, targetMinor=1, targetPatch=0, targetDraft=True
        )
        visitors = get_node_visitors(_SPEC)
        for node in self.fx.nodes:
            if node in self.constants:
                _add_const(
                    serializer,
                    _tensor_to_numpy(self.constants[node]),
                    TosaArg(node, _SPEC),
                    node.name,
                )
            elif node.op == "placeholder":
                process_inputs(node, serializer, _SPEC)
            else:
                process_call_function(node, serializer, visitors, _SPEC)
        serializer.addOutputTensor(
            serializer.currRegion.currBasicBlock.tensors[output.name]
        )
        return serializer

    def run(self, output):
        serializer = self.serialize(output)
        inputs = [
            (
                value.view(torch.uint16).numpy()
                if value.dtype == torch.bfloat16
                else value.numpy()
            )
            for value in self.inputs
        ]
        outputs, status = reference_model.run(
            serializer.serialize(),
            inputs,
            verbosity="LOW",
            initialize_variable_tensor_from_numpy=True,
        )
        assert status == reference_model.GraphStatus.TOSA_VALID
        expected = output.meta["val"]
        return _numpy_to_torch_tensor(outputs[0], expected.dtype, expected.shape)


@pytest.mark.parametrize("conversion", ["scalar", "to_mx", "from_mx"])
@pytest.mark.parametrize(
    "positional_dtype", [False, True], ids=["keyword", "positional"]
)
def test_cast_argument_forms(conversion, positional_dtype):
    value = torch.ones(2, 32)
    if conversion == "from_mx":
        value = _quantize(value, "f4e2m1")
    graph = _Graph()
    source = graph.input("x", value, constant=conversion == "from_mx")
    dtype = None if conversion == "to_mx" else torch.bfloat16
    kwargs = (
        {"mx_format": TosaMxType.from_payload_format("f4e2m1").type_id}
        if conversion == "to_mx"
        else {}
    )
    if positional_dtype:
        output = graph.op(exir_ops.backend.tosa.CAST.default, source, dtype, **kwargs)
    else:
        if dtype is not None:
            kwargs["dtype"] = dtype
        output = graph.op(exir_ops.backend.tosa.CAST.default, source, **kwargs)
    serializer = graph.serialize(output)
    tensor = serializer.currRegion.currBasicBlock.tensors[output.name]
    assert tensor.is_block_scaled == (conversion == "to_mx")


@pytest.mark.parametrize("composite_output", [False, True])
def test_cast_rejects_wrong_argument_count(composite_output):
    graph = _Graph()
    source = graph.input("x", torch.ones(2, 32))
    if composite_output:
        output = graph.cast(source, "f4e2m1")
        output.args = (source, torch.float32)
    else:
        output = graph.op(exir_ops.backend.tosa.CAST.default, source, torch.bfloat16)
        output.args = (source,)
    with pytest.raises(ValueError, match="Expected"):
        graph.serialize(output)


def test_mx_constant_requires_ml_dtypes():
    value = _quantize(torch.ones(2, 32), "f4e2m1")
    with patch.dict("sys.modules", {"ml_dtypes": None}), pytest.raises(
        RuntimeError, match="ml_dtypes is required to serialize composite MXFP"
    ):
        _tensor_to_numpy(value)


@pytest.mark.parametrize("fmt", _FORMATS)
@pytest.mark.parametrize("input_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("output_dtype", [torch.float32, torch.bfloat16])
def test_mx_cast_reference(fmt, input_dtype, output_dtype):
    x = torch.zeros(4, 64, dtype=input_dtype)
    x[0, :8] = torch.tensor([6.5, 0.5, -7, 7.75, 30, 464, 61440, -0.5])
    x[1] = torch.linspace(-2, 2, 64)
    x[2, 0] = float("nan")
    graph = _Graph()
    mx = graph.cast(graph.input("x", x), fmt)
    output = graph.op(exir_ops.backend.tosa.CAST.default, mx, output_dtype)
    expected = _dequantize(_quantize(x, fmt)).to(output_dtype)
    torch.testing.assert_close(
        graph.run(output), expected, rtol=0, atol=0, equal_nan=True
    )


@pytest.mark.parametrize("fmt", _FORMATS)
@pytest.mark.parametrize("constant", [False, True], ids=["input", "constant"])
def test_mx_tensor_encoding(fmt, constant):
    value = _quantize(torch.linspace(-6, 6, 128).reshape(2, 64), fmt)
    graph = _Graph()
    node = graph.input("mx", value, constant=constant)
    output = graph.op(exir_ops.backend.tosa.CAST.default, node, torch.float32)
    serializer = graph.serialize(output)
    decoded = ts.TosaSerializer()
    assert decoded.deserializeFlatbuffer(bytes(serializer.serialize()))
    tensor = decoded.regions[0].basicBlocks[0].tensors["mx"]
    info = ts.BlockScaledToTensorTypeInfo(map_dtype(value.mx_type))
    assert tensor.dtype == info.value_type
    assert tensor.scale_dtype == ts.DType.FP8UE8M0
    assert tensor.block_shape == ts.BlockShape.BLOCK_SHAPE_32
    assert list(tensor.shape) == [2, 64]
    arg = TosaArg(node, _SPEC)
    assert "BS32" in repr(arg)
    with pytest.raises(ValueError, match="does not support"):
        TosaArg(node, TosaSpecification.create_from_string("TOSA-1.1+FP"))
    if constant:
        assert (
            bytes(tensor.scale_data) == value.scales.view(torch.uint8).numpy().tobytes()
        )
        assert (
            len(tensor.data)
            == 128
            * {"f4e2m1": 4, "fp6e2m3": 6, "fp6e3m2": 6, "f8e4m3": 8, "f8e5m2": 8}[fmt]
            // 8
        )
        torch.testing.assert_close(
            graph.run(output), _dequantize(value), rtol=0, atol=0
        )


@pytest.mark.parametrize("lhs_fmt", _FORMATS)
@pytest.mark.parametrize("rhs_fmt", _FORMATS)
@pytest.mark.parametrize(
    "role", ["activation-activation", "activation-weight", "weight-activation"]
)
def test_mx_matmul_reference(lhs_fmt, rhs_fmt, role):
    a = torch.linspace(-3, 3, 128).reshape(2, 2, 32)
    b = torch.linspace(2, -2, 96).reshape(1, 3, 32)
    graph = _Graph()
    operands = []
    for name, value, fmt, is_weight in [
        ("a", a, lhs_fmt, role == "weight-activation"),
        ("b", b, rhs_fmt, role == "activation-weight"),
    ]:
        if is_weight:
            operands.append(graph.input(name, _quantize(value, fmt), constant=True))
        else:
            operands.append(graph.cast(graph.input(name, value), fmt))
    output = graph.op(exir_ops.backend.tosa.MATMUL_T.default, *operands)
    expected = _dequantize(_quantize(a, lhs_fmt)) @ _dequantize(
        _quantize(b, rhs_fmt)
    ).transpose(-1, -2)
    torch.testing.assert_close(graph.run(output), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("input_fmt", _FORMATS)
@pytest.mark.parametrize("weight_fmt", _FORMATS)
def test_mx_conv_reference(input_fmt, weight_fmt):
    x = torch.linspace(-3, 3, 384).reshape(1, 3, 4, 32)
    w = torch.linspace(2, -2, 128).reshape(2, 2, 1, 32)
    bias = torch.tensor([0.5, -0.25])
    graph = _Graph()
    mx = graph.cast(graph.input("x", x), input_fmt)
    weight = graph.input("weight", _quantize(w, weight_fmt), constant=True)
    bias_node = graph.input("bias", bias, constant=True)
    output = graph.op(
        exir_ops.backend.tosa.CONV2D.default,
        mx,
        weight,
        bias_node,
        [0, 0, 0, 0],
        [1, 1],
        [1, 1],
        0.0,
        0.0,
        local_bound=False,
        acc_type="FP32",
    )
    expected = torch.nn.functional.conv2d(
        _dequantize(_quantize(x, input_fmt)).permute(0, 3, 1, 2),
        _dequantize(_quantize(w, weight_fmt)).permute(0, 3, 1, 2),
        bias,
    ).permute(0, 2, 3, 1)
    torch.testing.assert_close(graph.run(output), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("fmt", _FORMATS)
@pytest.mark.parametrize(
    "process,getter",
    [
        (process_inputs_to_parameters, "get_param"),
        (process_inputs_to_buffers, "get_buffer"),
        (process_inputs_to_lifted_tensor_constants, "get_lifted_tensor_constant"),
    ],
)
def test_loaded_mx_constants(fmt, process, getter):
    value = _quantize(torch.linspace(-2, 2, 64).reshape(2, 32), fmt)
    graph = _Graph()
    node = graph.input("weight", value, constant=True)
    serializer = TosaSerializerWithConstantPool()
    with patch(f"executorch.backends.arm.process_node.{getter}", return_value=value):
        process(node, serializer, None, _SPEC)
    tensor = serializer.currRegion.currBasicBlock.tensors["weight"]
    assert tensor.is_block_scaled
    assert bytes(tensor.scale_data) == value.scales.view(torch.uint8).numpy().tobytes()


def test_mx_constant_pool_includes_scales_and_type():
    value = _quantize(torch.ones(2, 32), "fp6e2m3")
    payload, scales = _tensor_to_numpy(value)
    serializer = TosaSerializerWithConstantPool()
    dtype = map_dtype(value.mx_type)
    first = serializer.addConst([2, 32], dtype, payload, scale_vals=scales)
    repeated = serializer.addConst([2, 32], dtype, payload, scale_vals=scales.copy())
    changed_scale = serializer.addConst([2, 32], dtype, payload, scale_vals=scales * 2)
    changed_type = serializer.addConst(
        [2, 32],
        map_dtype(TosaMxType.from_payload_format("fp6e3m2")),
        payload,
        scale_vals=scales,
    )
    assert repeated is first
    assert changed_scale is not first
    assert changed_type is not first


@pytest.mark.parametrize(
    "a_shape,b_shape",
    [
        ((2, 32), (3, 32)),
        ((2, 1, 2, 32), (1, 3, 3, 32)),
    ],
)
def test_mx_matmul_ranks(a_shape, b_shape):
    graph = _Graph()
    a = torch.linspace(-2, 2, torch.Size(a_shape).numel()).reshape(a_shape)
    b = torch.linspace(3, -3, torch.Size(b_shape).numel()).reshape(b_shape)
    a_mx = graph.cast(graph.input("a", a), "f4e2m1")
    b_mx = graph.cast(graph.input("b", b), "fp6e3m2")
    output = graph.op(exir_ops.backend.tosa.MATMUL_T.default, a_mx, b_mx)
    expected = _dequantize(_quantize(a, "f4e2m1")) @ _dequantize(
        _quantize(b, "fp6e3m2")
    ).transpose(-1, -2)
    torch.testing.assert_close(graph.run(output), expected, rtol=1e-5, atol=1e-5)


def test_mx_serialization_does_not_enable_depthwise_conv():
    graph = _Graph()
    x = graph.cast(graph.input("x", torch.ones(1, 2, 2, 32)), "f4e2m1")
    w = graph.input(
        "weight", _quantize(torch.ones(32, 1, 1, 32), "f4e2m1"), constant=True
    )
    bias = graph.input("bias", torch.zeros(32), constant=True)
    node = graph.fx.call_function(
        exir_ops.backend.tosa.DEPTHWISE_CONV2D.default,
        (x, w, bias, [0, 0, 0, 0], [1, 1], [1, 1], 0.0, 0.0),
        {"local_bound": False, "acc_type": "FP32"},
    )
    node.meta["val"] = graph.mode.from_tensor(torch.empty(1, 2, 2, 32))
    with pytest.raises(ValueError, match="Expected tensor"):
        graph.serialize(node)


@pytest.mark.parametrize("fmt", _FORMATS)
def test_mx_constant_preserves_encoded_storage(fmt):
    mx_type = TosaMxType.from_payload_format(fmt)
    codes = torch.arange(256, dtype=torch.int16).to(torch.uint8).reshape(4, 64)
    if fmt in ("fp6e2m3", "fp6e3m2"):
        codes = codes & 63
    payload = codes.view(mx_type.payload_dtype)
    logical_last = 128 if fmt == "f4e2m1" else 64
    scales = (
        torch.tensor([0, 1, 126, 127, 128, 200, 254, 255], dtype=torch.uint8)
        .repeat(logical_last // 64)
        .reshape(4, logical_last // 32)
    )
    value = TosaMxTensor(payload, scales.view(torch.float8_e8m0fnu), mx_type)
    graph = _Graph()
    node = graph.input("weight", value, constant=True)
    output = graph.op(exir_ops.backend.tosa.CAST.default, node, torch.float32)
    serializer = graph.serialize(output)
    decoded = ts.TosaSerializer()
    assert decoded.deserializeFlatbuffer(bytes(serializer.serialize()))
    tensor = decoded.regions[0].basicBlocks[0].tensors["weight"]
    raw = torch.tensor(list(tensor.data), dtype=torch.uint8).numpy()
    if fmt == "f4e2m1":
        actual = unpack_4bit_array(raw)
        expected = torch.stack((codes & 15, codes >> 4), dim=-1).numpy()
    elif fmt in ("fp6e2m3", "fp6e3m2"):
        actual = unpack_6bit_array(raw)
        expected = codes.numpy()
    else:
        actual = raw
        expected = codes.numpy()
    assert actual.reshape(-1).tolist() == expected.reshape(-1).tolist()
    assert bytes(tensor.scale_data) == scales.numpy().tobytes()


def test_mx_metadata_takes_precedence_over_scalar_dtype():
    value = _quantize(torch.ones(2, 32), "f4e2m1")
    graph = _Graph()
    node = graph.input("weight", value, constant=True)
    node.meta[TosaSpecialDtype.meta_key()] = TosaSpecialDtype.FP4E2M1
    arg = TosaArg(node, _SPEC)
    assert arg.dtype == map_dtype(value.mx_type)
    assert arg.shape == (2, 32)
