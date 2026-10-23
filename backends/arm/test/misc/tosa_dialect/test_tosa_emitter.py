# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import operator

import executorch.backends.arm.tosa.dialect  # noqa: F401
import pytest
import torch

from executorch.backends.arm.tosa.dtypes import (
    TOSA_CONTROL_FLOW_REGION_NAME_META,
    TOSA_OUTPUT_DTYPES_META,
    TosaSpecialDtype,
)
from executorch.backends.arm.tosa.emitter import emit_node
from executorch.backends.arm.tosa.specification import (
    TosaLoweringContext,
    TosaSpecification,
)
from executorch.backends.arm.tosa.tosa_mx_tensor import TosaMxTensor, TosaMxType
from executorch.backends.arm.tosa.writer import output_infos, tensor_info
from executorch.exir.dialects._ops import ops as exir_ops
from torch._subclasses.fake_tensor import FakeTensorMode


class RecordingWriter:
    def __init__(self):
        self.tensors = []
        self.operations = []
        self.constants = []

    def constant(self, info, data):
        self.constants.append((info, data))
        return info.name

    def tensor(self, info, data=None):
        self.tensors.append((info, data))

    def operation(self, opcode, inputs, outputs, attributes, *, node=None):
        self.operations.append((opcode, inputs, outputs, attributes))


def test_native_schema_drives_emission_without_conversion():
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    with FakeTensorMode():
        source.meta["val"] = torch.empty((2, 3))
    reverse = graph.call_function(
        exir_ops.backend.tosa.REVERSE.default, (source,), {"axis": 1}
    )
    reverse.meta["val"] = source.meta["val"]
    writer = RecordingWriter()
    emit_node(reverse, writer, TosaSpecification.create_from_string("TOSA-1.1+FP"))
    assert writer.operations == [("REVERSE", ["source"], [reverse.name], {"axis": 1})]
    assert len(writer.tensors) == 1


@pytest.mark.parametrize("composite", [False, True])
def test_transpose_preserves_tensor_type(composite):
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    target = exir_ops.backend.tosa.TRANSPOSE.default
    node = graph.call_function(target, (source, [1, 0, 2]))
    base = "TOSA-1.1+FP"
    spec = TosaSpecification.create_from_string(
        base + "+mx_common+mx_fp4e2m1fn" if composite else base
    )
    with FakeTensorMode(), TosaLoweringContext(spec):
        value = torch.empty((2, 3, 32))
        if composite:
            mx_type = TosaMxType.from_payload_format("f4e2m1")
            value = TosaMxTensor(
                torch.empty((2, 3, 16), dtype=mx_type.payload_dtype),
                torch.empty((2, 3, 1), dtype=torch.float8_e8m0fnu),
                mx_type,
            )
        source.meta["val"] = value
        node.meta["val"] = target(value, [1, 0, 2])

    writer = RecordingWriter()
    emit_node(node, writer, spec)
    info = writer.tensors[0][0]
    assert info.dtype == (mx_type if composite else torch.float32)
    assert info.shape == (3, 2, 32)


def test_inference_dtype_is_result_metadata_not_an_attribute():
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    with FakeTensorMode():
        source.meta["val"] = torch.empty((2, 3))
        result = torch.empty((2, 3), dtype=torch.int32)
    cast = graph.call_function(
        exir_ops.backend.tosa.CAST.default, (source, torch.int32)
    )
    cast.meta["val"] = result
    writer = RecordingWriter()
    emit_node(cast, writer, TosaSpecification.create_from_string("TOSA-1.1+FP"))
    assert writer.operations[0][3] == {}
    assert writer.tensors[0][0].dtype == torch.int32


def test_unused_tuple_result_retains_its_logical_type():
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    producer = graph.call_function(
        exir_ops.backend.tosa.CAST_TO_BLOCK_SCALED.default,
        (source, 32),
        {"output_dtype": "FP4E2M1"},
    )
    with FakeTensorMode():
        producer.meta["val"] = (
            torch.empty((1, 16), dtype=torch.uint8),
            torch.empty((1, 1), dtype=torch.float8_e8m0fnu),
        )
    producer.meta[TOSA_OUTPUT_DTYPES_META] = (TosaSpecialDtype.FP4E2M1, None)
    scale = graph.call_function(operator.getitem, (producer, 1))
    infos = output_infos(producer)
    assert infos[0].dtype == TosaSpecialDtype.FP4E2M1
    assert infos[0].shape == (1, 32)
    assert tensor_info(scale) == infos[1]
    payload = graph.call_function(operator.getitem, (producer, 0))
    assert tensor_info(payload) == infos[0]


@pytest.mark.parametrize(
    "target,spec",
    [
        (torch.ops.aten.relu.default, "TOSA-1.1+FP"),
        (exir_ops.backend.tosa.DIM.default, "TOSA-1.0+FP"),
        (exir_ops.backend.tosa.RESCALE.default, "TOSA-1.1+FP"),
    ],
)
def test_emitter_rejects_unregistered_target_before_writing(target, spec):
    node = torch.fx.Graph().call_function(target)
    writer = RecordingWriter()
    with pytest.raises(ValueError, match="not registered"):
        emit_node(node, writer, TosaSpecification.create_from_string(spec))
    assert not writer.tensors and not writer.operations


def test_emit_shape_operands():
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    with FakeTensorMode():
        source.meta["val"] = torch.empty((2, 3))
    dim = graph.call_function(exir_ops.backend.tosa.DIM.default, (source,), {"axis": 1})
    constant = graph.call_function(exir_ops.backend.tosa.CONST_SHAPE.default, ([3],))
    for node in (dim, constant):
        node.meta["val"] = [3]
        node.meta[TosaSpecialDtype.meta_key()] = TosaSpecialDtype.SHAPE
    writer = RecordingWriter()
    spec = TosaSpecification.create_from_string("TOSA-1.1+FP")
    emit_node(constant, writer, spec)
    assert writer.tensors[0][1] == [3]
    emit_node(dim, writer, TosaSpecification.create_from_string("TOSA-1.1+FP+shape"))
    assert writer.operations == [("DIM", ["source"], [dim.name], {"axis": 1})]


def _control_flow_node(target, input_dtype, output_dtype):
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    predicate = graph.placeholder("predicate")
    first_region = graph.get_attr("first_region")
    second_region = graph.get_attr("second_region")
    first_region.meta[TOSA_CONTROL_FLOW_REGION_NAME_META] = "first"
    second_region.meta[TOSA_CONTROL_FLOW_REGION_NAME_META] = "second"
    with FakeTensorMode():
        source.meta["val"] = torch.empty((2, 3), dtype=input_dtype)
        predicate.meta["val"] = torch.empty((), dtype=torch.bool)
        output = torch.empty((2, 3), dtype=output_dtype)
    args = (
        (predicate, first_region, second_region, (source,))
        if target == torch.ops.higher_order.cond
        else (first_region, second_region, (source,), ())
    )
    node = graph.call_function(target, args)
    node.meta["val"] = (output,)
    return node


@pytest.mark.parametrize(
    "target", [torch.ops.higher_order.cond, torch.ops.higher_order.while_loop]
)
@pytest.mark.parametrize("version", ["1.0", "1.1"])
def test_control_flow_requires_cf_extension(target, version):
    node = _control_flow_node(target, torch.float32, torch.float32)
    writer = RecordingWriter()
    with pytest.raises(ValueError, match="cf"):
        emit_node(
            node, writer, TosaSpecification.create_from_string(f"TOSA-{version}+FP")
        )
    assert writer.tensors == []
    assert writer.operations == []


@pytest.mark.parametrize(
    "target", [torch.ops.higher_order.cond, torch.ops.higher_order.while_loop]
)
@pytest.mark.parametrize(
    "specification,input_dtype,output_dtype,error",
    [
        ("TOSA-1.1+INT+cf", torch.float16, torch.int32, "float16"),
        ("TOSA-1.1+INT+cf", torch.int32, torch.float16, "float16"),
        ("TOSA-1.1+INT+cf", torch.float32, torch.int32, "float32"),
        ("TOSA-1.1+FP+cf", torch.bfloat16, torch.float32, "bfloat16"),
        ("TOSA-1.1+FP+cf", torch.float32, torch.bfloat16, "bfloat16"),
        ("TOSA-1.1+FP+cf", torch.int64, torch.float32, "int64"),
        ("TOSA-1.1+FP+cf", torch.float16, torch.float16, None),
        ("TOSA-1.1+FP+bf16+cf", torch.bfloat16, torch.bfloat16, None),
        ("TOSA-1.1+INT+cf", torch.int32, torch.int32, None),
    ],
)
def test_control_flow_validates_input_and_output_dtypes(
    target, specification, input_dtype, output_dtype, error
):
    node = _control_flow_node(target, input_dtype, output_dtype)
    writer = RecordingWriter()
    spec = TosaSpecification.create_from_string(specification)
    if error is not None:
        with pytest.raises(ValueError, match=error):
            emit_node(node, writer, spec)
        assert writer.tensors == []
        assert writer.operations == []
    else:
        emit_node(node, writer, spec)
        assert len(writer.operations) == 1
        assert writer.operations[0][0] == (
            "COND_IF" if target == torch.ops.higher_order.cond else "WHILE_LOOP"
        )


def test_loop_invariants_are_not_silently_flattened():
    graph = torch.fx.Graph()
    condition = graph.get_attr("condition")
    body = graph.get_attr("body")
    source = graph.placeholder("source")
    loop = graph.call_function(
        torch.ops.higher_order.while_loop, (condition, body, (source,), (source,))
    )
    with pytest.raises(ValueError, match="additional_inputs"):
        emit_node(
            loop, RecordingWriter(), TosaSpecification.create_from_string("TOSA-1.1+FP")
        )


def test_mx_conv2d_emits_fp32_zero_points():
    spec = TosaSpecification.create_from_string("TOSA-1.1+FP+mx_common+mx_fp4e2m1fn")
    graph = torch.fx.Graph()
    x, weight, bias = (graph.placeholder(name) for name in ("x", "weight", "bias"))
    target = exir_ops.backend.tosa.CONV2D.default
    args = ([0] * 4, [1, 1], [1, 1], 0, 0)
    with TosaLoweringContext(spec), FakeTensorMode():
        for source, shape in ((x, (1, 8, 8, 32)), (weight, (4, 3, 3, 32))):
            source.meta["val"] = exir_ops.backend.tosa.CAST.default(
                torch.empty(shape), mx_format="bs32_fp8ue8m0_fp4e2m1fn_t"
            )
        bias.meta["val"] = torch.empty(4)
        node = graph.call_function(
            target, (x, weight, bias, *args), {"acc_type": "FP32"}
        )
        node.meta["val"] = target(
            x.meta["val"], weight.meta["val"], bias.meta["val"], *args, acc_type="FP32"
        )

    writer = RecordingWriter()
    emit_node(node, writer, spec)
    assert len(writer.constants) == 2
    for info, data in writer.constants:
        assert info.dtype == torch.float32
        assert info.shape == (1,)
        assert data == [0]
