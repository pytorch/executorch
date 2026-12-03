# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import operator

import pytest
import torch
from executorch.backends.arm._passes.decompose_topk_pass import get_static_topk_config
from executorch.backends.arm.operator_support.index_tensor_support import (
    IndexTensorSupported,
)
from executorch.backends.arm.operator_support.topk_support import TopKSupported
from executorch.backends.arm.operator_support.tosa_supported_operators import (
    _can_handle_int64_operands,
    CheckFPComparisonInputs,
    CheckKnownUnsupportedTOSASemantics,
    CheckProperQuantization,
)
from executorch.backends.arm.operator_support.where_support import WhereSupported
from executorch.backends.arm.tosa import TosaSpecification
from executorch.backends.arm.tosa.compile_spec import TosaCompileSpec
from executorch.backends.arm.tosa.partitioner import TOSAPartitioner
from executorch.exir import to_edge
from executorch.exir.backend.utils import WhyNoPartitionReporter
from executorch.exir.dialects._ops import ops as exir_ops
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.fx.passes.operator_support import OpSupports


def _fake_tensor(shape: tuple[int, ...], dtype: torch.dtype = torch.float32):
    with FakeTensorMode() as mode:
        return mode.from_tensor(torch.empty(shape, dtype=dtype))


def _placeholder(graph: torch.fx.Graph, name: str, shape, dtype=torch.float32):
    node = graph.placeholder(name)
    node.meta["val"] = _fake_tensor(shape, dtype)
    return node


def _checker() -> CheckKnownUnsupportedTOSASemantics:
    return CheckKnownUnsupportedTOSASemantics(WhyNoPartitionReporter())


def _fp_comparison_checker() -> CheckFPComparisonInputs:
    return CheckFPComparisonInputs(WhyNoPartitionReporter())


def _topk_node(shape=(2, 8), dtype=torch.float32, args=(2,), kwargs=None):
    graph = torch.fx.Graph()
    scores = _placeholder(graph, "scores", shape, dtype)
    return graph.call_function(
        exir_ops.edge.aten.topk.default, (scores, *args), kwargs or {}
    )


@pytest.mark.parametrize(
    "x_dtype,y_dtype",
    ((torch.bfloat16, torch.bfloat16), (torch.int32, torch.bfloat16)),
)
@pytest.mark.parametrize("bf16_enabled", (False, True))
def test_where_bf16_requires_extension(x_dtype, y_dtype, bf16_enabled) -> None:
    graph = torch.fx.Graph()
    condition = _placeholder(graph, "condition", (3,), torch.bool)
    x = _placeholder(graph, "x", (3,), x_dtype)
    y = _placeholder(graph, "y", (3,), y_dtype)
    node = graph.call_function(exir_ops.edge.aten.where.self, (condition, x, y))
    spec = "TOSA-1.0+FP+INT+bf16" if bf16_enabled else "TOSA-1.0+FP+INT"
    checker = WhereSupported(
        TosaSpecification.create_from_string(spec), WhyNoPartitionReporter()
    )

    assert checker.is_node_supported({}, node) == bf16_enabled


@pytest.mark.parametrize(
    "target",
    (
        exir_ops.edge.aten.eq.Tensor,
        exir_ops.edge.aten.ne.Tensor,
        exir_ops.edge.aten.ge.Tensor,
        exir_ops.edge.aten.gt.Tensor,
        exir_ops.edge.aten.le.Tensor,
        exir_ops.edge.aten.lt.Tensor,
    ),
)
@pytest.mark.parametrize(
    "dtype",
    (torch.bool, torch.uint8, torch.int64),
)
def test_fp_comparison_input_support(target, dtype) -> None:
    graph = torch.fx.Graph()
    x = _placeholder(graph, "x", (3, 4), dtype)
    y = _placeholder(graph, "y", (3, 4), dtype)
    node = graph.call_function(target, (x, y))
    node.meta["val"] = _fake_tensor((3, 4), torch.bool)

    assert _fp_comparison_checker().is_node_supported({}, node) == (
        target in {exir_ops.edge.aten.eq.Tensor, exir_ops.edge.aten.ne.Tensor}
        and dtype == torch.bool
    )


@pytest.mark.parametrize(
    "dtype",
    (
        torch.float16,
        torch.float32,
        torch.bfloat16,
        torch.int8,
        torch.int16,
    ),
)
def test_fp_comparison_accepts_supported_inputs(dtype) -> None:
    graph = torch.fx.Graph()
    x = _placeholder(graph, "x", (3, 4), dtype)
    y = _placeholder(graph, "y", (3, 4), dtype)
    node = graph.call_function(exir_ops.edge.aten.eq.Tensor, (x, y))
    node.meta["val"] = _fake_tensor((3, 4), torch.bool)

    assert _fp_comparison_checker().is_node_supported({}, node)


@pytest.mark.parametrize(
    ("dtypes", "supported"),
    (
        ((torch.int32, torch.float32), True),
        ((torch.float32, torch.int32), True),
        ((torch.int32, torch.float16), True),
        ((torch.int32, torch.bfloat16), True),
        ((torch.int16, torch.float32), True),
        ((torch.int16, torch.float16), True),
        ((torch.int16, torch.bfloat16), True),
        ((torch.int8, torch.float16), True),
        ((torch.uint8, torch.float32), False),
    ),
)
@pytest.mark.parametrize("int_supported", (False, True))
def test_fp_comparison_mixed_inputs(dtypes, supported, int_supported) -> None:
    graph = torch.fx.Graph()
    x = _placeholder(graph, "x", (3, 4), dtypes[0])
    y = _placeholder(graph, "y", (3, 4), dtypes[1])
    node = graph.call_function(exir_ops.edge.aten.eq.Tensor, (x, y))
    node.meta["val"] = _fake_tensor((3, 4), torch.bool)

    checker = CheckFPComparisonInputs(WhyNoPartitionReporter(), int_supported)
    assert checker.is_node_supported({}, node) == supported


@pytest.mark.parametrize("int_supported", (False, True))
def test_int32_comparison_requires_int_profile(int_supported) -> None:
    graph = torch.fx.Graph()
    x = _placeholder(graph, "x", (3, 4), torch.int32)
    y = _placeholder(graph, "y", (3, 4), torch.int32)
    node = graph.call_function(exir_ops.edge.aten.eq.Tensor, (x, y))
    node.meta["val"] = _fake_tensor((3, 4), torch.bool)

    checker = CheckFPComparisonInputs(WhyNoPartitionReporter(), int_supported)
    assert checker.is_node_supported({}, node) == int_supported


def test_rejects_argmax_without_int32_cast_user() -> None:
    graph = torch.fx.Graph()
    x = _placeholder(graph, "x", (3, 4))
    node = graph.call_function(exir_ops.edge.aten.argmax.default, (x, 1, False))
    node.meta["val"] = _fake_tensor((3,), torch.int64)

    assert not _checker().is_node_supported({}, node)


def test_accepts_argmax_with_int32_cast_user() -> None:
    graph = torch.fx.Graph()
    x = _placeholder(graph, "x", (3, 4))
    node = graph.call_function(exir_ops.edge.aten.argmax.default, (x, 1, False))
    node.meta["val"] = _fake_tensor((3,), torch.int64)
    cast = graph.call_function(
        exir_ops.edge.dim_order_ops._to_dim_order_copy.default,
        (node,),
        {"dtype": torch.int32},
    )
    cast.meta["val"] = _fake_tensor((3,), torch.int32)

    assert _checker().is_node_supported({}, node)


def test_accepts_argmax_with_all_users_casting_to_int32() -> None:
    graph = torch.fx.Graph()
    x = _placeholder(graph, "x", (3, 4))
    node = graph.call_function(exir_ops.edge.aten.argmax.default, (x, 1, False))
    node.meta["val"] = _fake_tensor((3,), torch.int64)
    cast = graph.call_function(
        exir_ops.edge.dim_order_ops._to_dim_order_copy.default,
        (node,),
        {"dtype": torch.int32},
    )
    cast.meta["val"] = _fake_tensor((3,), torch.int32)
    cast_2 = graph.call_function(
        exir_ops.edge.dim_order_ops._to_dim_order_copy.default,
        (node,),
        {"dtype": torch.int32},
    )
    cast_2.meta["val"] = _fake_tensor((3,), torch.int32)

    assert _checker().is_node_supported({}, node)


def test_rejects_argmax_with_mixed_int32_cast_and_raw_user() -> None:
    graph = torch.fx.Graph()
    x = _placeholder(graph, "x", (3, 4))
    node = graph.call_function(exir_ops.edge.aten.argmax.default, (x, 1, False))
    node.meta["val"] = _fake_tensor((3,), torch.int64)
    cast = graph.call_function(
        exir_ops.edge.dim_order_ops._to_dim_order_copy.default,
        (node,),
        {"dtype": torch.int32},
    )
    cast.meta["val"] = _fake_tensor((3,), torch.int32)
    raw_user = graph.call_function(torch.ops.aten.clone.default, (node,))
    raw_user.meta["val"] = _fake_tensor((3,), torch.int64)

    assert not _checker().is_node_supported({}, node)


@pytest.mark.parametrize("dtype", (torch.bool, torch.uint8))
def test_rejects_index_tensor_mask(dtype: torch.dtype) -> None:
    graph = torch.fx.Graph()
    x = _placeholder(graph, "x", (5, 2, 3))
    index = _placeholder(graph, "index", (5,), dtype)
    node = graph.call_function(exir_ops.edge.aten.index.Tensor, (x, [index]))
    node.meta["val"] = _fake_tensor((2, 2, 3))

    checker = IndexTensorSupported(
        TosaSpecification.create_from_string("TOSA-1.0+INT+u55"),
        WhyNoPartitionReporter(),
    )

    assert not checker.is_node_supported({}, node)


@pytest.mark.parametrize(
    "dynamic_values, dynamic_index", [(True, False), (False, True)]
)
def test_rejects_index_tensor_data_dependent_shapes(
    dynamic_values: bool, dynamic_index: bool
) -> None:
    shape_env = ShapeEnv()
    count = shape_env.create_unbacked_symint()
    shape_env.constrain_symbol_range(count.node.expr, compiler_min=0, compiler_max=512)
    graph = torch.fx.Graph()
    values = graph.placeholder("values")
    index = graph.placeholder("index")
    with FakeTensorMode(shape_env=shape_env):
        values.meta["val"] = torch.empty((count if dynamic_values else 8, 4))
        index.meta["val"] = torch.empty(
            (count if dynamic_index else 3,), dtype=torch.int32
        )
        node = graph.call_function(exir_ops.edge.aten.index.Tensor, (values, [index]))
        node.meta["val"] = torch.empty((count if dynamic_index else 3, 4))

    reporter = WhyNoPartitionReporter()
    checker = IndexTensorSupported(
        TosaSpecification.create_from_string("TOSA-1.1+FP+INT+shape"), reporter
    )

    assert not checker.is_node_supported({}, node)
    assert "Symbolic value or index shapes" in reporter.get_table_report()
    assert not shape_env.guards


@pytest.mark.parametrize(
    "shape,dtype,args,kwargs,reason",
    [
        ((8,), torch.float32, (1,), {}, "rank-2"),
        ((0, 8), torch.float32, (1,), {}, "positive static"),
        ((2, 0), torch.float32, (1,), {}, "positive static"),
        ((1, 2147483648), torch.float32, (1,), {}, "int32"),
        ((2, 8), torch.float32, (0,), {}, "constant"),
        ((2, 2), torch.float32, (3,), {}, "constant"),
        ((2, 8), torch.float32, (True,), {}, "constant"),
        ((2, 8), torch.float32, (2, 0), {}, "dim"),
        ((2, 8), torch.float32, (2, 3), {}, "dim"),
        ((2, 8), torch.float32, (2, True), {}, "dim"),
        ((2, 8), torch.float32, (2, -1, False), {}, "largest"),
        ((2, 8), torch.float32, (2,), {"sorted": False}, "sorted"),
        ((2, 8), torch.bfloat16, (1,), {}, "FP16 or FP32"),
        ((2, 8), torch.float64, (1,), {}, "FP16 or FP32"),
        ((2, 8), torch.int32, (1,), {}, "FP16 or FP32"),
    ],
)
def test_topk_unsupported_metadata(shape, dtype, args, kwargs, reason) -> None:
    node = _topk_node(shape, dtype, args, kwargs)
    spec = TosaSpecification.create_from_string("TOSA-1.0+FP+INT+bf16")
    reporter = WhyNoPartitionReporter()
    assert not TopKSupported(spec, reporter).is_node_supported({}, node)
    assert reason in reporter.get_table_report()


def test_topk_rejects_runtime_k() -> None:
    node = _topk_node()
    with node.graph.inserting_before(node):
        k = node.graph.placeholder("k")
    node.args = (node.args[0], k)
    config, reason = get_static_topk_config(
        node, TosaSpecification.create_from_string("TOSA-1.0+FP+INT")
    )
    assert config is None
    assert reason is not None and "constant" in reason


@pytest.mark.parametrize("index", [-2, -1], ids=["values", "indices"])
def test_topk_rejects_negative_tuple_indices(index) -> None:
    topk = _topk_node()
    extraction = topk.graph.call_function(operator.getitem, (topk, index))
    topk.graph.output(extraction)
    spec = TosaSpecification.create_from_string("TOSA-1.0+FP+INT")
    reporter = WhyNoPartitionReporter()
    assert not TopKSupported(spec, reporter).is_node_supported({}, topk)
    assert "canonical" in reporter.get_table_report()


@pytest.mark.parametrize("dim", [-1, 1])
def test_topk_keyword_arguments(dim) -> None:
    node = _topk_node(args=(), kwargs={"k": 4, "dim": dim})
    config, reason = get_static_topk_config(
        node, TosaSpecification.create_from_string("TOSA-1.0+FP+INT")
    )
    assert config is not None and config.k == 4
    assert reason is None


def test_int64_operand_check_skips_symbolic_inputs() -> None:
    graph = torch.fx.Graph()
    x = _placeholder(graph, "x", (8,), torch.int32)
    size = graph.placeholder("size")
    size.meta["val"] = ShapeEnv().create_unbacked_symint()
    node = graph.call_function(exir_ops.edge.aten.view_copy.default, (x, [size, -1]))

    assert _can_handle_int64_operands(node)


@pytest.mark.parametrize(
    ("dtypes", "supported"),
    (
        ((torch.int64, torch.int64), True),
        ((torch.int64, torch.int32), True),
        ((torch.int64, torch.bool), True),
        ((torch.int64, torch.int16), True),
        ((torch.int64, torch.int8), True),
        ((torch.int64, torch.uint8), False),
        ((torch.int8, torch.int32), True),
    ),
)
def test_int64_operand_check_widths(dtypes, supported) -> None:
    graph = torch.fx.Graph()
    x = _placeholder(graph, "x", (4,), dtypes[0])
    y = _placeholder(graph, "y", (4,), dtypes[1])
    node = graph.call_function(exir_ops.edge.aten.bitwise_or.Tensor, (x, y))
    node.meta["val"] = _fake_tensor((4,), torch.promote_types(*dtypes))

    assert _can_handle_int64_operands(node) == supported


@pytest.mark.parametrize(
    ("target", "dtype", "supported"),
    (
        (exir_ops.edge.aten.bitwise_or.Tensor, torch.int8, True),
        (exir_ops.edge.aten.add.Tensor, torch.int8, False),
        (exir_ops.edge.aten.add.Tensor, torch.int32, True),
    ),
)
def test_int64_operand_check_zero_dim(target, dtype, supported) -> None:
    graph = torch.fx.Graph()
    x = _placeholder(graph, "x", (4,), dtype)
    y = _placeholder(graph, "y", (), torch.int64)
    node = graph.call_function(target, (x, y))
    node.meta["val"] = _fake_tensor((4,), dtype)

    assert _can_handle_int64_operands(node) == supported


@pytest.mark.parametrize("boundary", ["input", "output", "internal"])
def test_tosa_symbolic_scalar_boundaries(boundary, caplog) -> None:
    class Reshape(torch.nn.Module):
        def forward(self, x):
            result = x.reshape(x.shape[0], -1).relu()
            return (result, x.shape[0]) if boundary == "output" else result

    program = to_edge(
        torch.export.export(
            Reshape(),
            (torch.randn(2, 2, 3),),
            dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=4)},),
        )
    ).exported_program()
    sym_size = program.graph.find_nodes(
        op="call_function", target=torch.ops.aten.sym_size.int
    )[0]
    checks = (
        [OpSupports.decline_if_node_in_names({sym_size.name})]
        if boundary == "input"
        else []
    )
    partitioner = TOSAPartitioner(
        TosaCompileSpec("TOSA-1.1+FP+shape"), additional_checks=checks
    )
    with caplog.at_level("INFO"):
        result = partitioner.partition(program)

    assert bool(result.partition_tags) is (boundary == "internal")
    if boundary != "internal":
        assert "Partition has unsupported scalar" in caplog.text


@pytest.mark.parametrize(
    (
        "producer_target",
        "producer_quantized",
        "zp",
        "activation_target",
        "activation_args",
        "quantize_output",
        "extra_activation_user",
        "expected_producer",
        "expected_activation",
    ),
    (
        (
            exir_ops.edge.aten.convolution.default,
            True,
            -128,
            exir_ops.edge.aten.relu.default,
            (),
            True,
            False,
            True,
            True,
        ),
        (
            exir_ops.edge.aten.convolution.default,
            True,
            -3,
            exir_ops.edge.aten.relu.default,
            (),
            True,
            False,
            True,
            True,
        ),
        (
            exir_ops.edge.aten.linear.default,
            True,
            -3,
            exir_ops.edge.aten.hardtanh.default,
            (0.0, 6.0),
            True,
            False,
            True,
            True,
        ),
        (
            exir_ops.edge.aten.convolution.default,
            False,
            -3,
            exir_ops.edge.aten.relu.default,
            (),
            True,
            False,
            False,
            False,
        ),
        (
            exir_ops.edge.aten.linear.default,
            True,
            -3,
            exir_ops.edge.aten.relu.default,
            (),
            False,
            False,
            False,
            False,
        ),
        (
            exir_ops.edge.aten.convolution.default,
            True,
            -3,
            exir_ops.edge.aten.relu.default,
            (),
            True,
            True,
            False,
            False,
        ),
    ),
)
def test_check_proper_quantization_conv_activation_pair(
    producer_target,
    producer_quantized: bool,
    zp: int,
    activation_target,
    activation_args: tuple,
    quantize_output: bool,
    extra_activation_user: bool,
    expected_producer: bool,
    expected_activation: bool,
) -> None:
    shape = (
        (2, 4) if producer_target == exir_ops.edge.aten.linear.default else (1, 4, 8, 8)
    )
    w_shape = (
        (4, 4) if producer_target == exir_ops.edge.aten.linear.default else (4, 4, 1, 1)
    )
    graph = torch.fx.Graph()
    if producer_quantized:
        x_int = _placeholder(graph, "x_int", shape, torch.int8)
        w_int = _placeholder(graph, "w_int", w_shape, torch.int8)
        x = graph.call_function(
            exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            (x_int, 0.1, 0, -128, 127, torch.int8),
        )
        x.meta["val"] = _fake_tensor(shape)
        w = graph.call_function(
            exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            (w_int, 0.1, 0, -128, 127, torch.int8),
        )
        w.meta["val"] = _fake_tensor(w_shape)
    else:
        x = _placeholder(graph, "x", shape)
        w = _placeholder(graph, "w", w_shape)

    producer = graph.call_function(producer_target, (x, w))
    producer.meta["val"] = _fake_tensor(shape)
    activation = graph.call_function(activation_target, (producer, *activation_args))
    activation.meta["val"] = _fake_tensor(shape)
    if quantize_output:
        quant = graph.call_function(
            exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            (activation, 0.1, zp, -128, 127, torch.int8),
        )
        quant.meta["val"] = _fake_tensor(shape, torch.int8)
    else:
        neg = graph.call_function(exir_ops.edge.aten.neg.default, (activation,))
        neg.meta["val"] = _fake_tensor(shape)

    if extra_activation_user:
        extra = graph.call_function(exir_ops.edge.aten.neg.default, (activation,))
        extra.meta["val"] = _fake_tensor(shape)

    checker = CheckProperQuantization(WhyNoPartitionReporter())
    assert checker.is_node_supported({}, producer) is expected_producer
    assert checker.is_node_supported({}, activation) is expected_activation
