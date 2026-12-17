# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import operator

import pytest
import torch

from executorch.backends.arm._passes.arm_pass_manager import ArmPassManager
from executorch.backends.arm._passes.decompose_topk_pass import get_static_topk_config
from executorch.backends.arm._passes.prepare_integer_clamp_pass import (
    PrepareIntegerClampPass,
)
from executorch.backends.arm.operator_support.ethos_u55_support import (
    EthosU55NotSupported,
)
from executorch.backends.arm.operator_support.index_tensor_support import (
    IndexTensorSupported,
)
from executorch.backends.arm.operator_support.topk_support import TopKSupported
from executorch.backends.arm.operator_support.tosa_supported_operators import (
    _can_handle_int64_operands,
    CheckFPComparisonInputs,
    CheckKnownUnsupportedTOSASemantics,
    MXFPSourceSupport,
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
    "bounds,expected", [((-2, 3), True), ((None, 3), False), ((-40000, 3), False)]
)
def test_u55_int32_clamp_requires_two_narrow_bounds(bounds, expected):
    graph = torch.fx.Graph()
    x = _placeholder(graph, "x", (4,), torch.int32)
    node = graph.call_function(exir_ops.edge.aten.clamp.default, (x, *bounds))
    node.meta["val"] = x.meta["val"]
    checker = EthosU55NotSupported(
        WhyNoPartitionReporter(),
        TosaSpecification.create_from_string("TOSA-1.0+INT+u55"),
    )
    assert checker.is_node_supported({}, node) == expected


@pytest.mark.parametrize(
    "dtype,low,high,removed",
    [
        (torch.int32, -2147483648, 2147483647, True),
        (torch.uint8, -1, 255, False),
        (torch.int32, torch.tensor(-2147483649), torch.tensor(2147483647), False),
        (torch.int32, torch.tensor(-2147483648), torch.tensor(2147483648), False),
    ],
)
def test_remove_identity_integer_clamp(dtype, low, high, removed):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.clamp(x, low, high)

    inputs = (torch.tensor([0, 1, 5], dtype=dtype),)
    expected = Model()(*inputs)
    ep = torch.export.export(Model(), inputs)
    PrepareIntegerClampPass(ep)(ep.graph_module)
    assert torch.equal(ep.module()(*inputs), expected)
    clamps = ep.graph.find_nodes(
        op="call_function", target=torch.ops.aten.clamp.default
    )
    clamps += ep.graph.find_nodes(
        op="call_function", target=torch.ops.aten.clamp.Tensor
    )
    assert bool(clamps) is not removed


@pytest.mark.parametrize("view", [False, True])
def test_identity_integer_clamp_output_does_not_alias_input(view):
    class Model(torch.nn.Module):
        def forward(self, x):
            y = torch.clamp(x, -128, 127)
            return y.view(2, 2) if view else y

    x = torch.zeros(4, dtype=torch.int8)
    ep = torch.export.export(Model(), (x,))
    PrepareIntegerClampPass(ep)(ep.graph_module)
    ep.module()(x).fill_(1)
    assert torch.equal(x, torch.zeros_like(x))


@pytest.mark.parametrize("mutation", ["bound", "output", "branch"])
def test_identity_integer_clamp_preserves_mutation(mutation):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("low", torch.tensor(-128, dtype=torch.int8))

        def forward(self, x, pred):
            y = torch.clamp(x, min=self.low)
            if mutation == "bound":
                self.low.add_(1)
            elif mutation == "output":
                y.add_(1)
            else:
                y = torch.cond(
                    pred, lambda z: z.add_(1).sum(), lambda z: z.add_(2).sum(), (y,)
                )
            return y, x

    reference = Model()
    with torch.no_grad():
        ep = torch.export.export(
            Model(), (torch.tensor([-128, 5], dtype=torch.int8), torch.tensor(True))
        )
        ArmPassManager(
            TosaCompileSpec("TOSA-1.0+INT")
        ).transform_for_pre_decomposition_pipeline(ep)
        prepared = ep.module()
        for _ in range(2):
            x = torch.tensor([-128, 5], dtype=torch.int8)
            actual = prepared(x.clone(), torch.tensor(True))
            expected = reference(x.clone(), torch.tensor(True))
            for result, value in zip(actual, expected):
                assert torch.equal(result, value)


@pytest.mark.parametrize(
    "target",
    [
        exir_ops.edge.aten.abs.default,
        exir_ops.edge.aten.maximum.default,
        exir_ops.edge.aten.minimum.default,
    ],
)
def test_u55_raw_int32_comparison_stays_portable(target):
    graph = torch.fx.Graph()
    x = _placeholder(graph, "x", (4,), torch.int32)
    node = graph.call_function(
        target, (x,) if target == exir_ops.edge.aten.abs.default else (x, x)
    )
    node.meta["val"] = x.meta["val"]
    checker = EthosU55NotSupported(
        WhyNoPartitionReporter(),
        TosaSpecification.create_from_string("TOSA-1.0+INT+u55"),
    )
    assert not checker.is_node_supported({}, node)


@pytest.mark.parametrize(
    "target",
    [
        exir_ops.edge.aten.abs.default,
        exir_ops.edge.aten.maximum.default,
        exir_ops.edge.aten.minimum.default,
    ],
)
@pytest.mark.parametrize("dtype", [torch.int8, torch.int16])
@pytest.mark.parametrize("mixed_user", [False, True])
def test_u55_quantized_comparison_is_legalized(target, dtype, mixed_user):
    graph = torch.fx.Graph()
    x = _placeholder(graph, "x", (4,), dtype)
    dq = graph.call_function(
        exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
        (x, 1.0, 0, -128, 127, dtype),
    )
    dq.meta["val"] = _fake_tensor((4,))
    node = graph.call_function(
        target, (dq,) if target == exir_ops.edge.aten.abs.default else (dq, dq)
    )
    node.meta["val"] = dq.meta["val"]
    graph.call_function(
        exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
        (node, 1.0, 0, -128, 127, dtype),
    )
    if mixed_user:
        graph.call_function(exir_ops.edge.aten.add.Tensor, (node, dq))
    checker = EthosU55NotSupported(
        WhyNoPartitionReporter(),
        TosaSpecification.create_from_string("TOSA-1.0+INT+u55"),
    )
    assert checker.is_node_supported({}, node) == (not mixed_user)


@pytest.mark.parametrize(
    "dynamic,expanded", [(False, False), (True, False), (False, True)]
)
def test_u55_tensor_clamp_requires_constant_bounds_and_same_shape(dynamic, expanded):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("low", torch.tensor([-2], dtype=torch.int32))
            self.register_buffer(
                "high",
                (
                    torch.tensor([3, 4], dtype=torch.int32)
                    if expanded
                    else torch.tensor([3], dtype=torch.int32)
                ),
            )

        def forward(self, x, low):
            return torch.clamp(x, low if dynamic else self.low, self.high)

    ep = torch.export.export(
        Model(),
        (torch.tensor([0], dtype=torch.int32), torch.tensor([-2], dtype=torch.int32)),
    )
    node = next(n for n in ep.graph.nodes if n.target == torch.ops.aten.clamp.Tensor)
    node.target = exir_ops.edge.aten.clamp.Tensor
    checker = EthosU55NotSupported(
        WhyNoPartitionReporter(),
        TosaSpecification.create_from_string("TOSA-1.0+INT+u55"),
        ep,
    )
    assert checker.is_node_supported({}, node) == (not dynamic and not expanded)


@pytest.mark.parametrize("layout", ["stride", "offset"])
def test_identity_clamp_preserves_layout_for_downstream_view(layout):
    class Model(torch.nn.Module):
        def forward(self, x):
            y = x[:2].expand(2, 2) if layout == "stride" else x[1:3]
            y = torch.clamp(y, -2147483648, 2147483647)
            return y.view(4) if layout == "stride" else y.as_strided((2,), (1,), 0)

    inputs = (torch.tensor([10, 20, 30, 40], dtype=torch.int32),)
    expected = Model()(*inputs)
    ep = torch.export.export(Model(), inputs)
    ArmPassManager(
        TosaCompileSpec("TOSA-1.0+INT")
    ).transform_for_pre_decomposition_pipeline(ep)
    assert torch.equal(ep.module()(*inputs), expected)


def test_identity_clamp_keeps_broadcast_output_shape():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer(
                "low", torch.full((2,), -2147483648, dtype=torch.int32)
            )

        def forward(self, x):
            return torch.clamp(x, min=self.low)

    ep = torch.export.export(Model(), (torch.tensor([5], dtype=torch.int32),))
    PrepareIntegerClampPass(ep)(ep.graph_module)
    assert any(n.target == torch.ops.aten.clamp.Tensor for n in ep.graph.nodes)


@pytest.mark.parametrize("constant", [True, False])
@pytest.mark.parametrize("low", [-2, 4294967294, 2147483648])
def test_integer_clamp_bounds_follow_only_constant_casts(constant, low):
    from executorch.backends.arm._passes.prepare_integer_clamp_pass import (
        integer_clamp_bounds,
    )

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("low", torch.tensor([low], dtype=torch.int64))
            self.register_buffer("high", torch.tensor([3], dtype=torch.int64))

        def forward(self, x, bound):
            return torch.clamp(
                x,
                (self.low if constant else bound).to(torch.int32),
                self.high.to(torch.int32),
            )

    ep = torch.export.export(
        Model(),
        (torch.tensor([0], dtype=torch.int32), torch.tensor([low], dtype=torch.int64)),
    )
    node = next(n for n in ep.graph.nodes if n.target == torch.ops.aten.clamp.Tensor)
    for cast in ep.graph.nodes:
        if cast.target == torch.ops.aten.to.dtype:
            dtype = cast.args[1]
            cast.target = exir_ops.edge.dim_order_ops._to_dim_order_copy.default
            cast.args = (cast.args[0],)
            cast.kwargs = {"dtype": dtype}
    bounds = integer_clamp_bounds(ep, node)
    if constant:
        assert bounds is not None
        assert bounds[0].item() == torch.tensor(low).to(torch.int32).item()
        node.target = exir_ops.edge.aten.clamp.Tensor
        checker = EthosU55NotSupported(
            WhyNoPartitionReporter(),
            TosaSpecification.create_from_string("TOSA-1.0+INT+u55"),
            ep,
        )
        assert checker.is_node_supported({}, node) == (low != 2147483648)
    else:
        assert bounds is None


def test_integer_clamp_proof_survives_fake_capability_parameters():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("low", torch.tensor([-2], dtype=torch.int32))
            self.register_buffer("high", torch.tensor([3], dtype=torch.int32))

        def forward(self, x):
            return torch.clamp(x, self.low, self.high)

    ep = torch.export.export(Model(), (torch.tensor([0], dtype=torch.int32),))
    PrepareIntegerClampPass(ep)(ep.graph_module)
    node = next(n for n in ep.graph.nodes if n.target == torch.ops.aten.clamp.Tensor)
    assert node.meta["custom"]["arm_int16_clamp_bounds"]
    for name, value in ep.state_dict.items():
        ep.state_dict[name] = _fake_tensor(tuple(value.shape), value.dtype)
    node.target = exir_ops.edge.aten.clamp.Tensor
    checker = EthosU55NotSupported(
        WhyNoPartitionReporter(),
        TosaSpecification.create_from_string("TOSA-1.0+INT+u55"),
        ep,
    )
    assert checker.is_node_supported({}, node)
    del node.meta["custom"]["arm_int16_clamp_bounds"]
    assert not checker.is_node_supported({}, node)


def test_integer_clamp_does_not_certify_mutable_buffer():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("low", torch.tensor([-2], dtype=torch.int32))
            self.register_buffer("high", torch.tensor([3], dtype=torch.int32))

        def forward(self, x):
            self.low.add_(1)
            return torch.clamp(x, self.low, self.high)

    ep = torch.export.export(
        Model(), (torch.tensor([0], dtype=torch.int32),)
    ).run_decompositions({})
    PrepareIntegerClampPass(ep)(ep.graph_module)
    assert not any(
        n.meta.get("custom", {}).get("arm_int16_clamp_bounds") for n in ep.graph.nodes
    )


@pytest.mark.parametrize(
    "dtype,low,high", [(torch.int8, -128, 127), (torch.int32, -2, 3)]
)
def test_integer_clamp_preserves_promoted_output_dtype(dtype, low, high):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("low", torch.tensor([low], dtype=torch.int64))
            self.register_buffer("high", torch.tensor([high], dtype=torch.int64))

        def forward(self, x):
            return torch.clamp(x, self.low, self.high)

    ep = torch.export.export(Model(), (torch.tensor([0, 1], dtype=dtype),))
    PrepareIntegerClampPass(ep)(ep.graph_module)
    nodes = [n for n in ep.graph.nodes if n.target == torch.ops.aten.clamp.Tensor]
    assert len(nodes) == 1
    node = nodes[0]
    assert node.meta["val"].dtype == torch.int64
    assert not node.meta.get("custom", {}).get("arm_int16_clamp_bounds")
    node.target = exir_ops.edge.aten.clamp.Tensor
    checker = EthosU55NotSupported(
        WhyNoPartitionReporter(),
        TosaSpecification.create_from_string("TOSA-1.0+INT+u55"),
        ep,
    )
    assert not checker.is_node_supported({}, node)


@pytest.mark.parametrize("bound_dtype", [torch.int8, torch.int16])
def test_integer_clamp_narrow_bounds_do_not_wrap_input_limits(bound_dtype):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("low", torch.tensor([-2], dtype=bound_dtype))
            self.register_buffer("high", torch.tensor([3], dtype=bound_dtype))

        def forward(self, x):
            return torch.clamp(x, self.low, self.high)

    inputs = (torch.tensor([-100, 100], dtype=torch.int32),)
    ep = torch.export.export(Model(), inputs)
    expected = ep.module()(*inputs)
    PrepareIntegerClampPass(ep)(ep.graph_module)
    assert torch.equal(ep.module()(*inputs), expected)
    assert any(n.target == torch.ops.aten.clamp.Tensor for n in ep.graph.nodes)


@pytest.mark.parametrize(
    "extensions,linear_supported,conv_supported",
    [
        ("+mxfp", False, False),
        ("+mx_common+mx_fp4e2m1fn+matmul_t", True, True),
        ("+mx_common+mx_fp4e2m1fn", False, True),
        ("+mx_common+matmul_t", False, False),
    ],
)
@pytest.mark.parametrize("convolution", [False, True])
def test_mxfp_source_support_requires_composite_extensions(
    extensions, linear_supported, conv_supported, convolution
):
    class Weights(torch.nn.Module):
        def __init__(self):
            super().__init__()
            prefix = (8, 1, 1) if convolution else (1, 8)
            self.register_buffer("payload", torch.zeros(*prefix, 16, dtype=torch.uint8))
            self.register_buffer(
                "scales", torch.ones(*prefix, 1).to(torch.float8_e8m0fnu)
            )

        def forward(self, x):
            return x, self.payload, self.scales

    shape = (1, 32, 2, 2) if convolution else (2, 32)
    ep = torch.export.export(Weights(), (torch.empty(shape),), strict=False)
    graph = ep.graph_module.graph
    payload, scales, activation = graph.find_nodes(op="placeholder")
    target = (
        exir_ops.edge.tosa_mxfp.conv2d.default
        if convolution
        else exir_ops.edge.tosa_mxfp.linear.default
    )
    args = (activation, payload, scales, None)
    if convolution:
        args += ([1, 1], [0, 0], [1, 1], 1)
    with graph.inserting_before(graph.output_node()):
        node = graph.call_function(target, (*args, 32, "f4e2m1"))
    spec = TosaSpecification.create_from_string("TOSA-1.1+FP" + extensions)
    check = MXFPSourceSupport(spec, ep, WhyNoPartitionReporter())
    supported = conv_supported if convolution else linear_supported
    assert check.is_node_supported({}, node) == supported
    if supported:
        node.args = (*args, 64, "f4e2m1")
        assert not check.is_node_supported({}, node)
