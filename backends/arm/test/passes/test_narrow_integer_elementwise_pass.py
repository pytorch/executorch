# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from executorch.backends.arm._passes.narrow_integer_elementwise_pass import (
    NarrowIntegerElementwisePass,
)
from executorch.backends.arm._passes.tosa_lowering_utils import (
    compute_multiplier_and_shift,
    create_rescale_node,
    rescale_parameters,
)
from executorch.backends.arm.tosa.specification import (
    TosaLoweringContext,
    TosaSpecification,
)
from executorch.exir.dialects._ops import ops
from torch.fx import Graph, GraphModule

TOSA = ops.backend.tosa


class _Add(torch.nn.Module):
    def forward(self, x, y):
        return x + y


def _graph(target, output_dtype=torch.int8):
    graph = Graph()
    x = graph.placeholder("x")
    y = graph.placeholder("y")
    x.meta["val"] = y.meta["val"] = torch.empty(4, dtype=torch.int32)
    args = (x,) if target == TOSA.ABS.default else (x, y)
    node = graph.call_function(target, args)
    node.meta["val"] = torch.empty(4, dtype=torch.int32)
    rescale = create_rescale_node(
        graph, (node, output_dtype, [0.37], 0, 0), from_node=node
    )
    rescale.meta["val"] = torch.empty(4, dtype=output_dtype)
    graph.output(rescale)
    gm = GraphModule({}, graph)
    program = torch.export.export(_Add(), (torch.ones(4), torch.ones(4)))
    fake_mode = next(iter(program.graph.nodes)).meta["val"].fake_mode
    for n in gm.graph.nodes:
        if "val" in n.meta:
            n.meta["val"] = fake_mode.from_tensor(n.meta["val"])
    program._graph_module = gm
    gm.test_program = program
    return gm


@pytest.mark.parametrize("target", [TOSA.MAXIMUM.default, TOSA.MINIMUM.default])
@pytest.mark.parametrize("dtype", [torch.int8, torch.int16])
def test_move_unchanged_output_rescale_to_both_branches(target, dtype):
    """Move unchanged output rescale to both branches."""
    gm = _graph(target, dtype)
    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.0+INT+int16+u55")
    ):
        result = NarrowIntegerElementwisePass(gm.test_program).call(gm)
    result.graph_module.graph.lint()
    branches = [
        n
        for n in gm.graph.nodes
        if n.target == TOSA.RESCALE.default
        and n.args[1] == compute_multiplier_and_shift([0.37])[0]
    ]
    assert len(branches) == 2
    assert all(n.kwargs["dtype"] == dtype and n.args[3:] == (0, 0) for n in branches)
    compares = [n for n in gm.graph.nodes if n.target == target]
    assert len(compares) == 1
    assert compares[0].meta["val"].dtype == torch.int32
    assert all(n.args[0].meta["val"].dtype == dtype for n in compares[0].args)


def test_unhandled_u55_int32_comparison_fails_clearly():
    """Unhandled u55 int32 comparison fails clearly."""
    gm = _graph(TOSA.MAXIMUM.default, torch.int32)
    with TosaLoweringContext(TosaSpecification.create_from_string("TOSA-1.0+INT+u55")):
        with pytest.raises(RuntimeError, match="U55"):
            NarrowIntegerElementwisePass(gm.test_program).call(gm)


@pytest.mark.parametrize(
    "target", [TOSA.MAXIMUM.default, TOSA.MINIMUM.default, TOSA.ABS.default]
)
@pytest.mark.parametrize("dtype", [torch.int8, torch.int16, torch.int32])
def test_u85_keeps_native_int32_comparison(target, dtype):
    """U85 supports native INT32 comparisons without extra rescales."""
    gm = _graph(target, dtype)
    if target == TOSA.ABS.default:
        _center_abs_input(gm)
    with TosaLoweringContext(TosaSpecification.create_from_string("TOSA-1.0+INT")):
        assert not NarrowIntegerElementwisePass(gm.test_program).call(gm).modified


def _evaluate(gm, x, y):
    from executorch.backends.arm._passes.arm_pass_utils import get_param_tensor

    values = {}
    for n in gm.graph.nodes:
        if n.op == "placeholder":
            if n.name in ("x", "y"):
                values[n] = x if n.name == "x" else y
            else:
                values[n] = get_param_tensor(gm.test_program, n)
        elif n.op == "call_function":
            args = tuple(
                values.get(a, a) if isinstance(a, torch.fx.Node) else a for a in n.args
            )
            if n.target == TOSA.RESCALE.default:
                value = args[0]
                scale, izp, ozp, dtype = rescale_parameters(n)
                info = torch.iinfo(dtype)
                values[n] = (
                    (torch.floor((value.double() - izp) * scale[0] + 0.5) + ozp)
                    .clamp(info.min, info.max)
                    .to(dtype)
                )
            elif n.target == TOSA.CAST.default:
                values[n] = args[0].to(args[1])
            elif n.target == TOSA.NEGATE.default:
                values[n] = -args[0]
            else:
                values[n] = {
                    TOSA.SUB.default: torch.sub,
                    TOSA.ABS.default: torch.abs,
                    TOSA.MAXIMUM.default: torch.maximum,
                    TOSA.MINIMUM.default: torch.minimum,
                }[n.target](*args)
        elif n.op == "output":
            return torch.fx.node.map_arg(n.args[0], lambda value: values[value])


def _center_abs_input(gm, dtype=torch.int16):
    x = next(n for n in gm.graph.nodes if n.name == "x")
    absolute = next(n for n in gm.graph.nodes if n.target == TOSA.ABS.default)
    x.meta["val"] = x.meta["val"].to(dtype=dtype)
    with gm.graph.inserting_before(absolute):
        rescale = create_rescale_node(
            gm.graph, (x, torch.int32, [1.0], 0, 0), from_node=x
        )
        rescale.meta["val"] = x.meta["val"].to(dtype=torch.int32)
    absolute.replace_input_with(x, rescale)


def test_abs_preserves_all_int16_codes_with_original_output_rounding():
    """Abs preserves all int16 codes with original output rounding."""
    gm = _graph(TOSA.ABS.default, torch.int16)
    _center_abs_input(gm)
    x = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16)
    expected = _evaluate(gm, x, x)
    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.0+INT+int16+u55")
    ):
        NarrowIntegerElementwisePass(gm.test_program).call(gm)
    assert torch.equal(_evaluate(gm, x, x), expected)
    assert not any(n.target == TOSA.ABS.default for n in gm.graph.nodes)
    gm.graph.lint()


@pytest.mark.parametrize("branched", [False, True])
def test_abs_int8_without_output_rescale_uses_cast_barrier(branched):
    """Abs int8 without output rescale uses cast barrier."""
    gm = _graph(TOSA.ABS.default, torch.int32)
    _center_abs_input(gm, torch.int8)
    if branched:
        output = next(n for n in gm.graph.nodes if n.op == "output")
        absolute = next(n for n in gm.graph.nodes if n.target == TOSA.ABS.default)
        with gm.graph.inserting_before(output):
            rescale = create_rescale_node(
                gm.graph, (absolute, torch.int8, [0.73], 0, 0), from_node=absolute
            )
        output.args = ((output.args[0], rescale),)
    x = torch.arange(-128, 128, dtype=torch.int8)
    expected = _evaluate(gm, x, x)
    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.0+INT+int16+u55")
    ):
        NarrowIntegerElementwisePass(gm.test_program).call(gm)
    torch.testing.assert_close(_evaluate(gm, x, x), expected, rtol=0, atol=0)
    assert any(n.target == TOSA.CAST.default for n in gm.graph.nodes)


@pytest.mark.parametrize("target", [TOSA.MAXIMUM.default, TOSA.MINIMUM.default])
def test_comparison_keeps_saturation_and_rounding(target):
    """Comparison keeps saturation and rounding."""
    gm = _graph(target, torch.int8)
    x = torch.tensor([-2147483648, -1001, -1, 0, 1, 1001, 2147483647])
    y = x.flip(0)
    expected = _evaluate(gm, x, y)
    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.0+INT+int16+u55")
    ):
        NarrowIntegerElementwisePass(gm.test_program).call(gm)
    assert torch.equal(_evaluate(gm, x, y), expected)


def test_rescale_metadata_preserves_broadcast_branch_shape():
    """Rescale metadata preserves broadcast branch shape."""
    gm = _graph(TOSA.MAXIMUM.default)
    y = next(n for n in gm.graph.nodes if n.name == "y")
    y.meta["val"] = y.meta["val"].new_empty((1,))
    with TosaLoweringContext(TosaSpecification.create_from_string("TOSA-1.0+INT+u55")):
        NarrowIntegerElementwisePass(gm.test_program).call(gm)
    branches = [
        n
        for n in gm.graph.nodes
        if n.target == TOSA.RESCALE.default
        and n.args[1] == compute_multiplier_and_shift([0.37])[0]
    ]
    assert {tuple(int(d) for d in n.meta["val"].shape) for n in branches} == {
        (4,),
        (1,),
    }


@pytest.mark.parametrize(
    "low_value,high_value",
    [
        (-123, 456),
        (456, -123),
        (torch.tensor([-1, 0, 1, 2]), torch.tensor([[3], [4]])),
        (torch.tensor([[-4], [4]]), torch.tensor([3, 2, 1, 0])),
        (torch.full((1, 2, 1), -10), torch.full((4,), 10)),
        (torch.full((2, 4), 10), torch.full((1, 1, 2, 4), -10)),
    ],
)
@pytest.mark.parametrize(
    "bound_dtype", [torch.uint8, torch.int8, torch.int16, torch.int32]
)
def test_bounded_int32_clamp_uses_full_range_safe_rescale(
    low_value, high_value, bound_dtype
):
    """Bounded int32 clamp uses full range safe rescale."""
    gm = _graph(TOSA.MAXIMUM.default, torch.int32)
    graph = gm.graph
    maximum = next(n for n in graph.nodes if n.target == TOSA.MAXIMUM.default)
    source = maximum.args[0]
    for n in graph.nodes:
        if "val" in n.meta:
            n.meta["val"] = n.meta["val"].new_empty((1, 1, 2, 4))
    rewrite = NarrowIntegerElementwisePass(gm.test_program)
    low = rewrite._constant(
        maximum, torch.as_tensor(low_value).to(bound_dtype), bound_dtype
    )
    high = rewrite._constant(
        maximum, torch.as_tensor(high_value).to(bound_dtype), bound_dtype
    )
    if bound_dtype != torch.int32:
        low = rewrite._node(maximum, TOSA.CAST.default, (low, torch.int32), torch.int32)
        high = rewrite._node(
            maximum, TOSA.CAST.default, (high, torch.int32), torch.int32
        )
    maximum.args = (source, low)
    final = next(n for n in graph.nodes if n.target == TOSA.RESCALE.default)
    with graph.inserting_before(final):
        minimum = graph.call_function(TOSA.MINIMUM.default, (maximum, high))
        minimum.meta["val"] = maximum.meta["val"]
    final.replace_input_with(maximum, minimum)
    x = torch.tensor([-2147483648, -32769, -123, 0, 456, 32768, 2147483647, 1])
    x = x.reshape(1, 1, 2, 4)
    expected = _evaluate(gm, x, x)
    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.0+INT+int16+u55")
    ):
        rewrite.call(gm)
    assert torch.equal(_evaluate(gm, x, x), expected)
    saturate = [
        n
        for n in graph.nodes
        if n.target == TOSA.RESCALE.default and n.kwargs.get("scale32") is False
    ]
    assert len(saturate) == 1
    assert any(n.target == TOSA.CAST.default for n in graph.nodes)
    graph.lint()


@pytest.mark.parametrize("zero_point", [-128, 127])
def test_widening_rescale_centers_nonzero_zero_point_before_int32_input(zero_point):
    """Center narrow codes before a CAST barrier feeds an INT32 rescale."""
    gm = _graph(TOSA.MAXIMUM.default, torch.int8)
    graph = gm.graph
    first = next(n for n in graph.nodes if n.target == TOSA.RESCALE.default)
    first.args = (*first.args[:4], zero_point)
    output = next(n for n in graph.nodes if n.op == "output")
    with graph.inserting_before(output):
        widen = create_rescale_node(
            graph, (first, torch.int32, [0.73], zero_point, 0), from_node=first
        )
        widen.meta["val"] = first.meta["val"].to(dtype=torch.int32)
    output.args = (widen,)
    x = torch.arange(-512, 512, dtype=torch.int32)
    y = x.flip(0)
    expected = _evaluate(gm, x, y)
    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.0+INT+int16+u55")
    ):
        NarrowIntegerElementwisePass(gm.test_program).call(gm)
        # Exercise the actual dialect validation: INT32 RESCALE forbids a
        # nonzero input zero point, even if a numerical evaluator permits it.
        for n in graph.nodes:
            if n.target == TOSA.RESCALE.default:
                n.target(n.args[0].meta["val"], *n.args[1:], **n.kwargs)
    assert widen.args[3] == 0
    assert rescale_parameters(widen)[0] == pytest.approx([0.73])
    assert widen.args[0].target == TOSA.SUB.default
    assert torch.equal(_evaluate(gm, x, y), expected)
    graph.lint()


def test_chained_comparisons_keep_output_rescale():
    gm = _graph(TOSA.MAXIMUM.default)
    maximum = next(n for n in gm.graph.nodes if n.target == TOSA.MAXIMUM.default)
    rescale = next(n for n in gm.graph.nodes if n.target == TOSA.RESCALE.default)
    with gm.graph.inserting_before(rescale):
        minimum = gm.graph.call_function(
            TOSA.MINIMUM.default, (maximum, maximum.args[1])
        )
        minimum.meta["val"] = maximum.meta["val"]
    rescale.replace_input_with(maximum, minimum)
    x = torch.tensor([-2147483648, -17, 123, 2147483647], dtype=torch.int32)
    y = torch.tensor([3, -100, 20, -9], dtype=torch.int32)
    expected = _evaluate(gm, x, y)
    with TosaLoweringContext(TosaSpecification.create_from_string("TOSA-1.0+INT+u55")):
        NarrowIntegerElementwisePass(gm.test_program).call(gm)
    gm.graph.lint()
    assert torch.equal(_evaluate(gm, x, y), expected)
    assert not any(n.target == TOSA.CAST.default for n in gm.graph.nodes)


@pytest.mark.parametrize(
    "target",
    [
        ops.edge.aten.abs.default,
        ops.edge.aten.maximum.default,
        ops.edge.aten.minimum.default,
    ],
)
@pytest.mark.parametrize("dtype", [torch.int8, torch.int16])
def test_split_comparison_per_output_quantizer(target, dtype):
    from executorch.backends.arm._passes.fuse_duplicate_users_pass import (
        FuseDuplicateUsersPass,
    )
    from executorch.backends.arm._passes.narrow_integer_elementwise_pass import (
        SplitQuantizedComparisonsPass,
    )

    graph = Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty(4, dtype=dtype)
    dq = graph.call_function(
        ops.edge.quantized_decomposed.dequantize_per_tensor.default,
        (x, 0.25, 0, -128, 127, dtype),
    )
    dq.meta["val"] = torch.empty(4)
    node = graph.call_function(
        target, (dq,) if target == ops.edge.aten.abs.default else (dq, dq)
    )
    node.meta["val"] = torch.empty(4)
    outputs = []
    for scale, output_dtype in ((0.5, dtype), (0.25, torch.int8)):
        limits = torch.iinfo(output_dtype)
        zero_point = -3 if output_dtype == torch.int8 else 0
        q = graph.call_function(
            ops.edge.quantized_decomposed.quantize_per_tensor.default,
            (node, scale, zero_point, limits.min, limits.max, output_dtype),
        )
        q.meta["val"] = torch.empty(4, dtype=output_dtype)
        outputs.append(q)
    graph.output(tuple(outputs))
    gm = GraphModule({}, graph)
    result = SplitQuantizedComparisonsPass()(gm)
    assert result.modified
    assert outputs[0].args[0] is not outputs[1].args[0]
    assert all(len(q.args[0].users) == 1 for q in outputs)
    assert not FuseDuplicateUsersPass()(result.graph_module).modified


def test_branched_comparisons_keep_each_output_rescale():
    gm = _graph(TOSA.MAXIMUM.default)
    maximum = next(n for n in gm.graph.nodes if n.target == TOSA.MAXIMUM.default)
    first = next(n for n in gm.graph.nodes if n.target == TOSA.RESCALE.default)
    output = next(n for n in gm.graph.nodes if n.op == "output")
    with gm.graph.inserting_before(first):
        minimum = gm.graph.call_function(
            TOSA.MINIMUM.default, (maximum, maximum.args[1])
        )
        minimum.meta["val"] = maximum.meta["val"]
    first.replace_input_with(maximum, minimum)
    with gm.graph.inserting_before(output):
        second = create_rescale_node(
            gm.graph, (maximum, torch.int16, [0.73], 0, 0), from_node=maximum
        )
    output.args = ((first, second),)
    x = torch.tensor([-2147483648, -17, 123, 2147483647], dtype=torch.int32)
    y = torch.tensor([3, -100, 20, -9], dtype=torch.int32)
    expected = _evaluate(gm, x, y)
    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.0+INT+int16+u55")
    ):
        NarrowIntegerElementwisePass(gm.test_program).call(gm)
    gm.graph.lint()
    assert all(torch.equal(a, b) for a, b in zip(_evaluate(gm, x, y), expected))


@pytest.mark.parametrize("target", ["ethos-u55-256", "ethos-u85-256"])
@pytest.mark.parametrize("bounds", ["matching", "mismatched", "partial"])
def test_quantized_tensor_clamp_fanout_lowers(target, bounds, caplog):
    from executorch.backends.arm import EthosUCompileSpec, EthosUPartitioner
    from executorch.backends.arm.common.annotation_meta import ArmAnnotationInfo
    from executorch.exir import to_edge_transform_and_lower

    class Model(torch.nn.Module):
        def forward(self, x, low, high):
            dq = torch.ops.quantized_decomposed.dequantize_per_tensor
            x = dq(x, 0.25, 0, -128, 127, torch.int8)
            if bounds != "partial":
                low = dq(low, 0.25, 0, -128, 127, torch.int8)
            high = dq(
                high, 0.1 if bounds == "mismatched" else 0.25, 0, -128, 127, torch.int8
            )
            value = torch.clamp(x, low, high)
            return tuple(
                torch.ops.quantized_decomposed.quantize_per_tensor(
                    value, scale, zero_point, -128, 127, torch.int8
                )
                for scale, zero_point in ((0.5, -3), (0.25, 2))
            )

    inputs = (
        torch.tensor([-128, -2, 3, 127], dtype=torch.int8),
        torch.tensor([-5], dtype=torch.float32 if bounds == "partial" else torch.int8),
        torch.tensor([7], dtype=torch.int8),
    )
    program = torch.export.export(Model(), inputs)
    clamp = next(
        n for n in program.graph.nodes if n.target == torch.ops.aten.clamp.Tensor
    )
    clamp.meta.setdefault("custom", {})[ArmAnnotationInfo.CUSTOM_META_KEY] = (
        ArmAnnotationInfo(quantized=True)
    )
    with caplog.at_level("INFO"):
        edge = to_edge_transform_and_lower(
            program, partitioner=[EthosUPartitioner(EthosUCompileSpec(target))]
        )
    nodes = list(edge.exported_program().graph.nodes)
    assert sum(
        n.target == torch.ops.higher_order.executorch_call_delegate for n in nodes
    ) == int(bounds == "matching")
    assert any(n.target == ops.edge.aten.clamp.Tensor for n in nodes) == (
        bounds != "matching"
    )
    if bounds == "partial" and target == "ethos-u85-256":
        assert "Quantized tensor clamp requires" in caplog.text


@pytest.mark.parametrize("target", ["ethos-u55-128", "ethos-u85-128"])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8, torch.int16, torch.int32])
def test_int32_clamp_with_narrow_constant_bounds_lowers(target, dtype):
    """Lower INT32 clamps with constant bounds stored in each integer dtype."""
    from executorch.backends.arm import EthosUCompileSpec, EthosUPartitioner
    from executorch.exir import to_edge_transform_and_lower

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer(
                "low", torch.tensor(0 if dtype == torch.uint8 else -10, dtype=dtype)
            )
            self.register_buffer("high", torch.tensor(10, dtype=dtype))

        def forward(self, x):
            return torch.clamp(x, self.low, self.high)

    inputs = (
        torch.tensor(
            [-2147483648, -32769, -11, 0, 11, 32768, 2147483647], dtype=torch.int32
        ),
    )
    edge = to_edge_transform_and_lower(
        torch.export.export(Model(), inputs),
        partitioner=[EthosUPartitioner(EthosUCompileSpec(target))],
    )
    nodes = list(edge.exported_program().graph.nodes)
    assert (
        sum(n.target == torch.ops.higher_order.executorch_call_delegate for n in nodes)
        == 1
    )
    assert not any(n.target == ops.edge.aten.clamp.Tensor for n in nodes)
