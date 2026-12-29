# Copyright 2024-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Callable, ClassVar, Dict, Tuple

import pytest
import torch
from executorch.backends.arm._passes import FoldAndAnnotateQParamsPass
from executorch.backends.arm._passes.arm_pass import ArmPass
from executorch.backends.arm.common.annotation_meta import ArmAnnotationInfo
from executorch.backends.arm.constants import DEQUANT_PER_TENSOR_OP, QUANT_PER_TENSOR_OP
from executorch.backends.arm.test import common
from executorch.backends.arm.test.tester.test_pipeline import PassPipeline
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import PassResult
from torch._subclasses.fake_tensor import FakeTensorMode


input_t = Tuple[torch.Tensor, torch.Tensor]  # Input x, y


@pytest.mark.parametrize("dtype", (torch.int8, torch.int16))
def test_fold_qdq_corrects_full_like_factory_dtype(dtype):
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    full_like = graph.call_function(
        exir_ops.edge.aten.full_like.default,
        (source, 3.2),
        {"dtype": torch.float32},
    )
    limits = torch.iinfo(dtype)
    quantize = graph.call_function(
        exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
        (full_like, 0.1, 0, limits.min, limits.max, dtype),
    )
    graph.output(quantize)
    with FakeTensorMode():
        source.meta["val"] = torch.empty(2, 3)
        full_like.meta["val"] = torch.empty(2, 3)
        quantize.meta["val"] = torch.empty(2, 3, dtype=dtype)

    result = FoldAndAnnotateQParamsPass()(torch.fx.GraphModule({}, graph))

    assert result is not None
    result.graph_module.graph.lint()
    factory = result.graph_module.graph.find_nodes(
        op="call_function", target=exir_ops.edge.aten.full_like.default
    )[0]
    assert factory.kwargs["dtype"] == dtype
    assert factory.meta["val"].dtype == dtype
    assert factory.meta["output_qparams"][0].dtype == dtype
    assert not result.graph_module.graph.find_nodes(
        op="call_function",
        target=exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
    )


_MIXED_PROFILE_PARTIAL_BINARY_TENSOR_TARGETS = (
    exir_ops.edge.aten.add.Tensor,
    exir_ops.edge.aten.sub.Tensor,
    exir_ops.edge.aten.mul.Tensor,
    exir_ops.edge.aten.div.Tensor,
    exir_ops.edge.aten.minimum.default,
    exir_ops.edge.aten.maximum.default,
    exir_ops.edge.aten.mm.default,
    exir_ops.edge.aten.bmm.default,
    exir_ops.edge.aten.eq.Tensor,
    exir_ops.edge.aten.ge.Tensor,
    exir_ops.edge.aten.gt.Tensor,
    exir_ops.edge.aten.le.Tensor,
    exir_ops.edge.aten.lt.Tensor,
)


class SimpleQuantizeModel(torch.nn.Module):
    test_data: ClassVar[Dict[str, input_t]] = {
        "rand": (torch.rand(1, 1280, 7, 7), torch.rand(1, 1280, 7, 7)),
    }

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return x + torch.maximum((x + x), (y + y))


@common.parametrize("test_data", SimpleQuantizeModel.test_data)
def test_fold_and_annotate_q_params_tosa_INT(test_data: input_t) -> None:
    """Tests the FoldAndAnnotateQParamsPass which folds dq/q nodes into the node
    and stores the quantization parameters in meta.

    Check that the pass runs for add operation and that one q node and one dq
    node is removed from the representation.

    """
    module = SimpleQuantizeModel()
    pipeline = PassPipeline[input_t](
        module,
        test_data,
        quantize=True,
        ops_before_pass={
            "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_tensor_default": 7,
            "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_tensor_default": 6,
        },
        ops_after_pass={
            "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_tensor_default": 1,
            "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_tensor_default": 2,
        },
        pass_list=[FoldAndAnnotateQParamsPass],
    )
    pipeline.pop_stage(-1)  # Do not compare output
    pipeline.run()


@pytest.mark.parametrize(
    "binary_target",
    (exir_ops.edge.aten.add.Tensor, exir_ops.edge.aten.sub.Tensor),
)
def test_fold_qdq_preserves_default_partial_binary_qdq(
    binary_target: Callable[..., object],
) -> None:
    _check_fold_qdq_preserves_partial_binary_qdq(binary_target)


@pytest.mark.parametrize(
    "binary_target",
    _MIXED_PROFILE_PARTIAL_BINARY_TENSOR_TARGETS,
)
def test_fold_qdq_preserves_mixed_profile_partial_binary_tensor_qdq(
    binary_target: Callable[..., object],
) -> None:
    _check_fold_qdq_preserves_partial_binary_qdq(
        binary_target, preserve_partial_binary_tensor_qdq=True
    )


def test_fold_qdq_preserves_mixed_profile_partial_grid_sampler_qdq() -> None:
    _check_fold_qdq_preserves_partial_binary_qdq(
        exir_ops.edge.aten.grid_sampler_2d.default,
        preserve_partial_binary_tensor_qdq=True,
        extra_args=(0, 0, False),
    )


def test_fold_qdq_mixed_profile_allowlist_has_test_coverage() -> None:
    tested_targets = {
        *_MIXED_PROFILE_PARTIAL_BINARY_TENSOR_TARGETS,
        exir_ops.edge.aten.grid_sampler_2d.default,
    }

    assert tested_targets == set(
        FoldAndAnnotateQParamsPass._mixed_profile_partial_binary_qdq_targets  # noqa: SLF001
    )


def test_fold_qdq_folds_default_partial_mul_qdq() -> None:
    _, mul, _, _ = _partial_binary_qdq_graph(exir_ops.edge.aten.mul.Tensor)

    assert not FoldAndAnnotateQParamsPass()._has_partial_binary_tensor_qdq_inputs(  # noqa: SLF001
        mul, {0: object()}  # type: ignore[dict-item]
    )


def test_fold_qdq_erases_shared_input_dq_once(monkeypatch: pytest.MonkeyPatch) -> None:
    graph_module, add, _, _ = _partial_binary_qdq_graph(exir_ops.edge.aten.add.Tensor)
    shared_dq = add.args[0]
    assert isinstance(shared_dq, torch.fx.Node)
    add.update_arg(1, shared_dq)

    erase_calls: list[torch.fx.Node] = []
    erase_node = graph_module.graph.erase_node

    def record_erase(node: torch.fx.Node) -> None:
        erase_calls.append(node)
        erase_node(node)

    monkeypatch.setattr(graph_module.graph, "erase_node", record_erase)
    monkeypatch.setattr(
        ArmPass,
        "call",
        lambda self, module: PassResult(module, True),
    )

    FoldAndAnnotateQParamsPass()(graph_module)

    assert erase_calls.count(shared_dq) == 1


@pytest.mark.parametrize(
    "target",
    (
        exir_ops.edge.aten.index_select.default,
        exir_ops.edge.aten.gather.default,
    ),
)
def test_fold_qdq_does_not_treat_index_as_binary_operand(
    target: Callable[..., object],
) -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    index = graph.placeholder("index")
    node = graph.call_function(target, (x, 0, index))

    assert not FoldAndAnnotateQParamsPass(
        preserve_partial_binary_tensor_qdq=True
    )._has_partial_binary_tensor_qdq_inputs(  # noqa: SLF001
        node, {0: object()}  # type: ignore[dict-item]
    )


def test_fold_qdq_does_not_fold_a_qparam_tensor_as_quantized_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dynamic zero point is a Q argument, not the value being quantized."""
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    scale = graph.placeholder("scale")
    zero_point = graph.call_function(
        exir_ops.edge.aten.full.default,
        ((1,), 0),
        {"dtype": torch.int32},
    )
    q = graph.call_function(
        exir_ops.edge.quantized_decomposed.quantize_per_tensor.tensor,
        (x, scale, zero_point, -127, 127, torch.int8),
    )
    output = graph.call_function(
        exir_ops.edge.aten.view_copy.default,
        (q, (1,)),
    )
    graph.output(output)
    graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)

    # This unit test checks rewiring only; avoid requiring fake metadata for the
    # handcrafted graph when FoldAndAnnotateQParamsPass refreshes metadata.
    monkeypatch.setattr(
        ArmPass,
        "call",
        lambda self, module: PassResult(module, True),
    )

    FoldAndAnnotateQParamsPass()(graph_module)

    assert q in graph_module.graph.nodes
    assert output.args[0] is q
    assert zero_point.args == ((1,), 0)


def _check_fold_qdq_preserves_partial_binary_qdq(
    binary_target: Callable[..., object],
    preserve_partial_binary_tensor_qdq: bool = False,
    extra_args: tuple[int | bool, ...] = (),
) -> None:
    graph_module, add, _, y = _partial_binary_qdq_graph(binary_target, extra_args)
    x_dq = add.args[0]
    add_q = next(iter(add.users))

    FoldAndAnnotateQParamsPass(
        preserve_partial_binary_tensor_qdq=preserve_partial_binary_tensor_qdq
    )(graph_module)

    assert set(add.meta["input_qparams"]) == {0}
    assert set(add.meta["output_qparams"]) == {0}
    assert add.args == (x_dq, y, *extra_args)
    assert add_q in add.users


def _partial_binary_qdq_graph(
    binary_target: Callable[..., object],
    extra_args: tuple[int | bool, ...] = (),
) -> tuple[torch.fx.GraphModule, torch.fx.Node, torch.fx.Node, torch.fx.Node]:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    y = graph.placeholder("y")
    x_q = graph.call_function(
        exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
        (x, 0.5, 0, -128, 127, torch.int8),
    )
    x_dq = graph.call_function(
        exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
        (x_q, 0.5, 0, -128, 127, torch.int8),
    )
    add = graph.call_function(binary_target, (x_dq, y, *extra_args))
    add.meta["custom"] = {
        ArmAnnotationInfo.CUSTOM_META_KEY: ArmAnnotationInfo(quantized=True)
    }
    add_q = graph.call_function(
        exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
        (add, 0.5, 0, -128, 127, torch.int8),
    )
    out = graph.call_function(
        exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
        (add_q, 0.5, 0, -128, 127, torch.int8),
    )
    graph.output(out)
    graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)

    return graph_module, add, x_q, y


def _cat_qdq_graph(
    scale_a: float,
    scale_b: float | None,
    out_scales: tuple[float, ...] = (0.1,),
    *,
    share_b_user: bool = False,
) -> torch.fx.GraphModule:
    qmin, qmax, dtype = -32767, 32767, torch.int16
    g = torch.fx.Graph()
    quant_meta = {ArmAnnotationInfo.CUSTOM_META_KEY: ArmAnnotationInfo(quantized=True)}

    def qdq(src: torch.fx.Node, scale: float) -> tuple[torch.fx.Node, torch.fx.Node]:
        q = g.call_function(QUANT_PER_TENSOR_OP, (src, scale, 0, qmin, qmax, dtype))
        dq = g.call_function(DEQUANT_PER_TENSOR_OP, (q, scale, 0, qmin, qmax, dtype))
        return q, dq

    x, y = g.placeholder("x"), g.placeholder("y")
    _, x_dq = qdq(x, scale_a)
    if scale_b is None:
        y_in = y
    else:
        _, y_in = qdq(y, scale_b)

    cat = g.call_function(exir_ops.edge.aten.cat.default, ([x_dq, y_in], 1))
    cat.meta["custom"] = dict(quant_meta)
    outputs = [qdq(cat, s)[1] for s in out_scales] if out_scales else [cat]
    if share_b_user:
        assert scale_b is not None
        neg = g.call_function(exir_ops.edge.aten.neg.default, (y_in,))
        neg.meta["custom"] = dict(quant_meta)
        outputs.append(qdq(neg, scale_b)[1])
    g.output(outputs[0] if len(outputs) == 1 else tuple(outputs))

    with FakeTensorMode():
        for node in g.nodes:
            if node.op == "placeholder":
                dt = dtype if (node is y and scale_b is None) else torch.float32
                node.meta["val"] = torch.empty(1, 4, dtype=dt)
            elif node.op == "call_function":
                assert callable(node.target)
                args = [
                    (
                        a.meta["val"]
                        if isinstance(a, torch.fx.Node)
                        else (
                            [e.meta["val"] for e in a if isinstance(e, torch.fx.Node)]
                            if isinstance(a, list)
                            else a
                        )
                    )
                    for a in node.args
                ]
                node.meta["val"] = node.target(*args, **node.kwargs)
    return torch.fx.GraphModule(torch.nn.Module(), g)


def _cat_inputs(cat: torch.fx.Node) -> list[torch.fx.Node]:
    raw = cat.args[0]
    assert isinstance(raw, (list, tuple))
    nodes = [e for e in raw if isinstance(e, torch.fx.Node)]
    assert len(nodes) == len(raw)
    return nodes


def _arg0_node(node: torch.fx.Node) -> torch.fx.Node:
    arg = node.args[0]
    assert isinstance(arg, torch.fx.Node)
    return arg


def _run_fold_cat(
    gm: torch.fx.GraphModule,
) -> tuple[torch.fx.GraphModule, torch.fx.Node]:
    result = FoldAndAnnotateQParamsPass()(gm)
    assert result is not None
    out_gm = result.graph_module
    out_gm.graph.lint()
    cat = out_gm.graph.find_nodes(
        op="call_function", target=exir_ops.edge.aten.cat.default
    )[0]
    return out_gm, cat


def test_fold_qdq_cat_matching_scales_adds_no_rescale() -> None:
    out_gm, cat = _run_fold_cat(_cat_qdq_graph(0.1, 0.1, (0.1,)))
    assert all(
        a.target == QUANT_PER_TENSOR_OP and _arg0_node(a).op == "placeholder"
        for a in _cat_inputs(cat)
    )
    assert (
        len(out_gm.graph.find_nodes(op="call_function", target=DEQUANT_PER_TENSOR_OP))
        == 1
    )


def test_fold_qdq_cat_mismatched_input_scale_preserves_rescale_edge() -> None:
    _, cat = _run_fold_cat(_cat_qdq_graph(0.1, 0.25, (0.1,)))
    arg_a, arg_b = _cat_inputs(cat)
    assert _arg0_node(arg_a).op == "placeholder"
    assert arg_b.target == QUANT_PER_TENSOR_OP and arg_b.args[1] == pytest.approx(0.1)
    assert arg_b.meta["val"].dtype == torch.int16
    assert "input_qparams" not in arg_b.meta and "output_qparams" not in arg_b.meta
    arg_b_dq = _arg0_node(arg_b)
    assert arg_b_dq.target == DEQUANT_PER_TENSOR_OP
    assert arg_b_dq.args[1] == pytest.approx(0.25)


def test_fold_qdq_cat_mismatched_output_scale_inserts_single_post_cat_rescale() -> None:
    _, cat = _run_fold_cat(_cat_qdq_graph(0.1, 0.1, (0.2,)))
    assert all(_arg0_node(a).op == "placeholder" for a in _cat_inputs(cat))
    dq_out = next(iter(cat.users))
    assert dq_out.target == DEQUANT_PER_TENSOR_OP and dq_out.args[1] == pytest.approx(
        0.1
    )
    assert dq_out.meta["val"].dtype == torch.float32
    assert "input_qparams" not in dq_out.meta and "output_qparams" not in dq_out.meta
    post_q = next(iter(dq_out.users))
    assert post_q.target == QUANT_PER_TENSOR_OP and post_q.args[1] == pytest.approx(0.2)


def test_fold_qdq_cat_mismatched_shared_dq_preserves_other_consumer() -> None:
    out_gm, cat = _run_fold_cat(_cat_qdq_graph(0.1, 0.25, (0.1,), share_b_user=True))
    neg = out_gm.graph.find_nodes(
        op="call_function", target=exir_ops.edge.aten.neg.default
    )[0]
    cat_b_q = _cat_inputs(cat)[1]
    assert list(_arg0_node(cat_b_q).users) == [cat_b_q]
    assert _arg0_node(_arg0_node(neg)).op == "placeholder"


def test_fold_qdq_cat_multiple_output_q_users_with_differing_scales() -> None:
    _, cat = _run_fold_cat(_cat_qdq_graph(0.1, 0.25, (0.1, 0.2)))
    # Matching output Q (0.1) folds directly; differing output Q (0.2) keeps DQ(0.1) -> Q(0.2)
    dq_users = [u for u in cat.users if u.target == DEQUANT_PER_TENSOR_OP]
    assert len(dq_users) == 2
    assert any(
        next(iter(u.users)).target == QUANT_PER_TENSOR_OP
        and next(iter(u.users)).args[1] == pytest.approx(0.2)
        for u in dq_users
    )


def test_fold_qdq_cat_non_dq_input_skips_mismatched_rescale_path() -> None:
    gm = _cat_qdq_graph(0.1, None, (0.2,))
    cat = gm.graph.find_nodes(
        op="call_function", target=exir_ops.edge.aten.cat.default
    )[0]
    assert not FoldAndAnnotateQParamsPass()._fold_cat_with_mismatched_qparams(  # noqa: SLF001
        gm, cat
    )


def test_fold_qdq_cat_non_q_consumer_skips_mismatched_rescale_path() -> None:
    gm = _cat_qdq_graph(0.1, 0.25, ())
    cat = gm.graph.find_nodes(
        op="call_function", target=exir_ops.edge.aten.cat.default
    )[0]
    assert not FoldAndAnnotateQParamsPass()._fold_cat_with_mismatched_qparams(  # noqa: SLF001
        gm, cat
    )
