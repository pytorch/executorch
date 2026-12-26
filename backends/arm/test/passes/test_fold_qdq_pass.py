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
from executorch.backends.arm.common.source_handles import SOURCE_HANDLES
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


@pytest.mark.parametrize("branch", ["single", "both_folded", "one_folded"])
def test_fold_qdq_source_handles(branch: str) -> None:
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    q = exir_ops.edge.quantized_decomposed.quantize_per_tensor.default
    dq = exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default
    params = (0.5, 0, -128, 127, torch.int8)
    shared = graph.call_function(dq, (x, *params))
    shared.meta[SOURCE_HANDLES] = (7,)
    outputs = []
    targets = [exir_ops.edge.aten.abs.default]
    if branch != "single":
        targets.append(exir_ops.edge.aten.neg.default)
    for index, target in enumerate(targets):
        op = graph.call_function(target, (shared,))
        op.meta[SOURCE_HANDLES] = (10 + index,)
        if index == 1 and branch == "one_folded":
            outputs.append(op)
            continue
        op.meta["custom"] = {
            ArmAnnotationInfo.CUSTOM_META_KEY: ArmAnnotationInfo(quantized=True)
        }
        quant = graph.call_function(q, (op, *params))
        quant.meta[SOURCE_HANDLES] = (20 + index,)
        outputs.append(quant)
    graph.output(tuple(outputs))
    with FakeTensorMode():
        x.meta["val"] = torch.empty(2, 3, dtype=torch.int8)
        for node in graph.nodes:
            if node.op == "call_function":
                dtype = torch.int8 if node.target == q else torch.float32
                node.meta["val"] = torch.empty(2, 3, dtype=dtype)

    result = FoldAndAnnotateQParamsPass()(torch.fx.GraphModule({}, graph))
    assert result is not None and result.modified
    rewritten = result.graph_module.graph
    rewritten.lint()
    nodes = {n.target: n for n in rewritten.nodes if n.op == "call_function"}
    assert q not in nodes
    if branch == "one_folded":
        assert nodes[dq].meta[SOURCE_HANDLES] == (7,)
        assert nodes[targets[0]].meta[SOURCE_HANDLES] == (10, 20)
        assert nodes[targets[1]].meta[SOURCE_HANDLES] == (11,)
        assert nodes[targets[1]].args[0] is nodes[dq]
    else:
        assert dq not in nodes
        for index, target in enumerate(targets):
            assert nodes[target].meta[SOURCE_HANDLES] == (7, 10 + index, 20 + index)
