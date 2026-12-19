# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy

import pytest
import torch
from executorch.backends.arm._passes import AccumulateIndexPutPass
from executorch.backends.arm._passes.accumulate_index_put_pass import (
    can_decompose_accumulated_index_put,
    get_accumulated_index_put_buffer_bytes,
    MAX_ACCUMULATED_INDEX_PUT_BUFFER_BYTES,
)
from executorch.backends.arm._passes.normalize_index_put_none_indices_pass import (
    NormalizeIndexPutNoneIndicesPass,
)
from executorch.backends.arm._passes.quant_args import QuantArgs
from executorch.backends.arm.common.annotation_meta import ArmAnnotationInfo
from executorch.backends.arm.operator_support.index_put_support import IndexPutSupported
from executorch.backends.arm.tosa import TosaSpecification
from executorch.backends.arm.tosa.compile_spec import TosaCompileSpec
from executorch.backends.arm.tosa.partitioner import TOSAPartitioner
from executorch.exir import EdgeCompileConfig, to_edge, to_edge_transform_and_lower
from executorch.exir.backend.utils import WhyNoPartitionReporter
from executorch.exir.dialects._ops import ops as exir_ops


class IndexPut(torch.nn.Module):
    def __init__(self, accumulate=True, inplace=False):
        super().__init__()
        self.accumulate = accumulate
        self.inplace = inplace

    def forward(self, source, indices, values):
        if self.inplace:
            result = source.clone()
            return torch.ops.aten.index_put_.default(
                result, indices, values, self.accumulate
            )
        return torch.ops.aten.index_put.default(
            source, indices, values, self.accumulate
        )


cases = {
    "repeated": (
        torch.ones(4),
        (torch.tensor([1, 1, 3]),),
        torch.tensor([2.0, 3.0, -1.0]),
    ),
    "unique": (
        torch.ones(4),
        (torch.tensor([0, 1, 3]),),
        torch.tensor([2.0, 3.0, -1.0]),
    ),
    "two_indices": (
        torch.ones(3, 2),
        (torch.tensor([1, 1, 2]), torch.tensor([0, 0, 1])),
        torch.tensor([5.0, 10.0, 15.0]),
    ),
    "broadcast_indices": (
        torch.ones(3, 2),
        (torch.tensor([1]), torch.tensor([0, 0, 1])),
        torch.tensor([5.0, 10.0, 15.0]),
    ),
    "broadcast_values": (
        torch.ones(4, 2),
        (torch.tensor([1, 1, 1]),),
        torch.tensor(5.0),
    ),
    "cancellation": (
        torch.ones(2),
        (torch.tensor([0, 0, 0]),),
        torch.tensor([100.0, -100.0, 1.0]),
    ),
    "singleton": (torch.ones(4, 2), (torch.tensor([1]),), torch.tensor([2.0, 3.0])),
    "empty": (
        torch.ones(4, 2),
        (torch.tensor([], dtype=torch.int64),),
        torch.empty(0, 2),
    ),
    "none_indices": (
        torch.ones(2, 3, 4),
        (None, torch.tensor([1, 1])),
        torch.tensor(2.0),
    ),
    "none_contiguous_indices": (
        torch.ones(2, 3, 3, 2),
        (None, torch.tensor([1, 1]), torch.tensor([1, 1])),
        torch.arange(8.0).reshape(2, 2, 2),
    ),
    "none_separated_indices": (
        torch.ones(3, 2, 3, 2),
        (torch.tensor([1, 1]), None, torch.tensor([1, 1])),
        torch.arange(8.0).reshape(2, 2, 2),
    ),
    "none_rank2_indices": (
        torch.ones(2, 3),
        (None, torch.tensor([[1, 1], [2, 2]])),
        torch.arange(8.0).reshape(2, 2, 2),
    ),
}


@pytest.mark.parametrize("case", cases)
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.int32])
@pytest.mark.parametrize("edge", [False, True])
@pytest.mark.parametrize("accumulate", [False, True])
def test_accumulate_index_put(case, inplace, dtype, edge, accumulate):
    source, indices, values = cases[case]
    inputs = (source.to(dtype), indices, values.to(dtype))
    model = IndexPut(inplace=inplace, accumulate=accumulate)
    expected = model(*copy.deepcopy(inputs))
    exported = torch.export.export(model, inputs, strict=True)
    passes = [
        NormalizeIndexPutNoneIndicesPass(tfa_pass=not edge),
        AccumulateIndexPutPass(tfa_pass=not edge),
    ]
    if edge:
        manager = to_edge(
            exported,
            compile_config=EdgeCompileConfig(
                _check_ir_validity=False,
                preserve_ops=[torch.ops.aten.index_put.default],
            ),
        ).transform(passes)
        graph = manager.exported_program().module()
    else:
        graph = exported.module()
        for pass_ in passes:
            graph = pass_(graph).graph_module

    torch.testing.assert_close(graph(*copy.deepcopy(inputs)), expected)
    for node in graph.graph.nodes if accumulate else ():
        if node.target in (
            torch.ops.aten.index_put.default,
            torch.ops.aten.index_put_.default,
            exir_ops.edge.aten.index_put.default,
        ):
            assert len(node.args) < 4 or not node.args[3]
            num_updates = torch.broadcast_shapes(
                *(index.shape for index in indices if index is not None)
            ).numel()
            assert all(
                index.meta["val"].numel() == num_updates for index in node.args[1]
            )
            if num_updates > 1:
                assert node.args[0].meta["val"].shape[0] == num_updates


def test_non_accumulating_index_put_is_unchanged():
    inputs = cases["unique"]
    graph = torch.export.export(
        IndexPut(accumulate=False), inputs, strict=True
    ).module()
    expected_code = graph.code
    graph = NormalizeIndexPutNoneIndicesPass(tfa_pass=True)(graph).graph_module
    graph = AccumulateIndexPutPass(tfa_pass=True)(graph).graph_module
    assert graph.code == expected_code


@pytest.mark.parametrize(
    "count,supported", [(8, True), (9, True), (10000, True), (20000, False)]
)
@pytest.mark.parametrize("none_index", [False, True])
def test_accumulation_allocation_budget(count, supported, none_index):
    indices = (torch.zeros(count, dtype=torch.int64),)
    source = torch.ones(4)
    if none_index:
        source = torch.ones(2, 4)
        indices = (None, *indices)
    inputs = (source, indices, torch.tensor(1.0))
    model = IndexPut()
    graph = torch.export.export(model, inputs, strict=True).module()
    original_code = graph.code
    node = next(
        node
        for node in graph.graph.nodes
        if node.target == torch.ops.aten.index_put.default
    )
    checker = IndexPutSupported(
        TosaSpecification.create_from_string("TOSA-1.0+FP"), WhyNoPartitionReporter()
    )
    assert checker.is_node_tosa_supported(node, checker.tosa_spec) == supported
    for pass_ in (
        NormalizeIndexPutNoneIndicesPass(tfa_pass=True),
        AccumulateIndexPutPass(tfa_pass=True),
    ):
        graph = pass_(graph).graph_module
    if not supported:
        assert graph.code == original_code
    else:
        updates = [
            node
            for node in graph.graph.nodes
            if node.target == torch.ops.aten.index_put.default
        ]
        assert len(updates) == 1
        assert all(len(node.args) < 4 or not node.args[3] for node in updates)
    torch.testing.assert_close(graph(*inputs), model(*inputs))


@pytest.mark.parametrize("count", [2, 8, 9, 32, 10000])
def test_accumulation_has_one_scatter_and_reduction(count):
    inputs = (
        torch.ones(4, 2),
        (torch.zeros(count, dtype=torch.int64),),
        torch.ones(count, 2),
    )
    graph = torch.export.export(IndexPut(), inputs, strict=True).module()
    graph = AccumulateIndexPutPass(tfa_pass=True)(graph).graph_module
    targets = [node.target for node in graph.graph.nodes]
    assert targets.count(torch.ops.aten.index_put.default) == 1
    assert targets.count(torch.ops.aten.sum.dim_IntList) == 1
    assert torch.ops.aten.index.Tensor not in targets
    assert torch.ops.aten.slice_copy.Tensor not in targets
    assert len(list(graph.graph.nodes)) < 20
    torch.testing.assert_close(graph(*inputs), IndexPut()(*inputs))


@pytest.mark.parametrize("none_index", [False, True])
@pytest.mark.parametrize("over_limit", [False, True])
def test_accumulation_buffer_limit(none_index, over_limit):
    # Two updates reserve 24 FP32 buffers per source element and 160 index bytes.
    numel = (MAX_ACCUMULATED_INDEX_PUT_BUFFER_BYTES - 160) // 96 + int(over_limit)
    source = torch.ones(1, numel) if none_index else torch.ones(numel)
    indices = (torch.zeros(2, dtype=torch.int64),)
    if none_index:
        indices = (None, *indices)
    inputs = (source, indices, torch.tensor(1.0))
    graph = torch.export.export(IndexPut(), inputs, strict=True).module()
    original_code = graph.code
    node = next(
        node
        for node in graph.graph.nodes
        if node.target == torch.ops.aten.index_put.default
    )
    checker = IndexPutSupported(
        TosaSpecification.create_from_string("TOSA-1.0+FP"), WhyNoPartitionReporter()
    )
    assert checker.is_node_tosa_supported(node, checker.tosa_spec) == (not over_limit)
    for pass_ in (
        NormalizeIndexPutNoneIndicesPass(tfa_pass=True),
        AccumulateIndexPutPass(tfa_pass=True),
    ):
        graph = pass_(graph).graph_module
    if over_limit:
        assert graph.code == original_code
    else:
        assert any(
            node.target == torch.ops.aten.sum.dim_IntList for node in graph.graph.nodes
        )
    torch.testing.assert_close(graph(*inputs), IndexPut()(*inputs))


def test_accumulation_buffer_limit_partition_falls_back_to_cpu():
    numel = (MAX_ACCUMULATED_INDEX_PUT_BUFFER_BYTES - 160) // 96 + 1
    inputs = (
        torch.zeros(numel),
        (torch.zeros(2, dtype=torch.int32),),
        torch.ones(2),
    )
    model = IndexPut()
    edge = to_edge_transform_and_lower(
        torch.export.export(model, inputs, strict=True),
        partitioner=[TOSAPartitioner(TosaCompileSpec("TOSA-1.0+FP"))],
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    )
    graph = edge.exported_program().graph
    assert not any(
        node.target == torch.ops.higher_order.executorch_call_delegate
        for node in graph.nodes
    )
    assert any(
        node.target == exir_ops.edge.aten.index_put.default and node.args[3]
        for node in graph.nodes
    )
    torch.testing.assert_close(
        edge.exported_program().module()(*inputs), model(*inputs)
    )


def test_accumulation_limit_counts_broadcast_updates():
    inputs = (
        torch.ones(4, 4),
        (
            torch.zeros(256, 1, dtype=torch.int64),
            torch.zeros(1, 256, dtype=torch.int64),
        ),
        torch.ones(256, 256),
    )
    graph = torch.export.export(IndexPut(), inputs, strict=True).module()
    original_code = graph.code
    node = next(
        node
        for node in graph.graph.nodes
        if node.target == torch.ops.aten.index_put.default
    )
    checker = IndexPutSupported(
        TosaSpecification.create_from_string("TOSA-1.0+FP"), WhyNoPartitionReporter()
    )
    assert not checker.is_node_tosa_supported(node, checker.tosa_spec)
    graph = AccumulateIndexPutPass(tfa_pass=True)(graph).graph_module
    assert graph.code == original_code
    torch.testing.assert_close(graph(*inputs), IndexPut()(*inputs))


@pytest.mark.parametrize("count", [20000, 100000])
def test_large_accumulation_partition_falls_back_to_cpu(count):
    inputs = (
        torch.zeros(4),
        (torch.zeros(count, dtype=torch.int32),),
        torch.ones(count),
    )
    model = IndexPut()
    edge = to_edge_transform_and_lower(
        torch.export.export(model, inputs, strict=True),
        partitioner=[TOSAPartitioner(TosaCompileSpec("TOSA-1.0+FP"))],
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    )
    graph = edge.exported_program().graph
    writes = [
        node
        for node in graph.nodes
        if node.target == exir_ops.edge.aten.index_put.default
    ]
    assert len(writes) == 1
    assert writes[0].args[3]
    assert not any(
        node.target == torch.ops.higher_order.executorch_call_delegate
        for node in graph.nodes
    )
    assert len(list(graph.nodes)) < 20
    torch.testing.assert_close(
        edge.exported_program().module()(*inputs), model(*inputs)
    )


@pytest.mark.parametrize(
    "dtype,data_bytes",
    [(torch.float16, 384), (torch.float32, 384), (torch.float64, 768)],
)
def test_allocation_estimate_includes_index_buffers(dtype, data_bytes):
    source = torch.empty(2, 2, dtype=dtype)
    assert get_accumulated_index_put_buffer_bytes(source, [(2,)]) == data_bytes + 160
    assert (
        get_accumulated_index_put_buffer_bytes(source, [(2,), (1,)]) == data_bytes + 248
    )


@pytest.mark.parametrize(
    "count,supported",
    [
        (10000, True),
        ((MAX_ACCUMULATED_INDEX_PUT_BUFFER_BYTES - 16) // 72, True),
        ((MAX_ACCUMULATED_INDEX_PUT_BUFFER_BYTES - 16) // 72 + 1, False),
        (100000, False),
    ],
)
def test_empty_source_still_budgets_indices(count, supported):
    source = torch.empty(1, 0)
    estimate = get_accumulated_index_put_buffer_bytes(source, [(count,)])
    assert estimate == 72 * count + 16
    assert can_decompose_accumulated_index_put(source, [(count,)]) == supported


def test_large_empty_accumulation_is_not_expanded():
    inputs = (
        torch.empty(1, 0),
        (torch.zeros(100000, dtype=torch.int64),),
        torch.empty(100000, 0),
    )
    graph = torch.export.export(IndexPut(), inputs, strict=True).graph_module
    original_code = graph.code
    graph = AccumulateIndexPutPass(tfa_pass=True)(graph).graph_module
    assert graph.code == original_code
    assert graph(inputs[0], inputs[1][0], inputs[2])[0].shape == (1, 0)


def test_symbolic_destination_stays_on_cpu():
    inputs = (torch.zeros(6), (torch.tensor([0, 0]),), torch.tensor([1.0, 2.0]))
    destinations = torch.export.Dim("destinations", min=3, max=9)
    exported = torch.export.export(
        IndexPut(),
        inputs,
        strict=True,
        dynamic_shapes=({0: destinations}, ({},), {}),
    )
    original_code = exported.graph_module.code
    graph = AccumulateIndexPutPass(tfa_pass=True)(exported.graph_module).graph_module
    assert graph.code == original_code
    node = next(
        node
        for node in graph.graph.nodes
        if node.target == torch.ops.aten.index_put.default
    )
    checker = IndexPutSupported(
        TosaSpecification.create_from_string("TOSA-1.1+FP+shape"),
        WhyNoPartitionReporter(),
    )
    assert not checker.is_node_tosa_supported(node, checker.tosa_spec)
    for count in (3, 6, 9):
        source = torch.zeros(count)
        torch.testing.assert_close(
            graph(source, inputs[1][0], inputs[2])[0],
            IndexPut()(source, inputs[1], inputs[2]),
        )


def test_symbolic_accumulation_stays_on_cpu():
    inputs = (torch.zeros(6), (torch.tensor([0, 0]),), torch.tensor([1.0, 2.0]))
    updates = torch.export.Dim("updates", min=2, max=5)
    exported = torch.export.export(
        IndexPut(),
        inputs,
        strict=True,
        dynamic_shapes=({}, ({0: updates},), {0: updates}),
    )
    graph = AccumulateIndexPutPass(tfa_pass=True)(exported.graph_module).graph_module
    checker = IndexPutSupported(
        TosaSpecification.create_from_string("TOSA-1.1+FP+shape"),
        WhyNoPartitionReporter(),
    )
    node = next(
        node
        for node in graph.graph.nodes
        if node.target == torch.ops.aten.index_put.default
    )
    node.target = exir_ops.edge.aten.index_put.default
    assert not checker.is_node_supported({}, node)
    node.target = torch.ops.aten.index_put.default
    for count in (2, 3, 5):
        args = (
            torch.zeros(6),
            (torch.zeros(count, dtype=torch.int64),),
            torch.arange(1.0, count + 1),
        )
        torch.testing.assert_close(
            graph(args[0], args[1][0], args[2])[0], IndexPut()(*args)
        )


@pytest.mark.parametrize(
    "qparam_keys",
    [("input_qparams",), ("output_qparams",), ("input_qparams", "output_qparams")],
)
def test_folded_quantized_accumulation_is_rejected(qparam_keys):
    inputs = (
        torch.ones(4, dtype=torch.int8),
        (torch.tensor([1, 1], dtype=torch.int32),),
        torch.tensor([2, 3], dtype=torch.int8),
    )
    graph = torch.export.export(IndexPut(), inputs, strict=True).graph_module
    qparams = QuantArgs(scale=0.1, zp=0, qmin=-128, qmax=127, dtype=torch.int8)
    node = next(
        node
        for node in graph.graph.nodes
        if node.target == torch.ops.aten.index_put.default
    )
    if "input_qparams" in qparam_keys:
        node.meta["input_qparams"] = {0: qparams, 2: qparams}
    if "output_qparams" in qparam_keys:
        node.meta["output_qparams"] = {0: qparams}
    checker = IndexPutSupported(
        TosaSpecification.create_from_string("TOSA-1.0+INT"), WhyNoPartitionReporter()
    )
    assert not checker.is_node_tosa_supported(node, checker.tosa_spec)
    with pytest.raises(
        RuntimeError, match="must be decomposed before quantization annotation"
    ):
        AccumulateIndexPutPass()(graph)


@pytest.mark.parametrize("quantized_inputs", [(0,), (1,), (0, 1)])
@pytest.mark.parametrize("profile", ["FP", "INT"])
def test_prequantized_accumulation_falls_back_to_cpu(quantized_inputs, profile):
    class PrequantizedIndexPut(torch.nn.Module):
        def forward(self, source, indices, values):
            tensors = [source, values]
            for i in quantized_inputs:
                quantized = torch.ops.quantized_decomposed.quantize_per_tensor.default(
                    tensors[i], 0.25, 0, -128, 127, torch.int8
                )
                tensors[i] = (
                    torch.ops.quantized_decomposed.dequantize_per_tensor.default(
                        quantized, 0.25, 0, -128, 127, torch.int8
                    )
                )
            result = torch.index_put(
                tensors[0], (indices,), tensors[1], accumulate=True
            )
            output = torch.ops.quantized_decomposed.quantize_per_tensor.default(
                result, 0.25, 0, -128, 127, torch.int8
            )
            return torch.ops.quantized_decomposed.dequantize_per_tensor.default(
                output, 0.25, 0, -128, 127, torch.int8
            )

    inputs = (
        torch.ones(4),
        torch.tensor([1, 1], dtype=torch.int32),
        torch.tensor([2.0, 3.0]),
    )
    model = PrequantizedIndexPut()
    exported = torch.export.export(model, inputs, strict=True)
    for node in exported.graph.nodes:
        if node.target == torch.ops.aten.index_put.default:
            node.meta["custom"] = {
                ArmAnnotationInfo.CUSTOM_META_KEY: ArmAnnotationInfo(quantized=True)
            }
    edge = to_edge_transform_and_lower(
        exported,
        partitioner=[TOSAPartitioner(TosaCompileSpec("TOSA-1.0+" + profile))],
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    )
    writes = [
        node
        for node in edge.exported_program().graph.nodes
        if node.target == exir_ops.edge.aten.index_put.default
    ]
    assert len(writes) == 1 and writes[0].args[3]
    torch.testing.assert_close(
        edge.exported_program().module()(*inputs), model(*inputs)
    )


@pytest.mark.parametrize("edge", [False, True])
@pytest.mark.parametrize("none_index", [False, True])
def test_accumulate_index_put_preserves_mutable_buffer(edge, none_index):
    class StatefulIndexPut(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer(
                "state", torch.ones(2, 3, 4) if none_index else torch.ones(4)
            )

        def forward(self, indices, values):
            if none_index:
                torch.ops.aten.index_put_.default(
                    self.state, [None, indices], values, True
                )
            else:
                self.state.index_put_((indices,), values, accumulate=True)
            return self.state.clone()

    inputs = (
        torch.tensor([1, 1]),
        torch.tensor(2.0) if none_index else torch.tensor([2.0, 3.0]),
    )
    model = StatefulIndexPut()
    exported = torch.export.export(StatefulIndexPut(), inputs, strict=True)
    if edge:
        manager = to_edge(
            exported,
            compile_config=EdgeCompileConfig(
                _check_ir_validity=False,
                preserve_ops=[torch.ops.aten.index_put.default],
            ),
        ).transform(
            [
                NormalizeIndexPutNoneIndicesPass(),
                AccumulateIndexPutPass(),
            ]
        )
        graph = manager.exported_program().module()
    else:
        graph = NormalizeIndexPutNoneIndicesPass(tfa_pass=True)(
            exported.module()
        ).graph_module
        graph = AccumulateIndexPutPass(tfa_pass=True)(graph).graph_module

    for _ in range(2):
        torch.testing.assert_close(graph(*inputs), model(*inputs))
