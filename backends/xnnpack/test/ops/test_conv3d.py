# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import unittest

import torch
import torch.nn.functional as F
from executorch.backends.xnnpack import XnnpackPartitioner
from executorch.backends.xnnpack.partition.config import ALL_PARTITIONER_CONFIGS
from executorch.backends.xnnpack.partition.config.gemm_configs import ConvolutionConfig
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
    get_symmetric_quantization_config,
)
from executorch.backends.xnnpack.test.tester import Quantize, Tester
from executorch.backends.xnnpack.test.tester.tester import (
    xnnpack_graphs,
    xnnpack_node_types,
)
from executorch.backends.xnnpack.utils.configs import get_transform_passes
from executorch.backends.xnnpack.utils.utils import conv3d_rejection_reason
from executorch.backends.xnnpack.xnnpack_preprocess import DEFAULT_DEBUG_HANDLE
from executorch.exir import to_edge, to_edge_transform_and_lower
from executorch.exir.dialects._ops import ops
from executorch.exir.passes.init_mutable_pass import InitializedMutableBufferPass
from executorch.export.utils import is_fbcode
from executorch.extension.pybindings.portable_lib import (
    _load_for_executorch_from_buffer,
)


class PatchProjection(torch.nn.Module):
    def __init__(self, bias=True, **kwargs):
        super().__init__()
        self.conv = torch.nn.Conv3d(2, 6, (2, 3, 4), bias=bias, **kwargs)

    def forward(self, x):
        return self.conv(x.reshape(-1, 2, 2, 3, 4)).flatten(1)


class TestConv3d(unittest.TestCase):
    def lower(self, ep, **kwargs):
        return to_edge_transform_and_lower(
            ep,
            transform_passes=get_transform_passes(),
            partitioner=[XnnpackPartitioner(**kwargs)],
        )

    def assert_no_unused_constants(self, graph):
        referenced = {
            value
            for node in graph["xnodes"]
            for key, value in node["xnode_union"].items()
            if key.endswith("_id")
        }
        for value in graph["xvalues"]:
            tensor = value["xvalue_union"]
            if tensor["constant_buffer_idx"]:
                self.assertIn(tensor["id_out"], referenced)

    def test_shared_patch_projection(self):
        class TwoInputs(PatchProjection):
            def forward(self, x, y):
                return super().forward(x) + super().forward(y)

        for dtype, bias in (
            (torch.float32, True),
            (torch.float16, False),
            (torch.float16, True),
            (torch.bfloat16, True),
        ):
            with self.subTest(dtype=dtype, bias=bias):
                if dtype == torch.bfloat16 and is_fbcode():
                    self.skipTest("requires the updated XNNPACK BF16 kernels")
                # Unit stride and nonuniform strides both select the entire patch once.
                model = TwoInputs(bias=bias, stride=1 if bias else (1, 2, 3)).to(dtype)
                inputs = tuple(torch.randn(5, 48, dtype=dtype) for _ in range(2))
                ep = torch.export.export(model, inputs)
                edge = self.lower(ep, enable_bf16=dtype == torch.bfloat16)
                (graph,) = xnnpack_graphs(edge.exported_program().graph_module)
                self.assertCountEqual(
                    [node["xnode_union_type"] for node in graph["xnodes"]],
                    ["XNNFullyConnected", "XNNFullyConnected", "XNNAdd"],
                )
                self.assert_no_unused_constants(graph)
                # Both FCs use the same static filter and its original O,C,D,H,W bytes.
                left, right = [
                    node["xnode_union"]["filter_id"]
                    for node in graph["xnodes"]
                    if node["xnode_union_type"] == "XNNFullyConnected"
                ]
                self.assertEqual(left, right)
                weight = graph["xvalues"][left]["xvalue_union"]
                self.assertEqual(weight["dims"], [6, 48])
                key = hashlib.sha256(
                    bytes(model.conv.weight.untyped_storage())
                ).hexdigest()
                self.assertEqual(
                    graph["constant_data"][weight["constant_buffer_idx"]]["named_key"],
                    key,
                )
                self.assertEqual(
                    ep.state_dict["conv.weight"].shape, model.conv.weight.shape
                )
                program = edge.to_executorch()
                self.assertEqual(
                    program.buffer.count(bytes(model.conv.weight.untyped_storage())), 1
                )
                self.assertFalse(program.executorch_program.execution_plan[0].operators)
                (actual,) = Tester.execute_from_file(program.buffer, inputs)
                tol = 1e-5 if dtype == torch.float32 else 0.01
                torch.testing.assert_close(actual, model(*inputs), atol=tol, rtol=tol)

    def test_external_filter_buffer_and_lifted_bias(self):
        class Shared(torch.nn.Module):
            def __init__(self, use_5d):
                super().__init__()
                self.use_5d = use_5d
                self.register_buffer("w", torch.randn(6, 2, 2, 3, 4))
                self.b = torch.randn(6)

            def forward(self, x):
                patches = x.reshape(-1, 2, 2, 3, 4)
                result = F.conv3d(patches, self.w, self.b).flatten(1)
                return (result, patches + self.w) if self.use_5d else (result,)

        for use_5d in (False, True):
            with self.subTest(use_5d=use_5d):
                model = Shared(use_5d)
                inputs = (torch.randn(6, 48),)
                ep = torch.export.export(model, inputs)
                (w,) = (
                    n
                    for n in ep.graph.nodes
                    if n.name in ep.graph_signature.inputs_to_buffers
                )
                w.meta["custom"] = {"delegate_constant_tag": "vision"}
                edge = self.lower(ep)
                (graph,) = xnnpack_graphs(edge.exported_program().graph_module)
                self.assert_no_unused_constants(graph)
                key = hashlib.sha256(bytes(model.w.untyped_storage())).hexdigest()
                weights = [
                    v["xvalue_union"]["dims"]
                    for v in graph["xvalues"]
                    if graph["constant_data"][
                        v["xvalue_union"]["constant_buffer_idx"]
                    ].get("named_key")
                    == key
                ]
                self.assertCountEqual(
                    weights, [[6, 48], [6, 2, 2, 3, 4]] if use_5d else [[6, 48]]
                )
                et = edge.to_executorch()
                self.assertEqual(
                    set(edge._named_data_store.external_data["vision"]), {key}
                )
                self.assertNotIn(key, edge._named_data_store.pte_data)
                self.assertEqual(set(ep.state_dict), {"w"})
                self.assertEqual(ep.state_dict["w"].shape, (6, 2, 2, 3, 4))
                runtime = _load_for_executorch_from_buffer(
                    et.buffer, bytes(et._tensor_data["vision"])
                )
                torch.testing.assert_close(
                    tuple(runtime.forward(inputs)), model(*inputs)
                )

    def test_two_flattened_outputs(self):
        class TwoViews(PatchProjection):
            def forward(self, x):
                y = self.conv(x)
                return y.flatten(1), y.view(-1, 6)

        model = TwoViews()
        inputs = (torch.randn(5, 2, 2, 3, 4),)
        edge = self.lower(torch.export.export(model, inputs))
        (graph,) = xnnpack_graphs(edge.exported_program().graph_module)
        self.assertEqual(
            [node["xnode_union_type"] for node in graph["xnodes"]],
            ["XNNStaticReshape", "XNNFullyConnected", "XNNStaticReshape"],
        )
        first, second = graph["output_ids"]
        self.assertNotEqual(first, second)
        actual = Tester.execute_from_file(edge.to_executorch().buffer, inputs)
        torch.testing.assert_close(tuple(actual), model(*inputs))

    def test_chained_projections(self):
        class Chain(torch.nn.Module):
            def __init__(self, reshape):
                super().__init__()
                self.first = torch.nn.Conv3d(2, 8, (2, 3, 4))
                self.reshape = reshape
                self.second = (
                    torch.nn.Conv3d(2, 6, (2, 2, 1))
                    if reshape
                    else torch.nn.Conv3d(8, 6, 1)
                )

            def forward(self, x):
                y = self.first(x)
                return self.second(y.reshape(-1, 2, 2, 2, 1) if self.reshape else y), y

        for reshape in (False, True):
            with self.subTest(reshape=reshape):
                model = Chain(reshape)
                inputs = (torch.randn(5, 2, 2, 3, 4),)
                edge = self.lower(torch.export.export(model, inputs))
                (graph,) = xnnpack_graphs(edge.exported_program().graph_module)
                first, second = [
                    n["xnode_union"]
                    for n in graph["xnodes"]
                    if n["xnode_union_type"] == "XNNFullyConnected"
                ]
                self.assertEqual(first["output_id"], second["input1_id"])
                self.assertEqual(
                    graph["xvalues"][first["output_id"]]["xvalue_union"]["dims"], [5, 8]
                )
                self.assertCountEqual(
                    [
                        graph["xvalues"][i]["xvalue_union"]["dims"]
                        for i in graph["output_ids"]
                    ],
                    [[5, 8, 1, 1, 1], [5, 6, 1, 1, 1]],
                )
                actual = Tester.execute_from_file(edge.to_executorch().buffer, inputs)
                torch.testing.assert_close(tuple(actual), model(*inputs))

    def test_symbolic_number_of_volumes_and_full_rank_result(self):
        model = torch.nn.Conv3d(2, 6, (2, 3, 4))
        x = torch.randn(7, 2, 2, 3, 4)
        ep = torch.export.export(
            model, (x,), dynamic_shapes=({0: torch.export.Dim("n", min=2, max=12)},)
        )
        edge = self.lower(ep)
        self.assertEqual(
            xnnpack_node_types(edge.exported_program().graph_module),
            {"XNNFullyConnected": 1, "XNNStaticReshape": 2},
        )
        program = edge.to_executorch().buffer
        for n in (3, 7, 11):
            sample = torch.randn(n, 2, 2, 3, 4)
            (actual,) = Tester.execute_from_file(program, (sample,))
            torch.testing.assert_close(actual, model(sample))

    def test_preserves_convolution_debug_handle(self):
        model = PatchProjection()
        x = torch.randn(5, 48)
        edge = to_edge(torch.export.export(model, (x,)))
        (conv,) = edge.exported_program().graph.find_nodes(
            op="call_function", target=ops.edge.aten.convolution.default
        )
        conv.meta["debug_handle"] = 73557
        lowered = edge.to_backend(XnnpackPartitioner())
        (graph,) = xnnpack_graphs(lowered.exported_program().graph_module)
        (xnode,) = graph["xnodes"]
        self.assertEqual(xnode["xnode_union_type"], "XNNFullyConnected")
        self.assertEqual(xnode["debug_handle"], 73557)

    def test_depth_covering_kernels_lower(self):
        class OneValueArgs(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.randn(6, 4, 1, 3, 3))

            def forward(self, x):
                return torch.ops.aten.convolution.default(
                    x, self.w, None, [2], [0], [2], False, [0], 1
                )

        x = torch.randn(2, 4, 3, 7, 9)
        # Conv2d runs in NHWC between layout transposes.
        conv = ["XNNStaticTranspose", "XNNConv2d", "XNNStaticTranspose"]
        for model, sample, dtype, xnodes in (
            (
                torch.nn.Conv3d(
                    4, 6, 3, stride=(2, 2, 1), padding=(0, 1, 2), dilation=(1, 2, 1)
                ),
                x,
                torch.float32,
                conv,
            ),
            (torch.nn.Conv3d(4, 6, 3, padding=(0, 1, 1)), x, torch.bfloat16, conv),
            (
                torch.nn.Sequential(
                    torch.nn.Conv3d(4, 6, (3, 2, 2), groups=2), torch.nn.ReLU()
                ),
                x,
                torch.float16,
                conv,
            ),
            (torch.nn.Conv3d(4, 6, (3, 7, 9), groups=2), x, torch.float32, conv),
            (
                torch.nn.Conv3d(4, 6, (3, 7, 9), padding=(0, 1, 1)),
                x,
                torch.float32,
                conv,
            ),
            (
                torch.nn.Conv3d(4, 6, (1, 7, 9), dilation=(2, 1, 1)),
                x[:, :, :1].contiguous(),
                torch.float32,
                conv,
            ),
            (
                torch.nn.Conv3d(4, 4, (1, 3, 3), groups=4, dilation=(2, 1, 1)),
                x[:, :, :1].contiguous(),
                torch.float32,
                ["XNNStaticTranspose", "XNNDepthwiseConv2d", "XNNStaticTranspose"],
            ),
            (OneValueArgs(), x[:, :, :1].contiguous(), torch.float32, conv),
        ):
            with self.subTest(model=model, dtype=dtype):
                if dtype == torch.bfloat16 and is_fbcode():
                    self.skipTest("requires the updated XNNPACK BF16 kernels")
                model = model.to(dtype)
                inputs = (sample.to(dtype),)
                edge = self.lower(
                    torch.export.export(model, inputs),
                    enable_bf16=dtype == torch.bfloat16,
                )
                (graph,) = xnnpack_graphs(edge.exported_program().graph_module)
                self.assertEqual(
                    [node["xnode_union_type"] for node in graph["xnodes"]],
                    ["XNNStaticReshape", *xnodes, "XNNStaticReshape"],
                )
                program = edge.to_executorch()
                self.assertFalse(program.executorch_program.execution_plan[0].operators)
                (actual,) = Tester.execute_from_file(program.buffer, inputs)
                tol = 1e-5 if dtype == torch.float32 else 0.01
                torch.testing.assert_close(actual, model(*inputs), atol=tol, rtol=tol)

    def test_conv2d_of_viewed_input(self):
        class Frames(torch.nn.Module):
            def __init__(self, channels, before=None):
                super().__init__()
                self.before = before or torch.nn.Identity()
                self.conv = torch.nn.Conv3d(4, channels, 3, padding=(0, 1, 1))

            def forward(self, x):
                x = self.before(x)
                return self.conv(x.view(2, 4, 3, 16, 16)).flatten(1, 2)

        x = torch.randn(2, 12, 16, 16)
        nhwc = x.to(memory_format=torch.channels_last)
        # The program expects contiguous results also after a channels-last
        # input. With 16 channels only the values tell the layouts apart.
        for model, sample in (
            (Frames(6), x),
            (Frames(16), nhwc),
            (Frames(6, torch.nn.Conv2d(12, 12, 1)), nhwc),
        ):
            with self.subTest(model=model):
                edge = self.lower(torch.export.export(model, (sample,)))
                program = edge.to_executorch()
                self.assertFalse(program.executorch_program.execution_plan[0].operators)
                (actual,) = Tester.execute_from_file(program.buffer, (sample,))
                torch.testing.assert_close(actual, model(sample))

    def test_lowers_next_to_a_crop_of_computed_width(self):
        class ConvAndCrop(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv3d(4, 6, 3)

            def forward(self, x, n):
                width = n.item()
                torch._check(width >= 1)
                crop = x[0, :1, :1, :1].narrow(3, 0, width)
                return self.conv(x), crop.clone(memory_format=torch.channels_last)

        # suggest_memory_format raises for a channels-last crop of shape [1, 1, 1, n].
        inputs = (torch.randn(2, 4, 3, 7, 9), torch.tensor(4))
        edge = self.lower(torch.export.export(ConvAndCrop(), inputs))
        graph_module = edge.exported_program().graph_module
        self.assertIn("XNNConv2d", xnnpack_node_types(graph_module))

    def test_sliding_kernels_lower(self):
        class Twice(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv3d(4, 6, 3, stride=2, groups=2)

            def forward(self, x):
                return self.conv(x).relu() + self.conv(x[:, :, :4])

        x = torch.randn(2, 4, 28, 5, 6)
        conv = torch.nn.Conv3d(4, 4, 3, padding=(0, 1, 1), dilation=(1, 2, 1))
        for model, sample, dtype, op, windows in (
            # A chain. The first one has 26 output frames, so its cat has 6 inputs.
            (
                torch.nn.Sequential(torch.nn.ZeroPad3d((0, 0, 0, 0, 1, 1)), conv, conv),
                x[:, :, :26],
                torch.float32,
                "XNNConv2d",
                [5, 5, 4, 4, 4, 4, 5, 5, 5, 5, 4],
            ),
            (
                torch.nn.Conv3d(4, 4, (1, 3, 3), groups=4, dilation=2),
                x[:1, :, :7],
                torch.float16,
                "XNNDepthwiseConv2d",
                [4, 3],
            ),
            # A wide filter, so more than 5 windows per Conv2d. One stride for all dims.
            (
                torch.nn.Sequential(
                    torch.nn.Conv3d(4, 64, 3, stride=(2,), groups=2), torch.nn.ReLU()
                ),
                x,
                torch.float32,
                "XNNConv2d",
                [7, 6],
            ),
            # Windows of one frame, and the stride skips every second frame.
            (
                torch.nn.Conv3d(4, 6, (1, 5, 6), stride=(2, 1, 1)),
                x[:, :, :5],
                torch.float32,
                "XNNConv2d",
                [3],
            ),
            # One output frame from four input frames, and a shared filter.
            (Twice(), x[:, :, :9], torch.bfloat16, "XNNConv2d", [4, 1]),
        ):
            with self.subTest(model=model, dtype=dtype):
                if dtype == torch.bfloat16 and is_fbcode():
                    self.skipTest("requires the updated XNNPACK BF16 kernels")
                model = model.to(dtype)
                inputs = (sample.to(dtype).contiguous(),)
                edge = self.lower(
                    torch.export.export(model, inputs),
                    enable_bf16=dtype == torch.bfloat16,
                )
                (graph,) = xnnpack_graphs(edge.exported_program().graph_module)
                convs = [n for n in graph["xnodes"] if n["xnode_union_type"] == op]
                filters = {n["xnode_union"]["filter_id"] for n in convs}
                self.assertEqual(len(filters), 1)
                dims = {
                    v["xvalue_union"]["id_out"]: v["xvalue_union"]["dims"]
                    for v in graph["xvalues"]
                }
                batches = [dims[n["xnode_union"]["input1_id"]][0] for n in convs]
                self.assertEqual(batches, [w * len(sample) for w in windows])
                handles = {n["debug_handle"] for n in convs}
                self.assertNotIn(DEFAULT_DEBUG_HANDLE, handles)
                self.assert_no_unused_constants(graph)
                program = edge.to_executorch()
                self.assertFalse(program.executorch_program.execution_plan[0].operators)
                tol = 1e-5 if dtype == torch.float32 else 0.01
                expected = [model(*inputs)]
                for enabled in (False, True):
                    cache = {"XnnpackBackend": {"weight_cache_enabled": enabled}}
                    actual = Tester.execute_from_file(
                        program.buffer, inputs, backend_options=cache
                    )
                    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)

    def test_config_keeps_sliding_kernels_portable(self):
        class NoSlidingConv3d(ConvolutionConfig):  # As in xnnpack-partitioner.rst.
            def get_deps(self, node, ep):
                slides = node.meta["val"].dim() == 5 and node.meta["val"].shape[2] > 1
                return (False, []) if slides else super().get_deps(node, ep)

        conv, conv2d = torch.nn.Conv3d(4, 4, 3), torch.nn.Conv2d(4, 4, 3)
        model = torch.nn.Sequential(conv, conv, torch.nn.Flatten(1, 2), conv2d)
        ep = torch.export.export(model, (torch.randn(1, 4, 5, 8, 8),))
        swap = {ConvolutionConfig: NoSlidingConv3d}
        edge = self.lower(ep, configs=[swap.get(c, c) for c in ALL_PARTITIONER_CONFIGS])
        nodes = xnnpack_node_types(edge.exported_program().graph_module)
        self.assertEqual(nodes["XNNConv2d"], 2)

    def test_filter_shared_by_linear_and_conv2d(self):
        class TwoSizes(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv3d(4, 6, (2, 3, 3))

            def forward(self, x, y):
                return self.conv(x), self.conv(y)

        model = TwoSizes()
        inputs = (torch.randn(2, 4, 2, 3, 3), torch.randn(2, 4, 2, 7, 7))
        edge = self.lower(torch.export.export(model, inputs))
        (graph,) = xnnpack_graphs(edge.exported_program().graph_module)
        types = [node["xnode_union_type"] for node in graph["xnodes"]]
        self.assertIn("XNNFullyConnected", types)
        self.assertIn("XNNConv2d", types)
        self.assert_no_unused_constants(graph)
        program = edge.to_executorch()
        self.assertFalse(program.executorch_program.execution_plan[0].operators)
        actual = Tester.execute_from_file(program.buffer, inputs)
        torch.testing.assert_close(tuple(actual), model(*inputs))

    def test_shared_filter_with_clashing_name(self):
        class TwoSizes(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(6, 4, 2, 3, 3))
                self.weight_flat2d = torch.nn.Parameter(torch.randn(6))
                # The name that FX gives a second node p_weight_flat2d, and the next
                # name that the pass tries.
                self.p_weight_flat2d_1 = torch.randn(6)
                self.p_weight_flat2d_ = torch.randn(6)

            def forward(self, x, y):
                biases = (
                    self.weight_flat2d,
                    self.p_weight_flat2d_1,
                    self.p_weight_flat2d_,
                )
                return tuple(
                    F.conv3d(v, self.weight, b) for v in (x, y) for b in biases
                )

        model = TwoSizes()
        inputs = (torch.randn(2, 4, 2, 3, 3), torch.randn(2, 4, 2, 7, 7))
        program = self.lower(torch.export.export(model, inputs)).to_executorch()
        actual = Tester.execute_from_file(program.buffer, inputs)
        torch.testing.assert_close(tuple(actual), model(*inputs))

    def test_computed_hardtanh_bound(self):
        class Clamp(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv3d(4, 6, (3, 2, 2))

            def forward(self, x, low):
                return torch.ops.aten.hardtanh.default(self.conv(x), low.item(), 2.0)

        model = Clamp()
        inputs = (torch.randn(2, 4, 3, 7, 9), torch.tensor(-0.5))
        program = self.lower(torch.export.export(model, inputs)).to_executorch()
        (actual,) = Tester.execute_from_file(program.buffer, inputs)
        torch.testing.assert_close(actual, model(*inputs))

    def test_dynamically_quantized_linear_after_view(self):
        class Patches(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv3d(4, 16, 3, padding=(0, 1, 1))
                self.linear = torch.nn.Linear(16, 8)

            def forward(self, x):
                return self.linear(self.conv(x).flatten(1, 2).permute(0, 2, 3, 1))

        config = get_symmetric_quantization_config(is_per_channel=True, is_dynamic=True)
        (
            Tester(Patches(), (torch.randn(2, 4, 3, 8, 8),))
            .quantize(Quantize(quantization_config=config))
            .export()
            .to_edge_transform_and_lower()
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs(atol=5e-2)
        )

    def test_channels_last_projection(self):
        model = torch.nn.Sequential(
            torch.nn.Conv3d(2, 6, (2, 3, 4)), torch.nn.Flatten()
        )
        x = torch.randn(5, 2, 2, 3, 4).to(memory_format=torch.channels_last_3d)
        program = self.lower(torch.export.export(model, (x,))).to_executorch()
        self.assertFalse(program.executorch_program.execution_plan[0].operators)
        (actual,) = Tester.execute_from_file(program.buffer, (x,))
        torch.testing.assert_close(actual, model(x))

    def test_dynamic_batch_stays_portable(self):
        model = torch.nn.Conv3d(4, 6, 3, padding=(0, 1, 1))
        ep = torch.export.export(
            model,
            (torch.randn(7, 4, 3, 7, 9),),
            dynamic_shapes=({0: torch.export.Dim("n", min=2, max=12)},),
        )
        program = self.lower(ep).to_executorch()
        (operator,) = program.executorch_program.execution_plan[0].operators
        self.assertEqual(operator.name, "aten::convolution")
        for n in (3, 12):
            sample = torch.randn(n, 4, 3, 7, 9)
            (actual,) = Tester.execute_from_file(program.buffer, (sample,))
            torch.testing.assert_close(actual, model(sample))

    def test_unsupported_projections(self):
        x = torch.randn(3, 2, 2, 3, 4)
        for model, sample in (
            (torch.nn.Conv3d(2, 6, 2, dilation=(2, 1, 1)), torch.randn(3, 2, 4, 3, 4)),
            (torch.nn.Conv3d(2, 6, (2, 3, 4), padding=(1, 0, 0)), x),
            # Both outputs are channels-last but recorded as contiguous.
            (
                torch.nn.Sequential(
                    torch.nn.Conv3d(2, 6, (2, 1, 1)), torch.nn.Conv3d(6, 6, 1)
                ),
                x.to(memory_format=torch.channels_last_3d),
            ),
            # Both channels-last and contiguous, because one dim has size 1.
            (
                torch.nn.Conv3d(1, 6, (2, 1, 1)),
                x[:, :1].to(memory_format=torch.channels_last_3d),
            ),
            (
                torch.nn.Conv3d(2, 2, (2, 1, 1), groups=2).to(
                    memory_format=torch.channels_last_3d
                ),
                x,
            ),
            (
                torch.nn.Conv3d(2, 6, (1, 2, 2)),
                x.to(memory_format=torch.channels_last_3d),
            ),
            (torch.nn.ConvTranspose3d(2, 2, (2, 3, 4)), x),
            (
                torch.nn.Conv3d(2, 6, (2, 3, 4)).bfloat16(),
                x.bfloat16(),
            ),  # No bf16 opt-in.
        ):
            with self.subTest(model=model):
                if sample.dtype == torch.bfloat16 and is_fbcode():
                    self.skipTest("BF16 Conv3d coverage is disabled in fbcode")
                edge = self.lower(torch.export.export(model, (sample,)))
                self.assertFalse(
                    xnnpack_node_types(edge.exported_program().graph_module)
                )
                program = edge.to_executorch()
                self.assertIn(
                    "aten::convolution",
                    [
                        op.name
                        for op in program.executorch_program.execution_plan[0].operators
                    ],
                )

    def test_sliding_kernel_needs_static_shape(self):
        conv, x = torch.nn.Conv3d(2, 6, 2), torch.randn(3, 2, 5, 3, 4)
        for dim in (0, 2, 3, 4):
            with self.subTest(dim=dim):
                shapes = ({dim: torch.export.Dim("n", min=3, max=8)},)
                ep = torch.export.export(conv, (x,), dynamic_shapes=shapes)
                graph_module = self.lower(ep).exported_program().graph_module
                self.assertFalse(xnnpack_node_types(graph_module))

    def test_runtime_filter_stays_portable(self):
        class RuntimeWeight(torch.nn.Module):
            def forward(self, x, w):
                return F.conv3d(x, w)

        inputs = (torch.randn(3, 2, 2, 3, 4), torch.randn(6, 2, 2, 3, 4))
        edge = self.lower(torch.export.export(RuntimeWeight(), inputs))
        self.assertFalse(xnnpack_node_types(edge.exported_program().graph_module))

    @unittest.skipIf(is_fbcode(), "BF16 Conv3d coverage is disabled in fbcode")
    def test_mixed_dtypes_stay_portable(self):
        model = PatchProjection()
        program = to_edge(
            torch.export.export(model, (torch.randn(3, 48),))
        ).exported_program()
        (conv,) = program.graph.find_nodes(
            op="call_function", target=ops.edge.aten.convolution.default
        )
        conv.args[2].meta["val"] = conv.args[2].meta["val"].bfloat16()
        self.assertIn("input dtype", conv3d_rejection_reason(conv, program))
        self.assertFalse(
            ConvolutionConfig(enable_bf16=True).check_constraints(conv, program)
        )

    def test_quantization_is_local_to_projection(self):
        class QuantizedBranch(PatchProjection):
            def __init__(self, source):
                super().__init__()
                self.source = source
                with torch.no_grad():
                    weight = self.conv.weight
                    weight.copy_(
                        torch.arange(weight.numel()).reshape_as(weight) % 5 - 2
                    )
                    self.conv.bias.copy_(torch.arange(self.conv.out_channels) - 2)

            def forward(self, x):
                qops = torch.ops.quantized_decomposed
                q = qops.quantize_per_tensor.default(x, 0.5, 0, -128, 127, torch.int8)
                dq = qops.dequantize_per_tensor.default(
                    q, 0.5, 0, -128, 127, torch.int8
                )
                if self.source == "clone":
                    return super().forward(dq.clone()), dq
                if self.source == "layout_copy":
                    return super().forward(dq.to(memory_format=torch.channels_last)), dq
                if self.source == "cast":
                    return super().forward(dq.half()), dq
                return super().forward(dq if self.source == "dequant" else x), dq

        # Quantization removes the offset. With these half-integers and small
        # integer weights, every partial dot product is exactly representable in FP16.
        x = (torch.arange(3 * 48).reshape(3, 2, 3, 8) % 9 - 4) * 0.5 + 0.125
        for source in ("dequant", "clone", "layout_copy", "cast", "unrelated"):
            with self.subTest(source=source):
                model = QuantizedBranch(source)
                if source == "cast":
                    model.half()
                delegates = source in ("cast", "unrelated")
                edge = self.lower(torch.export.export(model, (x,)))
                self.assertEqual(
                    xnnpack_node_types(edge.exported_program().graph_module)[
                        "XNNFullyConnected"
                    ],
                    int(delegates),
                )
                program = edge.to_executorch()
                self.assertEqual(
                    "aten::convolution"
                    in [
                        op.name
                        for op in program.executorch_program.execution_plan[0].operators
                    ],
                    not delegates,
                )
                actual = Tester.execute_from_file(program.buffer, (x,))
                torch.testing.assert_close(tuple(actual), model(x), atol=0, rtol=0)

    def test_folded_weights_and_fused_activation(self):
        class Computed(PatchProjection):
            def forward(self, x):
                y = F.conv3d(x, -self.conv.weight, -self.conv.bias)
                return F.hardtanh(y, -0.125, 0.375).flatten(1)

        inputs = (torch.randn(5, 2, 2, 3, 4),)
        model = Computed()
        edge = self.lower(torch.export.export(model, inputs))
        (graph,) = xnnpack_graphs(edge.exported_program().graph_module)
        (fc,) = [
            node
            for node in graph["xnodes"]
            if node["xnode_union_type"] == "XNNFullyConnected"
        ]
        self.assertEqual(
            [node["xnode_union_type"] for node in graph["xnodes"]],
            ["XNNStaticReshape", "XNNFullyConnected"],
        )
        self.assertEqual(
            fc["output_min_max"], {"output_min": -0.125, "output_max": 0.375}
        )
        (actual,) = Tester.execute_from_file(edge.to_executorch().buffer, inputs)
        torch.testing.assert_close(actual, model(*inputs))

    def test_mutated_filter_stays_portable(self):
        class Mutable(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("weight", torch.randn(6, 2, 2, 3, 4))

            def forward(self, x):
                y = F.conv3d(x, self.weight)
                self.weight.add_(1)
                return y

        inputs = (torch.randn(3, 2, 2, 3, 4),)
        model = Mutable()
        program = to_edge(torch.export.export(model, inputs)).exported_program()
        (conv,) = program.graph.find_nodes(
            op="call_function", target=ops.edge.aten.convolution.default
        )
        self.assertIn("mutated buffer", conv3d_rejection_reason(conv, program))
        edge = self.lower(torch.export.export(model, inputs))
        self.assertEqual(
            xnnpack_node_types(edge.exported_program().graph_module)[
                "XNNFullyConnected"
            ],
            0,
        )
        et = edge.transform([InitializedMutableBufferPass(["weight"])]).to_executorch()
        self.assertIn(
            "aten::convolution",
            [op.name for op in et.executorch_program.execution_plan[0].operators],
        )

        runtime = _load_for_executorch_from_buffer(et.buffer)
        for _ in range(2):
            (actual,) = runtime.forward(inputs)
            torch.testing.assert_close(actual, model(*inputs), atol=2e-5, rtol=1e-5)

    @unittest.skipIf(is_fbcode(), "requires the updated XNNPACK BF16 kernels")
    def test_bf16_bias_shared_with_add(self):
        class SharedBias(PatchProjection):
            def __init__(self):
                super().__init__()
                self.final = torch.nn.Linear(6, 6, bias=False)

            def forward(self, x, y):
                z = super().forward(x) + y
                return F.linear(z + self.conv.bias, self.final.weight, self.conv.bias)

        model = SharedBias().bfloat16()
        inputs = (torch.randn(5, 48).bfloat16(), torch.randn(5, 6).bfloat16())
        edge = self.lower(torch.export.export(model, inputs), enable_bf16=True)
        (graph,) = xnnpack_graphs(edge.exported_program().graph_module)
        self.assertCountEqual(
            [n["xnode_union_type"] for n in graph["xnodes"]],
            ["XNNFullyConnected", "XNNAdd", "XNNAdd", "XNNFullyConnected"],
        )
        first, second = [
            n["xnode_union"]["bias_id"]
            for n in graph["xnodes"]
            if n["xnode_union_type"] == "XNNFullyConnected"
        ]
        self.assertEqual(first, second)
        self.assert_no_unused_constants(graph)
        program = edge.to_executorch()
        actual = Tester.execute_from_file(program.buffer, inputs)
        torch.testing.assert_close(actual[0], model(*inputs), atol=0.016, rtol=0.016)
