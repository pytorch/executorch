# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from executorch.backends.xnnpack import XnnpackPartitioner
from executorch.backends.xnnpack.partition.config.gemm_configs import ConvolutionConfig
from executorch.backends.xnnpack.test.tester import Tester
from executorch.backends.xnnpack.test.tester.tester import xnnpack_node_types
from executorch.backends.xnnpack.utils.configs import get_transform_passes
from executorch.backends.xnnpack.xnnpack_preprocess import serialize_xnnpack_binary
from executorch.exir import to_edge, to_edge_transform_and_lower
from executorch.exir.dialects._ops import ops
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

    def test_shared_patch_projection(self):
        class TwoInputs(PatchProjection):
            def forward(self, x, y):
                return super().forward(x) + super().forward(y)

        for dtype, bias in (
            (torch.float32, True),
            (torch.float16, False),
            (torch.bfloat16, True),
        ):
            with self.subTest(dtype=dtype, bias=bias):
                # Unit stride and nonuniform strides both select the entire patch once.
                model = TwoInputs(bias=bias, stride=1 if bias else (1, 2, 3)).to(dtype)
                inputs = tuple(torch.randn(5, 48, dtype=dtype) for _ in range(2))
                ep = torch.export.export(model, inputs)
                with patch(
                    "executorch.backends.xnnpack.xnnpack_preprocess.serialize_xnnpack_binary",
                    wraps=serialize_xnnpack_binary,
                ) as serialize:
                    edge = self.lower(ep, enable_bf16=dtype == torch.bfloat16)
                self.assertEqual(
                    xnnpack_node_types(edge.exported_program().graph_module),
                    {"XNNFullyConnected": 2, "XNNAdd": 1},
                )
                # Both FCs use the same static filter and its original O,C,D,H,W bytes.
                serialize.assert_called_once()
                graph = serialize.call_args.args[0]
                left, right = [
                    n.xnode_union.filter_id
                    for n in graph.xnodes
                    if hasattr(n.xnode_union, "filter_id")
                ]
                self.assertEqual(left, right)
                weight = graph.xvalues[left].xvalue_union
                self.assertEqual(weight.dims, [6, 48])
                key = hashlib.sha256(
                    bytes(model.conv.weight.untyped_storage())
                ).hexdigest()
                self.assertEqual(
                    graph.constant_data[weight.constant_buffer_idx].named_key, key
                )
                program = edge.to_executorch()
                self.assertFalse(program.executorch_program.execution_plan[0].operators)
                (actual,) = Tester.execute_from_file(program.buffer, inputs)
                tol = 1e-5 if dtype == torch.float32 else 0.01
                torch.testing.assert_close(actual, model(*inputs), atol=tol, rtol=tol)

    def test_external_filter_buffer_and_lifted_bias(self):
        class Shared(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("w", torch.randn(6, 2, 2, 3, 4))
                self.b = torch.randn(6)

            def forward(self, x):
                patches = x.reshape(-1, 2, 2, 3, 4)
                result = F.conv3d(patches, self.w, self.b)
                return result.flatten(1), patches + self.w

        model = Shared()
        inputs = (torch.randn(6, 48),)
        ep = torch.export.export(model, inputs)
        (w,) = (
            n for n in ep.graph.nodes if n.name in ep.graph_signature.inputs_to_buffers
        )
        w.meta["custom"] = {"delegate_constant_tag": "vision"}
        edge = self.lower(ep)
        self.assertEqual(
            xnnpack_node_types(edge.exported_program().graph_module)[
                "XNNFullyConnected"
            ],
            1,
        )
        et = edge.to_executorch()
        key = hashlib.sha256(bytes(model.w.untyped_storage())).hexdigest()
        self.assertEqual(set(edge._named_data_store.external_data["vision"]), {key})
        self.assertNotIn(key, edge._named_data_store.pte_data)
        self.assertEqual(set(ep.state_dict), {"w"})
        self.assertEqual(ep.state_dict["w"].shape, (6, 2, 2, 3, 4))
        runtime = _load_for_executorch_from_buffer(
            et.buffer, bytes(et._tensor_data["vision"])
        )
        torch.testing.assert_close(tuple(runtime.forward(inputs)), model(*inputs))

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
        with patch(
            "executorch.backends.xnnpack.xnnpack_preprocess.serialize_xnnpack_binary",
            wraps=serialize_xnnpack_binary,
        ) as serialize:
            edge.to_backend(XnnpackPartitioner())
        (xnode,) = serialize.call_args.args[0].xnodes
        self.assertEqual(xnode.debug_handle, 73557)

    def test_unsupported_projections(self):
        x = torch.randn(3, 2, 2, 3, 4)
        for model in (
            torch.nn.Conv3d(2, 6, (1, 3, 4)),  # Partial volume.
            torch.nn.Conv3d(2, 6, (2, 3, 4), groups=2),
            torch.nn.Conv3d(2, 6, (2, 3, 4), padding=1),
            torch.nn.Conv3d(2, 6, (1, 3, 4), dilation=(2, 1, 1)),
            torch.nn.ConvTranspose3d(2, 6, (2, 3, 4)),
            torch.nn.Conv3d(2, 6, (2, 3, 4)).bfloat16(),  # No bf16 opt-in.
        ):
            with self.subTest(model=model):
                sample = x.to(model.weight.dtype)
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

    def test_runtime_filter_and_mixed_dtypes(self):
        class RuntimeWeight(torch.nn.Module):
            def forward(self, x, w):
                return F.conv3d(x, w)

        inputs = (torch.randn(3, 2, 2, 3, 4), torch.randn(6, 2, 2, 3, 4))
        edge = self.lower(torch.export.export(RuntimeWeight(), inputs))
        self.assertFalse(xnnpack_node_types(edge.exported_program().graph_module))

        model = PatchProjection()
        edge = to_edge(
            torch.export.export(model, (torch.randn(3, 48),))
        ).exported_program()
        (conv,) = edge.graph.find_nodes(
            op="call_function", target=ops.edge.aten.convolution.default
        )
        conv.args[2].meta["val"] = conv.args[2].meta["val"].bfloat16()
        self.assertFalse(
            ConvolutionConfig(enable_bf16=True).check_constraints(conv, edge)
        )

    def test_quantization_is_local_to_projection(self):
        class QuantizedBranch(PatchProjection):
            def __init__(self, feed_projection):
                super().__init__()
                self.feed_projection = feed_projection

            def forward(self, x):
                qops = torch.ops.quantized_decomposed
                q = qops.quantize_per_tensor.default(x, 0.1, 0, -128, 127, torch.int8)
                dq = qops.dequantize_per_tensor.default(
                    q, 0.1, 0, -128, 127, torch.int8
                )
                return super().forward(dq if self.feed_projection else x), dq

        for feed_projection in (True, False):
            model = QuantizedBranch(feed_projection)
            x = torch.randn(3, 48)
            edge = self.lower(torch.export.export(model, (x,)))
            self.assertEqual(
                xnnpack_node_types(edge.exported_program().graph_module)[
                    "XNNFullyConnected"
                ],
                int(not feed_projection),
            )
            program = edge.to_executorch()
            self.assertEqual(
                "aten::convolution"
                in [
                    op.name
                    for op in program.executorch_program.execution_plan[0].operators
                ],
                feed_projection,
            )

    def test_bf16_bias_shared_with_add(self):
        class SharedBias(PatchProjection):
            def forward(self, x, y):
                return super().forward(x) + y, y + self.conv.bias

        model = SharedBias().bfloat16()
        inputs = (torch.randn(5, 48).bfloat16(), torch.randn(5, 6).bfloat16())
        edge = self.lower(torch.export.export(model, inputs), enable_bf16=True)
        self.assertEqual(
            xnnpack_node_types(edge.exported_program().graph_module)[
                "XNNFullyConnected"
            ],
            1,
        )
        program = edge.to_executorch()
        actual = Tester.execute_from_file(program.buffer, inputs)
        torch.testing.assert_close(
            tuple(actual), model(*inputs), atol=0.016, rtol=0.016
        )
