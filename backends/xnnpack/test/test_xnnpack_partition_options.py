# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.exir import to_edge, to_edge_transform_and_lower
from torch.export import export


class TestXnnpackPartitionOptions(unittest.TestCase):
    def test_dynamic_linear_parameter_alias(self):
        for use_bias in (False, True):
            model = torch.nn.Linear(4, 3, bias=use_bias).eval()
            inputs = (torch.ones(2, 4),)
            expected_params = ("weight", "bias") if use_bias else ("weight",)
            for legacy_path in (False, True):
                for kwargs, expected in (
                    ({}, ()),
                    ({"force_fp32_dynamic_linear": False}, ()),
                    ({"force_fp32_dynamic_linear": True}, expected_params),
                    (
                        {"force_non_static_weights_for_f32_linear": True},
                        expected_params,
                    ),
                    (
                        {
                            "force_fp32_dynamic_linear": True,
                            "force_non_static_weights_for_f32_linear": False,
                        },
                        (),
                    ),
                    (
                        {
                            "force_fp32_dynamic_linear": False,
                            "force_non_static_weights_for_f32_linear": True,
                        },
                        expected_params,
                    ),
                ):
                    with self.subTest(
                        use_bias=use_bias, legacy_path=legacy_path, kwargs=kwargs
                    ):
                        partitioner = XnnpackPartitioner(**kwargs)
                        ep = export(model, inputs)
                        if legacy_path:
                            lowered = to_edge(ep).to_backend(partitioner)
                        else:
                            lowered = to_edge_transform_and_lower(
                                ep, partitioner=[partitioner]
                            )
                        program = lowered.exported_program()
                        self.assertEqual(program.graph_signature.parameters, expected)
                        self.assertTrue(
                            any(
                                node.target
                                is torch.ops.higher_order.executorch_call_delegate
                                for node in program.graph.nodes
                            )
                        )
