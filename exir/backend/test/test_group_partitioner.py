# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import operator
import random
import unittest
from typing import List

import torch
from executorch.exir.backend.canonical_partitioners.group_partitioner import (
    GroupBasedPartitioner,
)

from torch.fx.passes.infra.partitioner import CapabilityBasedPartitioner
from torch.fx.passes.operator_support import create_op_support, OperatorSupportBase
from torch.fx.passes.utils.fuser_utils import fuse_by_partitions, validate_partition


class TestGroupPartitioner(unittest.TestCase):
    class TestOperatorSupport(OperatorSupportBase):
        def __init__(self):
            super().__init__()
            self.supported_nodes = {
                "linear",
                "linear_1",
                "linear_2",
                "fake_quantize_per_tensor_affine",
                "fake_quantize_per_tensor_affine_1",
                "add",
                "bmm",
                "squeeze",
                "unsqueeze",
                "unsqueeze_1",
                "squeeze_1",
                "tanh",
                "relu",
            }

        def add_supported_nodes(self, node_names):
            self.supported_nodes.update(node_names)

        def is_node_supported(
            self, submodules, node
        ):  # submodules is required by interface
            if node.op == "get_attr":
                return True

            if node.name in self.supported_nodes:
                return True

            return False

    def _find_nodes_by_names(
        self, node_names: List[str], graph_module: torch.fx.GraphModule
    ) -> List[torch.fx.Node]:
        """
        Find nodes in the graph that match the given names.

        Args:
            node_names: A list of node names or patterns to match
            graph_module: The graph module to search in

        Returns:
            A list of nodes that match the given names
        """
        result = []
        not_found = []

        for name in node_names:
            found = False

            # First try exact name match
            for node in graph_module.graph.nodes:
                if node.name == name:
                    result.append(node)
                    found = True
                    break

            if not found:
                for node in graph_module.graph.nodes:
                    if name in node.name:
                        result.append(node)
                        found = True
                        break

                    if node.op == "call_function" and name in str(node.target):
                        result.append(node)
                        found = True
                        break

            if not found:
                not_found.append(name)

        if not_found:
            print(f"Warning: Could not find nodes matching: {not_found}")

        return result

    def create_model(self, model):
        return model().eval()

    def create_input(self):
        return torch.randn(5, 10)

    def export_program(self, model, x):
        return torch.export.export(model, (x,))

    def find_input_nodes(self, exported_program, names=None):
        if not names:
            return None
        out = []
        for group in names:
            out.append(self._find_nodes_by_names(group, exported_program.graph_module))
        return out

    def create_partitioner(self, exported_program, inputNodes):
        return GroupBasedPartitioner(
            exported_program.graph_module,
            self.TestOperatorSupport(),
            node_groups=inputNodes,
            allows_single_node_partition=True,
        )

    def check_partition(self, partitions, expected_partitions):
        partition_found = False
        for partition in partitions:
            node_names = {node.name for node in partition.nodes}
            if expected_partitions.issubset(node_names):
                partition_found = True
                break
        self.assertEqual(partition_found, True)

    def test_qdq_linear_group_partitioning(self):
        """
        Test that GroupBasedPartitioner correctly groups QDQ (quantize-dequantize) patterns with linear operations.
        """

        class SharedQDQModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(10, 10)
                self.linear2 = torch.nn.Linear(10, 5)

            def forward(self, x):
                scale = 0.1
                zero_point = 0

                # Simulate quantization
                x_q = torch.fake_quantize_per_tensor_affine(
                    x, scale, zero_point, 0, 255
                )

                # First linear path
                y1 = self.linear1(x_q)

                # Non-supported op path
                z = torch.sin(y1)  # Non-supported op
                out1 = torch.bmm(z.unsqueeze(1), z.unsqueeze(2)).squeeze()

                # Second linear path using the same quantized tensor
                y2 = self.linear2(x_q)

                return y1, y2, out1

        model = self.create_model(SharedQDQModel)
        x = self.create_input()
        exported_program = self.export_program(model, x)
        inputNodes = self.find_input_nodes(
            exported_program,
            [["linear", "linear_1", "fake_quantize_per_tensor_affine"]],
        )
        partitioner = self.create_partitioner(exported_program, inputNodes)
        partitions = partitioner.propose_partitions()
        self.check_partition(
            partitions, {"linear", "linear_1", "fake_quantize_per_tensor_affine"}
        )

    def test_complex_graph_with_interdependencies(self):
        """
        Test that GroupBasedPartitioner correctly handles complex graphs with interdependent paths.
        """

        class ComplexModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(10, 10)  # Changed output size to 10
                self.linear2 = torch.nn.Linear(10, 15)  # Changed input size to 10
                self.linear3 = torch.nn.Linear(15, 10)
                self.linear4 = torch.nn.Linear(10, 5)

            def forward(self, x):
                # Path 1
                a = self.linear1(x)
                b = torch.relu(a)

                # Path 2
                c = self.linear2(b)
                d = torch.tanh(c)

                # Path 3 with dependency on both paths
                e = self.linear3(d)
                f = e + b  # Creates dependency between paths

                # Path 4
                g = self.linear4(f)
                return g

        model = self.create_model(ComplexModel)
        x = self.create_input()
        exported_program = self.export_program(model, x)
        inputNodes = self.find_input_nodes(exported_program)
        partitioner = self.create_partitioner(exported_program, inputNodes)
        partitions = partitioner.propose_partitions()

        # Check that the partition includes the expected nodes
        self.check_partition(partitions, {"linear", "relu"})

    def test_branching_qdq_pattern(self):
        """
        Test a branching QDQ pattern where two linear ops share the same quantized input.
        """

        class BranchingQDQModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(10, 10)
                self.linear2 = torch.nn.Linear(10, 10)

            def forward(self, x):
                scale = 0.1
                zero_point = 0

                # Simulate quantization
                x_q = torch.fake_quantize_per_tensor_affine(
                    x, scale, zero_point, 0, 255
                )

                # Two linear paths using the same quantized tensor
                y1 = self.linear1(x_q)
                y2 = self.linear2(x_q)

                # Non-supported op on first path
                z = torch.sin(y1)

                # add z and a
                a = torch.add(z, y2)
                return a

        model = self.create_model(BranchingQDQModel)
        x = self.create_input()
        exported_program = self.export_program(model, x)
        inputNodes = self.find_input_nodes(
            exported_program,
            [["fake_quantize_per_tensor_affine", "linear", "linear_1"]],
        )
        partitioner = self.create_partitioner(exported_program, inputNodes)
        partitions = partitioner.propose_partitions()

        # Check that the quantize and both linear ops are in the same partition
        self.check_partition(
            partitions, {"linear", "linear_1", "fake_quantize_per_tensor_affine"}
        )
        self.check_partition(partitions, {"add"})

    def test_multi_level_dependencies(self):
        """
        Test a more complex pattern with multi-level dependencies.
        """

        class MultiLevelModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(10, 10)
                self.linear2 = torch.nn.Linear(10, 10)
                self.linear3 = torch.nn.Linear(10, 5)

            def forward(self, x):
                scale = 0.1
                zero_point = 0

                # Simulate quantization
                x_q = torch.fake_quantize_per_tensor_affine(
                    x, scale, zero_point, 0, 255
                )

                # First linear path
                y1 = self.linear1(x_q)

                # Second linear path
                y2 = self.linear2(x_q)

                # Third path depends on both previous paths
                y3 = y1 + y2
                out = self.linear3(y3)

                # Non-supported op
                z = torch.sin(out)

                return out, z

        model = self.create_model(MultiLevelModel)
        x = self.create_input()
        exported_program = self.export_program(model, x)
        inputNodes = self.find_input_nodes(
            exported_program,
            [["fake_quantize_per_tensor_affine", "linear", "linear_1", "linear_2"]],
        )
        partitioner = self.create_partitioner(exported_program, inputNodes)
        partitions = partitioner.propose_partitions()

        # Check that all linear ops and quantize are in the same partition
        self.check_partition(
            partitions,
            {"linear", "linear_1", "linear_2", "fake_quantize_per_tensor_affine"},
        )

    def test_double_QDQ_partitioning(self):
        """
        Test that GroupBasedPartitioner correctly handles models with multiple QDQ patterns.
        """

        class TwoSharedQDQModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(10, 10)
                self.linear2 = torch.nn.Linear(10, 5)
                self.linear3 = torch.nn.Linear(10, 10)

            def forward(self, x):
                scale = 0.1
                zero_point = 0

                # Simulate quantization
                x_q = torch.fake_quantize_per_tensor_affine(
                    x, scale, zero_point, 0, 255
                )

                # First linear path
                y1 = self.linear1(x_q)

                # Non-supported op path
                z = torch.sin(y1)  # Non-supported op
                out1 = torch.bmm(z.unsqueeze(1), z.unsqueeze(2)).squeeze()

                # Second linear path using the same quantized tensor
                y2 = self.linear2(x_q)

                # Simulate quantization
                x_q2 = torch.fake_quantize_per_tensor_affine(
                    x, scale, zero_point, 0, 255
                )
                z1 = self.linear3(x_q2)
                o = torch.add(z, z1)

                return o, y2, out1

        model = self.create_model(TwoSharedQDQModel)
        x = self.create_input()
        exported_program = self.export_program(model, x)

        nodeGroups = self.find_input_nodes(
            exported_program,
            [
                ["linear", "linear_1", "fake_quantize_per_tensor_affine"],
                ["add", "linear_2", "fake_quantize_per_tensor_affine_1"],
            ],
        )

        partitioner = GroupBasedPartitioner(
            exported_program.graph_module,
            self.TestOperatorSupport(),
            node_groups=nodeGroups,
            allows_single_node_partition=True,
        )

        partitions = partitioner.propose_partitions()

        self.check_partition(
            partitions, {"linear", "linear_1", "fake_quantize_per_tensor_affine"}
        )
        self.check_partition(
            partitions, {"add", "linear_2", "fake_quantize_per_tensor_affine_1"}
        )

    # New tests for node_groups = None and comparison with CapabilityBasedPartitioner

    def setup_model_for_testing(self, model_class, additional_supported_nodes=None):
        model = self.create_model(model_class)
        x = self.create_input()
        exported_program = self.export_program(model, x)

        # Create operator support
        op_support = self.TestOperatorSupport()
        if additional_supported_nodes:
            op_support.add_supported_nodes(additional_supported_nodes)

        return exported_program, op_support

    def create_both_partitioners(
        self,
        exported_program,
        op_support,
        allows_single_node_partition=True,
        non_compute_ops=None,
        allowed_single_node_partition_ops=None,
    ):

        # Create GroupBasedPartitioner
        group_partitioner = GroupBasedPartitioner(
            exported_program.graph_module,
            op_support,
            node_groups=None,
            allows_single_node_partition=allows_single_node_partition,
            non_compute_ops=non_compute_ops,
            allowed_single_node_partition_ops=allowed_single_node_partition_ops,
        )

        # Create CapabilityBasedPartitioner
        capability_partitioner = CapabilityBasedPartitioner(
            exported_program.graph_module,
            op_support,
            allows_single_node_partition=allows_single_node_partition,
            non_compute_ops=non_compute_ops,
            allowed_single_node_partition_ops=allowed_single_node_partition_ops,
        )

        return group_partitioner, capability_partitioner

    def run_and_compare_partitioners(
        self, group_partitioner, capability_partitioner, test_name=""
    ):
        """
        Run both partitioners and compare their results.

        Args:
            group_partitioner: The GroupBasedPartitioner instance
            capability_partitioner: The CapabilityBasedPartitioner instance
            test_name: Optional name for the test (for debug output)

        Returns:
            tuple: (group_partitions, capability_partitions)
        """
        # Get partitions from both partitioners
        group_partitions = group_partitioner.propose_partitions()
        capability_partitions = capability_partitioner.propose_partitions()

        # Check that both partitioners produce exactly the same partitions
        self.assertTrue(
            self.compare_partitions(group_partitions, capability_partitions),
            "GroupBasedPartitioner and CapabilityBasedPartitioner should produce the same partitions",
        )

        return group_partitions, capability_partitions

    def compare_partitions(self, partitions1, partitions2):
        """
        Compare two sets of partitions to see if they are equivalent.
        Two sets of partitions are considered equivalent if:
        1. They have the same number of partitions
        2. For each partition in the first set, there is a partition in the second set with the same nodes
        """
        if len(partitions1) != len(partitions2):
            print(
                f"Different number of partitions: {len(partitions1)} vs {len(partitions2)}"
            )
            return False

        # Convert partitions to sets of node names for easier comparison
        partition_sets1 = [
            frozenset(node.name for node in p.nodes) for p in partitions1
        ]
        partition_sets2 = [
            frozenset(node.name for node in p.nodes) for p in partitions2
        ]

        # Check if each partition in the first set has a matching partition in the second set
        for p1 in partition_sets1:
            if p1 not in partition_sets2:
                print(f"Partition {p1} not found in second set")
                return False

        # Also check the reverse to ensure both sets have the same partitions
        for p2 in partition_sets2:
            if p2 not in partition_sets1:
                print(f"Partition {p2} not found in first set")
                return False

        return True

    def test_null_node_groups_simple_model(self):
        """
        Test that GroupBasedPartitioner with node_groups=None produces similar results
        to CapabilityBasedPartitioner for a simple model.
        """

        class SimpleModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(10, 10)
                self.linear2 = torch.nn.Linear(10, 5)

            def forward(self, x):
                x = self.linear1(x)
                x = torch.relu(x)
                x = self.linear2(x)
                return x

        # Setup model and create partitioners
        exported_program, op_support = self.setup_model_for_testing(SimpleModel)
        group_partitioner, capability_partitioner = self.create_both_partitioners(
            exported_program, op_support
        )

        # Run partitioners and compare results
        self.run_and_compare_partitioners(
            group_partitioner, capability_partitioner, "Simple Model"
        )

    def test_null_node_groups_complex_model(self):
        """
        Test that GroupBasedPartitioner with node_groups=None produces reasonable partitions
        for a more complex model with multiple paths and dependencies.
        """

        class ComplexModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(10, 10)
                self.linear2 = torch.nn.Linear(10, 10)
                self.linear3 = torch.nn.Linear(10, 5)

            def forward(self, x):
                # Path 1
                a = self.linear1(x)
                b = torch.relu(a)

                # Path 2
                c = self.linear2(x)
                d = torch.tanh(c)

                # Merge paths
                e = b + d
                f = self.linear3(e)
                return f

        # Setup model and create partitioners
        exported_program, op_support = self.setup_model_for_testing(
            ComplexModel, additional_supported_nodes=["add_1"]
        )
        group_partitioner, capability_partitioner = self.create_both_partitioners(
            exported_program, op_support
        )

        # Run partitioners and compare results
        group_partitions, capability_partitions = self.run_and_compare_partitioners(
            group_partitioner, capability_partitioner, "Complex Model"
        )

        # Additional checks for fusion patterns
        linear_relu_found = False
        linear_tanh_found = False

        for p in group_partitions:
            node_names = {node.name for node in p.nodes}
            if "linear" in node_names and "relu" in node_names:
                linear_relu_found = True
            if "linear_1" in node_names and "tanh" in node_names:
                linear_tanh_found = True

        self.assertTrue(
            linear_relu_found or linear_tanh_found,
            "Expected to find linear+relu or linear+tanh fusion patterns",
        )

    def test_null_node_groups_with_cycles(self):
        """
        Test that GroupBasedPartitioner with node_groups=None handles potential cycles correctly.
        """

        class CyclicDependencyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(10, 10)
                self.linear2 = torch.nn.Linear(10, 10)
                self.linear3 = torch.nn.Linear(20, 5)

            def forward(self, x):
                # First path
                a = self.linear1(x)
                b = torch.relu(a)

                # Second path with dependency on first
                c = self.linear2(b)
                d = torch.tanh(c)

                # Create a potential cycle by concatenating with original input
                e = torch.cat([d, x], dim=1)
                f = self.linear3(e)
                return f

        model = self.create_model(CyclicDependencyModel)
        x = self.create_input()
        exported_program = self.export_program(model, x)

        # Add more supported nodes for this test
        op_support = self.TestOperatorSupport()
        op_support.add_supported_nodes(["cat", "linear_3"])

        # Create partitioner with node_groups=None
        partitioner = GroupBasedPartitioner(
            exported_program.graph_module,
            op_support,
            node_groups=None,
            allows_single_node_partition=True,
        )

        # This should not raise an exception
        partitions = partitioner.propose_partitions()

        # Check that all supported nodes are included in partitions
        all_supported_nodes = set()
        for node in exported_program.graph_module.graph.nodes:
            if op_support.is_node_supported(None, node):
                all_supported_nodes.add(node.name)

        partition_nodes = set()
        for p in partitions:
            for node in p.nodes:
                partition_nodes.add(node.name)

        self.assertEqual(partition_nodes, all_supported_nodes)

    def test_compare_with_capability_partitioner_branching(self):
        """
        Compare GroupBasedPartitioner with node_groups=None to CapabilityBasedPartitioner
        on a model with branching paths.
        """

        class BranchingModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(10, 10)
                self.linear2 = torch.nn.Linear(10, 10)
                self.linear3 = torch.nn.Linear(10, 5)

            def forward(self, x):
                # Branch 1
                a = self.linear1(x)
                b = torch.relu(a)

                # Branch 2
                c = self.linear2(x)
                d = torch.tanh(c)

                # Merge branches
                e = b + d
                f = self.linear3(e)
                return f

        model = self.create_model(BranchingModel)
        x = self.create_input()
        exported_program = self.export_program(model, x)

        # Add more supported nodes for this test
        op_support = self.TestOperatorSupport()
        op_support.add_supported_nodes(["add_1", "linear_3"])

        # Create both partitioners
        group_partitioner = GroupBasedPartitioner(
            exported_program.graph_module,
            op_support,
            node_groups=None,
            allows_single_node_partition=True,
        )

        capability_partitioner = CapabilityBasedPartitioner(
            exported_program.graph_module,
            op_support,
            allows_single_node_partition=True,
        )

        # Get partitions from both partitioners
        group_partitions = group_partitioner.propose_partitions()
        capability_partitions = capability_partitioner.propose_partitions()

        # Check that both partitioners produce exactly the same partitions
        self.assertTrue(
            self.compare_partitions(group_partitions, capability_partitions),
            "GroupBasedPartitioner and CapabilityBasedPartitioner should produce the same partitions",
        )

    def test_null_node_groups_with_unsqueeze_squeeze(self):
        """
        Test that GroupBasedPartitioner with node_groups=None handles unsqueeze/squeeze operations correctly.
        """

        class UnsqueezeSqueezeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(10, 10)
                self.linear2 = torch.nn.Linear(10, 5)

            def forward(self, x):
                # Path with unsqueeze/squeeze operations
                a = self.linear1(x)
                b = torch.unsqueeze(a, 1)  # Add a dimension
                c = torch.relu(b)
                d = torch.squeeze(c, 1)  # Remove the dimension
                e = self.linear2(d)
                return e

        model = self.create_model(UnsqueezeSqueezeModel)
        x = self.create_input()
        exported_program = self.export_program(model, x)

        # Create both partitioners
        group_partitioner = GroupBasedPartitioner(
            exported_program.graph_module,
            self.TestOperatorSupport(),
            node_groups=None,
            allows_single_node_partition=True,
        )

        capability_partitioner = CapabilityBasedPartitioner(
            exported_program.graph_module,
            self.TestOperatorSupport(),
            allows_single_node_partition=True,
        )

        # Get partitions from both partitioners
        group_partitions = group_partitioner.propose_partitions()
        capability_partitions = capability_partitioner.propose_partitions()

        # Check that both partitioners produce exactly the same partitions
        self.assertTrue(
            self.compare_partitions(group_partitions, capability_partitions),
            "GroupBasedPartitioner and CapabilityBasedPartitioner should produce the same partitions",
        )

    def test_complex_model_with_multiple_paths(self):
        """
        Test that GroupBasedPartitioner with node_groups=None produces the same partitions
        as CapabilityBasedPartitioner for a more complex model with multiple paths and operations.
        """

        class ComplexPathsModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(10, 10)
                self.linear2 = torch.nn.Linear(10, 10)
                self.linear3 = torch.nn.Linear(10, 10)
                self.linear4 = torch.nn.Linear(10, 5)

            def forward(self, x):
                # Path 1
                a = self.linear1(x)
                b = torch.relu(a)

                # Path 2
                c = self.linear2(x)
                d = torch.tanh(c)

                # Path 3
                e = self.linear3(x)
                f = torch.relu(e)

                # Merge paths 1 and 2
                g = b + d

                # Merge with path 3
                h = g + f

                # Final output
                i = self.linear4(h)
                return i

        model = self.create_model(ComplexPathsModel)
        x = self.create_input()
        exported_program = self.export_program(model, x)

        # Add more supported nodes for this test
        op_support = self.TestOperatorSupport()
        op_support.add_supported_nodes(["add_1", "add_2", "linear_3", "linear_4"])

        # Create both partitioners
        group_partitioner = GroupBasedPartitioner(
            exported_program.graph_module,
            op_support,
            node_groups=None,
            allows_single_node_partition=True,
        )

        capability_partitioner = CapabilityBasedPartitioner(
            exported_program.graph_module,
            op_support,
            allows_single_node_partition=True,
        )

        # Get partitions from both partitioners
        group_partitions = group_partitioner.propose_partitions()
        capability_partitions = capability_partitioner.propose_partitions()

        # Check that both partitioners produce exactly the same partitions
        self.assertTrue(
            self.compare_partitions(group_partitions, capability_partitions),
            "GroupBasedPartitioner and CapabilityBasedPartitioner should produce the same partitions",
        )

    def test_with_reshape_operations(self):
        """
        Test that GroupBasedPartitioner with node_groups=None handles reshape operations
        the same way as CapabilityBasedPartitioner.
        """

        class ReshapeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(10, 10)
                self.linear2 = torch.nn.Linear(10, 5)

            def forward(self, x):
                # Path with reshape operations
                a = self.linear1(x)
                b = torch.reshape(a, (5, 2, 5))
                c = torch.relu(b)
                d = torch.reshape(c, (5, 10))
                e = self.linear2(d)
                return e

        model = self.create_model(ReshapeModel)
        x = self.create_input()
        exported_program = self.export_program(model, x)

        # Add reshape operations to supported nodes
        op_support = self.TestOperatorSupport()
        op_support.add_supported_nodes(["reshape", "reshape_1"])

        # Create both partitioners
        group_partitioner = GroupBasedPartitioner(
            exported_program.graph_module,
            op_support,
            node_groups=None,
            allows_single_node_partition=True,
        )

        capability_partitioner = CapabilityBasedPartitioner(
            exported_program.graph_module,
            op_support,
            allows_single_node_partition=True,
        )

        # Get partitions from both partitioners
        group_partitions = group_partitioner.propose_partitions()
        capability_partitions = capability_partitioner.propose_partitions()

        # Check that both partitioners produce exactly the same partitions
        self.assertTrue(
            self.compare_partitions(group_partitions, capability_partitions),
            "GroupBasedPartitioner and CapabilityBasedPartitioner should produce the same partitions",
        )

    def test_with_multiple_outputs(self):
        """
        Test that GroupBasedPartitioner with node_groups=None handles models with multiple outputs
        the same way as CapabilityBasedPartitioner.
        """

        class MultiOutputModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(10, 10)
                self.linear2 = torch.nn.Linear(10, 5)
                self.linear3 = torch.nn.Linear(10, 3)

            def forward(self, x):
                a = self.linear1(x)
                b = torch.relu(a)

                # First output path
                c = self.linear2(b)

                # Second output path
                d = self.linear3(b)

                return c, d

        model = self.create_model(MultiOutputModel)
        x = self.create_input()
        exported_program = self.export_program(model, x)

        # Add more supported nodes for this test
        op_support = self.TestOperatorSupport()
        op_support.add_supported_nodes(["linear_3"])

        # Create both partitioners
        group_partitioner = GroupBasedPartitioner(
            exported_program.graph_module,
            op_support,
            node_groups=None,
            allows_single_node_partition=True,
        )

        capability_partitioner = CapabilityBasedPartitioner(
            exported_program.graph_module,
            op_support,
            allows_single_node_partition=True,
        )

        # Get partitions from both partitioners
        group_partitions = group_partitioner.propose_partitions()
        capability_partitions = capability_partitioner.propose_partitions()

        # Check that both partitioners produce exactly the same partitions
        self.assertTrue(
            self.compare_partitions(group_partitions, capability_partitions),
            "GroupBasedPartitioner and CapabilityBasedPartitioner should produce the same partitions",
        )

    def test_with_shared_subgraphs(self):
        """
        Test that GroupBasedPartitioner with node_groups=None handles models with shared subgraphs
        the same way as CapabilityBasedPartitioner.
        """

        class SharedSubgraphModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(10, 10)
                self.linear2 = torch.nn.Linear(10, 10)
                self.linear3 = torch.nn.Linear(10, 5)

            def forward(self, x):
                # Shared computation
                a = self.linear1(x)
                b = torch.relu(a)

                # Path 1 using shared computation
                c = self.linear2(b)

                # Path 2 using shared computation
                d = torch.tanh(b)

                # Merge paths
                e = c + d
                f = self.linear3(e)
                return f

        model = self.create_model(SharedSubgraphModel)
        x = self.create_input()
        exported_program = self.export_program(model, x)

        # Add more supported nodes for this test
        op_support = self.TestOperatorSupport()
        op_support.add_supported_nodes(["add_1", "linear_3"])

        # Create both partitioners
        group_partitioner = GroupBasedPartitioner(
            exported_program.graph_module,
            op_support,
            node_groups=None,
            allows_single_node_partition=True,
        )

        capability_partitioner = CapabilityBasedPartitioner(
            exported_program.graph_module,
            op_support,
            allows_single_node_partition=True,
        )

        # Get partitions from both partitioners
        group_partitions = group_partitioner.propose_partitions()
        capability_partitions = capability_partitioner.propose_partitions()

        # Check that both partitioners produce exactly the same partitions
        self.assertTrue(
            self.compare_partitions(group_partitions, capability_partitions),
            "GroupBasedPartitioner and CapabilityBasedPartitioner should produce the same partitions",
        )

    def test_with_non_compute_ops(self):
        """
        Test that GroupBasedPartitioner with node_groups=None handles non-compute operations
        the same way as CapabilityBasedPartitioner.
        """

        class NonComputeOpsModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(10, 10)
                self.linear2 = torch.nn.Linear(10, 5)

            def forward(self, x):
                # Path with view operations (typically considered non-compute)
                a = self.linear1(x)
                b = torch.reshape(a, (5, 2, 5))
                c = torch.relu(b)
                d = torch.reshape(c, (5, 10))
                e = self.linear2(d)
                return e

        model = self.create_model(NonComputeOpsModel)
        x = self.create_input()
        exported_program = self.export_program(model, x)

        # Add reshape operations to supported nodes
        op_support = self.TestOperatorSupport()
        op_support.add_supported_nodes(["reshape", "reshape_1"])

        # Define non-compute ops
        non_compute_ops = ["reshape", "reshape_1"]

        # Create both partitioners with non_compute_ops
        group_partitioner = GroupBasedPartitioner(
            exported_program.graph_module,
            op_support,
            node_groups=None,
            allows_single_node_partition=True,
            non_compute_ops=non_compute_ops,
        )

        capability_partitioner = CapabilityBasedPartitioner(
            exported_program.graph_module,
            op_support,
            allows_single_node_partition=True,
            non_compute_ops=non_compute_ops,
        )

        # Get partitions from both partitioners
        group_partitions = group_partitioner.propose_partitions()
        capability_partitions = capability_partitioner.propose_partitions()

        # Check that both partitioners produce exactly the same partitions
        self.assertTrue(
            self.compare_partitions(group_partitions, capability_partitions),
            "GroupBasedPartitioner and CapabilityBasedPartitioner should produce the same partitions",
        )

    def test_with_allowed_single_node_partition_ops(self):
        """
        Test that GroupBasedPartitioner with node_groups=None handles allowed single node partition ops
        the same way as CapabilityBasedPartitioner.
        """

        class SingleNodeOpsModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(10, 10)
                self.linear2 = torch.nn.Linear(10, 5)

            def forward(self, x):
                # Path with operations that might be allowed as single node partitions
                a = self.linear1(x)
                b = torch.sin(a)  # Non-supported op to break partitions
                c = torch.tanh(b)  # This will be allowed as a single node partition
                d = torch.sin(c)  # Non-supported op to break partitions
                e = self.linear2(d)
                return e

        model = self.create_model(SingleNodeOpsModel)
        x = self.create_input()
        exported_program = self.export_program(model, x)

        op_support = self.TestOperatorSupport()

        # Define allowed single node partition ops
        allowed_single_node_partition_ops = ["torch.ops.aten.tanh.default"]

        # Create both partitioners with allows_single_node_partition=False but specific ops allowed
        group_partitioner = GroupBasedPartitioner(
            exported_program.graph_module,
            op_support,
            node_groups=None,
            allows_single_node_partition=False,
            allowed_single_node_partition_ops=allowed_single_node_partition_ops,
        )

        capability_partitioner = CapabilityBasedPartitioner(
            exported_program.graph_module,
            op_support,
            allows_single_node_partition=False,
            allowed_single_node_partition_ops=allowed_single_node_partition_ops,
        )

        # Get partitions from both partitioners
        group_partitions = group_partitioner.propose_partitions()
        capability_partitions = capability_partitioner.propose_partitions()

        # Check that both partitioners produce exactly the same partitions
        self.assertTrue(
            self.compare_partitions(group_partitions, capability_partitions),
            "GroupBasedPartitioner and CapabilityBasedPartitioner should produce the same partitions",
        )
        self.assertEqual(
            [[n.name for n in p.nodes] for p in group_partitions], [["tanh"]]
        )

    def test_with_complex_dependency_cycles(self):
        """
        Test that GroupBasedPartitioner with node_groups=None handles complex dependency cycles
        the same way as CapabilityBasedPartitioner.
        """

        class ComplexCycleModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(10, 10)
                self.linear2 = torch.nn.Linear(10, 10)
                self.linear3 = torch.nn.Linear(10, 10)
                self.linear4 = torch.nn.Linear(10, 5)

            def forward(self, x):
                # Create a complex dependency pattern with potential cycles
                a = self.linear1(x)
                b = torch.relu(a)

                # Path with dependency on b
                c = self.linear2(b)
                d = torch.tanh(c)

                # Another path with dependency on b
                e = self.linear3(b)
                f = torch.relu(e)

                # Create a cycle-like dependency pattern
                g = d + f
                h = g + b  # Creates a cycle-like pattern

                i = self.linear4(h)
                return i

        model = self.create_model(ComplexCycleModel)
        x = self.create_input()
        exported_program = self.export_program(model, x)

        # Add more supported nodes for this test
        op_support = self.TestOperatorSupport()
        op_support.add_supported_nodes(["add_1", "add_2", "linear_3", "linear_4"])

        # Create both partitioners
        group_partitioner = GroupBasedPartitioner(
            exported_program.graph_module,
            op_support,
            node_groups=None,
            allows_single_node_partition=True,
        )

        capability_partitioner = CapabilityBasedPartitioner(
            exported_program.graph_module,
            op_support,
            allows_single_node_partition=True,
        )

        # Get partitions from both partitioners
        group_partitions = group_partitioner.propose_partitions()
        capability_partitions = capability_partitioner.propose_partitions()

        # Check that both partitioners produce exactly the same partitions
        self.assertTrue(
            self.compare_partitions(group_partitions, capability_partitions),
            "GroupBasedPartitioner and CapabilityBasedPartitioner should produce the same partitions",
        )

    def test_with_buffer_mutations(self):
        """
        Test that GroupBasedPartitioner with node_groups=None handles buffer mutations
        the same way as CapabilityBasedPartitioner.
        """

        class BufferMutationModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("counter", torch.zeros(1))
                self.linear = torch.nn.Linear(10, 5)

            def forward(self, x):
                # Increment counter (buffer mutation)
                self.counter.add_(1.0)

                # Use the buffer in computation
                y = x + self.counter
                z = self.linear(y)
                return z

        model = self.create_model(BufferMutationModel)
        x = self.create_input()
        exported_program = self.export_program(model, x)

        # Add more supported nodes for this test
        op_support = self.TestOperatorSupport()
        op_support.add_supported_nodes(["add", "add_"])

        # Create both partitioners
        group_partitioner = GroupBasedPartitioner(
            exported_program.graph_module,
            op_support,
            node_groups=None,
            allows_single_node_partition=True,
        )

        capability_partitioner = CapabilityBasedPartitioner(
            exported_program.graph_module,
            op_support,
            allows_single_node_partition=True,
        )

        # Get partitions from both partitioners
        group_partitions = group_partitioner.propose_partitions()
        capability_partitions = capability_partitioner.propose_partitions()

        # Check that both partitioners produce exactly the same partitions
        self.assertTrue(
            self.compare_partitions(group_partitions, capability_partitions),
            "GroupBasedPartitioner and CapabilityBasedPartitioner should produce the same partitions",
        )

    def test_with_dynamic_shapes(self):
        """
        Test that GroupBasedPartitioner with node_groups=None handles models with dynamic shapes
        the same way as CapabilityBasedPartitioner.
        """

        class DynamicShapeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(10, 10)
                self.linear2 = torch.nn.Linear(10, 5)

            def forward(self, x):
                # Operations that depend on input shape
                batch_size = x.size(0)
                a = self.linear1(x)
                b = torch.relu(a)

                # Reshape based on dynamic batch size
                c = torch.reshape(b, (batch_size, -1))
                d = self.linear2(c)
                return d

        model = self.create_model(DynamicShapeModel)
        x = self.create_input()
        exported_program = self.export_program(model, x)

        # Add more supported nodes for this test
        op_support = self.TestOperatorSupport()
        op_support.add_supported_nodes(["reshape", "size"])

        # Create both partitioners
        group_partitioner = GroupBasedPartitioner(
            exported_program.graph_module,
            op_support,
            node_groups=None,
            allows_single_node_partition=True,
        )

        capability_partitioner = CapabilityBasedPartitioner(
            exported_program.graph_module,
            op_support,
            allows_single_node_partition=True,
        )

        # Get partitions from both partitioners
        group_partitions = group_partitioner.propose_partitions()
        capability_partitions = capability_partitioner.propose_partitions()

        # Check that both partitioners produce exactly the same partitions
        self.assertTrue(
            self.compare_partitions(group_partitions, capability_partitions),
            "GroupBasedPartitioner and CapabilityBasedPartitioner should produce the same partitions",
        )

    def test_with_complex_graph_structure(self):
        """
        Test that GroupBasedPartitioner with node_groups=None handles complex graph structures
        the same way as CapabilityBasedPartitioner.
        """

        class ComplexGraphModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(10, 10)
                self.linear2 = torch.nn.Linear(10, 10)
                self.linear3 = torch.nn.Linear(10, 10)
                self.linear4 = torch.nn.Linear(10, 10)
                self.linear5 = torch.nn.Linear(10, 5)

            def forward(self, x):
                # Create a complex graph with multiple paths and dependencies

                # Path 1
                a = self.linear1(x)
                b = torch.relu(a)

                # Path 2
                c = self.linear2(x)
                d = torch.tanh(c)

                # Path 3 with dependency on path 1
                e = self.linear3(b)
                f = torch.relu(e)

                # Path 4 with dependency on path 2
                g = self.linear4(d)
                h = torch.tanh(g)

                # Merge paths 3 and 4
                i = f + h

                # Merge with original paths
                j = i + b + d

                # Final output
                k = self.linear5(j)
                return k

        model = self.create_model(ComplexGraphModel)
        x = self.create_input()
        exported_program = self.export_program(model, x)

        # Add more supported nodes for this test
        op_support = self.TestOperatorSupport()
        op_support.add_supported_nodes(
            ["add_1", "add_2", "linear_3", "linear_4", "linear_5"]
        )

        # Create both partitioners
        group_partitioner = GroupBasedPartitioner(
            exported_program.graph_module,
            op_support,
            node_groups=None,
            allows_single_node_partition=True,
        )

        capability_partitioner = CapabilityBasedPartitioner(
            exported_program.graph_module,
            op_support,
            allows_single_node_partition=True,
        )

        # Get partitions from both partitioners
        group_partitions = group_partitioner.propose_partitions()
        capability_partitions = capability_partitioner.propose_partitions()

        # Check that both partitioners produce exactly the same partitions
        self.assertTrue(
            self.compare_partitions(group_partitions, capability_partitions),
            "GroupBasedPartitioner and CapabilityBasedPartitioner should produce the same partitions",
        )

    def test_with_custom_operator_support(self):
        """
        Test that GroupBasedPartitioner with node_groups=None handles custom operator support
        the same way as CapabilityBasedPartitioner.
        """

        class CustomOpSupportModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(10, 10)
                self.linear2 = torch.nn.Linear(10, 5)

            def forward(self, x):
                a = self.linear1(x)
                b = torch.relu(a)
                c = torch.sigmoid(b)  # This will be supported by custom op support
                d = self.linear2(c)
                return d

        # Define a custom operator support class
        class CustomOperatorSupport(OperatorSupportBase):
            def __init__(self):
                super().__init__()
                # Support only specific operations
                self.supported_ops = {
                    torch.ops.aten.linear.default,
                    torch.ops.aten.relu.default,
                    torch.ops.aten.sigmoid.default,
                }

            def is_node_supported(self, submodules, node):
                if node.op == "get_attr":
                    return True

                if node.op == "call_function" and node.target in self.supported_ops:
                    return True

                return False

        model = self.create_model(CustomOpSupportModel)
        x = self.create_input()
        exported_program = self.export_program(model, x)

        # Create both partitioners with custom operator support
        group_partitioner = GroupBasedPartitioner(
            exported_program.graph_module,
            CustomOperatorSupport(),
            node_groups=None,
            allows_single_node_partition=True,
        )

        capability_partitioner = CapabilityBasedPartitioner(
            exported_program.graph_module,
            CustomOperatorSupport(),
            allows_single_node_partition=True,
        )

        # Get partitions from both partitioners
        group_partitions = group_partitioner.propose_partitions()
        capability_partitions = capability_partitioner.propose_partitions()

        # Check that both partitioners produce exactly the same partitions
        self.assertTrue(
            self.compare_partitions(group_partitions, capability_partitions),
            "GroupBasedPartitioner and CapabilityBasedPartitioner should produce the same partitions",
        )

    def test_with_fusion_patterns(self):
        """
        Test that GroupBasedPartitioner with node_groups=None handles fusion patterns
        the same way as CapabilityBasedPartitioner.
        """

        class FusionPatternModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(10, 10)
                self.linear2 = torch.nn.Linear(10, 10)
                self.linear3 = torch.nn.Linear(10, 5)

            def forward(self, x):
                # Pattern 1: Linear -> ReLU (common fusion pattern)
                a = self.linear1(x)
                b = torch.relu(a)

                # Pattern 2: Linear -> Tanh (another fusion pattern)
                c = self.linear2(x)
                d = torch.tanh(c)

                # Merge results
                e = b + d
                f = self.linear3(e)
                return f

        model = self.create_model(FusionPatternModel)
        x = self.create_input()
        exported_program = self.export_program(model, x)

        # Add more supported nodes for this test
        op_support = self.TestOperatorSupport()
        op_support.add_supported_nodes(["add_1", "linear_3"])

        # Create both partitioners
        group_partitioner = GroupBasedPartitioner(
            exported_program.graph_module,
            op_support,
            node_groups=None,
            allows_single_node_partition=True,
        )

        capability_partitioner = CapabilityBasedPartitioner(
            exported_program.graph_module,
            op_support,
            allows_single_node_partition=True,
        )

        # Get partitions from both partitioners
        group_partitions = group_partitioner.propose_partitions()
        capability_partitions = capability_partitioner.propose_partitions()

        # Check that both partitioners produce exactly the same partitions
        self.assertTrue(
            self.compare_partitions(group_partitions, capability_partitions),
            "GroupBasedPartitioner and CapabilityBasedPartitioner should produce the same partitions",
        )

        # Check that fusion patterns are preserved in partitions
        linear_relu_fusion = False
        linear_tanh_fusion = False

        for p in group_partitions:
            node_names = {node.name for node in p.nodes}
            if "linear" in node_names and "relu" in node_names:
                linear_relu_fusion = True
            if "linear_1" in node_names and "tanh" in node_names:
                linear_tanh_fusion = True

        self.assertTrue(
            linear_relu_fusion, "Linear->ReLU fusion pattern should be preserved"
        )
        self.assertTrue(
            linear_tanh_fusion, "Linear->Tanh fusion pattern should be preserved"
        )

    def test_with_large_model(self):
        """
        Test that GroupBasedPartitioner with node_groups=None handles large models
        the same way as CapabilityBasedPartitioner.
        """

        class LargeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                # Create a model with many layers
                self.layers = torch.nn.ModuleList(
                    [torch.nn.Linear(10, 10) for _ in range(10)]
                )
                self.final = torch.nn.Linear(10, 5)

            def forward(self, x):
                # Process through many layers with different activation functions
                for i, layer in enumerate(self.layers):
                    x = layer(x)
                    if i % 3 == 0:
                        x = torch.relu(x)
                    elif i % 3 == 1:
                        x = torch.tanh(x)
                    else:
                        x = torch.sigmoid(x)

                return self.final(x)

        model = self.create_model(LargeModel)
        x = self.create_input()
        exported_program = self.export_program(model, x)

        # Add more supported nodes for this test
        op_support = self.TestOperatorSupport()
        op_support.add_supported_nodes(
            [f"linear_{i}" for i in range(1, 11)]
            + [
                "sigmoid",
                "sigmoid_1",
                "sigmoid_2",
                "tanh_1",
                "tanh_2",
                "relu_1",
                "relu_2",
            ]
        )

        # Create both partitioners
        group_partitioner = GroupBasedPartitioner(
            exported_program.graph_module,
            op_support,
            node_groups=None,
            allows_single_node_partition=True,
        )

        capability_partitioner = CapabilityBasedPartitioner(
            exported_program.graph_module,
            op_support,
            allows_single_node_partition=True,
        )

        # Get partitions from both partitioners
        group_partitions = group_partitioner.propose_partitions()
        capability_partitions = capability_partitioner.propose_partitions()

        # Check that both partitioners produce exactly the same partitions
        self.assertTrue(
            self.compare_partitions(group_partitions, capability_partitions),
            "GroupBasedPartitioner and CapabilityBasedPartitioner should produce the same partitions",
        )

    def test_with_different_traversal_orders(self):
        """
        Test that GroupBasedPartitioner with node_groups=None produces the same partitions
        regardless of the order in which nodes are processed.
        """

        class TraversalOrderModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(10, 10)
                self.linear2 = torch.nn.Linear(10, 10)
                self.linear3 = torch.nn.Linear(10, 10)
                self.linear4 = torch.nn.Linear(10, 5)

            def forward(self, x):
                # Create a graph with multiple independent paths
                a = self.linear1(x)
                b = torch.relu(a)

                c = self.linear2(x)
                d = torch.tanh(c)

                e = self.linear3(x)
                f = torch.relu(e)

                # Merge all paths
                g = b + d + f
                h = self.linear4(g)
                return h

        model = self.create_model(TraversalOrderModel)
        x = self.create_input()
        exported_program = self.export_program(model, x)

        # Add more supported nodes for this test
        op_support = self.TestOperatorSupport()
        op_support.add_supported_nodes(["add_1", "add_2", "linear_3", "linear_4"])

        # Create both partitioners
        group_partitioner = GroupBasedPartitioner(
            exported_program.graph_module,
            op_support,
            node_groups=None,
            allows_single_node_partition=True,
        )

        capability_partitioner = CapabilityBasedPartitioner(
            exported_program.graph_module,
            op_support,
            allows_single_node_partition=True,
        )

        # Get partitions from both partitioners
        group_partitions = group_partitioner.propose_partitions()
        capability_partitions = capability_partitioner.propose_partitions()

        # Check that both partitioners produce exactly the same partitions
        self.assertTrue(
            self.compare_partitions(group_partitions, capability_partitions),
            "GroupBasedPartitioner and CapabilityBasedPartitioner should produce the same partitions",
        )

    def test_null_node_groups_single_node_partition_control(self):
        """
        Test that GroupBasedPartitioner with node_groups=None respects the
        allows_single_node_partition parameter.
        """

        class SimpleModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(10, 10)
                self.linear2 = torch.nn.Linear(10, 5)

            def forward(self, x):
                x = self.linear1(x)
                x = torch.sin(x)  # Non-supported op to break partitions
                x = self.linear2(x)
                return x

        model = self.create_model(SimpleModel)
        x = self.create_input()
        exported_program = self.export_program(model, x)

        # Create partitioner with allows_single_node_partition=False
        partitioner_no_single = GroupBasedPartitioner(
            exported_program.graph_module,
            self.TestOperatorSupport(),
            node_groups=None,
            allows_single_node_partition=False,
        )

        # Create partitioner with allows_single_node_partition=True
        partitioner_with_single = GroupBasedPartitioner(
            exported_program.graph_module,
            self.TestOperatorSupport(),
            node_groups=None,
            allows_single_node_partition=True,
        )

        partitions_no_single = partitioner_no_single.propose_partitions()
        partitions_with_single = partitioner_with_single.propose_partitions()

        # With allows_single_node_partition=False, we should have no partitions
        # since the non-supported op breaks the graph into single-node partitions
        self.assertEqual(len(partitions_no_single), 0)

        # With allows_single_node_partition=True, we should have partitions
        self.assertGreater(len(partitions_with_single), 0)

    def test_interleaved_groups_no_false_merge(self):
        """
        Test that _can_merge_partitions correctly rejects merges when two
        partition groups interleave in topological order.

        This reproduces a real-world failure with
        XnnpackDynamicallyQuantizedPartitioner on transformer decoder models
        where cross-attention K/V projections across multiple decoder layers
        share the same encoder ``memory`` input.  Dynamic quantization inserts
        a shared ``choose_qparams`` node for that input, causing the DSJ phase
        to create partition groups whose nodes span wide topological ranges.
        When GroupBasedPartitioner later tries to merge these groups, the
        original single-direction downstream check missed the cycle because it
        assumed p2 is entirely before p1 — which is false for interleaved
        groups.

        The model is a minimal two-layer cross-attention decoder:

        .. code-block:: text

            query ──→ layer0(query, memory) ──→ layer1(x, memory) ──→ output
                              ↑                         ↑
            memory ───────────┴─────────────────────────┘
                      (shared K/V input across layers)
        """
        import math

        class DecoderLayer(torch.nn.Module):
            def __init__(self, d: int = 256):
                super().__init__()
                self.q_proj = torch.nn.Linear(d, d, bias=False)
                self.k_proj = torch.nn.Linear(d, d, bias=False)
                self.v_proj = torch.nn.Linear(d, d, bias=False)
                self.out_proj = torch.nn.Linear(d, d, bias=False)
                self.ffn1 = torch.nn.Linear(d, d * 2, bias=False)
                self.ffn2 = torch.nn.Linear(d * 2, d, bias=False)
                self.norm1 = torch.nn.LayerNorm(d)
                self.norm2 = torch.nn.LayerNorm(d)

            def forward(self, x: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
                q = self.q_proj(x)
                k = self.k_proj(mem)
                v = self.v_proj(mem)
                attn = torch.bmm(q, k.transpose(-2, -1)) / math.sqrt(q.size(-1))
                attn = torch.softmax(attn, dim=-1)
                out = self.out_proj(torch.bmm(attn, v))
                x = self.norm1(x + out)
                x = self.norm2(x + self.ffn2(torch.relu(self.ffn1(x))))
                return x

        class TwoLayerDecoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer0 = DecoderLayer()
                self.layer1 = DecoderLayer()

            def forward(
                self, query: torch.Tensor, memory: torch.Tensor
            ) -> torch.Tensor:
                x = self.layer0(query, memory)
                x = self.layer1(x, memory)
                return x

        from executorch.backends.xnnpack.partition.xnnpack_partitioner import (
            XnnpackDynamicallyQuantizedPartitioner,
        )
        from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
            get_symmetric_quantization_config,
            XNNPACKQuantizer,
        )
        from executorch.exir import to_edge_transform_and_lower
        from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

        model = TwoLayerDecoder().eval()
        query = torch.randn(1, 10, 256)
        memory = torch.randn(1, 20, 256)

        exported = torch.export.export(model, (query, memory), strict=False)

        quantizer = XNNPACKQuantizer().set_global(
            get_symmetric_quantization_config(is_per_channel=True, is_dynamic=True)
        )
        prepared = prepare_pt2e(exported.module(), quantizer)
        with torch.no_grad():
            prepared(query, memory)
        converted = convert_pt2e(prepared)

        re_exported = torch.export.export(converted, (query, memory), strict=False)

        # Before the fix this raised:
        #   AssertionError: Invalid partition, found dependency cycles
        to_edge_transform_and_lower(
            re_exported,
            partitioner=[XnnpackDynamicallyQuantizedPartitioner()],
        )

    def test_dependency_tracking_memory(self):
        """
        Test that the partitioner keeps node dependencies compactly. A set of
        all downstream nodes for every node grows with the square of the graph
        size, so such sets run out of memory on large models.
        """
        import tracemalloc

        def peak_memory(function, *args):
            # Tracing may already be on, for example with PYTHONTRACEMALLOC.
            started = not tracemalloc.is_tracing()
            if started:
                tracemalloc.start()
            tracemalloc.reset_peak()
            before = tracemalloc.get_traced_memory()[0]
            try:
                result = function(*args)
                return result, tracemalloc.get_traced_memory()[1] - before
            finally:
                if started:
                    tracemalloc.stop()

        chain = torch.fx.Graph()
        x = chain.placeholder("x")
        for i in range(1000):
            op = (
                torch.ops.aten.sub.Tensor if i % 100 == 0 else torch.ops.aten.add.Tensor
            )
            x = chain.call_function(op, (x, x))
        chain.output(x)

        long_chain = torch.fx.Graph()
        x = long_chain.placeholder("x")
        for _ in range(1000):
            x = long_chain.call_function(torch.ops.aten.add.Tensor, (x, x))
        long_chain.output(x)

        # Two supported nodes among many independent ones joined at the end.
        wide = torch.fx.Graph()
        x = wide.placeholder("x")
        branches = [
            wide.call_function(torch.ops.aten.add.Tensor, (x, x)) for _ in range(2)
        ]
        branches += [
            wide.call_function(torch.ops.aten.sin.default, (x,)) for _ in range(10000)
        ]
        wide.output(wide.call_function(torch.ops.aten.cat.default, (branches,)))

        # One supported node after a long unsupported chain.
        single = torch.fx.Graph()
        x = single.placeholder("x")
        for _ in range(5000):
            x = single.call_function(torch.ops.aten.sin.default, (x,))
        single.output(single.call_function(torch.ops.aten.add.Tensor, (x, x)))

        support = create_op_support(
            lambda _, node: node.target == torch.ops.aten.add.Tensor
        )

        def partition(graph_module):
            return GroupBasedPartitioner(graph_module, support).propose_partitions()

        # The parent's sets of downstream nodes took about 21 MiB on the chains.
        cases = {
            # Each run of adds between two subs becomes one partition.
            "chain": (chain, [99] * 10, 8 * 2**20),
            "long_chain": (long_chain, [1000], 8 * 2**20),
            # Peaks at about 0.6 MiB, and at about 3.5 MiB with the parent's sets.
            "wide": (wide, [2], 2 * 2**20),
            # Nothing to merge, so nothing is built.
            "single": (single, [], 2**20),
        }
        for name, (graph, partition_sizes, budget) in cases.items():
            with self.subTest(name):
                graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)
                partitions, peak = peak_memory(partition, graph_module)
                self.assertEqual(
                    sorted(len(p.nodes) for p in partitions), partition_sizes
                )
                self.assertLess(peak, budget)

    def test_inherited_methods(self):
        """
        Test that the methods of CapabilityBasedPartitioner, including its
        propose_partitions, work on a GroupBasedPartitioner, whose constructor
        stands in for the parent's.
        """
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        x = graph.call_function(torch.ops.aten.view.default, (x, [4]))
        x = graph.call_function(torch.ops.aten.add.Tensor, (x, x))
        x = graph.call_function(torch.ops.aten.view.default, (x, [2, 2]))
        graph.output(x)
        graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)
        support = create_op_support(lambda _, node: node.op == "call_function")

        def without_bookends(**kwargs):
            partitioner = GroupBasedPartitioner(
                graph_module, support, allows_single_node_partition=True, **kwargs
            )
            partitions = partitioner.propose_partitions()
            partitioner.remove_bookend_non_compute_ops(partitions)
            return [sorted(str(n.target) for n in p.nodes) for p in partitions]

        self.assertEqual(
            without_bookends(),
            [["aten.add.Tensor", "aten.view.default", "aten.view.default"]],
        )
        self.assertEqual(
            without_bookends(non_compute_ops=["torch.ops.aten.view.default"]),
            [["aten.add.Tensor"]],
        )

        partitioner = GroupBasedPartitioner(
            graph_module, support, allows_single_node_partition=True
        )
        self.assertEqual(
            [
                sorted(str(n.target) for n in p.nodes)
                for p in CapabilityBasedPartitioner.propose_partitions(partitioner)
            ],
            [["aten.add.Tensor", "aten.view.default", "aten.view.default"]],
        )

        fused = GroupBasedPartitioner(
            graph_module, support, allows_single_node_partition=True
        ).partition_and_fuse()
        self.assertEqual(
            [n.op for n in fused.graph.nodes], ["placeholder", "call_module", "output"]
        )

        # An add, 2 unsupported nodes and another add, so direct users are not
        # enough to see the cycle, plus 2 independent branches: the result
        # depends on the full dependency sets and on horizontal fusion.
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        y = graph.call_function(torch.ops.aten.add.Tensor, (x, x))
        y = graph.call_function(torch.ops.aten.sin.default, (y,))
        y = graph.call_function(torch.ops.aten.cos.default, (y,))
        y = graph.call_function(torch.ops.aten.add.Tensor, (y, y))
        relu = graph.call_function(torch.ops.aten.relu.default, (x,))
        tanh = graph.call_function(torch.ops.aten.tanh.default, (x,))
        graph.output((y, relu, tanh))
        graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)
        unsupported = {torch.ops.aten.sin.default, torch.ops.aten.cos.default}
        support = create_op_support(
            lambda _, node: node.op == "call_function"
            and node.target not in unsupported
        )
        partitioner = GroupBasedPartitioner(
            graph_module, support, allows_single_node_partition=True
        )
        capability_partitioner = CapabilityBasedPartitioner(
            graph_module, support, allows_single_node_partition=True
        )
        self.assertTrue(
            self.compare_partitions(
                CapabilityBasedPartitioner.propose_partitions(partitioner),
                capability_partitioner.propose_partitions(),
            ),
            "GroupBasedPartitioner and CapabilityBasedPartitioner should produce the same partitions",
        )

    def test_constructor_matches_parent(self):
        """
        Test that the constructor sets the same attributes to the same values
        as CapabilityBasedPartitioner.__init__, except the ones it leaves out
        or adds.
        """
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        graph.output(graph.call_function(torch.ops.aten.add.Tensor, (x, x)))
        graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)
        support = create_op_support(lambda _, node: node.op == "call_function")
        ignored = {
            "dependency_viewer",
            "skip_horizontal_fusion",
            "node_groups",
            "node_to_group",
            "all_nodes_in_groups",
        }

        for kwargs in (
            {},
            {
                "allows_single_node_partition": True,
                "non_compute_ops": ["torch.ops.aten.view.default"],
                "allowed_single_node_partition_ops": ["torch.ops.aten.add.Tensor"],
            },
        ):
            with self.subTest(kwargs=kwargs):
                group = vars(GroupBasedPartitioner(graph_module, support, **kwargs))
                parent = vars(
                    CapabilityBasedPartitioner(graph_module, support, **kwargs)
                )
                self.assertEqual(
                    {k: v for k, v in group.items() if k not in ignored},
                    {k: v for k, v in parent.items() if k not in ignored},
                )
                # Fails once torch's constructor stops setting dependency_viewer,
                # as it would with the lazy viewer the TODO in __init__ waits for.
                self.assertIn("dependency_viewer", parent)

    def test_group_merges_with_supported_user(self):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        a = graph.call_function(torch.ops.aten.add.Tensor, (x, x))
        b = graph.call_function(torch.ops.aten.add.Tensor, (a, a))
        c = graph.call_function(torch.ops.aten.add.Tensor, (b, b))
        graph.output(c)
        partitioner = GroupBasedPartitioner(
            torch.fx.GraphModule(torch.nn.Module(), graph),
            create_op_support(lambda _, node: node.op == "call_function"),
            node_groups=[[a, b]],
        )
        partitions = partitioner.propose_partitions()
        self.assertEqual([set(p.nodes) for p in partitions], [{a, b, c}])

    def test_partitions_follow_graph_changes(self):
        """
        Test that proposing partitions again after the graph changed checks
        cycles in the changed graph.
        """
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        a = graph.call_function(torch.ops.aten.add.Tensor, (x, x))
        b = graph.call_function(torch.ops.aten.add.Tensor, (a, a))
        graph.output(b)
        partitioner = GroupBasedPartitioner(
            torch.fx.GraphModule(torch.nn.Module(), graph),
            create_op_support(lambda _, node: node.target == torch.ops.aten.add.Tensor),
            allows_single_node_partition=True,
        )
        partitions = partitioner.propose_partitions()
        self.assertEqual([set(p.nodes) for p in partitions], [{a, b}])

        with graph.inserting_after(a):
            sin = graph.call_function(torch.ops.aten.sin.default, (a,))
        b.args = (sin, sin)
        partitions = partitioner.propose_partitions()
        # Merging a and b now would make a cycle through the unsupported sin.
        self.assertCountEqual([set(p.nodes) for p in partitions], [{a}, {b}])

    def test_random_graphs_give_partitions_without_cycles(self):
        """
        Test that no proposed partition has a dependency cycle, on random
        graphs with random operator support and random node groups.
        """

        def reachable(node, next_nodes):
            seen, stack = set(), [node]
            while stack:
                for other in next_nodes(stack.pop()):
                    if other not in seen:
                        seen.add(other)
                        stack.append(other)
            return seen

        def supports(nodes):
            return create_op_support(lambda _, node: node in nodes)

        rng = random.Random(0)
        for _ in range(300):
            graph = torch.fx.Graph()
            nodes = [graph.placeholder("x"), graph.placeholder("y")]
            for _ in range(rng.randint(2, 40)):
                inputs = (rng.choice(nodes), rng.choice(nodes))
                nodes.append(graph.call_function(torch.ops.aten.add.Tensor, inputs))
            graph.output(nodes[-1])
            graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)
            compute_nodes = nodes[2:]

            node_groups, grouped = [], set()
            for _ in range(rng.randint(0, 3)):
                first, last = sorted(
                    rng.sample(compute_nodes, 2), key=compute_nodes.index
                )
                # Every node on a path between the two ends, so that the group
                # alone has no cycle.
                group = {first, last} | (
                    reachable(first, lambda n: n.users)
                    & reachable(last, lambda n: n.all_input_nodes)
                )
                if not group & grouped:
                    node_groups.append(list(group))
                    grouped |= group
            supported = grouped | {n for n in compute_nodes if rng.random() < 0.7}

            partitioner = GroupBasedPartitioner(
                graph_module,
                supports(supported),
                allows_single_node_partition=rng.random() < 0.5,
                node_groups=node_groups,
            )
            for partition in partitioner.propose_partitions():
                self.assertTrue(validate_partition(list(partition.nodes)))

    def test_no_cycle_through_another_partition(self):
        """
        Test that merging stops when the merged partition and another partition
        would depend on each other once both are fused:

            x -> a -> sin -> c        (c and d are one node group)
            x -> d -> sin -> b        (a and b would be merged)
        """
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        add, sin = torch.ops.aten.add.Tensor, torch.ops.aten.sin.default
        a = graph.call_function(add, (x, x))
        c = graph.call_function(add, (graph.call_function(sin, (a,)), x))
        d = graph.call_function(add, (x, x))
        b = graph.call_function(add, (graph.call_function(sin, (d,)), x))
        graph.output((b, c))
        graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)

        partitions = GroupBasedPartitioner(
            graph_module,
            create_op_support(lambda _, node: node.target == add),
            node_groups=[[c, d]],
            allows_single_node_partition=True,
        ).propose_partitions()

        self.assertCountEqual([set(p.nodes) for p in partitions], [{a}, {b}, {c, d}])
        # Before the fix this raised "Invalid partition, found dependency cycles".
        fuse_by_partitions(graph_module, [p.nodes for p in partitions])

    def test_merge_check_through_node_groups_that_depend_on_each_other(self):
        """
        Test that a merge check can walk through node groups that depend on
        each other until they are merged ({d, g} and {e, f}: d -> f, e -> g):

            x -> a -> b -> c, b -> d, b -> e, c -> e      (a and c are one group)
            d -> f, e -> f, e -> g, b -> g, f -> h, c -> h

        Before the fix, a, b and c merged, but {d, g} and {e, f, h} were left
        depending on each other and fusing raised "Invalid partition, found
        dependency cycles".
        """
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        add = torch.ops.aten.add.Tensor
        a = graph.call_function(add, (x, x))
        b = graph.call_function(add, (x, a))
        c = graph.call_function(add, (b, b))
        d = graph.call_function(add, (b, b))
        e = graph.call_function(add, (c, b))
        f = graph.call_function(add, (d, e))
        g = graph.call_function(add, (b, e))
        h = graph.call_function(add, (f, c))
        graph.output((g, h))
        graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)

        partitions = GroupBasedPartitioner(
            graph_module,
            create_op_support(lambda _, node: node.target == add),
            node_groups=[[a, c], [d, g], [e, f]],
            allows_single_node_partition=True,
        ).propose_partitions()

        self.assertCountEqual(
            [set(p.nodes) for p in partitions], [{a, b, c}, {d, e, f, g}, {h}]
        )
        fuse_by_partitions(graph_module, [p.nodes for p in partitions])

    def test_cycle_check_through_chained_and_filtered_partitions(self):
        """
        Test that the path from a to b is followed through two node groups in a
        row, so a and b are not merged:

            x -> a -> sin -> c1       (c1 and d1 are one node group)
            x -> d1 -> sin -> c2      (c2 and d2 are one node group)
            x -> d2 -> sin -> b

        and that a path through a node group that is filtered out (one add and
        one non-compute mul) does not stop a and b from merging:

            x -> a -> sin -> c        (c and m are one node group)
            x -> m -> sin -> b
        """
        add, mul, sin = (
            torch.ops.aten.add.Tensor,
            torch.ops.aten.mul.Tensor,
            torch.ops.aten.sin.default,
        )
        supported = create_op_support(lambda _, node: node.target in (add, mul))

        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        a = graph.call_function(add, (x, x))
        c1 = graph.call_function(add, (graph.call_function(sin, (a,)), x))
        d1 = graph.call_function(add, (x, x))
        c2 = graph.call_function(add, (graph.call_function(sin, (d1,)), x))
        d2 = graph.call_function(add, (x, x))
        b = graph.call_function(add, (graph.call_function(sin, (d2,)), x))
        graph.output((b, c1, c2))
        graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)
        partitions = GroupBasedPartitioner(
            graph_module,
            supported,
            node_groups=[[c1, d1], [c2, d2]],
            allows_single_node_partition=True,
        ).propose_partitions()
        self.assertCountEqual(
            [set(p.nodes) for p in partitions], [{a}, {b}, {c1, d1}, {c2, d2}]
        )
        fuse_by_partitions(graph_module, [p.nodes for p in partitions])

        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        a = graph.call_function(add, (x, x))
        c = graph.call_function(add, (graph.call_function(sin, (a,)), x))
        m = graph.call_function(mul, (x, x))
        b = graph.call_function(add, (graph.call_function(sin, (m,)), x))
        graph.output((b, c))
        graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)
        partitions = GroupBasedPartitioner(
            graph_module,
            supported,
            non_compute_ops=["torch.ops.aten.mul.Tensor"],
            node_groups=[[c, m]],
        ).propose_partitions()
        self.assertCountEqual([set(p.nodes) for p in partitions], [{a, b}])
        fuse_by_partitions(graph_module, [p.nodes for p in partitions])

    def test_merge_node_groups_that_already_depend_on_each_other(self):
        """
        Test that node groups which already depend on each other in a cycle
        ({a, d} -> {b, e} -> {c, f} -> {a, d}) are merged until it is gone:

            x -> a -> e, x -> b -> f, x -> c -> d
        """
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        add = torch.ops.aten.add.Tensor
        a = graph.call_function(add, (x, x))
        b = graph.call_function(add, (x, x))
        c = graph.call_function(add, (x, x))
        d = graph.call_function(add, (c, x))
        e = graph.call_function(add, (a, x))
        f = graph.call_function(add, (b, x))
        graph.output((d, e, f))
        graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)

        partitions = GroupBasedPartitioner(
            graph_module,
            create_op_support(lambda _, node: node.target == add),
            node_groups=[[e, b], [a, d], [c, f]],
        ).propose_partitions()

        self.assertCountEqual([set(p.nodes) for p in partitions], [{a, b, c, d, e, f}])
        fuse_by_partitions(graph_module, [p.nodes for p in partitions])

    def test_filtered_node_group_merged_only_where_it_closes_a_cycle(self):
        """
        Test that a node group which is filtered out (one add and one getitem)
        is merged when it already lies on a cycle with the other partition:

            x -> a -> b -> c, a -> split -> getitem -> d -> f, b -> f
            ({a, c}, {b, f} and {getitem, d} are node groups)

        {a, c} and {b, f} depend on each other and only fuse together with
        split, getitem and d. Before the fix, merging {getitem, d} was refused
        and fusing raised "Invalid partition, found dependency cycles".

        And that it is not merged otherwise:

            x -> a -> a3, x -> split -> getitem -> a2 -> a3, a -> a4
            ({a, a3} and {a4, getitem} are node groups, split is not supported)

        a2 reaches {a4, getitem} only at a4, through {a, a3}, so merging them
        would make a partition that depends on {a, a3} both ways.
        """
        add, split = torch.ops.aten.add.Tensor, torch.ops.aten.split.Tensor

        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        a = graph.call_function(add, (x, x))
        b = graph.call_function(add, (a, x))
        c = graph.call_function(add, (b, x))
        s = graph.call_function(split, (a, 1))
        getitem = graph.call_function(operator.getitem, (s, 0))
        d = graph.call_function(add, (getitem, x))
        f = graph.call_function(add, (d, b))
        graph.output((c, f))
        graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)
        partitions = GroupBasedPartitioner(
            graph_module,
            create_op_support(
                lambda _, node: node.target in (add, split, operator.getitem)
            ),
            node_groups=[[a, c], [b, f], [getitem, d]],
        ).propose_partitions()
        self.assertCountEqual(
            [set(p.nodes) for p in partitions], [{a, b, c, s, getitem, d, f}]
        )
        fuse_by_partitions(graph_module, [p.nodes for p in partitions])

        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        a = graph.call_function(add, (x, x))
        getitem = graph.call_function(
            operator.getitem, (graph.call_function(split, (x, 1)), 0)
        )
        a2 = graph.call_function(add, (getitem, getitem))
        a3 = graph.call_function(add, (a2, a))
        a4 = graph.call_function(add, (a, x))
        graph.output((a3, a4))
        graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)
        partitions = GroupBasedPartitioner(
            graph_module,
            create_op_support(lambda _, node: node.target in (add, operator.getitem)),
            node_groups=[[a, a3], [a4, getitem]],
        ).propose_partitions()
        self.assertCountEqual([set(p.nodes) for p in partitions], [{a, a2, a3}])
        fuse_by_partitions(graph_module, [p.nodes for p in partitions])
