# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-unsafe

import copy
import itertools
import unittest
from typing import cast

import executorch.backends.transforms.channels_last_ops  # noqa: F401

import torch
from executorch.backends.test.graph_builder import GraphBuilder, single_op_builder
from executorch.backends.transforms.fuse_cascaded_transpose_or_permute_ops import (
    FuseCascadedTransposeOrPermuteOps,
)
from executorch.backends.transforms.fuse_cascaded_view_ops import FuseCascadedViewOps
from executorch.backends.transforms.fuse_transpose_or_permute_op_pairs_pass import (
    FuseTransposeOrPermuteOpPairsPass,
)
from executorch.backends.transforms.fused_quant.graph_utils import (
    has_only_per_tensor_qparams,
)
from executorch.backends.transforms.permute_pass_utils import get_arg
from executorch.backends.transforms.postpone_permute_below_squeeze_view import (
    PostponePermuteOpBelowSqueezeOrUnsqueezeLikeView,
)
from executorch.backends.transforms.remove_permutes_around_elementwise_ops import (
    RemovePermutesAroundElementwiseOps,
)
from executorch.backends.transforms.replace_nop_transpose_or_permute_with_view import (
    ReplaceNopTransposeOrPermuteWithViewPass,
)
from executorch.backends.transforms.replace_squeeze_unsqueeze_with_view import (
    ReplaceSqueezeAndUnsqueezeWithViewPass,
)

from executorch.exir import EdgeCompileConfig, to_edge
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import PassResult
from parameterized import parameterized
from torch.utils import _pytree as pytree


def count_node(graph_module: torch.fx.GraphModule, target: torch.fx.node.Target) -> int:
    """Count the number of nodes with target `target` in the graph."""
    total = 0
    for node in graph_module.graph.nodes:
        if node.op == "call_function" and node.target == target:
            total += 1
    return total


def validate_numerics(
    original: torch.fx.GraphModule,
    modified: torch.fx.GraphModule,
    inputs: tuple[torch.Tensor, ...] | list[torch.Tensor],
    pass_name: str,
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> None:
    """Validate that two graph modules produce numerically equivalent outputs."""
    original.eval()
    modified.eval()
    with torch.no_grad():
        orig_out = original(*inputs)
        mod_out = modified(*inputs)

    flat_orig_out, _ = pytree.tree_flatten(orig_out)
    flat_mod_out, _ = pytree.tree_flatten(mod_out)

    for i, (orig_tensor, mod_tensor) in enumerate(zip(flat_orig_out, flat_mod_out)):
        if not torch.allclose(orig_tensor, mod_tensor, rtol=rtol, atol=atol):
            max_diff = torch.max(torch.abs(orig_tensor - mod_tensor)).item()
            raise AssertionError(
                f"Pass validation failed for pass {pass_name}. "
                f"Output tensor {i} differs by max {max_diff:.6e}. "
                f"Expected rtol={rtol}, atol={atol}."
            )


def get_compute_nodes(
    graph_module: torch.fx.GraphModule,
) -> list:
    """Return the target of each call_function node in order."""
    return [
        n.target
        for n in graph_module.graph.nodes
        if n.op == "call_function"
        and n.target
        not in (
            torch.ops.aten.sym_size.int,
            torch.ops.aten.sym_stride.int,
            torch.ops.aten.sym_numel.default,
        )
    ]


# ──────────────────────────────────────────────────────────────────────
# Tests for FuseCascadedTransposeOrPermuteOps
# ──────────────────────────────────────────────────────────────────────


class FuseCascadedTransposeOrPermuteOpsTest(unittest.TestCase):
    def test_permute_transpose_fusion(self) -> None:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(3, 1, 3, 1, 4))
        permute = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 4, 1, 3])
        )
        transpose = builder.call_operator(
            op=exir_ops.edge.aten.transpose_copy.int, args=(permute, 1, 0)
        )
        builder.output([transpose])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        p = FuseCascadedTransposeOrPermuteOps()
        result = cast(PassResult, p(original))
        self.assertTrue(result.modified)
        gm = result.graph_module
        self.assertEqual(count_node(gm, exir_ops.edge.aten.permute_copy.default), 1)
        self.assertEqual(count_node(gm, exir_ops.edge.aten.transpose_copy.int), 0)
        validate_numerics(
            gm_before,
            gm,
            [torch.randn(3, 1, 3, 1, 4)],
            "FuseCascadedTransposeOrPermuteOps",
        )

    def test_apply_inplace_preserves_identity_and_output_metadata(self) -> None:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(2, 3, 4))
        permute1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 1])
        )
        permute2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(permute1, [2, 1, 0])
        )
        builder.output([permute2])
        graph_module = builder.get_graph_module()
        placeholder = next(
            node for node in graph_module.graph.nodes if node.op == "placeholder"
        )
        placeholder.meta["apply_inplace_test"] = "preserved"
        placeholder_meta = placeholder.meta
        output_permute = graph_module.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.permute_copy.default
        )[1]
        output_permute.meta["apply_inplace_test"] = "output"
        output_meta = output_permute.meta

        modified = FuseCascadedTransposeOrPermuteOps().apply_inplace(graph_module)
        graph_module.graph.eliminate_dead_code()
        graph_module.recompile()

        self.assertTrue(modified)
        self.assertIn(placeholder, graph_module.graph.nodes)
        self.assertIs(placeholder.meta, placeholder_meta)
        self.assertEqual(placeholder.meta["apply_inplace_test"], "preserved")
        fused_permute = graph_module.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.permute_copy.default
        )[0]
        self.assertIs(fused_permute.meta, output_meta)
        self.assertEqual(fused_permute.meta["apply_inplace_test"], "output")

    def test_cascaded_permutes_multiple_users(self) -> None:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(2, 3, 4, 5))
        permute1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 3, 1])
        )
        permute2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(permute1, [0, 3, 1, 2])
        )
        permute3 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(permute1, [0, 2, 1, 3])
        )
        permute4 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(permute1, [3, 2, 0, 1])
        )
        permute5 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(permute4, [0, 1, 3, 2])
        )
        builder.output([permute2, permute3, permute5])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        p = FuseCascadedTransposeOrPermuteOps()
        result = cast(PassResult, p(original))
        self.assertTrue(result.modified)
        validate_numerics(
            gm_before,
            result.graph_module,
            [torch.randn(2, 3, 4, 5)],
            "FuseCascadedTransposeOrPermuteOps",
        )

    def test_permute_view_permute_fuse(self) -> None:
        """permute_3D([0,2,1]) → view(unsqueeze) → permute_4D([0,2,3,1]) should
        be replaced with a single view_copy (permutations cancel out)."""
        builder = GraphBuilder()
        x_data = torch.randn(1, 40, 18)
        x = builder.placeholder("x", x_data)
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 1])
        )
        v = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(p1, [1, 18, 1, 40])
        )
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(v, [0, 2, 3, 1])
        )
        builder.output([p2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        p = FuseCascadedTransposeOrPermuteOps()
        result = cast(PassResult, p(original))
        self.assertTrue(result.modified)
        gm = result.graph_module

        self.assertEqual(count_node(gm, exir_ops.edge.aten.permute_copy.default), 0)
        self.assertEqual(count_node(gm, exir_ops.edge.aten.view_copy.default), 1)
        validate_numerics(
            gm_before,
            gm,
            [x_data],
            "FuseCascadedAcrossView",
        )

    def test_permute_view_squeeze_permute_fuse(self) -> None:
        """permute_4D → view(squeeze) → permute_3D should fuse when
        the combined permutation is identity."""
        builder = GraphBuilder()
        x_data = torch.randn(1, 1, 40, 18)
        x = builder.placeholder("x", x_data)
        # NHWC-like permute
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 3, 1, 2])
        )
        # Squeeze dim 2 (size 1)
        v = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(p1, [1, 18, 40])
        )
        # Inverse 3D permute
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(v, [0, 2, 1])
        )
        builder.output([p2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        p = FuseCascadedTransposeOrPermuteOps()
        result = cast(PassResult, p(original))
        self.assertTrue(result.modified)
        gm = result.graph_module

        self.assertEqual(count_node(gm, exir_ops.edge.aten.permute_copy.default), 0)
        validate_numerics(
            gm_before,
            gm,
            [x_data],
            "FuseCascadedSqueezeView",
        )

    def test_transpose_view_permute_fuse(self) -> None:
        """transpose → view(unsqueeze) → permute should fuse when combined
        permutations cancel out."""
        builder = GraphBuilder()
        x_data = torch.randn(1, 40, 18)
        x = builder.placeholder("x", x_data)
        t1 = builder.call_operator(
            op=exir_ops.edge.aten.transpose_copy.int, args=(x, 1, 2)
        )
        v = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(t1, [1, 18, 1, 40])
        )
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(v, [0, 2, 3, 1])
        )
        builder.output([p2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        p = FuseCascadedTransposeOrPermuteOps()
        result = cast(PassResult, p(original))
        self.assertTrue(result.modified)
        gm = result.graph_module

        self.assertEqual(count_node(gm, exir_ops.edge.aten.permute_copy.default), 0)
        self.assertEqual(count_node(gm, exir_ops.edge.aten.transpose_copy.int), 0)
        validate_numerics(
            gm_before,
            gm,
            [x_data],
            "FuseTransposeViewPermute",
        )

    def test_no_fuse_non_squeeze_view(self) -> None:
        """permute → view (not squeeze/unsqueeze, changes shape) → permute
        should NOT fuse."""
        builder = GraphBuilder()
        x_data = torch.randn(1, 6, 8)
        x = builder.placeholder("x", x_data)
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 1])
        )
        # This view reshapes 8x6 → 4x12, NOT a squeeze/unsqueeze
        v = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(p1, [1, 4, 12])
        )
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(v, [0, 2, 1])
        )
        builder.output([p2])
        original = builder.get_graph_module()

        p = FuseCascadedTransposeOrPermuteOps()
        result = cast(PassResult, p(original))
        # The view is not a squeeze/unsqueeze so cross-view fusion should not fire
        self.assertFalse(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 2
        )

    def test_no_fuse_non_cancelling_across_view(self) -> None:
        """permute → view(unsqueeze) → permute where combined permutations
        are NOT identity should NOT be fused away."""
        builder = GraphBuilder()
        x_data = torch.randn(1, 40, 18)
        x = builder.placeholder("x", x_data)
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 1])
        )
        v = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(p1, [1, 18, 1, 40])
        )
        # This permute does NOT cancel with p1
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(v, [0, 1, 3, 2])
        )
        builder.output([p2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        p = FuseCascadedTransposeOrPermuteOps()
        result = cast(PassResult, p(original))
        # Should NOT have removed both permutes
        self.assertFalse(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 2
        )
        validate_numerics(
            gm_before,
            result.graph_module,
            [x_data],
            "FuseNonCancellingAcrossView",
        )


# ──────────────────────────────────────────────────────────────────────
# Tests for FuseCascadedViewOps
# ──────────────────────────────────────────────────────────────────────


class FuseCascadedViewOpsTest(unittest.TestCase):
    def test_view_fusion(self) -> None:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(8, 5, 3))
        v1 = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(x, [1, 8, 15])
        )
        v2 = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(v1, [1, 1, 120])
        )
        v3 = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(v2, [120])
        )
        builder.output([v3])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        p = FuseCascadedViewOps()
        result = cast(PassResult, p(original))
        self.assertTrue(result.modified)
        gm = result.graph_module
        self.assertEqual(count_node(gm, exir_ops.edge.aten.view_copy.default), 1)
        validate_numerics(
            gm_before,
            gm,
            [torch.randn(8, 5, 3)],
            "FuseCascadedViewOps",
        )

    def test_view_fusion_branched(self) -> None:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(8, 5, 3))
        y = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(x, [1, 8, 15])
        )
        branch1 = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(y, [1, 1, 120])
        )
        branch2 = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(y, [120, 1, 1])
        )
        builder.output([branch1, branch2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        p = FuseCascadedViewOps()
        result = cast(PassResult, p(original))
        self.assertTrue(result.modified)
        gm = result.graph_module
        self.assertEqual(count_node(gm, exir_ops.edge.aten.view_copy.default), 2)
        validate_numerics(
            gm_before,
            gm,
            [torch.randn(8, 5, 3)],
            "FuseCascadedViewOps",
        )


# ──────────────────────────────────────────────────────────────────────
# Tests for PostponePermuteOpBelowSqueezeOrUnsqueezeLikeView
# ──────────────────────────────────────────────────────────────────────


class PostponePermuteBelowSqueezeViewTest(unittest.TestCase):
    def test_permute3_view4_chains(self) -> None:
        """view→permute→view→permute reordered to view→view→permute→permute."""
        builder = GraphBuilder()
        x_data = torch.randn(3, 1, 768)
        x = builder.placeholder("x", x_data)
        v1 = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(x, [3, 12, 64])
        )
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(v1, [1, 0, 2])
        )
        v2 = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(p1, [1, 12, 3, 64])
        )
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(v2, [0, 1, 3, 2])
        )
        builder.output([p2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        pass_instance = PostponePermuteOpBelowSqueezeOrUnsqueezeLikeView()
        result = cast(PassResult, pass_instance.call(original))
        self.assertTrue(result.modified)
        gm = result.graph_module
        gm.graph.eliminate_dead_code()

        self.assertEqual(count_node(gm, exir_ops.edge.aten.view_copy.default), 2)
        self.assertEqual(count_node(gm, exir_ops.edge.aten.permute_copy.default), 2)
        targets = get_compute_nodes(gm)
        view_indices = [
            i
            for i, t in enumerate(targets)
            if t == exir_ops.edge.aten.view_copy.default
        ]
        permute_indices = [
            i
            for i, t in enumerate(targets)
            if t == exir_ops.edge.aten.permute_copy.default
        ]
        self.assertTrue(all(v < p for v in view_indices for p in permute_indices))

        validate_numerics(
            gm_before,
            gm,
            [x_data],
            "PostponePermuteOpBelowSqueezeOrUnsqueezeLikeView",
        )

    def test_permute4_view3_chains(self) -> None:
        """4d→permute→view→3d→permute reordered to view→view→permute→permute."""
        builder = GraphBuilder()
        x_data = torch.randn(3, 1, 768)
        x = builder.placeholder("x", x_data)
        v1 = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(x, [1, 3, 12, 64])
        )
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(v1, [3, 1, 0, 2])
        )
        v2 = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(p1, [64, 3, 12])
        )
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(v2, [2, 1, 0])
        )
        builder.output([p2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        pass_instance = PostponePermuteOpBelowSqueezeOrUnsqueezeLikeView()
        result = cast(PassResult, pass_instance.call(original))
        self.assertTrue(result.modified)
        gm = result.graph_module

        self.assertEqual(count_node(gm, exir_ops.edge.aten.view_copy.default), 2)
        self.assertEqual(count_node(gm, exir_ops.edge.aten.permute_copy.default), 2)
        targets = get_compute_nodes(gm)
        view_indices = [
            i
            for i, t in enumerate(targets)
            if t == exir_ops.edge.aten.view_copy.default
        ]
        permute_indices = [
            i
            for i, t in enumerate(targets)
            if t == exir_ops.edge.aten.permute_copy.default
        ]
        self.assertTrue(all(v < p for v in view_indices for p in permute_indices))

        validate_numerics(
            gm_before,
            gm,
            [x_data],
            "PostponePermuteOpBelowSqueezeOrUnsqueezeLikeView",
        )

    def test_postpone_permute_with_symbolic_shapes(self) -> None:
        class DynamicPermuteViewModule(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                y = x.view(x.shape[0], 12, 64)
                y = y.permute(1, 0, 2)
                y = y.view(1, 12, x.shape[0], 64)
                return y.permute(0, 1, 3, 2)

        exported_program = torch.export.export(
            DynamicPermuteViewModule(),
            (torch.randn(3, 1, 768),),
            dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=8)}},
        )
        edge_program = to_edge(
            exported_program,
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        )
        graph_module = edge_program.exported_program().graph_module

        result = cast(
            PassResult,
            PostponePermuteOpBelowSqueezeOrUnsqueezeLikeView().call(graph_module),
        )

        self.assertTrue(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.view_copy.default), 2
        )
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 2
        )

    def test_negative_not_squeeze_like(self) -> None:
        """View that reshapes (not just squeeze/unsqueeze) should NOT be reordered."""
        builder = GraphBuilder()
        x_data = torch.randn(3, 1, 768)
        x = builder.placeholder("x", x_data)
        v1 = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(x, [1, 3, 12, 64])
        )
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(v1, [3, 1, 0, 2])
        )
        v2 = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(p1, [64, 6, 6])
        )
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(v2, [2, 1, 0])
        )
        builder.output([p2])
        original = builder.get_graph_module()

        pass_instance = PostponePermuteOpBelowSqueezeOrUnsqueezeLikeView()
        result = cast(PassResult, pass_instance.call(original))
        self.assertFalse(result.modified)

        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.view_copy.default), 2
        )
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default),
            2,
        )
        targets = get_compute_nodes(result.graph_module)
        self.assertEqual(targets[0], exir_ops.edge.aten.view_copy.default)
        self.assertEqual(targets[1], exir_ops.edge.aten.permute_copy.default)

    def test_negative_permute_dims_below_unsqueeze_axis(self) -> None:
        builder = GraphBuilder()
        x_data = torch.randn(2, 3, 4)
        x = builder.placeholder("x", x_data)
        p = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [-3, 2, 1])
        )
        v = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(p, [2, 4, 1, 3])
        )
        builder.output([v])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        result = cast(
            PassResult,
            PostponePermuteOpBelowSqueezeOrUnsqueezeLikeView().call(original),
        )

        self.assertTrue(result.modified)
        gm = result.graph_module
        self.assertEqual(
            get_compute_nodes(gm),
            [
                exir_ops.edge.aten.view_copy.default,
                exir_ops.edge.aten.permute_copy.default,
            ],
        )
        (permute,) = gm.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.permute_copy.default
        )
        self.assertEqual(permute.args[1], [0, 3, 2, 1])
        validate_numerics(
            gm_before,
            gm,
            [x_data],
            "PostponePermuteOpBelowSqueezeOrUnsqueezeLikeView",
        )

    def test_negative_permute_dims_below_squeeze_axis(self) -> None:
        builder = GraphBuilder()
        x_data = torch.randn(2, 3, 1, 4)
        x = builder.placeholder("x", x_data)
        p = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [-4, 2, 1, 3])
        )
        v = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(p, [2, 3, 4])
        )
        builder.output([v])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        result = cast(
            PassResult,
            PostponePermuteOpBelowSqueezeOrUnsqueezeLikeView().call(original),
        )

        self.assertTrue(result.modified)
        gm = result.graph_module
        self.assertEqual(
            get_compute_nodes(gm),
            [
                exir_ops.edge.aten.view_copy.default,
                exir_ops.edge.aten.permute_copy.default,
            ],
        )
        (permute,) = gm.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.permute_copy.default
        )
        self.assertEqual(permute.args[1], [0, 1, 2])
        validate_numerics(
            gm_before,
            gm,
            [x_data],
            "PostponePermuteOpBelowSqueezeOrUnsqueezeLikeView",
        )


class FuseTransposeOrPermuteOpPairsTest(unittest.TestCase):
    def test_per_tensor_qdq_is_bypassed(self) -> None:
        for op, x_data in (
            (
                exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
                torch.randn(1, 2, 3, 4),
            ),
            (
                exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
                torch.randint(-128, 127, (1, 2, 3, 4), dtype=torch.int8),
            ),
        ):
            with self.subTest(op=op):
                builder = GraphBuilder()
                x = builder.placeholder("x", x_data)
                to_nhwc = builder.call_operator(
                    op=exir_ops.edge.aten.permute_copy.default,
                    args=(x, [0, 2, 3, 1]),
                )
                qdq = builder.call_operator(
                    op=op,
                    args=(to_nhwc, 0.25, 0, -128, 127, torch.int8),
                )
                to_nchw = builder.call_operator(
                    op=exir_ops.edge.aten.permute_copy.default,
                    args=(qdq, [0, 3, 1, 2]),
                )
                builder.output([to_nchw])
                graph_module = builder.get_graph_module()
                before = copy.deepcopy(graph_module)

                result = cast(
                    PassResult, FuseTransposeOrPermuteOpPairsPass()(graph_module)
                )

                self.assertTrue(result.modified)
                self.assertEqual(
                    count_node(
                        result.graph_module, exir_ops.edge.aten.permute_copy.default
                    ),
                    0,
                )
                validate_numerics(
                    before,
                    result.graph_module,
                    [x_data],
                    "FuseTransposeOrPermuteOpPairsPass",
                )

    def test_per_channel_qdq_is_not_bypassed_without_axis_remap(self) -> None:
        for op, x_data in (
            (
                exir_ops.edge.quantized_decomposed.quantize_per_channel.default,
                torch.randn(1, 2, 3, 4),
            ),
            (
                exir_ops.edge.quantized_decomposed.dequantize_per_channel.default,
                torch.randint(-128, 127, (1, 2, 3, 4), dtype=torch.int8),
            ),
        ):
            with self.subTest(op=op):
                builder = GraphBuilder()
                x = builder.placeholder("x", x_data)
                scales = builder.placeholder("scales", torch.tensor([0.25, 0.5]))
                zero_points = builder.placeholder(
                    "zero_points", torch.tensor([0, 0], dtype=torch.int64)
                )
                to_nhwc = builder.call_operator(
                    op=exir_ops.edge.aten.permute_copy.default,
                    args=(x, [0, 2, 3, 1]),
                )
                qdq = builder.call_operator(
                    op=op,
                    # NHWC axis 3 would need to become NCHW axis 1 if the
                    # surrounding permutes were removed.
                    args=(to_nhwc, scales, zero_points, 3, -128, 127, torch.int8),
                )
                to_nchw = builder.call_operator(
                    op=exir_ops.edge.aten.permute_copy.default,
                    args=(qdq, [0, 3, 1, 2]),
                )
                builder.output([to_nchw])
                graph_module = builder.get_graph_module()
                before = copy.deepcopy(graph_module)

                result = cast(
                    PassResult, FuseTransposeOrPermuteOpPairsPass()(graph_module)
                )

                self.assertFalse(result.modified)
                self.assertEqual(
                    count_node(
                        result.graph_module, exir_ops.edge.aten.permute_copy.default
                    ),
                    2,
                )
                validate_numerics(
                    before,
                    result.graph_module,
                    [x_data, torch.tensor([0.25, 0.5]), torch.tensor([0, 0])],
                    "FuseTransposeOrPermuteOpPairsPass",
                )

    def test_per_channel_qdq_chain_is_not_bypassed(self) -> None:
        builder = GraphBuilder()
        x_data = torch.randn(1, 2, 3, 4)
        scales_data = torch.tensor([0.25, 0.5])
        zero_points_data = torch.tensor([0, 0], dtype=torch.int64)
        x = builder.placeholder("x", x_data)
        scales = builder.placeholder("scales", scales_data)
        zero_points = builder.placeholder("zero_points", zero_points_data)
        to_nhwc = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default,
            args=(x, [0, 2, 3, 1]),
        )
        quantize = builder.call_operator(
            op=exir_ops.edge.quantized_decomposed.quantize_per_channel.default,
            args=(to_nhwc, scales, zero_points, 3, -128, 127, torch.int8),
        )
        dequantize = builder.call_operator(
            op=exir_ops.edge.quantized_decomposed.dequantize_per_channel.default,
            args=(quantize, scales, zero_points, 3, -128, 127, torch.int8),
        )
        to_nchw = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default,
            args=(dequantize, [0, 3, 1, 2]),
        )
        builder.output([to_nchw])
        graph_module = builder.get_graph_module()
        before = copy.deepcopy(graph_module)

        result = cast(PassResult, FuseTransposeOrPermuteOpPairsPass()(graph_module))

        self.assertFalse(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default),
            2,
        )
        validate_numerics(
            before,
            result.graph_module,
            [x_data, scales_data, zero_points_data],
            "FuseTransposeOrPermuteOpPairsPass",
        )

    def test_per_channel_branch_blocks_shared_permute_fusion(self) -> None:
        builder = GraphBuilder()
        x_data = torch.randn(1, 2, 3, 4)
        scales_data = torch.tensor([0.25, 0.5])
        zero_points_data = torch.tensor([0, 0], dtype=torch.int64)
        x = builder.placeholder("x", x_data)
        scales = builder.placeholder("scales", scales_data)
        zero_points = builder.placeholder("zero_points", zero_points_data)
        to_nhwc = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default,
            args=(x, [0, 2, 3, 1]),
        )
        per_tensor = builder.call_operator(
            op=exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
            args=(to_nhwc, 0.25, 0, -128, 127, torch.int8),
        )
        per_channel = builder.call_operator(
            op=exir_ops.edge.quantized_decomposed.quantize_per_channel.default,
            args=(to_nhwc, scales, zero_points, 3, -128, 127, torch.int8),
        )
        per_tensor_out = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default,
            args=(per_tensor, [0, 3, 1, 2]),
        )
        per_channel_out = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default,
            args=(per_channel, [0, 3, 1, 2]),
        )
        builder.output([per_tensor_out, per_channel_out])
        graph_module = builder.get_graph_module()

        result = cast(PassResult, FuseTransposeOrPermuteOpPairsPass()(graph_module))

        self.assertFalse(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default),
            3,
        )


# ──────────────────────────────────────────────────────────────────────
# Tests for ReplaceNopTransposeOrPermuteWithViewPass
# ──────────────────────────────────────────────────────────────────────


class ReplaceNopTransposeOrPermuteWithViewTest(unittest.TestCase):
    def test_replace_nop_transpose_with_view_float(self) -> None:
        x = torch.randn(2, 1, 3, 1)
        gm = single_op_builder(
            placeholders=(x,),
            op=exir_ops.edge.aten.transpose_copy.int,
            args=(x, 1, 3),
        )
        gm_before = copy.deepcopy(gm)

        p = ReplaceNopTransposeOrPermuteWithViewPass()
        result = cast(PassResult, p(gm))
        self.assertTrue(result.modified)
        gm_after = result.graph_module
        self.assertEqual(
            count_node(gm_after, exir_ops.edge.aten.permute_copy.default), 0
        )
        self.assertEqual(count_node(gm_after, exir_ops.edge.aten.view_copy.default), 1)
        validate_numerics(
            gm_before, gm_after, [x], "ReplaceNopTransposeOrPermuteWithViewPass"
        )

    def test_replace_nop_transpose_with_view_int(self) -> None:
        x = torch.randint(low=0, high=100, size=(2, 1, 5), dtype=torch.int64)
        gm = single_op_builder(
            placeholders=(x,),
            op=exir_ops.edge.aten.transpose_copy.int,
            args=(x, 1, 0),
        )
        gm_before = copy.deepcopy(gm)

        p = ReplaceNopTransposeOrPermuteWithViewPass()
        result = cast(PassResult, p(gm))
        self.assertTrue(result.modified)
        gm_after = result.graph_module
        self.assertEqual(count_node(gm_after, exir_ops.edge.aten.transpose_copy.int), 0)
        self.assertEqual(count_node(gm_after, exir_ops.edge.aten.view_copy.default), 1)
        validate_numerics(
            gm_before, gm_after, [x], "ReplaceNopTransposeOrPermuteWithViewPass"
        )

    def test_replace_nop_permute_5d(self) -> None:
        x = torch.randn(3, 1, 3, 1, 4)
        gm = single_op_builder(
            placeholders=(x,),
            op=exir_ops.edge.aten.permute_copy.default,
            args=(x, [0, 2, 4, 1, 3]),
        )
        gm_before = copy.deepcopy(gm)

        p = ReplaceNopTransposeOrPermuteWithViewPass()
        result = cast(PassResult, p(gm))
        self.assertTrue(result.modified)
        gm_after = result.graph_module
        self.assertEqual(
            count_node(gm_after, exir_ops.edge.aten.permute_copy.default), 0
        )
        self.assertEqual(count_node(gm_after, exir_ops.edge.aten.view_copy.default), 1)
        validate_numerics(
            gm_before, gm_after, [x], "ReplaceNopTransposeOrPermuteWithViewPass"
        )

    def test_replace_nop_permute_3d(self) -> None:
        x = torch.randn(1, 3, 4)
        gm = single_op_builder(
            placeholders=(x,),
            op=exir_ops.edge.aten.permute_copy.default,
            args=(x, [1, 2, 0]),
        )
        gm_before = copy.deepcopy(gm)

        p = ReplaceNopTransposeOrPermuteWithViewPass()
        result = cast(PassResult, p(gm))
        self.assertTrue(result.modified)
        gm_after = result.graph_module
        self.assertEqual(
            count_node(gm_after, exir_ops.edge.aten.permute_copy.default), 0
        )
        self.assertEqual(count_node(gm_after, exir_ops.edge.aten.view_copy.default), 1)
        validate_numerics(
            gm_before, gm_after, [x], "ReplaceNopTransposeOrPermuteWithViewPass"
        )


# ──────────────────────────────────────────────────────────────────────
# Tests for RemovePermutesAroundElementwiseOps cross-view handling
# ──────────────────────────────────────────────────────────────────────


def _canonicalize_and_remove_permutes(
    gm: torch.fx.GraphModule,
) -> PassResult:
    """Canonicalise squeeze/unsqueeze to view_copy, then remove permutes.

    RemovePermutesAroundElementwiseOps reasons about view_copy alone, so this
    mirrors the ordering every backend pipeline uses.
    """
    canonical = cast(
        PassResult, ReplaceSqueezeAndUnsqueezeWithViewPass()(gm)
    ).graph_module
    return cast(PassResult, RemovePermutesAroundElementwiseOps()(canonical))


class RemovePermutesAcrossViewTest(unittest.TestCase):
    def test_permute_view_squeeze_elementwise_view_unsqueeze_permute(self) -> None:
        """permute(3D) → view(unsqueeze) → mul(4D) → view(squeeze) → permute(3D)
        should have both permutes removed."""
        builder = GraphBuilder()
        x_data = torch.randn(1, 128, 16)
        x = builder.placeholder("x", x_data)
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 1])
        )
        v1 = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(p1, [1, 16, 1, 128])
        )
        mul = builder.call_operator(op=exir_ops.edge.aten.mul.Tensor, args=(v1, v1))
        v2 = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(mul, [1, 16, 128])
        )
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(v2, [0, 2, 1])
        )
        builder.output([p2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        p = RemovePermutesAroundElementwiseOps()
        result = cast(PassResult, p(original))
        self.assertTrue(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 0
        )
        validate_numerics(
            gm_before,
            result.graph_module,
            [x_data],
            "RemovePermutesAcrossView",
        )

    def test_target_filter_blocks_permutation(self) -> None:
        """A target_filter that rejects a node keeps its permutes in place."""

        def build() -> tuple[torch.fx.GraphModule, torch.Tensor]:
            builder = GraphBuilder()
            x_data = torch.randn(1, 128, 16)
            x = builder.placeholder("x", x_data)
            p1 = builder.call_operator(
                op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 1])
            )
            mul = builder.call_operator(op=exir_ops.edge.aten.mul.Tensor, args=(p1, p1))
            p2 = builder.call_operator(
                op=exir_ops.edge.aten.permute_copy.default, args=(mul, [0, 2, 1])
            )
            builder.output([p2])
            return builder.get_graph_module(), x_data

        # Baseline: with no filter the pass cancels both permutes.
        unfiltered = cast(PassResult, RemovePermutesAroundElementwiseOps()(build()[0]))
        self.assertEqual(
            count_node(
                unfiltered.graph_module, exir_ops.edge.aten.permute_copy.default
            ),
            0,
        )

        original, x_data = build()
        gm_before = copy.deepcopy(original)
        p = RemovePermutesAroundElementwiseOps(
            target_filters={exir_ops.edge.aten.mul.Tensor: lambda node: False}
        )
        result = cast(PassResult, p(original))

        self.assertFalse(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 2
        )
        validate_numerics(
            gm_before,
            result.graph_module,
            [x_data],
            "RemovePermutesAroundElementwiseOps",
        )

    def test_4d_permute_squeeze_clamp_3d_permute(self) -> None:
        """Cascade detector conv→LN boundary: permute_4D([0,3,1,2]) →
        view(squeeze) → hardtanh → permute_3D([0,2,1]).
        The two permutes should cancel across the squeeze+clamp."""
        builder = GraphBuilder()
        x_data = torch.randn(1, 1, 16, 128)
        x = builder.placeholder("x", x_data)
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 3, 1, 2])
        )
        v1 = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(p1, [1, 128, 16])
        )
        clamp = builder.call_operator(
            op=exir_ops.edge.aten.hardtanh.default, args=(v1,)
        )
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(clamp, [0, 2, 1])
        )
        builder.output([p2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        p = RemovePermutesAroundElementwiseOps()
        result = cast(PassResult, p(original))
        self.assertTrue(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 0
        )
        validate_numerics(
            gm_before,
            result.graph_module,
            [x_data],
            "4D_permute_squeeze_clamp_3D_permute",
        )

    def test_permute_unsqueeze_cat_mul_squeeze_permute(self) -> None:
        """Complex interaction: permute(3D) → view(unsqueeze to 4D) →
        cat(two branches) → mul → view(squeeze to 3D) → permute(3D).
        Tests cat + mul interacting with view/squeeze/unsqueeze boundaries."""
        builder = GraphBuilder()
        x_data = torch.randn(1, 128, 16)
        y_data = torch.randn(1, 128, 16)
        x = builder.placeholder("x", x_data)
        y = builder.placeholder("y", y_data)
        # Permute both inputs
        px = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 1])
        )
        py = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(y, [0, 2, 1])
        )
        # Unsqueeze via view to 4D
        vx = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(px, [1, 16, 1, 128])
        )
        vy = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(py, [1, 16, 1, 128])
        )
        # Cat along dim 2 (the unsqueezed dim)
        cat = builder.call_operator(
            op=exir_ops.edge.aten.cat.default, args=([vx, vy], 2)
        )
        # Mul with itself
        mul = builder.call_operator(op=exir_ops.edge.aten.mul.Tensor, args=(cat, cat))
        # Squeeze back via view
        v_sq = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(mul, [1, 16, 256])
        )
        # End permute
        p_end = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(v_sq, [0, 2, 1])
        )
        builder.output([p_end])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        p = RemovePermutesAroundElementwiseOps()
        result = cast(PassResult, p(original))
        # The cat changes output shape so squeeze view won't match the
        # original unsqueeze pattern; the pass should not fire here.
        self.assertFalse(result.modified)
        validate_numerics(
            gm_before,
            result.graph_module,
            [x_data, y_data],
            "permute_unsqueeze_cat_mul_squeeze_permute",
        )

    def test_permute_view_add_sub_mul_view_permute(self) -> None:
        """Chain of multiple elementwise ops between view boundaries:
        permute(3D) → view(unsqueeze) → add → sub → mul → view(squeeze) → permute(3D).
        All three elementwise ops should be handled."""
        builder = GraphBuilder()
        x_data = torch.randn(1, 128, 16)
        x = builder.placeholder("x", x_data)
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 1])
        )
        # Unsqueeze via view
        v1 = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(p1, [1, 16, 1, 128])
        )
        # Chain of elementwise ops
        add = builder.call_operator(op=exir_ops.edge.aten.add.Tensor, args=(v1, v1))
        sub = builder.call_operator(op=exir_ops.edge.aten.sub.Tensor, args=(add, v1))
        mul = builder.call_operator(op=exir_ops.edge.aten.mul.Tensor, args=(sub, sub))
        # Squeeze via view
        v2 = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(mul, [1, 16, 128])
        )
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(v2, [0, 2, 1])
        )
        builder.output([p2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        p = RemovePermutesAroundElementwiseOps()
        result = cast(PassResult, p(original))
        self.assertTrue(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 0
        )
        validate_numerics(
            gm_before,
            result.graph_module,
            [x_data],
            "permute_view_add_sub_mul_view_permute",
        )

    @parameterized.expand([("positional", False), ("keyword", True)])
    def test_permute_constant_pad_nd_permute(self, _name, use_kwargs) -> None:
        builder = GraphBuilder()
        x_data = torch.randn(1, 64, 64, 3)
        x = builder.placeholder("x", x_data)
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 3, 1, 2])
        )
        pad = builder.call_operator(
            op=exir_ops.edge.aten.constant_pad_nd.default,
            args=(p1,) if use_kwargs else (p1, [0, 0, 0, 0, 0, 1], 0.0),
            kwargs={"pad": [0, 0, 0, 0, 0, 1], "value": 0.0} if use_kwargs else {},
        )
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(pad, [0, 2, 3, 1])
        )
        builder.output([p2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        p = RemovePermutesAroundElementwiseOps()
        result = cast(PassResult, p(original))
        self.assertTrue(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 0
        )
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.constant_pad_nd.default),
            1,
        )

        pad_nodes = [
            node
            for node in result.graph_module.graph.nodes
            if node.target == exir_ops.edge.aten.constant_pad_nd.default
        ]
        self.assertEqual(get_arg(pad_nodes[0], "pad"), [0, 1])
        validate_numerics(
            gm_before,
            result.graph_module,
            [x_data],
            "permute_constant_pad_nd_permute",
        )

    def test_permute_fused_quant_pad_permute(self) -> None:
        builder = GraphBuilder()
        x_data = torch.arange(-128, 128, dtype=torch.int8).reshape(2, 4, 8, 4)
        scale_data = torch.tensor(0.25)
        zero_point_data = torch.tensor(-7)
        x = builder.placeholder("x", x_data)
        scale = builder.placeholder("scale", scale_data)
        zero_point = builder.placeholder("zero_point", zero_point_data)
        nchw = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 3, 1, 2])
        )
        pad_op = exir_ops.edge.fused_quant.constant_pad_nd.default
        pad = builder.call_operator(
            op=pad_op,
            args=(
                nchw,
                scale,
                zero_point,
                torch.float32,
                -128,
                127,
                scale,
                zero_point,
                torch.int8,
                -128,
                127,
                [1, 2, 3, 4],
            ),
        )
        nhwc = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(pad, [0, 2, 3, 1])
        )
        builder.output([nhwc])
        original = builder.get_graph_module()
        before = copy.deepcopy(original)

        result = cast(
            PassResult,
            RemovePermutesAroundElementwiseOps(
                extra_pad_ops={pad_op},
                target_filters={pad_op: has_only_per_tensor_qparams},
            )(original),
        )
        self.assertTrue(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 0
        )
        (pad_node,) = result.graph_module.graph.find_nodes(
            op="call_function", target=pad_op
        )
        self.assertEqual(get_arg(pad_node, "pad"), [0, 0, 1, 2, 3, 4])
        validate_numerics(
            before,
            result.graph_module,
            [x_data, scale_data, zero_point_data],
            "permute_fused_quant_pad_permute",
            rtol=0,
            atol=0,
        )

    def test_permute_aten_pad_permute(self) -> None:
        builder = GraphBuilder()
        x_data = torch.randn(1, 64, 64, 3)
        x = builder.placeholder("x", x_data)
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 3, 1, 2])
        )
        pad = builder.call_operator(
            op=exir_ops.edge.aten.pad.default,
            args=(p1, [0, 0, 0, 0, 0, 1], "constant", 0.0),
        )
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(pad, [0, 2, 3, 1])
        )
        builder.output([p2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        p = RemovePermutesAroundElementwiseOps()
        result = cast(PassResult, p(original))
        self.assertTrue(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 0
        )
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.pad.default), 1
        )

        pad_nodes = [
            node
            for node in result.graph_module.graph.nodes
            if node.target == exir_ops.edge.aten.pad.default
        ]
        self.assertEqual(pad_nodes[0].args[1], [0, 1])
        validate_numerics(
            gm_before,
            result.graph_module,
            [x_data],
            "permute_aten_pad_permute",
        )

    def test_permute_squeeze_clamp_add_permute(self) -> None:
        """4D permute → squeeze(view) → hardtanh → add(with self) → 3D permute.
        Tests clamp + add interacting across a squeeze boundary."""
        builder = GraphBuilder()
        x_data = torch.randn(1, 1, 16, 128)
        x = builder.placeholder("x", x_data)
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 3, 1, 2])
        )
        # Squeeze dim 2 (size 1) via view
        v1 = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(p1, [1, 128, 16])
        )
        clamp = builder.call_operator(
            op=exir_ops.edge.aten.hardtanh.default, args=(v1,)
        )
        add = builder.call_operator(
            op=exir_ops.edge.aten.add.Tensor, args=(clamp, clamp)
        )
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(add, [0, 2, 1])
        )
        builder.output([p2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        p = RemovePermutesAroundElementwiseOps()
        result = cast(PassResult, p(original))
        self.assertTrue(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 0
        )
        validate_numerics(
            gm_before,
            result.graph_module,
            [x_data],
            "permute_squeeze_clamp_add_permute",
        )

    def test_no_fire_non_squeeze_view(self) -> None:
        """permute → view (not a squeeze/unsqueeze, changes shape) → mul → permute.
        The pass should NOT remove permutes when the view is not a simple
        squeeze/unsqueeze."""
        builder = GraphBuilder()
        x_data = torch.randn(1, 6, 8)
        x = builder.placeholder("x", x_data)
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 1])
        )
        # This view reshapes 8x6 → 4x12, which is NOT a squeeze/unsqueeze
        v1 = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(p1, [1, 4, 12])
        )
        mul = builder.call_operator(op=exir_ops.edge.aten.mul.Tensor, args=(v1, v1))
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(mul, [0, 2, 1])
        )
        builder.output([p2])
        original = builder.get_graph_module()

        p = RemovePermutesAroundElementwiseOps()
        result = cast(PassResult, p(original))
        # Should NOT have removed permutes (view is not squeeze/unsqueeze-like)
        self.assertFalse(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 2
        )

    def test_permute_unsqueeze_copy_mul_squeeze_copy_permute(self) -> None:
        """permute(3D) → unsqueeze_copy(dim=2) → mul(4D) → squeeze_copy(dim=2) → permute(3D).
        Canonicalisation rewrites both shape ops to view_copy, which
        _adapt_permute_across_view then crosses."""
        builder = GraphBuilder()
        x_data = torch.randn(1, 128, 16)
        x = builder.placeholder("x", x_data)
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 1])
        )
        unsq = builder.call_operator(
            op=exir_ops.edge.aten.unsqueeze_copy.default, args=(p1, 2)
        )
        mul = builder.call_operator(op=exir_ops.edge.aten.mul.Tensor, args=(unsq, unsq))
        sq = builder.call_operator(
            op=exir_ops.edge.aten.squeeze_copy.dim, args=(mul, 2)
        )
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(sq, [0, 2, 1])
        )
        builder.output([p2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        result = _canonicalize_and_remove_permutes(original)
        self.assertTrue(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 0
        )
        validate_numerics(
            gm_before,
            result.graph_module,
            [x_data],
            "permute_unsqueeze_copy_mul_squeeze_copy_permute",
        )

    def test_4d_permute_squeeze_copy_clamp_3d_permute(self) -> None:
        """4D permute([0,3,1,2]) → squeeze_copy(dim=2) → hardtanh → 3D permute([0,2,1]).
        Covers a rank change at the start boundary, reached through the
        view_copy that canonicalisation leaves behind."""
        builder = GraphBuilder()
        x_data = torch.randn(1, 1, 16, 128)
        x = builder.placeholder("x", x_data)
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 3, 1, 2])
        )
        sq = builder.call_operator(op=exir_ops.edge.aten.squeeze_copy.dim, args=(p1, 2))
        clamp = builder.call_operator(
            op=exir_ops.edge.aten.hardtanh.default, args=(sq,)
        )
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(clamp, [0, 2, 1])
        )
        builder.output([p2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        result = _canonicalize_and_remove_permutes(original)
        self.assertTrue(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 0
        )
        validate_numerics(
            gm_before,
            result.graph_module,
            [x_data],
            "4D_permute_squeeze_copy_clamp_3D_permute",
        )

    def test_4d_permute_squeeze_view_slice_mul_3d_permute(self) -> None:
        """4D permute([2,0,1,3]) → view(squeeze dim 0) → slice → mul → permute([1,0,2]).
        Regression test for the Transformer pattern where the squeezed dim
        position (0) differs from its permutation value (perm[0]=2).
        Without the fix, _adapt_permute_across_view confuses the position
        with the value, causing the pass to create an invalid subgraph that
        leads to a shape mismatch at runtime."""
        builder = GraphBuilder()
        # Distinct dim sizes to expose mismatched slicing
        x_data = torch.randn(10, 32, 1, 64)
        x = builder.placeholder("x", x_data)
        # Permute puts the size-1 dim (input dim 2) at position 0
        # [10, 32, 1, 64] -> [1, 10, 32, 64]
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [2, 0, 1, 3])
        )
        # Squeeze dim 0 (size 1) via view_copy: [10, 32, 64]
        v1 = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(p1, [10, 32, 64])
        )
        # Slice dim 0, taking 3 elements from size 10
        sl = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor, args=(v1, 0, 0, 3)
        )
        # Elementwise op
        mul = builder.call_operator(op=exir_ops.edge.aten.mul.Tensor, args=(sl, sl))
        # End permute [1, 0, 2]: swap dims 0 and 1
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(mul, [1, 0, 2])
        )
        builder.output([p2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        p = RemovePermutesAroundElementwiseOps()
        # The adapted permutation is the identity [0,1,2], so the end permute
        # [1,0,2] does not match it. Rather than discarding the region, the end
        # permute is kept with its permutation composed against the adapted
        # start -- the identity here, so it stays [1,0,2] -- while the leading
        # permute is removed. Before the fix, the wrong adapted permutation
        # [1,0,2] would match the end permute and create an invalid subgraph.
        result = cast(PassResult, p(original))
        self.assertTrue(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default),
            1,
        )
        validate_numerics(
            gm_before,
            result.graph_module,
            [x_data],
            "4D_permute_squeeze_view_slice_mul_3D_permute",
        )

    def test_permute_unsqueeze_copy_neg_dim_mul_squeeze_copy_permute(self) -> None:
        """permute(3D) → unsqueeze_copy(dim=-1) → mul(4D) → squeeze_copy(dim=3) → permute(3D).
        Tests unsqueeze with negative dim (output-space rank+1 normalization)
        and dim=rank edge case that would IndexError with incorrect handling."""
        builder = GraphBuilder()
        x_data = torch.randn(1, 128, 16)
        x = builder.placeholder("x", x_data)
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 1])
        )
        unsq = builder.call_operator(
            op=exir_ops.edge.aten.unsqueeze_copy.default, args=(p1, -1)
        )
        mul = builder.call_operator(op=exir_ops.edge.aten.mul.Tensor, args=(unsq, unsq))
        sq = builder.call_operator(
            op=exir_ops.edge.aten.squeeze_copy.dim, args=(mul, 3)
        )
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(sq, [0, 2, 1])
        )
        builder.output([p2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        result = _canonicalize_and_remove_permutes(original)
        self.assertTrue(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 0
        )
        validate_numerics(
            gm_before,
            result.graph_module,
            [x_data],
            "permute_unsqueeze_copy_neg_dim_mul_squeeze_copy_permute",
        )

    def test_unsqueeze_at_moved_position(self) -> None:
        """The permutation moves the unsqueeze position (P[index] != index), so
        the adapted permutation must be built from P[index], not index."""
        builder = GraphBuilder()
        x_data = torch.randn(1, 8, 16)
        x = builder.placeholder("x", x_data)
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 1])
        )
        u = builder.call_operator(
            op=exir_ops.edge.aten.unsqueeze_copy.default, args=(p1, 1)
        )
        mul = builder.call_operator(op=exir_ops.edge.aten.mul.Tensor, args=(u, u))
        sq = builder.call_operator(
            op=exir_ops.edge.aten.squeeze_copy.dim, args=(mul, 1)
        )
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(sq, [0, 2, 1])
        )
        builder.output([p2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        result = _canonicalize_and_remove_permutes(original)
        self.assertTrue(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 0
        )
        validate_numerics(
            gm_before, result.graph_module, [x_data], "UnsqueezeAtMovedPosition"
        )

    def test_squeeze_dims_multiple_unit_dims(self) -> None:
        """squeeze_copy.dims dropping more than one unit dim at once."""
        builder = GraphBuilder()
        x_data = torch.randn(1, 8, 16)
        x = builder.placeholder("x", x_data)
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 1])
        )
        u1 = builder.call_operator(
            op=exir_ops.edge.aten.unsqueeze_copy.default, args=(p1, 1)
        )
        u2 = builder.call_operator(
            op=exir_ops.edge.aten.unsqueeze_copy.default, args=(u1, 2)
        )
        mul = builder.call_operator(op=exir_ops.edge.aten.mul.Tensor, args=(u2, u2))
        sq = builder.call_operator(
            op=exir_ops.edge.aten.squeeze_copy.dims, args=(mul, [1, 2])
        )
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(sq, [0, 2, 1])
        )
        builder.output([p2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        result = _canonicalize_and_remove_permutes(original)
        self.assertTrue(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 0
        )
        validate_numerics(
            gm_before, result.graph_module, [x_data], "SqueezeDimsMultiple"
        )

    def test_view_copy_multi_unit_dim_rank_change(self) -> None:
        """A view_copy adding and removing two unit dims at once.

        Exercises the N-dim rank change directly, without relying on
        canonicalisation to produce the view_copy.
        """
        builder = GraphBuilder()
        x_data = torch.randn(1, 8, 16)
        x = builder.placeholder("x", x_data)
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 1])
        )
        v1 = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(p1, [1, 1, 1, 16, 8])
        )
        mul = builder.call_operator(op=exir_ops.edge.aten.mul.Tensor, args=(v1, v1))
        v2 = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(mul, [1, 16, 8])
        )
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(v2, [0, 2, 1])
        )
        builder.output([p2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        p = RemovePermutesAroundElementwiseOps()
        result = cast(PassResult, p(original))
        self.assertTrue(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 0
        )
        validate_numerics(
            gm_before, result.graph_module, [x_data], "ViewCopyMultiUnitDim"
        )

    def test_squeeze_on_non_unit_dim_is_not_optimized(self) -> None:
        """A squeeze only drops size-1 dims, so listing a non-unit dim makes it a
        no-op. Canonicalisation turns it into a same-rank view_copy, which is
        not a crossable rank change, so the region must be skipped. Covers both
        the squeeze_copy.dim and squeeze_copy.dims overloads."""
        for op, dim_arg, name in (
            (exir_ops.edge.aten.squeeze_copy.dim, 1, "SqueezeDimNonUnit"),
            (exir_ops.edge.aten.squeeze_copy.dims, [1], "SqueezeDimsNonUnit"),
        ):
            with self.subTest(name=name):
                builder = GraphBuilder()
                x_data = torch.randn(1, 8, 16)
                x = builder.placeholder("x", x_data)
                p1 = builder.call_operator(
                    op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 1])
                )
                mul = builder.call_operator(
                    op=exir_ops.edge.aten.mul.Tensor, args=(p1, p1)
                )
                # dim 1 has size 16, so the squeeze leaves it in place.
                sq = builder.call_operator(op=op, args=(mul, dim_arg))
                p2 = builder.call_operator(
                    op=exir_ops.edge.aten.permute_copy.default, args=(sq, [0, 2, 1])
                )
                builder.output([p2])
                original = builder.get_graph_module()
                gm_before = copy.deepcopy(original)

                result = _canonicalize_and_remove_permutes(original)
                self.assertFalse(result.modified)
                validate_numerics(gm_before, result.graph_module, [x_data], name)

    def test_upstream_view_rank_mismatch_no_crash(self) -> None:
        """Regression test for IndexError when a squeeze/unsqueeze view_copy
        is reached via upstream traversal with a permutation whose rank does
        not match the view's input tensor rank.

        Graph:
            full([16, 128], 1.0)           x [1, 128, 16]
                    |                            |
            view_copy (unsqueeze 2D→3D)    permute [0, 2, 1]
            [1, 16, 128]                   [1, 16, 128]
                    \\                          /
                     ---- add (3D) -----------
                            |
                      permute [0, 2, 1]
                            |
                         output

        The view_copy (unsqueeze) is reached as an upstream input to `add`.
        Its node_start_permute gets the 3D permutation [0, 2, 1], but its
        input (the full op) is 2D.  Before the fix, update_view_copy would
        crash with IndexError: tuple index out of range."""
        builder = GraphBuilder()
        x_data = torch.randn(1, 128, 16)
        x = builder.placeholder("x", x_data)
        # 2D constant — treated as compile-time constant by _is_constant
        const_2d = builder.call_operator(
            op=exir_ops.edge.aten.full.default, args=([16, 128], 1.0)
        )
        # Unsqueeze via view_copy: [16, 128] → [1, 16, 128]
        view_unsq = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(const_2d, [1, 16, 128])
        )
        # Start permute: [1, 128, 16] → [1, 16, 128]
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 1])
        )
        # Add the permuted input with the unsqueezed constant
        add = builder.call_operator(
            op=exir_ops.edge.aten.add.Tensor, args=(p1, view_unsq)
        )
        # End permute: [1, 16, 128] → [1, 128, 16]
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(add, [0, 2, 1])
        )
        builder.output([p2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        # Should not crash, and should skip the subgraph due to rank mismatch
        p = RemovePermutesAroundElementwiseOps()
        result = cast(PassResult, p(original))
        # The subgraph is skipped, so the graph should be unmodified
        self.assertFalse(result.modified)
        # Both permutes are preserved
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 2
        )
        validate_numerics(
            gm_before,
            result.graph_module,
            [x_data],
            "upstream_view_rank_mismatch_no_crash",
        )

    def test_permutation_sink_view_splitting_the_non_unit_dim(self) -> None:
        """A reshape whose input has a single non-unit dim is a permutation sink
        even when it splits that dim rather than flattening it:
        (1, 1, 1, 4) -> (1, 2, 2) walks the same elements under any layout, so
        the upstream permute is dropped with no compensating permute and the
        view's shape arg must be left untouched."""
        x_data = torch.randn(1, 4, 1, 1)
        builder = GraphBuilder()
        x = builder.placeholder("x", x_data)
        permute = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 3, 1])
        )
        mul = builder.call_operator(
            op=exir_ops.edge.aten.mul.Tensor, args=(permute, permute)
        )
        view = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(mul, [1, 2, 2])
        )
        builder.output([view])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        p = RemovePermutesAroundElementwiseOps()
        result = cast(PassResult, p(original))
        self.assertTrue(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 0
        )
        (view_after,) = result.graph_module.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.view_copy.default
        )
        self.assertEqual(view_after.args[1], [1, 2, 2])
        validate_numerics(
            gm_before,
            result.graph_module,
            [x_data],
            "permutation_sink_view_splitting_the_non_unit_dim",
        )

    def test_permutation_sink_view_terminal_broadcast_is_optimized(self) -> None:
        x_data = torch.randn(1, 4, 1, 1)
        direct_data = torch.randn(1, 8, 4)
        builder = GraphBuilder()
        x = builder.placeholder("x", x_data)
        direct = builder.placeholder("direct", direct_data)
        permute = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 3, 1])
        )
        mul = builder.call_operator(
            op=exir_ops.edge.aten.mul.Tensor, args=(permute, permute)
        )
        view = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(mul, [1, 1, 4])
        )
        sub = builder.call_operator(
            op=exir_ops.edge.aten.sub.Tensor, args=(direct, view)
        )
        builder.output([sub])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        result = cast(PassResult, RemovePermutesAroundElementwiseOps()(original))
        self.assertTrue(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 0
        )
        validate_numerics(
            gm_before,
            result.graph_module,
            [x_data, direct_data],
            "permutation_sink_view_terminal_broadcast_is_optimized",
        )

    def test_numel_one_operand_does_not_block_region(self) -> None:
        x_data = torch.randn(1, 4, 2, 3)
        scale_data = torch.tensor(0.5)
        builder = GraphBuilder()
        x = builder.placeholder("x", x_data)
        scale = builder.placeholder("scale", scale_data)
        permute_in = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 3, 1])
        )
        mul = builder.call_operator(
            op=exir_ops.edge.aten.mul.Tensor, args=(permute_in, scale)
        )
        permute_out = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(mul, [0, 3, 1, 2])
        )
        builder.output([permute_out])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        result = cast(PassResult, RemovePermutesAroundElementwiseOps()(original))
        self.assertTrue(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 0
        )
        validate_numerics(
            gm_before,
            result.graph_module,
            [x_data, scale_data],
            "numel_one_operand_does_not_block_region",
        )

    def test_cat_with_different_concat_sizes_does_not_block_region(self) -> None:
        x_data = torch.randn(1, 4, 2, 2)
        y_data = torch.randn(1, 6, 2, 2)
        builder = GraphBuilder()
        x = builder.placeholder("x", x_data)
        y = builder.placeholder("y", y_data)
        permute_x = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 3, 1])
        )
        permute_y = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(y, [0, 2, 3, 1])
        )
        cat = builder.call_operator(
            op=exir_ops.edge.aten.cat.default, args=([permute_x, permute_y], 3)
        )
        permute_out = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(cat, [0, 3, 1, 2])
        )
        builder.output([permute_out])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        result = cast(PassResult, RemovePermutesAroundElementwiseOps()(original))
        self.assertTrue(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 0
        )
        validate_numerics(
            gm_before,
            result.graph_module,
            [x_data, y_data],
            "cat_with_different_concat_sizes_does_not_block_region",
        )

    def test_split_sink_view_is_not_remapped_for_broadcast(self) -> None:
        x_data = torch.randn(1, 4, 2)
        sink_data = torch.randn(1, 1, 1, 8)
        builder = GraphBuilder()
        x = builder.placeholder("x", x_data)
        sink_source = builder.placeholder("sink_source", sink_data)
        permute_in = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 1])
        )
        split_sink = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default,
            args=(sink_source, [1, 2, 4]),
        )
        mul = builder.call_operator(
            op=exir_ops.edge.aten.mul.Tensor, args=(permute_in, split_sink)
        )
        permute_out = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(mul, [0, 2, 1])
        )
        builder.output([permute_out])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        result = cast(PassResult, RemovePermutesAroundElementwiseOps()(original))
        self.assertFalse(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 2
        )
        validate_numerics(
            gm_before,
            result.graph_module,
            [x_data, sink_data],
            "split_sink_view_is_not_remapped_for_broadcast",
        )

    def test_shared_singleton_view_boundaries_are_not_remapped(self) -> None:
        x_data = torch.randn(1, 4, 8)
        builder = GraphBuilder()
        x = builder.placeholder("x", x_data)
        permute_in = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 1])
        )
        view = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default,
            args=(permute_in, [1, 8, 4, 1]),
        )
        first_out = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default,
            args=(view, [0, 2, 3, 1]),
        )
        second_out = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default,
            args=(view, [0, 3, 1, 2]),
        )
        builder.output([first_out, second_out])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        result = cast(PassResult, RemovePermutesAroundElementwiseOps()(original))
        # The view feeds two differing outgoing permutes, so its shape cannot be
        # composed across the boundary. Both outgoing permutes survive; only the
        # incoming permute is folded into them.
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 2
        )
        validate_numerics(
            gm_before,
            result.graph_module,
            [x_data],
            "shared_singleton_view_boundaries_are_not_remapped",
        )

    def test_permutation_sink_view_preserves_cat_layout(self) -> None:
        x_data = torch.randn(1, 4, 1, 1)
        direct_data = torch.randn(1, 7, 4)
        builder = GraphBuilder()
        x = builder.placeholder("x", x_data)
        direct = builder.placeholder("direct", direct_data)
        permute = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 3, 1])
        )
        mul = builder.call_operator(
            op=exir_ops.edge.aten.mul.Tensor, args=(permute, permute)
        )
        view = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(mul, [1, 1, 4])
        )
        cat = builder.call_operator(
            op=exir_ops.edge.aten.cat.default, args=([direct, view], 1)
        )
        builder.output([cat])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        result = cast(PassResult, RemovePermutesAroundElementwiseOps()(original))
        self.assertTrue(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 0
        )
        (view_after,) = result.graph_module.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.view_copy.default
        )
        self.assertEqual(view_after.args[1], [1, 1, 4])
        validate_numerics(
            gm_before,
            result.graph_module,
            [x_data, direct_data],
            "permutation_sink_view_preserves_cat_layout",
        )

    def test_permutation_sink_view_preserves_keyword_broadcast_layout(self) -> None:
        x_data = torch.randn(1, 4, 1, 1)
        direct_data = torch.randn(1, 8, 4)
        builder = GraphBuilder()
        x = builder.placeholder("x", x_data)
        direct = builder.placeholder("direct", direct_data)
        permute = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 3, 1])
        )
        mul = builder.call_operator(
            op=exir_ops.edge.aten.mul.Tensor, args=(permute, permute)
        )
        view = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(mul, [1, 1, 4])
        )
        sub = builder.call_operator(
            op=exir_ops.edge.aten.sub.Tensor,
            args=(view,),
            kwargs={"other": direct},
        )
        builder.output([sub])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        result = cast(PassResult, RemovePermutesAroundElementwiseOps()(original))
        self.assertTrue(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 0
        )
        (view_after,) = result.graph_module.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.view_copy.default
        )
        self.assertEqual(view_after.args[1], [1, 1, 4])
        validate_numerics(
            gm_before,
            result.graph_module,
            [x_data, direct_data],
            "permutation_sink_view_preserves_keyword_broadcast_layout",
        )

    def test_upstream_squeeze_view_rank_mismatch_no_crash(self) -> None:
        """Regression test for IndexError when a squeeze view_copy is reached
        via upstream traversal with a permutation at the view's output rank.

        Graph:
            y [8, 4, 1]                    x [4, 8]
                    |                            |
            view_copy (squeeze 3D→2D)      permute [1, 0]
            [8, 4]                         [8, 4]
                    \\                          /
                     ---- add (2D) -----------
                            |
                      permute [1, 0]
                            |
                         output

        `visit` reaches the view_copy from `add` with the 2D permutation
        [1, 0], but the view's input is 3D, so the squeezed position (2) is
        out of range for the permutation. Before the fix,
        _adapt_permute_across_view crashed with IndexError: list index out
        of range."""
        builder = GraphBuilder()
        x_data = torch.randn(4, 8)
        y_data = torch.randn(8, 4, 1)
        x = builder.placeholder("x", x_data)
        y = builder.placeholder("y", y_data)
        # Squeeze via view_copy: [8, 4, 1] → [8, 4]
        view_sq = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(y, [8, 4])
        )
        # Start permute: [4, 8] → [8, 4]
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [1, 0])
        )
        add = builder.call_operator(
            op=exir_ops.edge.aten.add.Tensor, args=(p1, view_sq)
        )
        # End permute: [8, 4] → [4, 8]
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(add, [1, 0])
        )
        builder.output([p2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        # Should not crash, and should skip the subgraph due to rank mismatch
        p = RemovePermutesAroundElementwiseOps()
        result = cast(PassResult, p(original))
        self.assertFalse(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 2
        )
        validate_numerics(
            gm_before,
            result.graph_module,
            [x_data, y_data],
            "upstream_squeeze_view_rank_mismatch_no_crash",
        )

    def test_broadcast_rank_increase_no_crash(self) -> None:
        """Regression test for IndexError when broadcasting raises a node's
        rank above the rank of the permutation it is visited with.

        Graph:
            x [1, 8]                full([1, 1, 1])
                |                        |
            permute [1, 0]               |
            [8, 1]                       |
                \\                       /
                 ------ add ------------
                    [1, 8, 1]  (rank 3)
                        |
                slice_copy(dim=2)
                        |
                view_copy -> [8]   (permutation sink)

        `add` is visited with the rank-2 permutation [1, 0] but broadcasts to
        rank 3. The numel-1 `full` input and the sink `view_copy` both let
        traversal terminate without ever meeting a rank-matched permute, so the
        subgraph closed with a rank-2 permutation on rank-3 nodes. Before the
        fix, update_slice_copy did `start_permute[2]` and raised
        IndexError: list index out of range."""
        builder = GraphBuilder()
        x_data = torch.randn(1, 8)
        x = builder.placeholder("x", x_data)
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [1, 0])
        )
        ones = builder.call_operator(
            op=exir_ops.edge.aten.full.default, args=([1, 1, 1], 1.0)
        )
        # Broadcast [8, 1] + [1, 1, 1] -> [1, 8, 1]: rank 3 under a rank 2 permute
        add = builder.call_operator(op=exir_ops.edge.aten.add.Tensor, args=(p1, ones))
        sl = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor, args=(add, 2, 0, 1)
        )
        # Sink view: input [1, 8, 1] has a single non-unit dim
        sink = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(sl, [8])
        )
        builder.output([sink])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        # Should not crash, and should skip the subgraph due to rank mismatch
        p = RemovePermutesAroundElementwiseOps()
        result = cast(PassResult, p(original))
        self.assertFalse(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 1
        )
        validate_numerics(
            gm_before,
            result.graph_module,
            [x_data],
            "broadcast_rank_increase_no_crash",
        )


# ──────────────────────────────────────────────────────────────────────
# Tests for RemovePermutesAroundElementwiseOps
# ──────────────────────────────────────────────────────────────────────


class RemovePermutesAroundRepeatInterleaveTest(unittest.TestCase):
    """repeat_interleave lowers to unsqueeze -> expand_copy -> merging view_copy.

    The triple is rank-preserving, so a permutation flows through it once the
    interleaved dim is remapped. Shapes here mirror torchaudio's Stretch2d as it
    appears in wavernn between two channels-last convolutions.
    """

    @staticmethod
    def _interleave(
        builder: GraphBuilder,
        inp: object,
        shape: list[int],
        dim: int,
        scale: int,
    ) -> object:
        """Emit unsqueeze(dim+1) -> expand_copy(scale) -> view_copy(merge)."""
        unsqueezed = list(shape)
        unsqueezed.insert(dim + 1, 1)
        expanded = list(unsqueezed)
        expanded[dim + 1] = scale
        merged = list(shape)
        merged[dim] *= scale

        u = builder.call_operator(
            op=exir_ops.edge.aten.unsqueeze_copy.default, args=(inp, dim + 1)
        )
        e = builder.call_operator(
            op=exir_ops.edge.aten.expand_copy.default, args=(u, expanded)
        )
        return builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(e, merged)
        )

    def test_removes_permutes_around_repeat_interleave(self) -> None:
        """permute(NHWC->NCHW) -> interleave(W) -> permute(NCHW->NHWC):
        both permutes should cancel and the interleave move to the NHWC dim."""
        builder = GraphBuilder()
        x_data = torch.randn(1, 16, 20, 1)
        x = builder.placeholder("x", x_data)
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 3, 1, 2])
        )
        v = self._interleave(builder, p1, [1, 1, 16, 20], dim=3, scale=2)
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(v, [0, 2, 3, 1])
        )
        builder.output([p2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        p = RemovePermutesAroundElementwiseOps()
        result = cast(PassResult, p(original))
        self.assertTrue(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 0
        )
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.expand_copy.default), 1
        )
        validate_numerics(
            gm_before, result.graph_module, [x_data], "RepeatInterleavePermutes"
        )

    def test_repeat_interleave_with_keyword_arguments(self) -> None:
        """The matcher and rewrite support schema arguments passed by keyword."""
        builder = GraphBuilder()
        x_data = torch.randn(1, 16, 20, 1)
        x = builder.placeholder("x", x_data)
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 3, 1, 2])
        )
        u = builder.call_operator(
            op=exir_ops.edge.aten.unsqueeze_copy.default,
            args=(p1,),
            kwargs={"dim": 4},
        )
        e = builder.call_operator(
            op=exir_ops.edge.aten.expand_copy.default,
            args=(u,),
            kwargs={"size": [1, 1, 16, 20, 2]},
        )
        v = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default,
            args=(e,),
            kwargs={"size": [1, 1, 16, 40]},
        )
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(v, [0, 2, 3, 1])
        )
        builder.output([p2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        result = cast(PassResult, RemovePermutesAroundElementwiseOps()(original))
        self.assertTrue(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 0
        )
        validate_numerics(
            gm_before, result.graph_module, [x_data], "RepeatInterleaveKwargs"
        )

    def test_repeat_interleave_rank_mismatch_is_not_rewritten(self) -> None:
        """Reject a triple whose active boundary permutation has the wrong rank."""
        builder = GraphBuilder()
        x_data = torch.randn(1, 16, 20, 1)
        x = builder.placeholder("x", x_data)
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 3, 1, 2])
        )
        interleaved = self._interleave(builder, p1, [1, 1, 16, 20], dim=3, scale=2)
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default,
            args=(interleaved, [0, 2, 3, 1]),
        )
        builder.output([p2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)
        start_permute = original.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.permute_copy.default
        )[0]

        class RankMismatchPass(RemovePermutesAroundElementwiseOps):
            def get_permutation(self, node: torch.fx.Node) -> list[int] | None:
                if node is start_permute:
                    return [0, 2, 1]
                return super().get_permutation(node)

        result = cast(PassResult, RankMismatchPass()(original))
        self.assertFalse(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 2
        )
        validate_numerics(
            gm_before,
            result.graph_module,
            [x_data],
            "RepeatInterleaveRankMismatch",
        )

    def test_repeat_interleave_after_nop_stretch(self) -> None:
        """The wavernn region verbatim: a freq_scale=1 Stretch2d leaves a nop
        unsqueeze/view pair ahead of the real interleave. The permutation must
        round-trip across it and still reach the triple."""
        builder = GraphBuilder()
        x_data = torch.randn(1, 16, 20, 1)
        x = builder.placeholder("x", x_data)
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 3, 1, 2])
        )
        u0 = builder.call_operator(
            op=exir_ops.edge.aten.unsqueeze_copy.default, args=(p1, 3)
        )
        v0 = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(u0, [1, 1, 16, 20])
        )
        v = self._interleave(builder, v0, [1, 1, 16, 20], dim=3, scale=2)
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(v, [0, 2, 3, 1])
        )
        builder.output([p2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        result = _canonicalize_and_remove_permutes(original)
        self.assertTrue(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 0
        )
        validate_numerics(
            gm_before, result.graph_module, [x_data], "RepeatInterleaveNopStretch"
        )

    def test_repeat_interleave_scale_four_on_middle_dim(self) -> None:
        """Interleaving a non-trailing dim with a scale other than 2."""
        builder = GraphBuilder()
        x_data = torch.randn(1, 16, 20, 3)
        x = builder.placeholder("x", x_data)
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 3, 1, 2])
        )
        v = self._interleave(builder, p1, [1, 3, 16, 20], dim=2, scale=4)
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(v, [0, 2, 3, 1])
        )
        builder.output([p2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        p = RemovePermutesAroundElementwiseOps()
        result = cast(PassResult, p(original))
        self.assertTrue(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 0
        )
        validate_numerics(
            gm_before, result.graph_module, [x_data], "RepeatInterleaveMiddleDim"
        )

    def test_repeat_interleave_composes_with_elementwise(self) -> None:
        """An interleave and a pointwise op in the same permuted region."""
        builder = GraphBuilder()
        x_data = torch.randn(1, 16, 20, 1)
        x = builder.placeholder("x", x_data)
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 3, 1, 2])
        )
        mul = builder.call_operator(op=exir_ops.edge.aten.mul.Tensor, args=(p1, p1))
        v = self._interleave(builder, mul, [1, 1, 16, 20], dim=3, scale=2)
        relu = builder.call_operator(op=exir_ops.edge.aten.hardtanh.default, args=(v,))
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(relu, [0, 2, 3, 1])
        )
        builder.output([p2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        p = RemovePermutesAroundElementwiseOps()
        result = cast(PassResult, p(original))
        self.assertTrue(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 0
        )
        validate_numerics(
            gm_before, result.graph_module, [x_data], "RepeatInterleaveElementwise"
        )

    def test_absorbs_repeat_interleave_before_reusing_end_permute(self) -> None:
        builder = GraphBuilder()
        x_data = torch.randn(1, 3, 4, 2)
        y_data = torch.randn(1, 3, 8, 2)
        x = builder.placeholder("x", x_data)
        y = builder.placeholder("y", y_data)
        # Discover the add from y before visiting the interleave branch from x.
        y_nchw = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(y, [0, 3, 1, 2])
        )
        x_nchw = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 3, 1, 2])
        )
        repeated = self._interleave(builder, x_nchw, [1, 2, 3, 4], dim=3, scale=2)
        relu = builder.call_operator(
            op=exir_ops.edge.aten.relu.default, args=(repeated,)
        )
        relu_nhwc = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(relu, [0, 2, 3, 1])
        )
        added = builder.call_operator(
            op=exir_ops.edge.aten.add.Tensor, args=(relu, y_nchw)
        )
        added_nhwc = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(added, [0, 2, 3, 1])
        )
        builder.output([relu_nhwc, added_nhwc])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        result = cast(PassResult, RemovePermutesAroundElementwiseOps()(original))

        self.assertTrue(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 0
        )
        validate_numerics(
            gm_before, result.graph_module, (x_data, y_data), "InterleaveBeforeReuse"
        )

    def test_resnet_stretch_region(self) -> None:
        """wavernn's resnet_stretch: the region enters through an unsqueeze at a
        position the permutation moves, and leaves through squeeze_copy.dims."""
        builder = GraphBuilder()
        x_data = torch.randn(1, 8, 16)
        x = builder.placeholder("x", x_data)
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 1])
        )
        u1 = builder.call_operator(
            op=exir_ops.edge.aten.unsqueeze_copy.default, args=(p1, 1)
        )
        # freq_scale=1 Stretch2d leaves a nop unsqueeze/view pair.
        u2 = builder.call_operator(
            op=exir_ops.edge.aten.unsqueeze_copy.default, args=(u1, 3)
        )
        v2 = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(u2, [1, 1, 16, 8])
        )
        v3 = self._interleave(builder, v2, [1, 1, 16, 8], dim=3, scale=4)
        sq = builder.call_operator(
            op=exir_ops.edge.aten.squeeze_copy.dims, args=(v3, [1])
        )
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(sq, [0, 2, 1])
        )
        builder.output([p2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        result = _canonicalize_and_remove_permutes(original)
        self.assertTrue(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 0
        )
        validate_numerics(
            gm_before, result.graph_module, [x_data], "ResnetStretchRegion"
        )

    def test_non_merging_view_after_expand_is_not_optimized(self) -> None:
        """A view that is not the (dim, dim+1) merge is not layout-invariant,
        so the region must be left alone."""
        builder = GraphBuilder()
        x_data = torch.randn(1, 16, 20, 1)
        x = builder.placeholder("x", x_data)
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 3, 1, 2])
        )
        u = builder.call_operator(
            op=exir_ops.edge.aten.unsqueeze_copy.default, args=(p1, 4)
        )
        e = builder.call_operator(
            op=exir_ops.edge.aten.expand_copy.default, args=(u, [1, 1, 16, 20, 2])
        )
        # Squeezes the leading dim instead of merging dims 3 and 4.
        v = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(e, [1, 16, 20, 2])
        )
        builder.output([v])
        original = builder.get_graph_module()

        p = RemovePermutesAroundElementwiseOps()
        result = cast(PassResult, p(original))
        self.assertFalse(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 1
        )

    def test_expand_with_extra_user_is_not_optimized(self) -> None:
        """Rewriting the triple in place would corrupt a second consumer of the
        expand, so the triple must not be claimed."""
        builder = GraphBuilder()
        x_data = torch.randn(1, 16, 20, 1)
        x = builder.placeholder("x", x_data)
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 3, 1, 2])
        )
        u = builder.call_operator(
            op=exir_ops.edge.aten.unsqueeze_copy.default, args=(p1, 4)
        )
        e = builder.call_operator(
            op=exir_ops.edge.aten.expand_copy.default, args=(u, [1, 1, 16, 20, 2])
        )
        v = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(e, [1, 1, 16, 40])
        )
        other = builder.call_operator(op=exir_ops.edge.aten.mul.Tensor, args=(e, e))
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(v, [0, 2, 3, 1])
        )
        builder.output([p2, other])
        original = builder.get_graph_module()

        p = RemovePermutesAroundElementwiseOps()
        result = cast(PassResult, p(original))
        self.assertFalse(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 2
        )


class RemovePermutesAroundElementwiseOpsTest(unittest.TestCase):
    def test_no_permutes_is_noop(self) -> None:
        """With no surrounding permutes, the pass makes no change."""
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 4, 8, 8))
        mul = builder.call_operator(op=exir_ops.edge.aten.mul.Tensor, args=(x, x))
        builder.output([mul])
        original = builder.get_graph_module()

        p = RemovePermutesAroundElementwiseOps()
        result = cast(PassResult, p(original))
        self.assertFalse(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 0
        )

    def test_deep_elementwise_region_does_not_recurse(self) -> None:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 2, 3))
        node = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 1])
        )
        for _ in range(1100):
            node = builder.call_operator(
                op=exir_ops.edge.aten.hardtanh.default, args=(node,)
            )
        node = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(node, [0, 2, 1])
        )
        builder.output([node])

        result = RemovePermutesAroundElementwiseOps().call(builder.get_graph_module())

        self.assertTrue(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 0
        )

    def test_region_ending_in_permute_then_view(self) -> None:
        """permute -> mul -> permute -> view(squeeze).

        The end permute is expressed at the region's rank while the view that
        follows changes rank, so no boundary spanning both can ever match. The
        end permute is folded on its own instead, absorbing the start permute as
        [1,0,2]."""
        builder = GraphBuilder()
        x_data = torch.randn(1, 3, 4)
        x = builder.placeholder("x", x_data)
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [1, 2, 0])
        )
        mul = builder.call_operator(op=exir_ops.edge.aten.mul.Tensor, args=(p1, p1))
        # Not the inverse of [1,2,0] (that would be [2,0,1]).
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(mul, [0, 2, 1])
        )
        view = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(p2, [3, 4])
        )
        builder.output([view])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        p = RemovePermutesAroundElementwiseOps()
        result = cast(PassResult, p(original))
        self.assertTrue(result.modified)

        permutes = result.graph_module.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.permute_copy.default
        )
        self.assertEqual(len(permutes), 1)
        self.assertEqual(list(permutes[0].args[1]), [1, 0, 2])

        validate_numerics(
            gm_before,
            result.graph_module,
            [x_data],
            "region_ending_in_permute_then_view",
        )

    def test_view_seeded_region_with_shared_view(self) -> None:
        """permute -> squeeze view -> two slices, only one of which is visited.

        The view-seeded path requires the permute to have a single user, but not
        the view. It adds the view to the region and rewrites its shape arg,
        while traversing only one of the view's users, so a sibling consumer is
        left indexing the pre-rewrite layout: here slice_b keeps slicing dim 0
        after the view's shape arg becomes [6, 4], yielding [2, 4] instead of
        [2, 6]."""
        builder = GraphBuilder()
        x_data = torch.randn(1, 6, 4)
        x = builder.placeholder("x", x_data)
        # Sole user of the permute is a squeeze view -> takes the view-seeded path.
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 1])
        )
        view = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(p1, [4, 6])
        )
        # Two consumers of the same view; each is independently permutable.
        slice_a = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor, args=(view, 0, 0, 2)
        )
        slice_b = builder.call_operator(
            op=exir_ops.edge.aten.slice_copy.Tensor, args=(view, 0, 2, 4)
        )
        # A matching end permute, so slice_a's region is applied.
        pa = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(slice_a, [1, 0])
        )
        builder.output([pa, slice_b])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        p = RemovePermutesAroundElementwiseOps()
        result = cast(PassResult, p(original))
        validate_numerics(
            gm_before,
            result.graph_module,
            [x_data],
            "view_seeded_region_with_shared_view",
        )

    def test_non_matching_end_permute_is_composed(self) -> None:
        """permute([1,2,0]) → mul → permute([1,0,2]), where the end permute is
        not the inverse of the start one.

        The end permute cannot be dropped, but it can absorb the start permute
        instead of the region being discarded: with the start permute gone the
        producer is back in the original layout, so composing the two as
        R[k] = start[end[k]] = [2,1,0] leaves the consumer's tensor unchanged
        and still removes one permute."""
        builder = GraphBuilder()
        # Distinct dim sizes so a wrong permutation cannot go unnoticed.
        x_data = torch.randn(2, 3, 4)
        x = builder.placeholder("x", x_data)
        p1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [1, 2, 0])
        )
        mul = builder.call_operator(op=exir_ops.edge.aten.mul.Tensor, args=(p1, p1))
        # [1,0,2] is not the inverse of [1,2,0] (that would be [2,0,1]).
        p2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(mul, [1, 0, 2])
        )
        builder.output([p2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        p = RemovePermutesAroundElementwiseOps()
        result = cast(PassResult, p(original))
        self.assertTrue(result.modified)

        permutes = result.graph_module.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.permute_copy.default
        )
        self.assertEqual(len(permutes), 1)
        self.assertEqual(list(permutes[0].args[1]), [2, 1, 0])

        validate_numerics(
            gm_before,
            result.graph_module,
            [x_data],
            "non_matching_end_permute_is_composed",
        )

    def test_chained_regions_absorb_into_last_permute(self) -> None:
        """permute(A) -> mul -> permute(B) -> add -> permute(C), no pair matching.

        Each region folds its start permute into its end permute, so the chain
        collapses into the trailing permute carrying A∘B∘C = [2,0,1]. One region
        folds per invocation: rewriting B in place invalidates the candidate the
        second region was planned against, so it is skipped until the next run
        rediscovers it against the rewritten graph."""
        builder = GraphBuilder()
        # Distinct dim sizes so a wrong permutation cannot go unnoticed.
        x_data = torch.randn(2, 3, 4)
        x = builder.placeholder("x", x_data)
        # inverse([1,2,0]) is [2,0,1], so B does not match A's region.
        pa = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [1, 2, 0])
        )
        mul = builder.call_operator(op=exir_ops.edge.aten.mul.Tensor, args=(pa, pa))
        pb = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(mul, [1, 0, 2])
        )
        add = builder.call_operator(op=exir_ops.edge.aten.add.Tensor, args=(pb, pb))
        pc = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(add, [0, 2, 1])
        )
        builder.output([pc])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        # One region folds per invocation, so the three-permute chain needs a
        # few rounds; the bound just keeps a non-converging pass from hanging.
        graph_module = original
        for _ in range(5):
            result = cast(
                PassResult, RemovePermutesAroundElementwiseOps()(graph_module)
            )
            graph_module = result.graph_module
            if not result.modified:
                break
        else:
            self.fail("pass did not reach a fixed point")

        permutes = graph_module.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.permute_copy.default
        )
        self.assertEqual(len(permutes), 1)
        self.assertEqual(list(permutes[0].args[1]), [2, 0, 1])

        validate_numerics(
            gm_before,
            graph_module,
            [x_data],
            "chained_regions_absorb_into_last_permute",
        )

    def test_permute_bypassed_by_one_region_is_kept_by_another(self) -> None:
        """Region A bypasses pb as an incoming permute, so mul reads tanh
        directly. Region B would remove pb as its outgoing permute and change
        tanh's layout, so it must be skipped."""
        builder = GraphBuilder()
        x_data = torch.randn(2, 3, 4)
        y_data = torch.randn(2, 4, 3)
        x = builder.placeholder("x", x_data)
        y = builder.placeholder("y", y_data)
        pa = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 1])
        )
        pc = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(y, [0, 2, 1])
        )
        tanh = builder.call_operator(op=exir_ops.edge.aten.tanh.default, args=(pc,))
        pb = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(tanh, [0, 2, 1])
        )
        mul = builder.call_operator(op=exir_ops.edge.aten.mul.Tensor, args=(pa, pb))
        out = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(mul, [0, 2, 1])
        )
        builder.output([out])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        result = cast(PassResult, RemovePermutesAroundElementwiseOps()(original))

        self.assertTrue(result.modified)
        validate_numerics(
            gm_before,
            result.graph_module,
            [x_data, y_data],
            "permute_bypassed_by_one_region_is_kept_by_another",
        )

    def test_lower_rank_constant_is_transposed_into_region_layout(self) -> None:
        # Constants that reorder non-unit dims need a transpose; constants that
        # only move unit dims reshape. The channels-last cases use a start
        # permutation that is not its own inverse, so applying the wrong one fails.
        ncl_to_nlc = ((1, 4, 6), [0, 2, 1], [0, 2, 1])
        nchw_to_nhwc = ((1, 3, 4, 5), [0, 2, 3, 1], [0, 3, 1, 2])
        cases = (
            (ncl_to_nlc, (6, 4), 1),
            (ncl_to_nlc, (4,), 0),
            (ncl_to_nlc, (6, 1), 0),
            (nchw_to_nhwc, (4, 5, 3), 1),
            (nchw_to_nhwc, (5, 3), 1),
            (nchw_to_nhwc, (3,), 0),
            (nchw_to_nhwc, (4, 1, 1), 0),
        )
        for (x_shape, start, end), const_shape, expected_permutes in cases:
            with self.subTest(x_shape=x_shape, const_shape=const_shape):
                builder = GraphBuilder()
                x_data = torch.randn(*x_shape)
                const_data = torch.randn(*const_shape)
                x = builder.placeholder("x", x_data)
                const = builder.placeholder("p_const", const_data)
                p1 = builder.call_operator(
                    op=exir_ops.edge.aten.permute_copy.default, args=(x, start)
                )
                add = builder.call_operator(
                    op=exir_ops.edge.aten.add.Tensor, args=(p1, const)
                )
                p2 = builder.call_operator(
                    op=exir_ops.edge.aten.permute_copy.default, args=(add, end)
                )
                builder.output([p2])
                original = builder.get_graph_module()
                gm_before = copy.deepcopy(original)

                result = cast(
                    PassResult, RemovePermutesAroundElementwiseOps()(original)
                )

                self.assertTrue(result.modified)
                validate_numerics(
                    gm_before,
                    result.graph_module,
                    [x_data, const_data],
                    f"lower_rank_constant_{const_shape}",
                )
                self.assertEqual(
                    count_node(
                        result.graph_module, exir_ops.edge.aten.permute_copy.default
                    ),
                    expected_permutes,
                )


_NHWC_SHAPE = [2, 3, 4, 5]
_AXIS_NAMES = "NHWC"
# x.permute(_NHWC_FROM_NCHW) turns an NCHW tensor into NHWC.
_NHWC_FROM_NCHW = [0, 2, 3, 1]


def _nchw_order(nhwc: list[int]) -> list[int]:
    return [nhwc[0], nhwc[3], nhwc[1], nhwc[2]]


def _case_name(broadcast: tuple[int, ...], kept_states: dict[int, str]) -> str:
    parts = (
        ["broadcast_" + "".join(_AXIS_NAMES[a] for a in broadcast)] if broadcast else []
    )
    parts += [f"{_AXIS_NAMES[a]}_{state}" for a, state in kept_states.items()]
    return "_".join(parts)


def _region_expand_cases() -> list[tuple[str, tuple[int, ...], dict[int, str]]]:
    cases = []
    for count in range(1, 5):
        for broadcast in itertools.combinations(range(4), count):
            kept = [a for a in range(4) if a not in broadcast]
            for states in itertools.product(
                ("size", "minus_one", "dynamic"), repeat=len(kept)
            ):
                kept_states = dict(zip(kept, states))
                cases.append(
                    (_case_name(broadcast, kept_states), broadcast, kept_states)
                )
    return cases


def _constant_expand_cases() -> list[tuple[str, int, tuple[int, ...], dict[int, str]]]:
    cases = []
    for rank in range(1, 4):
        own_axes = list(range(4 - rank, 4))
        for count in range(rank + 1):
            for broadcast in itertools.combinations(own_axes, count):
                kept = [a for a in own_axes if a not in broadcast]
                for states in itertools.product(
                    ("size", "minus_one"), repeat=len(kept)
                ):
                    kept_states = dict(zip(kept, states))
                    name = f"rank{rank}_" + _case_name(broadcast, kept_states)
                    cases.append((name.rstrip("_"), rank, broadcast, kept_states))
    return cases


def _export_to_edge(
    module: torch.nn.Module,
    example_inputs: tuple[torch.Tensor, ...],
    dynamic_shapes: dict[str, dict[int, torch.export.Dim] | None] | None,
) -> torch.fx.GraphModule:
    exported = torch.export.export(
        module, example_inputs, dynamic_shapes=dynamic_shapes
    )
    edge = to_edge(exported, compile_config=EdgeCompileConfig(_check_ir_validity=False))
    return edge.exported_program().graph_module


class RemovePermutesAroundExpandCopyTest(unittest.TestCase):
    """An NHWC region around ``expand_copy``, for every set of broadcast axes,
    with kept axes written as their size, as -1, or as -1 on a dynamic dim."""

    def _remove_permutes(self, original: torch.fx.GraphModule) -> torch.fx.GraphModule:
        result = cast(PassResult, RemovePermutesAroundElementwiseOps()(original))
        self.assertTrue(result.modified)
        gm = result.graph_module
        # A constant whose non-unit dims change order keeps a permute of its
        # own; only the activation path has to be permute-free.
        permute = exir_ops.edge.aten.permute_copy.default
        (x,) = (n for n in gm.graph.nodes if n.op == "placeholder" and n.name == "x")
        self.assertNotIn(permute, [user.target for user in x.users])
        (output,) = gm.graph.find_nodes(op="output")
        self.assertNotEqual(output.args[0][0].target, permute)
        return gm

    def _expand_size(self, gm: torch.fx.GraphModule) -> list[int]:
        (expand,) = gm.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.expand_copy.default
        )
        return expand.args[1]

    @parameterized.expand(_region_expand_cases())
    def test_expand_of_region_tensor(
        self, name: str, broadcast: tuple[int, ...], kept_states: dict[int, str]
    ) -> None:
        dynamic_axes = [a for a, state in kept_states.items() if state == "dynamic"]
        size = [
            -1 if kept_states.get(a) in ("minus_one", "dynamic") else _NHWC_SHAPE[a]
            for a in range(4)
        ]

        class PermuteExpandPermute(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x.permute(0, 2, 3, 1).expand(*size).permute(0, 3, 1, 2)

        input_nhwc = [1 if a in broadcast else _NHWC_SHAPE[a] for a in range(4)]
        x = torch.randn(*_nchw_order(input_nhwc))
        dims = {
            _NHWC_FROM_NCHW[a]: torch.export.Dim(f"d{a}", min=2, max=16)
            for a in dynamic_axes
        }
        original = _export_to_edge(PermuteExpandPermute(), (x,), {"x": dims or None})
        gm_before = copy.deepcopy(original)

        gm = self._remove_permutes(original)

        expected_nhwc = [-1 if a in dynamic_axes else _NHWC_SHAPE[a] for a in range(4)]
        self.assertEqual(self._expand_size(gm), _nchw_order(expected_nhwc))
        resized_nhwc = [
            d + 3 if a in dynamic_axes else d for a, d in enumerate(input_nhwc)
        ]
        for inputs in ([x], [torch.randn(*_nchw_order(resized_nhwc))]):
            validate_numerics(gm_before, gm, inputs, name)

    @parameterized.expand(_constant_expand_cases())
    def test_rank_growing_expand_of_constant(
        self,
        name: str,
        rank: int,
        broadcast: tuple[int, ...],
        kept_states: dict[int, str],
    ) -> None:
        bias_shape = [
            1 if a in broadcast else _NHWC_SHAPE[a] for a in range(4 - rank, 4)
        ]
        size = [
            -1 if kept_states.get(a) == "minus_one" else _NHWC_SHAPE[a]
            for a in range(4)
        ]
        builder = GraphBuilder()
        x_data = torch.randn(*_nchw_order(_NHWC_SHAPE))
        bias_data = torch.randn(*bias_shape)
        x = builder.placeholder("x", x_data)
        bias = builder.placeholder("p_bias", bias_data)
        nhwc = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 2, 3, 1])
        )
        expanded = builder.call_operator(
            op=exir_ops.edge.aten.expand_copy.default, args=(bias, size)
        )
        scaled = builder.call_operator(
            op=exir_ops.edge.aten.mul.Tensor, args=(nhwc, expanded)
        )
        nchw = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(scaled, [0, 3, 1, 2])
        )
        builder.output([nchw])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        gm = self._remove_permutes(original)

        self.assertEqual(self._expand_size(gm), _nchw_order(_NHWC_SHAPE))
        validate_numerics(gm_before, gm, [x_data, bias_data], name)

    def test_keep_entry_moved_onto_an_added_dim(self) -> None:
        # Undoing the [1, 0, 2, 3] swap moves the -1 onto the dim the expand
        # adds, so it has to be spelled out as 1 first.
        builder = GraphBuilder()
        x_data = torch.randn(1, 4, 5, 3)
        bias_data = torch.randn(1, 5, 3)
        x = builder.placeholder("x", x_data)
        bias = builder.placeholder("p_bias", bias_data)
        swapped = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [1, 0, 2, 3])
        )
        expanded = builder.call_operator(
            op=exir_ops.edge.aten.expand_copy.default, args=(bias, [4, -1, 5, 3])
        )
        scaled = builder.call_operator(
            op=exir_ops.edge.aten.mul.Tensor, args=(swapped, expanded)
        )
        back = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(scaled, [1, 0, 2, 3])
        )
        builder.output([back])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        gm = self._remove_permutes(original)

        self.assertEqual(self._expand_size(gm), [1, 4, 5, 3])
        validate_numerics(gm_before, gm, [x_data, bias_data], "added_dim")

    @parameterized.expand([(f"symbolic_target_{_AXIS_NAMES[a]}", a) for a in range(4)])
    def test_symbolic_broadcast_target_leaves_region(
        self, name: str, axis: int
    ) -> None:
        class ExpandToSymbolicSize(torch.nn.Module):
            def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                size = [-1] * 4
                size[axis] = t.shape[0]
                return x.permute(0, 2, 3, 1).expand(*size).permute(0, 3, 1, 2)

        input_nhwc = [1 if a == axis else _NHWC_SHAPE[a] for a in range(4)]
        x = torch.randn(*_nchw_order(input_nhwc))
        original = _export_to_edge(
            ExpandToSymbolicSize(),
            (x, torch.randn(6)),
            {"x": None, "t": {0: torch.export.Dim("t", min=2, max=16)}},
        )
        gm_before = copy.deepcopy(original)

        result = cast(PassResult, RemovePermutesAroundElementwiseOps()(original))

        self.assertFalse(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 2
        )
        for t_size in (6, 9):
            validate_numerics(
                gm_before, result.graph_module, [x, torch.randn(t_size)], name
            )


class SymbolicScalarInputTest(unittest.TestCase):
    """A region whose ops take a symbolic size is left alone rather than
    crashing the pass."""

    def test_symbolic_arguments_leave_the_region_unchanged(self) -> None:
        def nhwc(x: torch.Tensor) -> torch.Tensor:
            return x.permute(0, 2, 3, 1)

        def nchw(x: torch.Tensor) -> torch.Tensor:
            return x.permute(0, 3, 1, 2)

        class SymbolicArgument(torch.nn.Module):
            def __init__(self, op: str) -> None:
                super().__init__()
                self.op = op

            def forward(self, x: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
                y = nhwc(x)
                if self.op == "expand":
                    y = y.expand(2, n.shape[0], 8, 3)
                elif self.op == "slice":
                    y = y[:, :, : n.shape[0], :]
                else:
                    y = torch.nn.functional.pad(y, (0, 0, 0, n.shape[0]))
                return nchw(y)

        for op in ("expand", "slice", "pad"):
            with self.subTest(op=op):
                x = torch.randn(2, 3, 1 if op == "expand" else 4, 8)
                original = _export_to_edge(
                    SymbolicArgument(op),
                    (x, torch.randn(4)),
                    {"x": None, "n": {0: torch.export.Dim("n", min=2, max=7)}},
                )
                gm_before = copy.deepcopy(original)

                result = cast(
                    PassResult, RemovePermutesAroundElementwiseOps()(original)
                )

                self.assertFalse(result.modified)
                self.assertEqual(
                    count_node(
                        result.graph_module, exir_ops.edge.aten.permute_copy.default
                    ),
                    2,
                )
                validate_numerics(
                    gm_before, result.graph_module, [x, torch.randn(6)], op
                )


class LayoutPermuteVisibilityTest(unittest.TestCase):
    """The data-movement passes must see both permute dialects.

    Before the shared target set these passes matched only
    ``aten.permute_copy``, so a ``channels_last.permute_copy`` pair inserted by
    the layout replacement was invisible and survived untouched.
    """

    def test_inverse_layout_copy_pair_around_elementwise_is_removed(self) -> None:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 2, 3, 4))
        to_nhwc = builder.call_operator(
            op=exir_ops.edge.channels_last.permute_copy.default,
            args=(x, [0, 2, 3, 1]),
        )
        relu = builder.call_operator(
            op=exir_ops.edge.aten.hardtanh.default, args=(to_nhwc,)
        )
        to_nchw = builder.call_operator(
            op=exir_ops.edge.channels_last.permute_copy.default,
            args=(relu, [0, 3, 1, 2]),
        )
        builder.output([to_nchw])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        result = cast(PassResult, RemovePermutesAroundElementwiseOps()(original))
        self.assertTrue(result.modified)
        gm = result.graph_module
        self.assertEqual(
            count_node(gm, exir_ops.edge.channels_last.permute_copy.default), 0
        )
        validate_numerics(
            gm_before,
            gm,
            (torch.randn(1, 2, 3, 4),),
            "RemovePermutesAroundElementwiseOps",
        )

    def test_reuses_existing_end_permute_on_non_region_producer(self) -> None:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 2, 3, 4))
        y = builder.placeholder("y", torch.randn(1, 3, 4, 2))
        x_nhwc = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default,
            args=(x, [0, 2, 3, 1]),
        )
        y_nchw = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default,
            args=(y, [0, 3, 1, 2]),
        )
        added = builder.call_operator(
            op=exir_ops.edge.aten.add.Tensor,
            args=(x, y_nchw),
        )
        added_nhwc = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default,
            args=(added, [0, 2, 3, 1]),
        )
        builder.output([x_nhwc, added_nhwc])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        result = cast(PassResult, RemovePermutesAroundElementwiseOps()(original))
        self.assertTrue(result.modified)
        gm = result.graph_module
        self.assertEqual(count_node(gm, exir_ops.edge.aten.permute_copy.default), 1)
        validate_numerics(
            gm_before,
            gm,
            (torch.randn(1, 2, 3, 4), torch.randn(1, 3, 4, 2)),
            "RemovePermutesAroundElementwiseOps",
        )

    def test_reuses_end_permute_of_permutable_producer_fed_by_nchw_only_op(
        self,
    ) -> None:
        # relu is permutable, but absorbing it would reach cumsum, which is not;
        # the region reads relu through its existing NHWC permute instead.
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 2, 3, 4))
        y = builder.placeholder("y", torch.randn(1, 3, 4, 2))
        summed = builder.call_operator(
            op=exir_ops.edge.aten.cumsum.default, args=(x, 1)
        )
        relu = builder.call_operator(op=exir_ops.edge.aten.relu.default, args=(summed,))
        relu_nhwc = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(relu, [0, 2, 3, 1])
        )
        y_nchw = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(y, [0, 3, 1, 2])
        )
        added = builder.call_operator(
            op=exir_ops.edge.aten.add.Tensor, args=(relu, y_nchw)
        )
        added_nhwc = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(added, [0, 2, 3, 1])
        )
        builder.output([relu_nhwc, added_nhwc])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        result = cast(PassResult, RemovePermutesAroundElementwiseOps()(original))
        self.assertTrue(result.modified)
        gm = result.graph_module
        self.assertEqual(count_node(gm, exir_ops.edge.aten.permute_copy.default), 1)
        validate_numerics(
            gm_before,
            gm,
            (torch.randn(1, 2, 3, 4), torch.randn(1, 3, 4, 2)),
            "RemovePermutesAroundElementwiseOps",
        )

    def _layout_bound_consumer_graph(
        self, rank_change: bool = False
    ) -> torch.fx.GraphModule:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 3, 4, 2))
        y = builder.placeholder("y", torch.randn(1, 3, 4, 2))
        x_nchw = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 3, 1, 2])
        )
        y_nchw = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(y, [0, 3, 1, 2])
        )
        added = builder.call_operator(
            op=exir_ops.edge.aten.add.Tensor, args=(x_nchw, y_nchw)
        )
        end_permute = [0, 2, 3, 1]
        if rank_change:
            added = builder.call_operator(
                op=exir_ops.edge.aten.view_copy.default, args=(added, [1, 2, 3, 4, 1])
            )
            end_permute.append(4)
        added_nhwc = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(added, end_permute)
        )
        summed = builder.call_operator(
            op=exir_ops.edge.aten.cumsum.default, args=(added, 1)
        )
        builder.output([added_nhwc, summed])
        return builder.get_graph_module()

    @parameterized.expand([("same_rank", False), ("rank_change", True)])
    def test_compensates_layout_bound_consumer(self, _name, rank_change) -> None:
        original = self._layout_bound_consumer_graph(rank_change)
        gm_before = copy.deepcopy(original)
        result = cast(
            PassResult,
            RemovePermutesAroundElementwiseOps()(original),
        )
        self.assertTrue(result.modified)
        gm = result.graph_module
        # Three permutes removed, one restoring NCHW for cumsum inserted.
        self.assertEqual(count_node(gm, exir_ops.edge.aten.permute_copy.default), 1)
        validate_numerics(
            gm_before,
            gm,
            (torch.randn(1, 3, 4, 2), torch.randn(1, 3, 4, 2)),
            "RemovePermutesAroundElementwiseOps",
        )

    def test_restoring_permute_has_metadata_before_retrace(self) -> None:
        gm = self._layout_bound_consumer_graph()
        rewrite = RemovePermutesAroundElementwiseOps()
        added = next(
            n for n in gm.graph.nodes if n.target == exir_ops.edge.aten.add.Tensor
        )
        summed = next(
            n for n in gm.graph.nodes if n.target == exir_ops.edge.aten.cumsum.default
        )
        subgraph = rewrite.Subgraph([0, 3, 1, 2], [0, 2, 3, 1])
        self.assertTrue(rewrite.visit(added, subgraph, set()))
        self.assertTrue(rewrite.permute_subgraph(subgraph))

        restored = summed.all_input_nodes[0]
        self.assertEqual(restored.target, exir_ops.edge.aten.permute_copy.default)
        self.assertEqual(restored.meta["val"].shape, (1, 2, 3, 4))
        self.assertEqual(restored.meta["val"].dtype, torch.float32)

    def test_compensates_at_concat_with_nchw_only_operand(self) -> None:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 3, 4, 2))
        y = builder.placeholder("y", torch.randn(1, 3, 4, 2))
        z = builder.placeholder("z", torch.randn(1, 2, 3, 4))
        x_nchw = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 3, 1, 2])
        )
        y_nchw = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(y, [0, 3, 1, 2])
        )
        added = builder.call_operator(
            op=exir_ops.edge.aten.add.Tensor, args=(x_nchw, y_nchw)
        )
        added_nhwc = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(added, [0, 2, 3, 1])
        )
        summed = builder.call_operator(
            op=exir_ops.edge.aten.cumsum.default, args=(z, 1)
        )
        cat = builder.call_operator(
            op=exir_ops.edge.aten.cat.default, args=([added, summed], 1)
        )
        builder.output([added_nhwc, cat])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)
        result = cast(
            PassResult,
            RemovePermutesAroundElementwiseOps()(original),
        )
        self.assertTrue(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default), 1
        )
        validate_numerics(
            gm_before,
            result.graph_module,
            (torch.randn(1, 3, 4, 2), torch.randn(1, 3, 4, 2), torch.randn(1, 2, 3, 4)),
            "RemovePermutesAroundElementwiseOps",
        )

    def test_preserves_consumer_inputs_in_both_layouts(self) -> None:
        builder = GraphBuilder()
        x_data, y_data = (torch.randn(1, 2, 2, 2) for _ in range(2))
        x = builder.placeholder("x", x_data)
        y = builder.placeholder("y", y_data)
        permute = exir_ops.edge.aten.permute_copy.default
        x_nchw = builder.call_operator(op=permute, args=(x, [0, 3, 1, 2]))
        y_nchw = builder.call_operator(op=permute, args=(y, [0, 3, 1, 2]))
        added = builder.call_operator(
            op=exir_ops.edge.aten.add.Tensor, args=(x_nchw, y_nchw)
        )
        added_nhwc = builder.call_operator(op=permute, args=(added, [0, 2, 3, 1]))
        cat = builder.call_operator(
            op=exir_ops.edge.aten.cat.default, args=([added, added_nhwc], 1)
        )
        builder.output([cat])
        original = builder.get_graph_module()
        result = cast(
            PassResult, RemovePermutesAroundElementwiseOps()(copy.deepcopy(original))
        )
        self.assertTrue(result.modified)
        self.assertEqual(count_node(result.graph_module, permute), 1)
        validate_numerics(
            original, result.graph_module, (x_data, y_data), "MixedLayoutConsumer"
        )

    @parameterized.expand([("static", False), ("dynamic", True)])
    def test_cat_singleton_permutes_do_not_pay_for_output_transpose(
        self, _name, dynamic
    ) -> None:
        class Cat(torch.nn.Module):
            def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                inputs = (x.transpose(0, 1), y.transpose(0, 1))
                return torch.cat(inputs, dim=1).cumsum(1)

        batch = torch.export.Dim("batch", min=2, max=8)
        gm = _export_to_edge(
            Cat(),
            (torch.randn(1, 2, 8), torch.randn(1, 2, 8)),
            {"x": {1: batch}, "y": {1: batch}} if dynamic else None,
        )
        self.assertEqual(count_node(gm, exir_ops.edge.aten.permute_copy.default), 2)
        result = cast(PassResult, RemovePermutesAroundElementwiseOps()(gm))
        self.assertFalse(result.modified)

    @parameterized.expand([("singleton", 1, False), ("transpose", 2, True)])
    def test_compensation_counts_only_data_moving_exit_permutes(
        self, _name: str, length: int, should_rewrite: bool
    ) -> None:
        class StatefulCat(torch.nn.Module):
            def forward(
                self, state: torch.Tensor, frames: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor]:
                joined = torch.cat((state.transpose(1, 2), frames.transpose(1, 2)), 2)
                return joined.cumsum(2), joined[..., -length:].transpose(1, 2)

        # The frames transpose pays for restoring the cumsum input. Only a
        # non-singleton state slice saves another data-moving transpose.
        inputs = (torch.randn(1, 1, 40), torch.randn(1, 4, 40))
        model = StatefulCat()
        gm = _export_to_edge(model, inputs, None)
        self.assertEqual(count_node(gm, exir_ops.edge.aten.permute_copy.default), 3)
        result = cast(PassResult, RemovePermutesAroundElementwiseOps()(gm))
        self.assertEqual(result.modified, should_rewrite)
        torch.testing.assert_close(result.graph_module(*inputs), model(*inputs))

    @parameterized.expand([("single_user", False, 0), ("shared", True, 2)])
    def test_gate_view_behind_elementwise_op(
        self, _name: str, shared: bool, expected_permutes: int
    ) -> None:
        """A singleton gate follows the region through an elementwise op, unless
        another consumer needs the view's original shape."""
        builder = GraphBuilder()
        inputs = (torch.randn(1, 8, 4), torch.randn(1, 1, 1, 4))
        x = builder.placeholder("x", inputs[0])
        gate_source = builder.placeholder("gate_source", inputs[1])
        permute = exir_ops.edge.aten.permute_copy.default
        x_ncl = builder.call_operator(op=permute, args=(x, [0, 2, 1]))
        features = builder.call_operator(
            op=exir_ops.edge.aten.relu.default, args=(x_ncl,)
        )
        features_nlc = builder.call_operator(op=permute, args=(features, [0, 2, 1]))
        gate_view = builder.call_operator(
            op=exir_ops.edge.aten.view_copy.default, args=(gate_source, [1, 4, 1])
        )
        gate = builder.call_operator(
            op=exir_ops.edge.aten.sigmoid.default, args=(gate_view,)
        )
        gated = builder.call_operator(
            op=exir_ops.edge.aten.mul.Tensor, args=(features, gate)
        )
        gated_nlc = builder.call_operator(op=permute, args=(gated, [0, 2, 1]))
        builder.output([features_nlc, gated_nlc] + ([gate_view] if shared else []))
        original = builder.get_graph_module()
        result = cast(
            PassResult, RemovePermutesAroundElementwiseOps()(copy.deepcopy(original))
        )
        self.assertTrue(result.modified)
        self.assertEqual(count_node(result.graph_module, permute), expected_permutes)
        validate_numerics(
            original,
            result.graph_module,
            inputs,
            "RemovePermutesAroundElementwiseOps",
        )

    def test_compensation_not_applied_without_net_gain(self) -> None:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 3, 4, 2))
        x_nchw = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default, args=(x, [0, 3, 1, 2])
        )
        relu = builder.call_operator(op=exir_ops.edge.aten.relu.default, args=(x_nchw,))
        summed = builder.call_operator(
            op=exir_ops.edge.aten.cumsum.default, args=(relu, 1)
        )
        builder.output([summed])
        result = cast(
            PassResult,
            RemovePermutesAroundElementwiseOps()(builder.get_graph_module()),
        )
        self.assertFalse(result.modified)

    def test_region_node_with_outgoing_end_permute_not_treated_as_reused(self) -> None:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 3, 4, 2))
        y = builder.placeholder("y", torch.randn(1, 3, 4, 2))
        z = builder.placeholder("z", torch.randn(1, 3, 4, 2))
        x_nchw = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default,
            args=(x, [0, 3, 1, 2]),
        )
        y_nchw = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default,
            args=(y, [0, 3, 1, 2]),
        )
        z_nchw = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default,
            args=(z, [0, 3, 1, 2]),
        )
        a = builder.call_operator(
            op=exir_ops.edge.aten.add.Tensor,
            args=(x_nchw, y_nchw),
        )
        b = builder.call_operator(
            op=exir_ops.edge.aten.mul.Tensor,
            args=(a, z_nchw),
        )
        out1 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default,
            args=(b, [0, 2, 3, 1]),
        )
        out2 = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default,
            args=(a, [0, 2, 3, 1]),
        )
        builder.output([out1, out2])
        original = builder.get_graph_module()
        gm_before = copy.deepcopy(original)

        result = cast(PassResult, RemovePermutesAroundElementwiseOps()(original))
        self.assertTrue(result.modified)
        gm = result.graph_module
        self.assertEqual(count_node(gm, exir_ops.edge.aten.permute_copy.default), 0)
        validate_numerics(
            gm_before,
            gm,
            (
                torch.randn(1, 3, 4, 2),
                torch.randn(1, 3, 4, 2),
                torch.randn(1, 3, 4, 2),
            ),
            "RemovePermutesAroundElementwiseOps",
        )
