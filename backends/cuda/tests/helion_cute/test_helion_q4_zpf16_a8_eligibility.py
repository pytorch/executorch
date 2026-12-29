# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The q4_zpf16_a8 swap's decisions that need no Helion and no GPU: which
dynamic-M calls a Helion kernel serves (the rest keep their Triton ops without
the swap requiring Helion), and the small-M torch.cond's graph."""

import operator
import unittest
import unittest.mock

import torch
from executorch.backends.cuda.helion import q4_zpf16_a8_swap
from torch._dynamo.source import ConstantSource
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv


class _Required(Exception):
    pass


def _fakes(gated, n, k, group_size, low, high):
    """A dynamic-M call's six operands, M in [low, high]."""
    shape_env = ShapeEnv()
    symbol = shape_env.create_symbol(low, source=ConstantSource("m"))
    shape_env.constrain_symbol_range(symbol, compiler_min=low, compiler_max=high)
    m = shape_env.create_symintnode(symbol, hint=low)
    rows = 2 * n if gated else n
    with FakeTensorMode(shape_env=shape_env):
        return m, (
            torch.empty(m, k, dtype=torch.int8),
            torch.empty(m, 1, dtype=torch.float16),
            torch.empty(m, k // group_size, dtype=torch.int32),
            torch.empty(rows, k // 2, dtype=torch.uint8),
            torch.empty(rows, k // group_size, dtype=torch.float16),
            torch.empty(rows, k // group_size, dtype=torch.float16),
        )


class DynamicEligibilityTest(unittest.TestCase):
    """Calls no dynamic-M Helion kernel serves keep their Triton ops before the
    swap requires Helion's C export; served calls require it."""

    def _swap(self, arch, gated, n, k, group_size, low, high):
        m, fakes = _fakes(gated, n, k, group_size, low, high)
        name = q4_zpf16_a8_swap._GATE_UP if gated else q4_zpf16_a8_swap._LINEAR
        with unittest.mock.patch.object(
            q4_zpf16_a8_swap, "require_cute_export", side_effect=_Required
        ):
            return (
                q4_zpf16_a8_swap.ReplaceQ4Zpf16A8PrefillWithHelionPass()._dynamic_swap(
                    name, fakes, m, {}, arch
                )
            )

    def test_calls_no_kernel_serves_keep_the_triton_ops_without_helion(self):
        # SM120 at group size 32
        self.assertIsNone(self._swap("sm120", False, 6656, 4096, 32, 65, 512))
        # SM89, a weight without SM89 configs
        self.assertIsNone(self._swap("sm89", False, 512, 1280, 256, 65, 512))
        # SM89 O projection whose M range starts past its 224-row cutoff
        self.assertIsNone(self._swap("sm89", False, 6656, 4096, 256, 257, 512))

    def test_served_calls_require_helion(self):
        for arch, gated, n, k in (
            ("sm120", False, 6656, 4096),
            ("sm89", False, 6656, 4096),
            ("sm89", True, 19968, 6656),
        ):
            with self.subTest(arch=arch, gated=gated), self.assertRaises(_Required):
                self._swap(arch, gated, n, k, 256, 65, 512)


class SmallMSpliceTest(unittest.TestCase):
    """``splice_small_m_helion_call``'s graph, on CPU: the captured Helion call
    is stood in for by the original op, so the test needs no GPU."""

    def _splice(self, module, args, dynamic_shapes, target):
        program = torch.export.export(module, args, dynamic_shapes=dynamic_shapes)
        root = program.graph_module
        (node,) = [n for n in root.graph.nodes if n.target is target]

        def stand_in(graph, node, captured, operands, aligned, m_ranges):
            return node

        with unittest.mock.patch.object(
            q4_zpf16_a8_swap, "splice_helion_call", stand_in
        ):
            q4_zpf16_a8_swap.splice_small_m_helion_call(
                root,
                node,
                None,
                tuple(node.args),
                frozenset(),
                ((2, None),),
                128,
                program.graph_signature,
            )
        root.graph.lint()
        root.recompile()
        (cond,) = [
            n for n in root.graph.nodes if n.target is torch.ops.higher_order.cond
        ]
        return root, cond

    def test_cond_on_m_with_pinned_operands(self):
        class Linear(torch.nn.Module):
            def forward(self, x, w):
                return torch.mm(x, w)

        x, w = torch.randn(80, 16), torch.randn(16, 8)
        root, cond = self._splice(
            Linear(),
            (x, w),
            ({0: torch.export.Dim("m", min=2, max=512)}, None),
            torch.ops.aten.mm.default,
        )
        predicate = cond.args[0]
        self.assertIs(predicate.target, operator.le)
        self.assertEqual(predicate.args[1], 128)
        self.assertEqual(
            [o.target for o in cond.args[3]],
            [torch.ops.prims.inductor_force_stride_order.default] * 2,
        )
        for m in (80, 200):
            x = torch.randn(m, 16)
            (got,) = root(x, w)
            torch.testing.assert_close(got, x @ w)

    def test_a_repeated_operand_is_one_branch_input(self):
        # the same buffer as two operands (a scale passed as the offset too)
        class Square(torch.nn.Module):
            def forward(self, x):
                return torch.mul(x, x)

        root, cond = self._splice(
            Square(),
            (torch.randn(80, 16),),
            ({0: torch.export.Dim("m", min=2, max=512)},),
            torch.ops.aten.mul.Tensor,
        )
        self.assertEqual(len(cond.args[3]), 1)
        for m in (80, 200):
            x = torch.randn(m, 16)
            (got,) = root(x)
            torch.testing.assert_close(got, x * x)
