# mypy: disable-error-code=import-not-found

import contextlib
import io
import itertools
import operator
import unittest
from unittest import mock

import torch
from executorch.backends.openvino import preprocess
from executorch.backends.openvino._passes import (
    fold_constant_cumsum_pass,
    FoldConstantCumsumPass,
)
from executorch.backends.openvino.partitioner import OpenvinoOperatorsSupport
from executorch.backends.openvino.tests.ops.base_openvino_op_test import (
    BaseOpenvinoOpTest,
)
from executorch.exir import to_edge
from executorch.exir.dialects._ops import ops as exir_ops
from openvino import Model, opset13, Type  # type: ignore[import-untyped]
from openvino.frontend.pytorch.torchdynamo.op_support import (  # type: ignore[import-untyped]
    OperatorSupport,
)


class TestIntegerReductions(BaseOpenvinoOpTest):
    """PyTorch reduces bool and small integer tensors to int64."""

    def test_cumsum(self):
        class CumSum(torch.nn.Module):
            def forward(self, x):
                return torch.cumsum(x, 1)

        for x in (
            torch.rand(2, 7) > 0.5,
            torch.randint(0, 5, (2, 7), dtype=torch.int32),
        ):
            with self.subTest(dtype=x.dtype):
                self.execute_layer_test(CumSum(), (x,))

    def test_sum(self):
        class Sum(torch.nn.Module):
            def forward(self, x):
                return x.sum(1)

        # More than 255 true values in a row, which 8 bits cannot count.
        mask = torch.arange(800).reshape(2, 400) % 4 != 0
        for x in (mask, torch.randint(0, 5, (2, 7), dtype=torch.int32)):
            with self.subTest(dtype=x.dtype):
                self.execute_layer_test(Sum(), (x,))

    def test_prod(self):
        class Prod(torch.nn.Module):
            def __init__(self, dim):
                super().__init__()
                self.dim = dim

            def forward(self, x):
                return x.prod() if self.dim is None else x.prod(self.dim)

        support = OperatorSupport([])._support_dict
        x = torch.randint(1, 4, (2, 5), dtype=torch.int32)
        for dim, op in ((1, "prod.dim_int"), (None, "prod.default")):
            with self.subTest(op=op):
                if f"torch.ops.aten.{op}" not in support:
                    self.skipTest(f"this OpenVINO release does not delegate {op}")
                self.execute_layer_test(Prod(dim), (x,))

    def test_attention_masks_with_more_valid_tokens(self):
        class AttentionMasks(torch.nn.Module):
            """Masks and positions from padding, as pi0 builds them."""

            def __init__(self, dtype, from_input):
                super().__init__()
                self.dtype = dtype
                self.from_input = from_input

            def forward(self, pad_masks):
                if self.from_input:
                    # Constant too, but only once OpenVINO folds the shape.
                    att_masks = torch.ones_like(pad_masks[0])
                else:
                    att_masks = torch.tensor([0] * 765 + [1] * 51, dtype=torch.bool)
                cumsum = torch.cumsum(att_masks[None, :], dim=1, dtype=self.dtype)
                att_2d = cumsum[:, None, :] <= cumsum[:, :, None]
                pad_2d = pad_masks[:, None, :] * pad_masks[:, :, None]
                return att_2d & pad_2d, torch.cumsum(pad_masks, dim=1) - 1

        def pad_masks(valid):
            return (torch.arange(816) < valid)[None, :]

        for dtype, from_input in itertools.product(
            (torch.int64, torch.int32), (False, True)
        ):
            with self.subTest(dtype=dtype, from_input=from_input):
                # One loaded program, run again with more valid tokens.
                self.execute_layer_test(
                    AttentionMasks(dtype, from_input),
                    (pad_masks(300),),
                    more_inputs=((pad_masks(700),),),
                )

    def test_cumsum_over_ones_like_of_inputs_read_nowhere_else(self):
        class Positions(torch.nn.Module):
            def forward(self, input_ids, offset, mask):
                positions = torch.cumsum(torch.ones_like(input_ids), 1) - 1
                return positions + offset * torch.cumsum(torch.ones_like(mask), 1)

        # Once the cumsums are folded, nothing in the partition reads input_ids
        # or mask: the first input and one after it.
        input_ids = torch.zeros(1, 8, dtype=torch.int64)
        mask = torch.zeros(1, 8, dtype=torch.int32)
        self.execute_layer_test(
            Positions(),
            (input_ids, torch.arange(8)[None], mask),
        )


class TestBoolMinMax(BaseOpenvinoOpTest):
    """OpenVINO converts min, max, clamp and sign to ops that take no bool tensors."""

    def test_bool_ops_run_on_the_cpu(self):
        class BoolMinMax(torch.nn.Module):
            def forward(self, x):
                m = x > 0
                n = m.flip(1)
                return (
                    *m.min(1),
                    *m.max(1),
                    m.amin(1),
                    m.amax(1),
                    m.min(),
                    m.max(),
                    torch.minimum(m, n),
                    torch.maximum(m, n),
                    torch.sign(m),
                    m.clamp(min=0.5),
                )

        # One row all true and one all false, so min and max differ by row and
        # their indices must pick the first of the ties.
        x = torch.randn(3, 7)
        x[0] = x[0].abs() + 0.1
        x[1] = -x[1].abs() - 0.1
        # x > 0 and its flip form one partition, since the getitems of m.min(1)
        # and m.max(1) stay on the CPU with those ops.
        self.execute_layer_test(BoolMinMax(), (x,))

    def test_getitem_is_supported_like_its_source(self):
        class MaxOfMask(torch.nn.Module):
            def forward(self, x):
                return (x > 0).max(1)

        program = to_edge(torch.export.export(MaxOfMask(), (torch.randn(3, 7),)))
        support = OpenvinoOperatorsSupport()
        with contextlib.redirect_stdout(io.StringIO()) as log:
            supported = {
                node.name
                for node in program.exported_program().graph.nodes
                if support.is_node_supported({}, node)
            }
        # The getitems of the bool max stay out with it, and its reason is
        # printed once, though each getitem checks it again.
        self.assertEqual(supported, {"aten_gt_scalar"})
        self.assertEqual(log.getvalue().count("aten.max.dim"), 1)
        # Only a hand-built graph has a getitem whose input is not a node.
        getitem = torch.fx.Graph().call_function(operator.getitem, ((1, 2), 0))
        self.assertFalse(support.is_node_supported({}, getitem))

    def test_bool_mask_returned_as_a_copy(self):
        class MinAndCopy(torch.nn.Module):
            def forward(self, x):
                m = x > 0
                return (*m.min(1), m.clone())

        # The partition returns x > 0 for the min on the CPU, and its copy, which
        # stays in the partition.
        program = self.execute_layer_test(MinAndCopy(), (torch.randn(3, 7),))
        operators = program.executorch_program.execution_plan[0].operators
        self.assertNotIn(
            "dim_order_ops::_clone_dim_order", [op.name for op in operators]
        )

    def test_copies_of_a_returned_copy(self):
        class MinOfCopy(torch.nn.Module):
            def forward(self, x):
                c = (x > 0).clone()
                return (*c.min(1), c.clone().clone())

        # The partition returns c for the min on the CPU, and a copy of a copy of
        # c, which stays in the partition.
        program = self.execute_layer_test(MinOfCopy(), (torch.randn(3, 7),))
        operators = program.executorch_program.execution_plan[0].operators
        self.assertNotIn(
            "dim_order_ops::_clone_dim_order", [op.name for op in operators]
        )

    def test_bool_min_of_a_buffer(self):
        class BufferMin(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("w", torch.tensor([1.0, -2.0, 3.0]))

            def forward(self, x):
                return x + (self.w > 0).min().float()

        # The comparison reads only the buffer, so its partition has no inputs.
        self.execute_layer_test(BufferMin(), (torch.randn(3),), expected_partitions=2)

    def test_maximum_of_bool_and_float_stays_with_openvino(self):
        class Maximum(torch.nn.Module):
            def forward(self, mask, x):
                return torch.maximum(mask, x)

        # Computed in float, which OpenVINO converts.
        x = torch.randn(2, 7)
        self.execute_layer_test(Maximum(), (x > 0, x))


class TestMatchPartitionInputs(unittest.TestCase):
    def test_only_an_unused_first_input_is_put_back(self):
        class Add(torch.nn.Module):
            def forward(self, x, y):
                return x + y

        class Second(torch.nn.Module):
            def forward(self, x, y):
                return y * 2

        def converted_without_the_first_input():
            y = opset13.parameter([3], Type.f32)
            return Model([opset13.relu(y)], [y])

        shapes, types = [[1, 3], [3]], [torch.int64, torch.float32]
        model = converted_without_the_first_input()
        preprocess._match_partition_inputs(
            model, torch.fx.symbolic_trace(Second()), shapes, types
        )
        # The runtime binds inputs by position.
        self.assertEqual(
            [
                (list(p.get_partial_shape().to_shape()), p.get_element_type())
                for p in model.get_parameters()
            ],
            [([1, 3], Type.i64), ([3], Type.f32)],
        )
        # Add reads its first input, so losing it fails lowering.
        with self.assertRaisesRegex(RuntimeError, "expected 2 parameters"):
            preprocess._match_partition_inputs(
                converted_without_the_first_input(),
                torch.fx.symbolic_trace(Add()),
                shapes,
                types,
            )


class TestFoldConstantCumsumPass(unittest.TestCase):
    def fold(self, module, inputs):
        """Edge program module of module, with constant cumsums folded."""
        edge = to_edge(torch.export.export(module, inputs))
        folded = edge.exported_program().module()
        FoldConstantCumsumPass()(folded)
        return folded

    def test_buffer_written_by_the_graph_is_not_folded(self):
        class State(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("s", torch.arange(3))

            def forward(self, x):
                self.s.add_(1)
                return torch.cumsum(self.s, 0) + x

        x = torch.zeros(3, dtype=torch.int64)
        folded = self.fold(State(), (x,))
        eager = State()
        for _ in range(2):
            torch.testing.assert_close(folded(x), eager(x))

    def test_folded_name_does_not_replace_a_buffer(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "_folded_cumsum_aten_cumsum_default", torch.ones(3)
                )

            def forward(self, x):
                counts = torch.cumsum(torch.ones(3, dtype=torch.int64), 0)
                return counts + x + self._folded_cumsum_aten_cumsum_default

        x = torch.zeros(3)
        folded = self.fold(Model(), (x,))
        # The folded cumsum would have taken this name.
        self.assertTrue(hasattr(folded, "_folded_cumsum_aten_cumsum_default_"))
        torch.testing.assert_close(folded(x), Model()(x))

    def test_a_cumsum_that_cannot_be_evaluated_leaves_the_others_folded(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                ones = torch.ones(3, dtype=torch.int64)
                return torch.cumsum(ones, 0) + torch.cumsum(ones * 2, 0) + x

        evaluate = fold_constant_cumsum_pass._evaluate

        def fail_on_the_doubled_one(graph_module, target):
            if "mul" in str(target.args[0].target):
                raise RuntimeError("not on the CPU")
            return evaluate(graph_module, target)

        x = torch.zeros(3, dtype=torch.int64)
        with mock.patch.object(
            fold_constant_cumsum_pass, "_evaluate", side_effect=fail_on_the_doubled_one
        ), self.assertLogs(level="WARNING") as logs:
            folded = self.fold(Model(), (x,))
        targets = [n.target for n in folded.graph.nodes]
        self.assertEqual(targets.count(exir_ops.edge.aten.cumsum.default), 1)
        self.assertIn("wrong results", logs.output[0])
        torch.testing.assert_close(folded(x), Model()(x))

    def test_float_cumsum_is_not_folded(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.cumsum(torch.ones(3), 0) + x

        folded = self.fold(Model(), (torch.zeros(3),))
        self.assertIn(
            exir_ops.edge.aten.cumsum.default,
            [n.target for n in folded.graph.nodes],
        )

    def test_random_draws_are_not_folded(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                c = torch.ones(3)
                r = torch.cond(
                    torch.tensor(True),
                    lambda c: (torch.rand(3) * 100 + c).long(),
                    lambda c: c.long(),
                    (c,),
                )
                direct = (torch.rand(3) * 100).long()
                return torch.cumsum(r, 0) + torch.cumsum(direct, 0) + x

        folded = self.fold(Model(), (torch.zeros(3, dtype=torch.int64),))
        targets = [n.target for n in folded.graph.nodes]
        self.assertEqual(targets.count(exir_ops.edge.aten.cumsum.default), 2)

    def test_cumsum_over_a_split_constant_is_folded(self):
        class Model(torch.nn.Module):
            def __init__(self, dtype):
                super().__init__()
                self.dtype = dtype

            def forward(self, x):
                part = torch.ones(6, dtype=torch.int64).split(3)[1]
                return torch.cumsum(part, 0, dtype=self.dtype) + x

        for dtype in (torch.int64, torch.int32):
            with self.subTest(dtype=dtype):
                # Of the same dtype, so the result keeps the folded dtype.
                x = torch.zeros(3, dtype=dtype)
                folded = self.fold(Model(dtype), (x,))
                self.assertNotIn(
                    exir_ops.edge.aten.cumsum.default,
                    [n.target for n in folded.graph.nodes],
                )
                torch.testing.assert_close(folded(x), Model(dtype)(x))

    def test_constants_are_folded_without_a_gpu(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                ones = torch.ones(3, dtype=torch.int64, device="cuda")
                pinned = torch.ones(3, dtype=torch.int64, pin_memory=True)
                return torch.cumsum(ones, 0).cpu() + torch.cumsum(pinned, 0) + x

        x = torch.zeros(3, dtype=torch.int64)
        folded = self.fold(Model(), (x,))
        self.assertNotIn(
            exir_ops.edge.aten.cumsum.default,
            [n.target for n in folded.graph.nodes],
        )
        torch.testing.assert_close(folded(x), torch.tensor([2, 4, 6]))

    def test_full_like_is_folded_under_another_default_device(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.cumsum(torch.ones_like(x), 0) + x

        x = torch.zeros(3, dtype=torch.int64)
        folded = to_edge(torch.export.export(Model(), (x,))).exported_program().module()
        # Without the fix, the meta device keeps the cumsum unfolded on every
        # build, because a meta tensor has no data to copy to the CPU. CUDA
        # would only show it on a build without CUDA.
        with torch.device("meta"):
            FoldConstantCumsumPass()(folded)
        self.assertNotIn(
            exir_ops.edge.aten.cumsum.default,
            [n.target for n in folded.graph.nodes],
        )
        torch.testing.assert_close(folded(x), torch.tensor([1, 2, 3]))
