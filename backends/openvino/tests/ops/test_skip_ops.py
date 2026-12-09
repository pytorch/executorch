import torch
from executorch.backends.openvino.partitioner import OpenvinoPartitioner
from executorch.backends.openvino.tests.ops.base_openvino_op_test import (
    BaseOpenvinoOpTest,
)
from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower
from executorch.exir.backend.backend_details import CompileSpec


class AddMul(torch.nn.Module):
    def forward(self, x):
        return (x + 1) * 2


class AddMulAdd(torch.nn.Module):
    def forward(self, x):
        return ((x + 1) * 2) + 3


class Stack(torch.nn.Module):
    def forward(self, x):
        return torch.stack([x + 1, x * 2])


class Upsample(torch.nn.Module):
    def forward(self, x):
        return torch.nn.functional.interpolate(x + 1, scale_factor=2.0)


class Int4Weight(torch.nn.Module):
    """Unpacks a weight the way NNCF stores int4 weights, 2 values per uint8."""

    def __init__(self):
        super().__init__()
        self.register_buffer("w", torch.randint(0, 256, (4, 2), dtype=torch.uint8))

    def unpacked(self):
        w = torch.stack(
            [torch.bitwise_and(self.w, 15), torch.bitwise_right_shift(self.w, 4)], -1
        )
        return w.reshape(4, 4)

    def forward(self, x):
        return x @ (self.unpacked().float() - 8).t()


class TestSkipOps(BaseOpenvinoOpTest):

    def cpu_ops(self, module, skip, expected_partitions=1, **kwargs):
        program = self.execute_layer_test(
            module,
            (torch.randn(1, 2, 3, 4),),
            expected_partitions=expected_partitions,
            partitioner_kwargs=skip,
            **kwargs,
        )
        return [
            op.name for op in program.executorch_program.execution_plan[0].operators
        ]

    def test_skipped_ops_stay_on_the_cpu(self):
        for skip in (
            {"op_types_to_skip": {"aten.mul.Tensor"}},
            {"op_names_to_skip": {"aten_mul_tensor"}},
        ):
            with self.subTest(**skip):
                self.assertEqual(self.cpu_ops(AddMul(), skip), ["aten::mul"])

    def test_skipped_op_splits_the_partition(self):
        skip = {"op_types_to_skip": {"aten.mul.Tensor"}}
        self.assertEqual(self.cpu_ops(AddMulAdd(), skip, 2), ["aten::mul"])

    def test_skipped_op_converted_whole_is_decomposed(self):
        skip = {"op_types_to_skip": {"aten.stack.default"}}
        kept, _ = OpenvinoPartitioner([], **skip).ops_to_not_decompose(None)
        self.assertNotIn(torch.ops.aten.stack.default, kept)
        # Its parts are not skipped, so they still go to OpenVINO.
        self.assertEqual(self.cpu_ops(Stack(), skip), [])

    def test_skipped_op_turns_off_the_nncf_int4_pattern(self):
        # The right shift that stays on the CPU is not a core ATen op.
        config = EdgeCompileConfig(_check_ir_validity=False)
        for skip, partitions, cpu_ops in (
            ({}, 1, []),
            # The skipped sub reads the weight only after the cast to float.
            ({"op_types_to_skip": {"aten.sub.Tensor"}}, 2, ["aten::sub"]),
            (
                {"op_types_to_skip": {"aten.bitwise_and.Scalar"}},
                1,
                ["aten::bitwise_and", "aten::bitwise_right_shift"],
            ),
            # Otherwise OpenVINO would return the int4 weight to the skipped cast.
            (
                {"op_names_to_skip": {"dim_order_ops__to_dim_order_copy_default"}},
                2,
                ["aten::bitwise_right_shift", "dim_order_ops::_to_dim_order_copy"],
            ),
            (
                {"op_types_to_skip": {"aten.stack.default"}},
                1,
                ["aten::bitwise_right_shift"],
            ),
        ):
            with self.subTest(**skip):
                self.assertEqual(
                    self.cpu_ops(Int4Weight(), skip, partitions, compile_config=config),
                    cpu_ops,
                )

    def test_nncf_int4_pattern_is_found_per_method(self):
        class ReshapedInt4Weight(Int4Weight):
            def forward(self, x):
                return super().forward(x.reshape(2, 4))

        x = torch.randn(2, 4)
        # This name is the reshape of x in "a", but the weight's reshape in "b",
        # so only the pattern in "b" is turned off.
        skip = {"op_names_to_skip": {"aten_view_copy_default"}}
        program = to_edge_transform_and_lower(
            {
                "a": torch.export.export(ReshapedInt4Weight(), (x,)),
                "b": torch.export.export(Int4Weight(), (x,)),
            },
            partitioner=[
                OpenvinoPartitioner(
                    [CompileSpec("device", self.device.encode())], **skip
                )
            ],
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        ).to_executorch()
        plans = {plan.name: plan for plan in program.executorch_program.execution_plan}
        self.assertIn(
            "aten::bitwise_right_shift", [op.name for op in plans["b"].operators]
        )

    def test_skip_behind_a_list_turns_off_the_nncf_int4_pattern(self):
        class SplitInt4Weight(Int4Weight):
            def forward(self, x):
                # The cast reads a uint8 part of the list that split returns.
                return x @ (self.unpacked().split(2)[0].float() - 8).t()

        skip = {"op_types_to_skip": {"dim_order_ops._to_dim_order_copy.default"}}
        self.assertEqual(
            self.cpu_ops(
                SplitInt4Weight(),
                skip,
                2,
                compile_config=EdgeCompileConfig(_check_ir_validity=False),
            ),
            ["aten::bitwise_right_shift", "dim_order_ops::_to_dim_order_copy"],
        )

    def test_skipped_upsample_stays_on_the_cpu(self):
        for skip in (
            {"op_types_to_skip": {"aten.upsample_nearest2d.vec"}},
            {"op_names_to_skip": {"aten_upsample_nearest2d_vec"}},
        ):
            with self.subTest(**skip):
                self.assertEqual(
                    self.cpu_ops(Upsample(), skip), ["aten::upsample_nearest2d"]
                )

    def test_op_kept_whole_cannot_be_skipped_by_name(self):
        class UpsampleDefault(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.upsample_nearest2d.default(x + 1, [6, 8])

        for module, name, message in (
            (Stack(), "aten_stack_default", "Skip aten.stack.default by type"),
            (
                UpsampleDefault(),
                "aten_upsample_nearest2d_default",
                "no CPU kernel",
            ),
        ):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, message):
                    self.cpu_ops(module, {"op_names_to_skip": {name}})

    def test_getitems_follow_their_source(self):
        class Max(torch.nn.Module):
            def forward(self, x):
                v, i = x.max(1)
                return v + 1, i

        # A skipped getitem would leave a tuple as a partition output.
        with self.assertRaisesRegex(ValueError, "Skip aten_max_dim, not its getitem"):
            self.cpu_ops(Max(), {"op_names_to_skip": {"getitem_1"}})
        self.assertEqual(
            self.cpu_ops(Max(), {"op_types_to_skip": {"aten.max.dim"}}), ["aten::max"]
        )
