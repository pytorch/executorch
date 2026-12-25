from unittest import mock

import torch
from executorch.backends.openvino.partitioner import OpenvinoPartitioner
from executorch.backends.openvino.tests.ops.base_openvino_op_test import (
    BaseOpenvinoOpTest,
)
from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower
from executorch.exir.backend.backend_details import CompileSpec
from executorch.runtime import Runtime


class TestNncfInt4Weights(BaseOpenvinoOpTest):

    def test_pattern_is_found_per_method(self):
        class Int4Weight(torch.nn.Module):
            """Unpacks a weight the way NNCF stores int4 weights, 2 values per uint8."""

            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "w", torch.randint(0, 256, (4, 2), dtype=torch.uint8)
                )

            def forward(self, x):
                unpacked = torch.stack(
                    [
                        torch.bitwise_and(self.w, 15),
                        torch.bitwise_right_shift(self.w, 4),
                    ],
                    -1,
                ).reshape(4, 4)
                return x @ (unpacked.float() - 8).t()

        class Shift(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "w", torch.randint(0, 256, (4, 4), dtype=torch.uint8)
                )

            def forward(self, x):
                # Its shift has the name of the shift in the pattern of "a", but it
                # is not in a pattern, and OpenVINO does not take it on its own.
                return x @ (torch.bitwise_right_shift(self.w, 4).float() - 8).t()

        x = torch.randn(2, 4)
        modules = {"a": Int4Weight(), "b": Shift(), "c": Int4Weight()}
        compile_spec = [CompileSpec("device", self.device.encode())]
        partitioner = OpenvinoPartitioner(compile_spec)
        skipping = OpenvinoPartitioner(compile_spec, {"aten.bitwise_and.Scalar"})
        partition = partitioner.partition
        lowered: list[tuple[bool, bool]] = []

        def record(program):
            names = {node.name for node in program.graph.nodes}
            shift = "aten_bitwise_right_shift_tensor_scalar"
            lowered.append(("aten_stack_default" in names, shift in names))
            return partition(program)

        with mock.patch.object(partitioner, "partition", record):
            program = to_edge_transform_and_lower(
                {name: torch.export.export(m, (x,)) for name, m in modules.items()},
                partitioner={"a": [partitioner], "b": [partitioner], "c": [skipping]},
                # The unpacking uses bitwise_right_shift, which is not a core ATen op.
                compile_config=EdgeCompileConfig(_check_ir_validity=False),
            ).to_executorch()
        # The test needs "a", with the stack of the pattern, lowered first, and a
        # shift in "b" with the same name as the shift in "a".
        self.assertEqual(lowered, [(True, True), (False, True)])
        plans = {plan.name: plan for plan in program.executorch_program.execution_plan}
        loaded = Runtime.get().load_program(program.buffer)
        # OpenVINO takes a shift only in the whole pattern. "b" has only the shift, and
        # "c" skips the bitwise_and of the pattern.
        ops = ["aten::bitwise_and", "aten::bitwise_right_shift"]
        for name, cpu_ops in (("a", []), ("b", ops[1:]), ("c", ops)):
            with self.subTest(method=name):
                self.assertEqual([op.name for op in plans[name].operators], cpu_ops)
                out = loaded.load_method(name).execute((x,))[0]
                torch.testing.assert_close(
                    out, modules[name](x), atol=self.atol, rtol=self.rtol
                )
