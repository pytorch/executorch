import torch
from executorch.backends.openvino.partitioner import OpenvinoPartitioner
from executorch.backends.openvino.tests.ops.base_openvino_op_test import (
    BaseOpenvinoOpTest,
)
from executorch.exir import to_edge_transform_and_lower
from executorch.exir.backend.backend_details import CompileSpec


class AddMul(torch.nn.Module):
    def forward(self, x):
        return (x + 1) * 2


class TestSkipOps(BaseOpenvinoOpTest):

    def test_skipped_ops_stay_on_the_cpu(self):
        x = torch.randn(2, 3)
        for skip in (
            {"op_types_to_skip": {"aten.mul.Tensor"}},
            {"op_names_to_skip": {"aten_mul_tensor"}},
        ):
            with self.subTest(**skip):
                program = to_edge_transform_and_lower(
                    torch.export.export(AddMul(), (x,)),
                    partitioner=[
                        OpenvinoPartitioner(
                            [CompileSpec("device", self.device.encode())], **skip
                        )
                    ],
                ).to_executorch()
                plan = program.executorch_program.execution_plan[0]
                self.assertEqual(len(plan.delegates), 1)
                self.assertEqual([op.name for op in plan.operators], ["aten::mul"])
                (output,) = self.execute_program(program, [(x,)])
                torch.testing.assert_close(
                    output[0], AddMul()(x), atol=self.atol, rtol=self.rtol
                )
