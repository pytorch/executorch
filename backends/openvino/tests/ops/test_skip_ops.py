import executorch.kernels.quantized  # noqa: F401
import torch
from executorch.backends.openvino.partitioner import (
    OpenvinoOperatorsSupport,
    OpenvinoPartitioner,
)
from executorch.backends.openvino.tests.ops.base_openvino_op_test import (
    BaseOpenvinoOpTest,
)
from executorch.exir import to_edge, to_edge_transform_and_lower
from executorch.exir.backend.backend_details import CompileSpec


class TwoMuls(torch.nn.Module):
    def forward(self, x):
        return (x * 2 + 1) * 3


class Double(torch.nn.Module):
    def forward(self, x):
        return x + x


class QuantizePair(torch.nn.Module):
    def forward(self, x):
        qparams = 0.1, 0, -128, 127, torch.int8
        codes = torch.ops.quantized_decomposed.quantize_per_tensor(x, *qparams)
        return torch.ops.quantized_decomposed.dequantize_per_tensor(codes, *qparams) + 1


class Max(torch.nn.Module):
    def forward(self, x):
        return x.max(1).values


class TestSkipOps(BaseOpenvinoOpTest):

    def test_skipped_ops_are_not_delegated(self):
        floats = torch.randn(1, 2, 3, 3)
        # OpenVINO saturates 8-bit math (#27103), so it would return 127 for 100 + 100.
        ints = torch.tensor([3, 100, -100], dtype=torch.int8)
        muls, adds = ["aten_mul_tensor", "aten_mul_tensor_1"], ["aten_add_tensor"]
        # A dequantize op leaves with its quantize op.
        pair = [
            "quantized_decomposed_quantize_per_tensor_default",
            "quantized_decomposed_dequantize_per_tensor_default",
        ]
        # This op is in ops_to_not_decompose.
        upsample = {"op_types_to_skip": {"aten.upsample_nearest2d.vec"}}
        upsamples = ["aten_upsample_nearest2d_vec"]
        for module, x, options, expected in (
            (TwoMuls(), floats, {"op_types_to_skip": {"aten.mul.Tensor"}}, muls),
            (TwoMuls(), floats, {"op_names_to_skip": {"aten_mul_tensor_1"}}, muls[1:]),
            (Double(), ints, {"op_types_to_skip": {"aten.add.Tensor"}}, adds),
            (QuantizePair(), floats, {"op_names_to_skip": {pair[0]}}, pair),
            (torch.nn.Upsample(scale_factor=2), floats, upsample, upsamples),
        ):
            with self.subTest(**options):
                lowered = to_edge_transform_and_lower(
                    torch.export.export(module, (x,)),
                    partitioner=[
                        OpenvinoPartitioner(
                            [CompileSpec("device", self.device.encode())], **options
                        )
                    ],
                )
                names = [node.name for node in lowered.exported_program().graph.nodes]
                outside = [n for n in names if n.startswith(("aten_", "quantized_"))]
                self.assertEqual(outside, expected)
                (output,) = self.execute_program(lowered.to_executorch(), [(x,)])
                torch.testing.assert_close(
                    output[0], module(x), atol=self.atol, rtol=self.rtol
                )

    def test_skip_wins_over_enabled_ops_by_name(self):
        program = to_edge(torch.export.export(Double(), (torch.randn(2, 3),)))
        nodes = program.exported_program().graph.nodes
        (add,) = [node for node in nodes if node.op == "call_function"]
        support = OpenvinoOperatorsSupport(
            op_types_to_skip={"aten.add.Tensor"}, enabled_ops_by_name={add.name}
        )
        self.assertFalse(support.is_node_supported(None, add))

    def test_getitem_follows_its_source(self):
        program = to_edge(torch.export.export(Max(), (torch.randn(2, 3),)))
        nodes = program.exported_program().graph.nodes
        (getitem,) = [node for node in nodes if node.name == "getitem"]
        for name, supported in (("getitem", True), ("aten_max_dim", False)):
            with self.subTest(skipped=name):
                support = OpenvinoOperatorsSupport(op_names_to_skip={name})
                self.assertEqual(support.is_node_supported(None, getitem), supported)
