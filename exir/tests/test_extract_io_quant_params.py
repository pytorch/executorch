# Copyright 2025 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import unittest

import torch
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
    get_symmetric_quantization_config,
    XNNPACKQuantizer,
)
from executorch.exir import to_edge, to_edge_transform_and_lower
from executorch.exir.passes.quantize_io_pass import (
    extract_io_quant_params,
    QuantizeOutputs,
)

from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e


class SimpleAdd(torch.nn.Module):
    def forward(self, x, y):
        return x + y


class StatefulLinear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("calls", torch.zeros(1))
        self.linear = torch.nn.Linear(4, 4)

    def forward(self, x):
        self.calls.add_(1)
        return torch.relu(self.linear(x))


def _quantized_edge(mod, example_inputs):
    quantizer = XNNPACKQuantizer()
    quantizer.set_global(get_symmetric_quantization_config())
    exported = torch.export.export(mod, example_inputs, strict=False)
    prepared = prepare_pt2e(exported.module(), quantizer)
    _ = prepared(*example_inputs)
    converted = convert_pt2e(prepared)
    return to_edge(torch.export.export(converted, example_inputs, strict=False))


class TestExtractIOQuantParamsPT2E(unittest.TestCase):
    def setUp(self):
        self.example_inputs = (
            torch.ones(1, 5),
            torch.full(
                (
                    1,
                    5,
                ),
                2.0,
            ),
        )
        self.mod = SimpleAdd().eval()

        # Setup XNNPACK quantizer for example
        self.quantizer = XNNPACKQuantizer()
        operator_config = get_symmetric_quantization_config()
        self.quantizer.set_global(operator_config)

        exported = torch.export.export(
            self.mod,
            copy.deepcopy(self.example_inputs),
            strict=True,
        )
        prepared = prepare_pt2e(exported.module(), self.quantizer)

        # Call observers to calibrate
        _ = prepared(*self.example_inputs)

        converted = convert_pt2e(prepared)

        # Export again with quant parameters
        final_export = torch.export.export(
            converted,
            self.example_inputs,
            strict=True,
        )

        # Lower to EdgeProgramManager
        self.edge_prog = to_edge_transform_and_lower(final_export)

    def test_roundtrip_extracts_io_params(self):
        # Get dict with quant parameters
        q = extract_io_quant_params(
            self.edge_prog,
            input_idxs=(0, 1),
            output_idxs=(0,),
        )

        # Validate structure
        self.assertIn("inputs", q)
        self.assertIn("outputs", q)
        self.assertEqual(len(q["inputs"]), 2)
        self.assertEqual(len(q["outputs"]), 1)

        # Each entry must have a float 'scale' and int 'zero_point'
        for name, params in q["inputs"].items():
            self.assertIsInstance(name, str)
            self.assertIsInstance(params["scale"], float)
            self.assertIsInstance(params["zero_point"], int)

        out_name, out_params = next(iter(q["outputs"].items()))
        self.assertIsInstance(out_name, str)
        self.assertIsInstance(out_params["scale"], float)
        self.assertIsInstance(out_params["zero_point"], int)

    def test_params_and_buffer_mutations_are_not_io(self):
        # Weights stay in the graph as placeholders and the buffer mutation is
        # the first graph output; neither is a user input or output.
        edge_prog = _quantized_edge(StatefulLinear().eval(), (torch.randn(2, 4),))
        graph_signature = edge_prog.exported_program().graph_signature
        self.assertEqual(graph_signature.user_inputs, ("x",))
        self.assertEqual(len(graph_signature.buffers_to_mutate), 1)

        q = extract_io_quant_params(edge_prog, input_idxs=(0,), output_idxs=(0,))

        self.assertEqual(list(q["inputs"]), ["x"])
        self.assertEqual(len(q["outputs"]), 1)
        out_name = next(iter(q["outputs"]))
        self.assertEqual(
            out_name, edge_prog.exported_program().graph_signature.user_outputs[0]
        )

    def test_quantize_outputs_skips_buffer_mutation(self):
        example_inputs = (torch.randn(2, 4),)
        edge_prog = _quantized_edge(StatefulLinear().eval(), example_inputs)

        edge_prog = edge_prog.transform([QuantizeOutputs(edge_prog, [0])])

        exported_program = edge_prog.exported_program()
        output_list = exported_program.graph_module.graph.output_node().args[0]
        self.assertEqual(
            [node.name for node in output_list],
            [spec.arg.name for spec in exported_program.graph_signature.output_specs],
        )
        user_output = output_list[-1]
        self.assertEqual(user_output.meta["val"].dtype, torch.int8)
        self.assertNotEqual(output_list[0].meta["val"].dtype, torch.int8)
        self.assertEqual(
            exported_program.graph_signature.buffers_to_mutate,
            {output_list[0].name: "calls"},
        )


if __name__ == "__main__":
    unittest.main()
