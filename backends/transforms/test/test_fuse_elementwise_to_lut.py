# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from executorch.backends.transforms.fuse_elementwise_to_lut import (
    FuseElementwiseToLUTPass,
    QuantizedElementwiseToLUTPass,
)
from executorch.backends.transforms.utils import (
    _validate_graph_signature,
    create_constant_placeholder,
    get_param_tensor,
)
from executorch.exir import to_edge
from executorch.exir.dialects._ops import ops as exir_ops
from torch.export import export
from torch.export.graph_signature import (
    ExportGraphSignature,
    InputKind,
    OutputKind,
    OutputSpec,
    TensorArgument,
)


@torch.library.custom_op("test_elementwise_lut::lookup_table", mutates_args=())
def _lookup_table(input: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    return table[input.to(torch.int64) + 128]


@_lookup_table.register_fake
def _lookup_table_fake(input, table):
    return torch.empty_like(input)


def _fusion_pass(program, table_op=None, **kwargs):
    if table_op is None:
        table_op = exir_ops.edge.test_elementwise_lut.lookup_table.default
    return FuseElementwiseToLUTPass(
        program,
        table_op,
        {
            exir_ops.edge.aten.clamp.default,
            exir_ops.edge.aten.minimum.default,
            exir_ops.edge.aten.maximum.default,
        },
        **kwargs,
    )


class _Identity(torch.nn.Module):
    def forward(self, x):
        return x


class _TwoInputs(torch.nn.Module):
    def forward(self, x, y):
        return x, y


def _program(two_inputs=False, dtype=torch.int8):
    model = _TwoInputs() if two_inputs else _Identity()
    inputs = (torch.arange(-128, 128, dtype=dtype),)
    if two_inputs:
        inputs += (torch.arange(-128, 128, dtype=dtype),)
    program = to_edge(export(model, inputs)).exported_program()
    placeholders = [node for node in program.graph.nodes if node.op == "placeholder"]
    return program, placeholders


def _table(program, target, input_node, values, name):
    graph = program.graph
    first = next(node for node in graph.nodes if node.op == "placeholder")
    with graph.inserting_before(first):
        constant = create_constant_placeholder(
            program,
            graph,
            name,
            InputKind.BUFFER,
            values,
            persistent_buffer=True,
        )
    output = graph.output_node()
    with graph.inserting_before(output):
        node = graph.call_function(target, (input_node, constant))
    node.meta["val"] = input_node.meta["val"]
    return node


def _constant(program, values, name):
    first = next(node for node in program.graph.nodes if node.op == "placeholder")
    with program.graph.inserting_before(first):
        return create_constant_placeholder(
            program,
            program.graph,
            name,
            InputKind.BUFFER,
            values,
            persistent_buffer=True,
        )


def _set_output(program, node):
    program.graph.output_node().args = ((node,),)
    program._graph_signature = ExportGraphSignature(
        program.graph_signature.input_specs,
        [OutputSpec(OutputKind.USER_OUTPUT, TensorArgument(node.name), None)],
    )


class FuseElementwiseToLUTTests(unittest.TestCase):
    def test_exported_buffer_target_is_reserved_for_table_constants(self):
        class NegateAndClamp(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "b_aten_clamp_default_table_constant_1",
                    torch.full((256,), 7, dtype=torch.int8),
                )

            def forward(self, x):
                return (
                    torch.clamp(torch.neg(x), -20, 30),
                    self.b_aten_clamp_default_table_constant_1,
                )

        domain = torch.arange(-128, 128, dtype=torch.int8)
        model = NegateAndClamp()
        program = to_edge(export(model, (domain,))).exported_program()
        with program.graph.inserting_before(program.graph.output_node()):
            erased = program.graph.create_node(
                "call_function",
                exir_ops.edge.aten.neg.default,
                (),
                name="b_aten_clamp_default_table_constant",
            )
        program.graph.erase_node(erased)
        fusion = FuseElementwiseToLUTPass(
            program,
            exir_ops.edge.test_elementwise_lut.lookup_table.default,
            {exir_ops.edge.aten.neg.default, exir_ops.edge.aten.clamp.default},
        )

        self.assertTrue(fusion.call(program.graph_module).modified)

        program.validate()
        torch.testing.assert_close(program.module()(domain), model(domain))
        torch.testing.assert_close(
            program.state_dict["b_aten_clamp_default_table_constant_1"],
            torch.full((256,), 7, dtype=torch.int8),
        )

    def test_existing_table_constant_name_does_not_reuse_stale_values(self):
        program, (source,) = _program()
        target = exir_ops.edge.test_elementwise_lut.lookup_table.default
        domain = torch.arange(-128, 128, dtype=torch.int8)
        first = _table(program, target, source, domain.flip((0,)), "first_lut")
        sink = _table(program, target, first, domain, "b_sink_table_constant")
        sink.name = "sink"
        _set_output(program, sink)

        self.assertTrue(_fusion_pass(program).call(program.graph_module).modified)

        program.validate()
        self.assertNotEqual(
            sink.args[1].meta["requested_name"], "b_sink_table_constant"
        )
        torch.testing.assert_close(
            get_param_tensor(program, sink.args[1]), domain.flip((0,))
        )
        torch.testing.assert_close(program.module()(domain), domain.flip((0,)))

    def test_graph_walks_are_linear_when_regions_are_rejected(self):
        for supported in (False, True):
            with self.subTest(supported=supported):
                program, (source,) = _program()
                graph = program.graph
                output = graph.output_node()
                with graph.inserting_before(output):
                    for _ in range(256):
                        node = graph.call_function(
                            (
                                exir_ops.edge.aten.clamp.default
                                if supported
                                else torch.abs
                            ),
                            (source, -20, 30) if supported else (source,),
                        )
                        node.meta["val"] = source.meta["val"]
                fusion = _fusion_pass(
                    program, min_region_size=1, region_filter=lambda region: False
                )
                node_list_type = type(graph.nodes)
                iterate = node_list_type.__iter__
                visits = 0

                def counted_iter(nodes, iterate=iterate):
                    nonlocal visits
                    for node in iterate(nodes):
                        visits += 1
                        yield node

                count = len(list(graph.nodes))
                with patch.object(node_list_type, "__iter__", counted_iter):
                    result = fusion.call(program.graph_module)
                self.assertFalse(result.modified)
                self.assertLessEqual(visits, count * 2)

    def test_returned_chain_is_rejected_with_linear_discovery(self):
        for length in (128, 256, 512):
            with self.subTest(length=length):
                program, (source,) = _program()
                chain = []
                previous = source
                with program.graph.inserting_before(program.graph.output_node()):
                    for _ in range(length):
                        node = program.graph.call_function(
                            exir_ops.edge.aten.clamp.default, (previous, -20, 30)
                        )
                        node.meta["val"] = source.meta["val"]
                        chain.append(node)
                        previous = node
                program.graph.output_node().args = (tuple(chain),)
                program._graph_signature = ExportGraphSignature(
                    program.graph_signature.input_specs,
                    [
                        OutputSpec(
                            OutputKind.USER_OUTPUT, TensorArgument(node.name), None
                        )
                        for node in chain
                    ],
                )
                fusion = _fusion_pass(
                    program, min_region_size=1, region_filter=lambda region: False
                )

                with (
                    patch.object(
                        fusion, "_is_supported_node", wraps=fusion._is_supported_node
                    ) as supported,
                    patch.object(
                        fusion, "_data_inputs", wraps=fusion._data_inputs
                    ) as inputs,
                ):
                    result = fusion.call(program.graph_module)

                self.assertFalse(result.modified)
                program.validate()
                self.assertLessEqual(supported.call_count, 2 * length + 2)
                self.assertLessEqual(inputs.call_count, 4 * length)

    def test_linear_chain_with_configured_table_target(self):
        domain = torch.arange(-128, 128, dtype=torch.int8)
        for target in (
            torch.ops.test_elementwise_lut.lookup_table.default,
            exir_ops.edge.test_elementwise_lut.lookup_table.default,
        ):
            with self.subTest(target=target):
                program, (source,) = _program()
                first_values = torch.bitwise_xor(
                    domain, torch.tensor(0x55, dtype=torch.int8)
                )
                second_values = torch.flip(domain, (0,))
                first = _table(program, target, source, first_values, "first_lut")
                with program.graph.inserting_before(program.graph.output_node()):
                    clamp = program.graph.call_function(
                        exir_ops.edge.aten.clamp.default, (first, -20, 30)
                    )
                clamp.meta["val"] = source.meta["val"]
                last = _table(program, target, clamp, second_values, "last_lut")
                _set_output(program, last)

                result = _fusion_pass(program, target).call(program.graph_module)

                self.assertTrue(result.modified)
                tables = [
                    node for node in program.graph.nodes if node.op == "call_function"
                ]
                self.assertEqual(len(tables), 1)
                self.assertIs(tables[0].target, target)
                self.assertIs(tables[0].args[0], source)
                expected = second_values[
                    torch.clamp(first_values, -20, 30).to(torch.int64) + 128
                ]
                torch.testing.assert_close(
                    get_param_tensor(program, tables[0].args[1]), expected
                )
                _validate_graph_signature(program)
                self.assertFalse(
                    _fusion_pass(program, target).call(program.graph_module).modified
                )

    def test_diamond_with_minimum(self):
        program, (source,) = _program()
        target = exir_ops.edge.test_elementwise_lut.lookup_table.default
        domain = torch.arange(-128, 128, dtype=torch.int8)
        left_values = -domain
        right_values = torch.clamp(domain, -70, 70)
        left = _table(program, target, source, left_values, "left_lut")
        right = _table(program, target, source, right_values, "right_lut")
        with program.graph.inserting_before(program.graph.output_node()):
            minimum = program.graph.call_function(
                exir_ops.edge.aten.minimum.default, (left, right)
            )
        minimum.meta["val"] = source.meta["val"]
        _set_output(program, minimum)

        result = _fusion_pass(program).call(program.graph_module)

        self.assertTrue(result.modified)
        nodes = [node for node in program.graph.nodes if node.op == "call_function"]
        self.assertEqual(len(nodes), 1)
        torch.testing.assert_close(
            get_param_tensor(program, nodes[0].args[1]),
            torch.minimum(left_values, right_values),
        )
        _validate_graph_signature(program)

    def test_single_input_suffix_after_multiple_input_prefix(self):
        program, (left, right) = _program(two_inputs=True)
        with program.graph.inserting_before(program.graph.output_node()):
            minimum = program.graph.call_function(
                exir_ops.edge.aten.minimum.default, (left, right)
            )
            first = program.graph.call_function(
                exir_ops.edge.aten.clamp.default, (minimum, -70, 70)
            )
            last = program.graph.call_function(
                exir_ops.edge.aten.clamp.default, (first, -20, 30)
            )
        for node in (minimum, first, last):
            node.meta["val"] = left.meta["val"]
        _set_output(program, last)

        self.assertTrue(_fusion_pass(program).call(program.graph_module).modified)

        nodes = [node for node in program.graph.nodes if node.op == "call_function"]
        self.assertEqual(nodes, [minimum, last])
        self.assertIs(last.args[0], minimum)
        self.assertIs(
            last.target, exir_ops.edge.test_elementwise_lut.lookup_table.default
        )
        domain = torch.arange(-128, 128, dtype=torch.int8)
        torch.testing.assert_close(
            get_param_tensor(program, last.args[1]), torch.clamp(domain, -20, 30)
        )
        _validate_graph_signature(program)

    def test_scalar_constant_is_fused_and_retired(self):
        program, (source,) = _program()
        target = exir_ops.edge.test_elementwise_lut.lookup_table.default
        domain = torch.arange(-128, 128, dtype=torch.int8)
        table = _table(program, target, source, domain, "scalar_table")
        constant = _constant(program, torch.tensor(7, dtype=torch.int8), "limit")
        with program.graph.inserting_before(program.graph.output_node()):
            minimum = program.graph.call_function(
                exir_ops.edge.aten.minimum.default, (table, constant)
            )
        minimum.meta["val"] = source.meta["val"]
        _set_output(program, minimum)

        result = _fusion_pass(program).call(program.graph_module)

        self.assertTrue(result.modified)
        self.assertNotIn("limit", program.state_dict)
        tables = [node for node in program.graph.nodes if node.op == "call_function"]
        torch.testing.assert_close(
            get_param_tensor(program, tables[0].args[1]),
            torch.minimum(domain, torch.tensor(7, dtype=torch.int8)),
        )
        _validate_graph_signature(program)

    def test_constant_only_branch_joins_single_input_region(self):
        program, (source,) = _program()
        constant = _constant(program, torch.tensor(7, dtype=torch.int8), "limit")
        with program.graph.inserting_before(program.graph.output_node()):
            clamp = program.graph.call_function(
                exir_ops.edge.aten.clamp.default, (constant, -20, 30)
            )
            minimum = program.graph.call_function(
                exir_ops.edge.aten.minimum.default, (source, clamp)
            )
        clamp.meta["val"] = constant.meta["val"]
        minimum.meta["val"] = source.meta["val"]
        _set_output(program, minimum)

        self.assertTrue(_fusion_pass(program).call(program.graph_module).modified)

        program.validate()
        domain = torch.arange(-128, 128, dtype=torch.int8)
        torch.testing.assert_close(program.module()(domain), domain.clamp(max=7))
        self.assertNotIn("limit", program.state_dict)

    def test_non_scalar_constant_does_not_fuse(self):
        program, (source,) = _program()
        target = exir_ops.edge.test_elementwise_lut.lookup_table.default
        domain = torch.arange(-128, 128, dtype=torch.int8)
        table = _table(program, target, source, domain, "ranked_table")
        constant = _constant(
            program, torch.tensor([7, 8], dtype=torch.int8), "ranked_limit"
        )
        with program.graph.inserting_before(program.graph.output_node()):
            minimum = program.graph.call_function(
                exir_ops.edge.aten.minimum.default, (table, constant)
            )
        minimum.meta["val"] = source.meta["val"]
        _set_output(program, minimum)

        self.assertFalse(_fusion_pass(program).call(program.graph_module).modified)

    def test_mutated_buffer_is_not_treated_as_a_constant(self):
        class Mutable(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("value", torch.zeros(256, dtype=torch.int8))

            def forward(self, x):
                self.value.add_(1)
                return x

        program = to_edge(
            export(Mutable(), (torch.arange(-128, 128, dtype=torch.int8),))
        ).exported_program()
        buffer = next(
            node
            for node in program.graph.nodes
            if node.op == "placeholder"
            and node.name in program.graph_signature.inputs_to_buffers
        )
        self.assertIsNone(_fusion_pass(program)._constant(buffer))

    def test_side_user_stops_cluster_at_boundary(self):
        program, (source,) = _program()
        target = exir_ops.edge.test_elementwise_lut.lookup_table.default
        domain = torch.arange(-128, 128, dtype=torch.int8)
        first = _table(program, target, source, domain, "side_first")
        second = _table(program, target, first, torch.flip(domain, (0,)), "side_second")
        third = _table(program, target, second, domain, "side_third")
        program.graph.output_node().args = ((first, third),)

        result = _fusion_pass(program).call(program.graph_module)

        self.assertTrue(result.modified)
        tables = [node for node in program.graph.nodes if node.op == "call_function"]
        self.assertEqual(len(tables), 2)
        self.assertIs(tables[-1].args[0], first)
        torch.testing.assert_close(
            get_param_tensor(program, tables[-1].args[1]), torch.flip(domain, (0,))
        )

    def test_two_variable_sources_are_not_fused(self):
        program, (x, y) = _program(two_inputs=True)
        target = exir_ops.edge.test_elementwise_lut.lookup_table.default
        domain = torch.arange(-128, 128, dtype=torch.int8)
        left = _table(program, target, x, domain, "two_left")
        right = _table(program, target, y, domain, "two_right")
        with program.graph.inserting_before(program.graph.output_node()):
            minimum = program.graph.call_function(
                exir_ops.edge.aten.minimum.default, (left, right)
            )
        minimum.meta["val"] = x.meta["val"]
        _set_output(program, minimum)

        result = _fusion_pass(program).call(program.graph_module)

        self.assertFalse(result.modified)
        self.assertEqual(
            len([node for node in program.graph.nodes if node.op == "call_function"]),
            3,
        )

    def test_configured_pointwise_ops_fuse_without_an_existing_table(self):
        class NegateAndClamp(torch.nn.Module):
            def forward(self, x):
                return torch.clamp(torch.neg(x), min=-20, max=30)

        domain = torch.arange(-128, 128, dtype=torch.int8)
        model = NegateAndClamp()
        program = to_edge(export(model, (domain,))).exported_program()
        transform = FuseElementwiseToLUTPass(
            program,
            exir_ops.edge.test_elementwise_lut.lookup_table.default,
            {exir_ops.edge.aten.neg.default, exir_ops.edge.aten.clamp.default},
        )

        self.assertTrue(transform.call(program.graph_module).modified)
        program.validate()
        torch.testing.assert_close(program.module()(domain), model(domain))
        self.assertEqual(
            sum(node.op == "call_function" for node in program.graph.nodes), 1
        )

    def test_one_element_tensor_arithmetic(self):
        class ScalarArithmetic(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("constant", torch.tensor([[7]], dtype=torch.int8))

            def forward(self, x):
                return (x + self.constant) * self.constant - self.constant

        domain = torch.arange(-128, 128, dtype=torch.int8).reshape(1, 256)
        model = ScalarArithmetic()
        program = to_edge(export(model, (domain,))).exported_program()
        transform = FuseElementwiseToLUTPass(
            program,
            exir_ops.edge.test_elementwise_lut.lookup_table.default,
            {
                exir_ops.edge.aten.add.Tensor,
                exir_ops.edge.aten.mul.Tensor,
                exir_ops.edge.aten.sub.Tensor,
            },
        )

        self.assertTrue(transform.call(program.graph_module).modified)
        program.validate()
        torch.testing.assert_close(program.module()(domain), model(domain))
        self.assertNotIn("constant", program.state_dict)

    def test_unconfigured_operator_is_a_boundary(self):
        program, (source,) = _program()
        target = exir_ops.edge.test_elementwise_lut.lookup_table.default
        domain = torch.arange(-128, 128, dtype=torch.int8)
        first = _table(program, target, source, domain, "boundary_first")
        with program.graph.inserting_before(program.graph.output_node()):
            bitwise_not = program.graph.call_function(
                exir_ops.edge.aten.bitwise_not.default, (first,)
            )
        bitwise_not.meta["val"] = source.meta["val"]
        second = _table(program, target, bitwise_not, domain, "boundary_second")
        _set_output(program, second)

        self.assertFalse(_fusion_pass(program).call(program.graph_module).modified)
        torch.testing.assert_close(program.module()(domain), torch.bitwise_not(domain))
        self.assertEqual(len(program.state_dict), 2)

    def test_region_filter_can_reject_fusion(self):
        program, (source,) = _program()
        target = exir_ops.edge.test_elementwise_lut.lookup_table.default
        domain = torch.arange(-128, 128, dtype=torch.int8)
        first = _table(program, target, source, domain, "filter_first")
        second = _table(program, target, first, domain, "filter_second")
        _set_output(program, second)

        self.assertFalse(
            _fusion_pass(program, region_filter=lambda region: False)
            .call(program.graph_module)
            .modified
        )
        self.assertEqual(len(program.state_dict), 2)

    def test_invalid_operator_signature_is_not_silently_skipped(self):
        program, (source,) = _program()
        target = exir_ops.edge.test_elementwise_lut.lookup_table.default
        with program.graph.inserting_before(program.graph.output_node()):
            malformed = program.graph.call_function(target, (source,))
        malformed.meta["val"] = source.meta["val"]
        _set_output(program, malformed)

        with self.assertRaises(ValueError):
            _fusion_pass(program).call(program.graph_module)

    def test_kwargs_are_evaluated_in_the_lookup_table(self):
        program, (source,) = _program()
        target = exir_ops.edge.test_elementwise_lut.lookup_table.default
        domain = torch.arange(-128, 128, dtype=torch.int8)
        first = _table(program, target, source, domain, "kwargs_first")
        with program.graph.inserting_before(program.graph.output_node()):
            clamp = program.graph.call_function(
                exir_ops.edge.aten.clamp.default, (first,), {"min": -20, "max": 30}
            )
        clamp.meta["val"] = source.meta["val"]
        _set_output(program, clamp)

        self.assertTrue(_fusion_pass(program).call(program.graph_module).modified)
        torch.testing.assert_close(
            program.module()(domain), torch.clamp(domain, -20, 30)
        )


class QuantizedElementwiseToLUTTests(unittest.TestCase):
    def test_quantized_two_input_chain_is_rejected_with_linear_discovery(self):
        for length in (64, 128):
            with self.subTest(length=length):
                program, (source, other) = _program(two_inputs=True)
                qparams = SimpleNamespace(
                    scale=0.1,
                    zp=0,
                    qmin=-128,
                    qmax=127,
                    dtype=torch.int8,
                    per_channel=False,
                )
                previous = source
                with program.graph.inserting_before(program.graph.output_node()):
                    for _ in range(length):
                        node = program.graph.call_function(
                            exir_ops.edge.aten.add.Tensor, (previous, other)
                        )
                        node.meta["val"] = source.meta["val"]
                        node.meta["input_qparams"] = {0: qparams, 1: qparams}
                        node.meta["output_qparams"] = {0: qparams}
                        previous = node
                _set_output(program, previous)
                fusion = QuantizedElementwiseToLUTPass(
                    program,
                    exir_ops.edge.test_elementwise_lut.lookup_table.default,
                    (),
                    {exir_ops.edge.aten.add.Tensor},
                    quantize_op=exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
                    dequantize_op=exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
                    clamp_op=exir_ops.edge.aten.clamp.default,
                    qparams_from_node=lambda node: self.fail("No explicit Q/DQ nodes"),
                    supported_dtypes=(torch.int8, torch.float32),
                    quantized_dtypes=((torch.int8, torch.int8),),
                )

                with (
                    patch.object(
                        fusion, "_is_supported_node", wraps=fusion._is_supported_node
                    ) as supported,
                    patch.object(
                        fusion, "_data_inputs", wraps=fusion._data_inputs
                    ) as inputs,
                ):
                    result = fusion.call(program.graph_module)

                self.assertFalse(result.modified)
                self.assertLessEqual(supported.call_count, 2 * length + 3)
                self.assertLessEqual(inputs.call_count, 4 * length)

    def test_float_chain_is_rejected_with_linear_eligibility_checks(self):
        for length in (128, 256):
            with self.subTest(length=length):
                program, (source,) = _program(dtype=torch.float32)
                previous = source
                with program.graph.inserting_before(program.graph.output_node()):
                    for _ in range(length):
                        node = program.graph.call_function(
                            exir_ops.edge.aten.sigmoid.default, (previous,)
                        )
                        node.meta["val"] = source.meta["val"]
                        previous = node
                _set_output(program, previous)
                fusion = QuantizedElementwiseToLUTPass(
                    program,
                    exir_ops.edge.test_elementwise_lut.lookup_table.default,
                    {exir_ops.edge.aten.sigmoid.default},
                    (),
                    quantize_op=exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
                    dequantize_op=exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
                    clamp_op=exir_ops.edge.aten.clamp.default,
                    qparams_from_node=lambda node: self.fail(
                        "Float regions have no quantization parameters"
                    ),
                    supported_dtypes=(torch.int8, torch.float32),
                    quantized_dtypes=((torch.int8, torch.int8),),
                )

                with patch.object(
                    fusion, "_is_supported_node", wraps=fusion._is_supported_node
                ) as supported:
                    result = fusion.call(program.graph_module)

                self.assertFalse(result.modified)
                self.assertLessEqual(supported.call_count, 2 * length + 2)


if __name__ == "__main__":
    unittest.main()
