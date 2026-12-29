# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# pyre-strict
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import random
import unittest
from types import SimpleNamespace
from typing import List, Tuple

import executorch.backends.vulkan.custom_ops_lib  # noqa: F401
import torch
from executorch.backends.vulkan.serialization import (
    vulkan_graph_builder as graph_builder_module,
)

from executorch.backends.vulkan.serialization.vulkan_graph_schema import (
    Double,
    DoubleList,
    IntList,
    OperatorCall,
    String,
    VkGraph,
    VkTensor,
    VkValue,
)

from executorch.backends.vulkan.serialization.vulkan_graph_serialize import (
    convert_to_flatbuffer,
    flatbuffer_to_vk_graph,
    serialize_vulkan_graph,
    VulkanDelegateHeader,
)
from torch.export.graph_signature import (
    ExportGraphSignature,
    InputKind,
    InputSpec,
    OutputKind,
    OutputSpec,
    TensorArgument,
)


class TestSerialization(unittest.TestCase):
    def _build_mutation_program(
        self, prepack: bool, shared_user_output: bool = False
    ) -> Tuple[SimpleNamespace, torch.fx.Node, torch.fx.Node, torch.fx.Node]:
        graph = torch.fx.Graph()
        state = graph.placeholder("state")
        user_input = graph.placeholder("user_input")
        state.meta["spec"] = graph_builder_module.TensorSpec.from_tensor(torch.zeros(4))
        user_input.meta["spec"] = graph_builder_module.TensorSpec.from_tensor(
            torch.ones(4)
        )

        state_value = state
        if prepack:
            state_value = graph.call_function(
                graph_builder_module.exir_ops.edge.et_vk.prepack.default,
                (state,),
            )
            state_value.meta["spec"] = graph_builder_module.TensorSpec.from_tensor(
                torch.zeros(4)
            )

        mutation = graph.call_function(
            torch.ops.aten.add.Tensor, (state_value, user_input)
        )
        mutation.meta["spec"] = graph_builder_module.TensorSpec.from_tensor(
            torch.ones(4)
        )
        user_output = mutation
        if not shared_user_output:
            user_output = graph.call_function(
                torch.ops.aten.mul.Tensor, (user_input, 2.0)
            )
            user_output.meta["spec"] = graph_builder_module.TensorSpec.from_tensor(
                torch.ones(4)
            )
        graph.output((mutation, user_output))

        graph_module = torch.fx.GraphModule({}, graph)
        signature = SimpleNamespace(
            buffers_to_mutate={mutation.name: "state"},
            inputs_to_buffers={state.name: "state"},
            inputs_to_lifted_tensor_constants={},
            inputs_to_parameters={},
            non_persistent_buffers=set(),
            user_outputs=(user_output.name,),
        )
        program = SimpleNamespace(
            constants={},
            graph_module=graph_module,
            graph_signature=signature,
            state_dict={"state": torch.zeros(4)},
        )
        return program, state_value, mutation, user_output

    def test_alias_buffer_mutations_is_opt_in(self) -> None:
        for prepack in (False, True):
            with self.subTest(prepack=prepack):
                program, state_value, mutation, user_output = (
                    self._build_mutation_program(prepack)
                )

                default_builder = graph_builder_module.VkGraphBuilder(
                    program,
                    graph_builder_module.DelegateMappingBuilder(
                        generated_identifiers=True
                    ),
                )
                default_graph = default_builder.build_graph()
                mutation_id = default_builder.node_to_value_ids[mutation]
                state_id = default_builder.node_to_value_ids[state_value]
                output_id = default_builder.node_to_value_ids[user_output]
                self.assertNotEqual(mutation_id, state_id)
                if prepack:
                    self.assertEqual(default_graph.output_ids, [output_id])
                    writeback = default_graph.chain[-1]
                    self.assertEqual(writeback.name, "aten.clone.default")
                    self.assertEqual(writeback.args[::2], [mutation_id, state_id])
                else:
                    self.assertEqual(default_graph.output_ids, [mutation_id, output_id])

                explicit_false_builder = graph_builder_module.VkGraphBuilder(
                    program,
                    graph_builder_module.DelegateMappingBuilder(
                        generated_identifiers=True
                    ),
                    alias_buffer_mutations=False,
                )
                self.assertEqual(default_graph, explicit_false_builder.build_graph())

                aliasing_builder = graph_builder_module.VkGraphBuilder(
                    program,
                    graph_builder_module.DelegateMappingBuilder(
                        generated_identifiers=True
                    ),
                    alias_buffer_mutations=True,
                )
                aliasing_graph = aliasing_builder.build_graph()
                restored = flatbuffer_to_vk_graph(convert_to_flatbuffer(aliasing_graph))
                state_id = aliasing_builder.node_to_value_ids[state_value]
                state_tensor = restored.values[state_id].value
                assert isinstance(state_tensor, VkTensor)
                self.assertEqual(state_tensor.persistent, prepack)
                self.assertEqual(
                    aliasing_builder.node_to_value_ids[mutation],
                    aliasing_builder.node_to_value_ids[state_value],
                )
                self.assertEqual(
                    aliasing_graph.output_ids,
                    [aliasing_builder.node_to_value_ids[user_output]],
                )

    def test_alias_buffer_mutations_preserves_shared_user_output(self) -> None:
        for prepack in (False, True):
            with self.subTest(prepack=prepack):
                program, state_value, mutation, _ = self._build_mutation_program(
                    prepack, shared_user_output=True
                )
                builder = graph_builder_module.VkGraphBuilder(
                    program,
                    graph_builder_module.DelegateMappingBuilder(
                        generated_identifiers=True
                    ),
                    alias_buffer_mutations=True,
                )

                graph = builder.build_graph()

                self.assertEqual(
                    builder.node_to_value_ids[mutation],
                    builder.node_to_value_ids[state_value],
                )
                self.assertEqual(
                    graph.output_ids,
                    [builder.node_to_value_ids[mutation]],
                )

    def test_mutation_aliasing_user_output_gets_one_slot(self) -> None:
        # A mutated buffer returned through a view: once the view is removed
        # the mutation and the user output are the same node. With aliasing on
        # the mutation is applied in place. A prepacked buffer can also be
        # updated with a copy. Both leave just the user output slot.
        for prepack in (False, True):
            for with_specs in (False, True):
                program, _, mutation, _ = self._build_mutation_program(
                    prepack, shared_user_output=True
                )
                if with_specs:
                    program.graph_signature.output_specs = [
                        SimpleNamespace(kind=OutputKind.BUFFER_MUTATION),
                        SimpleNamespace(kind=OutputKind.USER_OUTPUT),
                    ]
                for alias in (True, False):
                    expected_slots = 1 if alias or prepack else 2
                    with self.subTest(
                        prepack=prepack,
                        output_specs=with_specs,
                        alias_buffer_mutations=alias,
                    ):
                        builder = graph_builder_module.VkGraphBuilder(
                            program,
                            graph_builder_module.DelegateMappingBuilder(
                                generated_identifiers=True
                            ),
                            alias_buffer_mutations=alias,
                        )
                        graph = builder.build_graph()
                        self.assertEqual(
                            graph.output_ids,
                            [builder.node_to_value_ids[mutation]] * expected_slots,
                        )

    def test_in_place_buffer_mutation_keeps_its_placeholder(self) -> None:
        # An in-place mutation (e.g. llama.update_cache) leaves the buffer
        # placeholder itself as the mutation output; with aliasing on, the
        # placeholder must still get its own value instead of aliasing itself.
        for prepack in (False, True):
            with self.subTest(prepack=prepack):
                graph = torch.fx.Graph()
                state = graph.placeholder("state")
                user_input = graph.placeholder("user_input")
                for node, value in (
                    (state, torch.zeros(4)),
                    (user_input, torch.ones(4)),
                ):
                    node.meta["spec"] = graph_builder_module.TensorSpec.from_tensor(
                        value
                    )
                state_value = state
                if prepack:
                    state_value = graph.call_function(
                        graph_builder_module.exir_ops.edge.et_vk.prepack.default,
                        (state,),
                    )
                    state_value.meta["spec"] = (
                        graph_builder_module.TensorSpec.from_tensor(torch.zeros(4))
                    )
                user_output = graph.call_function(
                    torch.ops.aten.add.Tensor, (state_value, user_input)
                )
                user_output.meta["spec"] = graph_builder_module.TensorSpec.from_tensor(
                    torch.ones(4)
                )
                graph.output((state, user_output))
                program = SimpleNamespace(
                    constants={},
                    graph_module=torch.fx.GraphModule({}, graph),
                    graph_signature=SimpleNamespace(
                        buffers_to_mutate={state.name: "state"},
                        inputs_to_buffers={state.name: "state"},
                        inputs_to_lifted_tensor_constants={},
                        inputs_to_parameters={},
                        non_persistent_buffers=set(),
                        user_outputs=(user_output.name,),
                    ),
                    state_dict={"state": torch.zeros(4)},
                )
                builder = graph_builder_module.VkGraphBuilder(
                    program,
                    graph_builder_module.DelegateMappingBuilder(
                        generated_identifiers=True
                    ),
                    alias_buffer_mutations=True,
                )
                vk_graph = builder.build_graph()
                self.assertIn(state, builder.node_to_value_ids)
                self.assertEqual(
                    vk_graph.output_ids, [builder.node_to_value_ids[user_output]]
                )

    def test_alias_buffer_mutations_in_place_mutation(self) -> None:
        # After auto_functionalized is removed, an in-place op such as
        # llama.update_cache mutates the buffer directly and the buffer
        # placeholder itself is the mutation output. It must be serialized as
        # its own value, and the mutation takes no output slot.
        for prepack in (False, True):
            with self.subTest(prepack=prepack):
                graph = torch.fx.Graph()
                state = graph.placeholder("state")
                user_input = graph.placeholder("user_input")
                for node in (state, user_input):
                    node.meta["spec"] = graph_builder_module.TensorSpec.from_tensor(
                        torch.zeros(4)
                    )
                state_value = state
                if prepack:
                    state_value = graph.call_function(
                        graph_builder_module.exir_ops.edge.et_vk.prepack.default,
                        (state,),
                    )
                    state_value.meta["spec"] = (
                        graph_builder_module.TensorSpec.from_tensor(torch.zeros(4))
                    )
                update = graph.call_function(
                    torch.ops.aten.add_.Tensor, (state_value, user_input)
                )
                update.meta["spec"] = graph_builder_module.TensorSpec.from_tensor(
                    torch.zeros(4)
                )
                user_output = graph.call_function(
                    torch.ops.aten.mul.Tensor, (state_value, 2.0)
                )
                user_output.meta["spec"] = graph_builder_module.TensorSpec.from_tensor(
                    torch.zeros(4)
                )
                graph.output((state, user_output))

                program = SimpleNamespace(
                    constants={},
                    graph_module=torch.fx.GraphModule({}, graph),
                    graph_signature=ExportGraphSignature(
                        input_specs=[
                            InputSpec(
                                kind=InputKind.BUFFER,
                                arg=TensorArgument(name=state.name),
                                target="state",
                                persistent=True,
                            ),
                            InputSpec(
                                kind=InputKind.USER_INPUT,
                                arg=TensorArgument(name=user_input.name),
                                target=None,
                            ),
                        ],
                        output_specs=[
                            OutputSpec(
                                kind=OutputKind.BUFFER_MUTATION,
                                arg=TensorArgument(name=state.name),
                                target="state",
                            ),
                            OutputSpec(
                                kind=OutputKind.USER_OUTPUT,
                                arg=TensorArgument(name=user_output.name),
                                target=None,
                            ),
                        ],
                    ),
                    state_dict={"state": torch.zeros(4)},
                )
                builder = graph_builder_module.VkGraphBuilder(
                    program,
                    graph_builder_module.DelegateMappingBuilder(
                        generated_identifiers=True
                    ),
                    alias_buffer_mutations=True,
                )

                vk_graph = builder.build_graph()

                self.assertIn(state, builder.node_to_value_ids)
                self.assertEqual(
                    vk_graph.input_ids,
                    [builder.node_to_value_ids[user_input]],
                )
                self.assertEqual(
                    vk_graph.output_ids,
                    [builder.node_to_value_ids[user_output]],
                )

    def test_duplicate_user_outputs_get_two_slots(self) -> None:
        # `Node.all_input_nodes` de-duplicates, so a graph returning the same
        # value twice must still serialize one output id per output, or the
        # runtime's argument count check fails.
        graph = torch.fx.Graph()
        user_input = graph.placeholder("user_input")
        user_input.meta["spec"] = graph_builder_module.TensorSpec.from_tensor(
            torch.ones(4)
        )
        output = graph.call_function(torch.ops.aten.mul.Tensor, (user_input, 2.0))
        output.meta["spec"] = graph_builder_module.TensorSpec.from_tensor(torch.ones(4))
        graph.output((output, output))

        program = SimpleNamespace(
            constants={},
            graph_module=torch.fx.GraphModule({}, graph),
            graph_signature=SimpleNamespace(
                buffers_to_mutate={},
                inputs_to_buffers={},
                inputs_to_lifted_tensor_constants={},
                inputs_to_parameters={},
                non_persistent_buffers=set(),
                user_outputs=(output.name, output.name),
            ),
            state_dict={},
        )
        builder = graph_builder_module.VkGraphBuilder(
            program,
            graph_builder_module.DelegateMappingBuilder(generated_identifiers=True),
        )
        vk_graph = builder.build_graph()
        self.assertEqual(
            vk_graph.output_ids,
            [builder.node_to_value_ids[output]] * 2,
        )

    def _generate_random_const_tensors(self, num_tensors: int) -> List[torch.Tensor]:
        """
        Helper function to generate `num_tensor` buffers of random sizes and random contents,
        we return a tuple of (list_of_buffers, list_of_mem_sizes),
        """
        tensors = []
        for _ in range(num_tensors):
            width = random.randint(4, 100)
            height = random.randint(4, 100)
            channels = random.randint(2, 8)

            tensor = torch.randn(channels, width, height)
            tensors.append(tensor)

        return tensors

    def test_serialize_vulkan_binary(self) -> None:
        vk_graph = VkGraph(
            version="0",
            chain=[],
            values=[],
            input_ids=[],
            output_ids=[],
            constants=[],
            shaders=[],
        )
        const_tensors = self._generate_random_const_tensors(5)
        const_tensors.append(torch.randn(3, 4, 4)[1])
        const_tensors.append(torch.randn(3, 4, 4)[1].t())

        serialized_binary = serialize_vulkan_graph(vk_graph, const_tensors, [])

        # Check header
        self.assertEqual(serialized_binary[0:4], b"\x00\x00\x00\x00")
        self.assertEqual(serialized_binary[VulkanDelegateHeader.MAGIC_IX], b"VH00")
        flatbuffer_offset = int.from_bytes(
            serialized_binary[VulkanDelegateHeader.FLATBUFFER_OFFSET_IX],
            byteorder="little",
        )
        constants_offset = int.from_bytes(
            serialized_binary[VulkanDelegateHeader.BYTES_OFFSET_IX],
            byteorder="little",
        )
        constants_size = int.from_bytes(
            serialized_binary[VulkanDelegateHeader.BYTES_SIZE_IX],
            byteorder="little",
        )

        # Flatbuffer magic should be in the same spot as the Header's magic
        self.assertEqual(
            serialized_binary[flatbuffer_offset:][VulkanDelegateHeader.MAGIC_IX],
            b"VK00",
        )

        constant_data_payload = serialized_binary[
            constants_offset : constants_offset + constants_size
        ]

        # We check that constant data indexes stored in the vk_graph correctly index
        # into the correct buffer in the constant data section
        self.assertEqual(len(vk_graph.constants), len(const_tensors))
        for bytes_range, tensor in zip(vk_graph.constants, const_tensors):
            offset = bytes_range.offset
            length = bytes_range.length

            constant_data_bytes = constant_data_payload[offset : offset + length]

            self.assertEqual(constant_data_bytes, tensor.numpy().tobytes())

    def test_serialize_deserialize_vkgraph(self) -> None:
        in_vk_graph = VkGraph(
            version="1",
            chain=[
                OperatorCall(node_id=1, name="foo", args=[1, 2, 3]),
                OperatorCall(node_id=2, name="bar", args=[]),
            ],
            values=[
                VkValue(
                    value=String(
                        string_val="abc",
                    ),
                ),
                VkValue(
                    value=IntList(
                        items=[-1, -4, 2],
                    ),
                ),
            ],
            input_ids=[],
            output_ids=[],
            constants=[],
            shaders=[],
        )

        bs = convert_to_flatbuffer(in_vk_graph)
        out_vk_graph = flatbuffer_to_vk_graph(bs)

        self.assertEqual(in_vk_graph, out_vk_graph)

    def _round_trip(self, values, chain=None) -> VkGraph:
        in_vk_graph = VkGraph(
            version="1",
            chain=chain if chain is not None else [],
            values=values,
            input_ids=[],
            output_ids=[],
            constants=[],
            shaders=[],
        )
        out_vk_graph = flatbuffer_to_vk_graph(convert_to_flatbuffer(in_vk_graph))
        self.assertEqual(in_vk_graph, out_vk_graph)
        return out_vk_graph

    def test_serialize_deserialize_non_finite_scalars(self) -> None:
        # Python's json module spells the infinities "Infinity" / "-Infinity"
        # while flatc spells them "inf" / "-inf" and rejects Python's spelling,
        # so both directions need translating. A graph picks up a non-finite
        # scalar whenever the model has one -- the -inf fill value of a
        # transformer attention mask being the usual source.
        self._round_trip(
            [
                VkValue(value=Double(double_val=float("-inf"))),
                VkValue(value=Double(double_val=float("inf"))),
                VkValue(value=Double(double_val=1.5)),
            ]
        )

    def test_serialize_deserialize_signed_zero(self) -> None:
        values = [
            VkValue(Double(-0.0)),
            VkValue(Double(0.0)),
            VkValue(DoubleList([-0.0, 0.0])),
        ]
        self.assertEqual(repr(self._round_trip(values).values), repr(values))

    def test_serialize_deserialize_non_finite_floats_in_list(self) -> None:
        # json only emits a float as a chunk of its own inside an object; in a
        # list the chunk carries the delimiter with it, so a rewrite that works
        # on the scalar above can still miss every element of a DoubleList.
        self._round_trip(
            [
                VkValue(value=DoubleList(items=[float("-inf")])),
                VkValue(
                    value=DoubleList(items=[1.5, float("inf"), 2.5, float("-inf")])
                ),
                VkValue(value=DoubleList(items=[])),
            ]
        )

    def test_serialize_nan_float_raises(self) -> None:
        # flatc rejects nan, NaN and Nan alike for a value inside a union, and
        # every float in the Vulkan schema is a member of the VkValue union, so
        # report it here rather than emitting JSON that flatc cannot read.
        for value in (
            Double(double_val=float("nan")),
            DoubleList(items=[1.0, float("nan")]),
        ):
            vk_graph = VkGraph(
                version="1",
                chain=[],
                values=[VkValue(value=value)],
                input_ids=[],
                output_ids=[],
                constants=[],
                shaders=[],
            )
            with self.assertRaisesRegex(ValueError, "NaN"):
                convert_to_flatbuffer(vk_graph)

    def test_serialize_deserialize_leaves_strings_alone(self) -> None:
        # The token rewrites run over the serialized JSON, so they must not
        # reach into string literals in either direction.
        self._round_trip(
            [
                VkValue(value=String(string_val="value: inf, -inf")),
                VkValue(value=String(string_val="Infinity NaN nan")),
                VkValue(value=String(string_val='quoted "inf" and \\ inf')),
            ],
            chain=[OperatorCall(node_id=1, name="inf_shader", args=[])],
        )
