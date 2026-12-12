# Copyright 2024-2026 NXP
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import operator

import executorch.backends.nxp.backend.ir.logger as logger
import flatbuffers
from executorch.backends.nxp.backend.ir.conversion_config import ConversionConfig
from executorch.backends.nxp.backend.ir.conversion_context import ConversionContext
from executorch.backends.nxp.backend.ir.converter.builder.aten_model_builder_director import (
    AtenModelBuilderDirector,
)
from executorch.backends.nxp.backend.ir.converter.node_converter import (
    CustomDelegationOptions,
)
from torch._subclasses import FakeTensor
from torch.export import ExportedProgram
from torch.export.graph_signature import ExportGraphSignature, InputKind
from torch.fx import Node
from torch.nn.parameter import Parameter
from executorch.backends.nxp.backend.ir.converter.node_converters.ops_converters import *  # noqa F403
from executorch.backends.nxp.backend.compile_spec_defaults import DEFAULT_TARGET
from executorch.backends.nxp.backend.data_format import DataFormat, NXP_NODE_FORMAT
from executorch.backends.nxp.backend.neutron_target_spec import NeutronTargetSpec
from executorch.exir.dialects._ops import ops as exir_ops

# noinspection PyProtectedMember
functions_converters = {
    exir_ops.edge.aten.abs.default: AbsConverter,  # noqa F405
    exir_ops.edge.aten._adaptive_avg_pool2d.default: AdaptiveAvgPool2dConverter,  # noqa F405
    exir_ops.edge.aten.addmm.default: AddMMConverter,  # noqa F405
    exir_ops.edge.aten.add.Tensor: AddTensorConverter,  # noqa F405
    exir_ops.edge.aten.amax.default: AmaxConverter,  # noqa F405
    exir_ops.edge.aten.amin.default: AminConverter,  # noqa F405
    exir_ops.edge.aten.avg_pool2d.default: AvgPool2dConverter,  # noqa F405
    exir_ops.edge.aten.bmm.default: BMMConverter,  # noqa F405
    exir_ops.edge.aten.cat.default: CatConverter,  # noqa F405
    exir_ops.edge.aten.clamp.default: ClampConverter,  # noqa F405
    exir_ops.edge.aten.clone.default: CloneConverter,  # noqa F405
    exir_ops.edge.dim_order_ops._clone_dim_order.default: CloneConverter,  # noqa F405
    exir_ops.edge.aten.constant_pad_nd.default: ConstantPadNDConverter,  # noqa F405
    exir_ops.edge.aten.convolution.default: ConvolutionConverter,  # noqa F405
    exir_ops.edge.aten.convolution.out: ConvolutionConverter,  # noqa F405
    exir_ops.edge.aten.exp.default: ExpConverter,  # noqa F405
    exir_ops.edge.aten.hardswish.default: HardswishConverter,  # noqa F405
    exir_ops.edge.aten.hardtanh.default: HardTanhConverter,  # noqa F405
    exir_ops.edge.aten.leaky_relu.default: LeakyReluConverter,  # noqa F405
    exir_ops.edge.aten.log.default: LogConverter,  # noqa F405
    exir_ops.edge.aten.max_pool2d_with_indices.default: MaxPool2DWithIndicesConverter,  # noqa F405
    exir_ops.edge.aten.maximum.default: MaximumConverter,  # noqa F405
    exir_ops.edge.aten.mean.dim: MeanDimConverter,  # noqa F405
    exir_ops.edge.aten.minimum.default: MinimumConverter,  # noqa F405
    exir_ops.edge.aten.mm.default: MMConverter,  # noqa F405
    exir_ops.edge.aten.mul.Tensor: MulTensorConverter,  # noqa F405
    exir_ops.edge.aten.neg.default: NegConverter,  # noqa F405
    exir_ops.edge.aten.pad.default: PadConverter,  # noqa F405
    exir_ops.edge.aten.permute_copy.default: PermuteCopyConverter,  # noqa F405
    exir_ops.edge.aten.prelu.default: PReLUConverter,  # noqa F405
    exir_ops.edge.aten.relu.default: ReLUConverter,  # noqa F405
    exir_ops.edge.aten.rsqrt.default: RsqrtConverter,  # noqa F405
    exir_ops.edge.aten.sigmoid.default: SigmoidConverter,  # noqa F405
    exir_ops.edge.aten.slice_copy.Tensor: SliceCopyTensorConverter,  # noqa F405
    exir_ops.edge.aten._softmax.default: SoftmaxConverter,  # noqa F405
    exir_ops.edge.aten.sub.Tensor: SubTensorConverter,  # noqa F405
    exir_ops.edge.aten.sum.dim_IntList: SumDimIntListConverter,  # noqa F405
    exir_ops.edge.aten.tanh.default: TanhConverter,  # noqa F405
    exir_ops.edge.aten.upsample_bilinear2d.vec: UpsampleBilinear2DConverter,  # noqa F405
    exir_ops.edge.aten.upsample_nearest2d.vec: UpsampleNearest2DConverter,  # noqa F405
    exir_ops.edge.aten.view_copy.default: ViewCopyConverter,  # noqa F405
}


NXP_PROCESSED_TAG = "NXP_PROCESSED_TAG"


class EdgeProgramToIRConverter:
    """
    Converter from convertion of ExportedProgram in Edge dialect to IR (TFLite Flatbuffers).
    """

    _default_conversion_config = ConversionConfig()
    _default_target_spec = NeutronTargetSpec(DEFAULT_TARGET)
    _default_delegation_options = CustomDelegationOptions()

    def __init__(self):
        self.edge_to_tflite_map = {}

    def convert_program(
        self,
        edge_program: ExportedProgram,
        conversion_config: ConversionConfig = _default_conversion_config,
        neutron_target_spec: NeutronTargetSpec = _default_target_spec,
        custom_delegation_options: CustomDelegationOptions = _default_delegation_options,
    ) -> tuple[bytes, dict[str, dict[str, DataFormat]], dict[int, tuple[int, ...]]]:
        """
        Convert ExportedProgram in Edge dialect to IR (TFLite flatbuffers) as bytes.

        :param edge_program: Converter ExportedProgram.
        :param conversion_config: ConversionConfig instance.
        :param neutron_target_spec: Object for querying the target platform to retrieve its properties.
        :param custom_delegation_options: Custom user options which affect node delegation.
        :return: TFLite flatbuffers as bytes, I/O formats, and edge-to-tflite mapping.
        """
        # Reset the edge to tflite map for each conversion
        self.edge_to_tflite_map = {}

        parameters_mapping = self.map_inputs_to_parameters(edge_program)
        dim_order_map = self.map_nodes_to_dim_order(edge_program)

        cc = self.build_conversion_context(
            parameters_mapping,
            dim_order_map,
            neutron_target_spec,
            edge_program.graph_signature,
            conversion_config,
            custom_delegation_options,
        )

        # Program conversion
        self.append_placeholders_and_tensors(edge_program.graph.nodes, cc)
        self._convert_qdq_cluster_q_dq_nodes(edge_program.graph.nodes, cc)
        self._process_nodes(edge_program.graph.nodes, cc)

        # Make sure the operators are correctly ordered.
        cc.tflite_builder.sort_operators_topologically()

        # Assign the model its inputs and outputs.
        cc.tflite_builder.assign_model_io_to_subgraph(edge_program.graph_signature)

        # Apply optimizations and finalize the model.
        internal_tflite_model = cc.tflite_builder.finish()

        # Get the final edge to tflite mapping after optimization
        self.edge_to_tflite_map = cc.tflite_builder.edge_to_tflite_map

        # Extract the formats of the model's inputs and outputs.
        io_formats = cc.tflite_builder.get_io_formats(edge_program.graph_signature)

        # TFLite model generation
        flatbuffers_builder = flatbuffers.Builder()
        internal_tflite_model.gen_tflite(flatbuffers_builder)

        return bytes(flatbuffers_builder.Output()), io_formats, self.edge_to_tflite_map

    @staticmethod
    def append_placeholders_and_tensors(nodes: list[Node], context: ConversionContext):
        for node in nodes:
            if node.op == "placeholder":
                node_format = node.meta[NXP_NODE_FORMAT]

                if node.name in context.parameters_mapping:
                    # Node is placeholder and has data -> append as static tensor with data
                    tensor = context.parameters_mapping[node.name]
                    context.tflite_builder.append_as_static_tensor(
                        node, node_format, tensor
                    )
                else:
                    # Node is placeholder and doesn't have data (user input) -> append as fake tensor
                    context.tflite_builder.append_as_fake_tensor(node, node_format)
            elif node.op == "call_function":
                # Node is call function -> append only output as a tensor
                node_format = node.meta[NXP_NODE_FORMAT]
                context.tflite_builder.append_as_fake_tensor(node, node_format)
            elif node.op == "output":
                # Nothing to do
                pass
            else:
                logger.e(
                    logger.Code.INTERNAL_ERROR, f"Unexpected node op type: '{node.op}'!"
                )

    def _process_nodes(self, nodes: list[Node], conversion_context: ConversionContext):
        """
        Go through program nodes and append their TFLite siblings into ModelBuilder.

        :param nodes: Program's nodes.
        :param conversion_context: ConversionContext instance.
        """

        qdq_related_functions = [
            exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
            exir_ops.edge.quantized_decomposed.dequantize_per_channel.default,
            exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
        ]
        for node in nodes:
            if node.op == "call_function":
                if node.target in qdq_related_functions and "cluster" in node.meta:
                    # Skip (De)Quantize nodes that were already processed
                    pass
                elif node.target == operator.getitem and node.meta.get(
                    NXP_PROCESSED_TAG, False
                ):
                    # The node was already processed alongside the Q/DQ ops.
                    pass
                elif node.target in functions_converters:
                    # Get TFLite op count BEFORE conversion
                    tflite_op_count_before = len(
                        conversion_context.tflite_builder.get_operators().vector
                    )
                    # Convert the node
                    functions_converters[node.target](conversion_context).convert(node)
                    # Get TFLite op count AFTER conversion
                    tflite_op_count_after = len(
                        conversion_context.tflite_builder.get_operators().vector
                    )

                    # Track the mapping - store edge debug handle in operators.
                    # Get the edge debug handle so it can be associated with newly created operators.
                    edge_debug_handle = node.meta.get("debug_handle", None)
                    if (
                        edge_debug_handle is not None
                        and tflite_op_count_after > tflite_op_count_before
                    ):
                        operators = (
                            conversion_context.tflite_builder.get_operators().vector
                        )
                        # Node converters append new operators to the TFLite builder.
                        # Only operators added during this conversion step (from "before" to "after")
                        # are tagged with the current edge_debug_handle.
                        for i in range(tflite_op_count_before, tflite_op_count_after):
                            # Store edge debug handle in operator's temporary attribute
                            operators[i].tmp_edge_debug_handle = edge_debug_handle
                        logger.d(
                            f"Tagged TFLite ops {list(range(tflite_op_count_before, tflite_op_count_after))} with edge debug_handle={edge_debug_handle} for node '{node.name}'"
                        )

                else:
                    logger.e(
                        logger.Code.NOT_IMPLEMENTED,
                        f"Converter for '{node.target.__name__}' not implemented!",
                    )

    @staticmethod
    def map_inputs_to_parameters(
        edge_program: ExportedProgram,
        post_quantization_state_dict: dict[str, Parameter] | None = None,
    ) -> dict[str, Parameter]:
        """
        Create mapping between program parameters (input nodes & static data nodes) and their names.

        :param edge_program: EdgeProgram instance.
        :param post_quantization_state_dict: State-dict of the model right after quantization. During partitioning, the
                                              `edge_program` only contains fake tensors without any data. In this case,
                                              this state dict is used instead (if provided). Notice: It may potentially
                                              contain outdated data,
        :return: Mapping from parameter name to parameter instance.
        """
        result_map = {}

        for input_spec in edge_program.graph_signature.input_specs:
            if input_spec.kind in [InputKind.PARAMETER, InputKind.BUFFER]:

                # First, try to load the static data from the model.
                param = edge_program.state_dict[input_spec.target]

                if not isinstance(param, FakeTensor):
                    # Use the data from the model.
                    result_map[input_spec.arg.name] = param

                else:
                    # It is the partitioning stage, which uses a FakeModel with FakeTensors (without the actual data).
                    # Try to load the data from the post-quantization state dict.
                    if (
                        post_quantization_state_dict is not None
                        and (
                            param := post_quantization_state_dict.get(
                                input_spec.target, None
                            )
                        )
                        is not None
                    ):
                        result_map[input_spec.arg.name] = param

                    else:
                        logger.w(
                            f"No real or post-quantization data found for '{input_spec.target}'. "
                            f"Using a FakeTensor."
                        )
                        param = edge_program.state_dict[input_spec.target]
                        result_map[input_spec.arg.name] = param

        return result_map

    @staticmethod
    def map_nodes_to_dim_order(edge_program: ExportedProgram) -> dict[str, Parameter]:
        """
        Create mapping between node names and their dim-orders.

        :param edge_program: EdgeProgram instance.
        :return: Mapping from node name to dim-order.
        """

        return {
            n.name: val.dim_order()
            for n in edge_program.graph.nodes
            if hasattr(val := n.meta.get("val", None), "dim_order")
        }

    @staticmethod
    def build_conversion_context(
        parameters_mapping: dict,
        dim_order_map: dict[str, Parameter],
        neutron_target_spec: NeutronTargetSpec,
        edge_program_signature: ExportGraphSignature,
        conversion_config: ConversionConfig = _default_conversion_config,
        custom_delegation_options: CustomDelegationOptions = _default_delegation_options,
    ) -> ConversionContext:
        tflite_builder = AtenModelBuilderDirector(
            3,
            "TFLite from EdgeProgram",
            neutron_target_spec,
            dim_order_map,
            conversion_config,
        )

        # Add "sentinel" buffer (defined in schema.fbs)
        tflite_builder.build_empty_buffer()

        context = ConversionContext(
            tflite_builder,
            conversion_config,
            parameters_mapping,
            custom_delegation_options,
            edge_program_signature,
        )

        return context

    def _convert_qdq_cluster_q_dq_nodes(
        self, nodes: list[Node], conversion_context: ConversionContext
    ):
        """Go through the program and convert [De]Quantize nodes that are part of a QDQ cluster into tensors.
            Also convert related `GetItem` nodes to NO-OPs, which just propagate the quantization.

        :param nodes: Program's nodes.
        :param conversion_context: ConversionContext instance.
        """
        qdq_q_ops_converters = {
            exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default: QDQPerTensorDequantizeConverter,  # noqa F405
            exir_ops.edge.quantized_decomposed.dequantize_per_channel.default: QDQPerChannelDequantizeConverter,  # noqa F405
            exir_ops.edge.quantized_decomposed.quantize_per_tensor.default: QDQQuantizeConverter,  # noqa F405
        }

        for node in nodes:
            part_of_qdq_cluster = "cluster" in node.meta
            if (
                node.op == "call_function"
                and node.target in qdq_q_ops_converters
                and part_of_qdq_cluster
            ):
                qdq_q_ops_converters[node.target](conversion_context).convert(node)

        # Usually, `getitem` nodes are a part of a "foreign" QDQ cluster. They consume the output of the main compute
        #  operator, and they are followed by a `Quantize` operator, which specifies the output quantization parameters
        #  of the cluster. So the input of the `GetItem` is float32, and the output is quantized. Due to how the Neutron
        #  IR represents quantization, the quantization parameters must be propagated from the output to the input.
        for node in nodes:
            if node.target == operator.getitem:
                # Convert the builtin function into a "NO-OP" in the IR, and propagate the quantization parameters in
                #  reverse.
                GetItemConverter(conversion_context).convert(node)  # noqa: F405
                node.meta[NXP_PROCESSED_TAG] = True
