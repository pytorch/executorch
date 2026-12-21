# Copyright 2024-2026 NXP
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
import operator
from abc import ABC, abstractmethod
from math import prod
from typing import Callable

import torch

from executorch.backends.nxp.backend.custom_delegation_options import (
    CustomDelegationOptions,
)
from executorch.backends.nxp.backend.data_format import DataFormat, NXP_NODE_FORMAT
from executorch.backends.nxp.backend.edge_helper import (
    input_quantization_parameters,
    output_quantization_parameters,
)
from executorch.backends.nxp.backend.ir import logger as logger
from executorch.backends.nxp.backend.ir.conversion_context import ConversionContext
from executorch.backends.nxp.backend.ir.converter.builder.aten_model_builder_director import (
    AtenModelBuilderDirector,
)

from executorch.backends.nxp.backend.ir.converter.tensor_utils import (
    get_name_of_node_output,
)
from executorch.backends.nxp.backend.ir.tflite_generator import tflite_model
from executorch.backends.nxp.backend.neutron_target_spec import NeutronTargetSpec
from executorch.exir.dialects._ops import ops as exir_ops
from torch.fx import Node
from torch.fx.passes.infra.partitioner import Partition
from torch.nn import Parameter


def _is_quant_node(node: torch.fx.Node) -> bool:
    return node.target in [
        exir_ops.edge.quantized_decomposed.quantize_per_channel.default,
        exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
        exir_ops.edge.quantized_decomposed.quantize_per_tensor.tensor,
    ]


def _is_dequant_node(node: torch.fx.Node) -> bool:
    return node.target in [
        exir_ops.edge.quantized_decomposed.dequantize_per_channel.default,
        exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
        exir_ops.edge.quantized_decomposed.dequantize_per_tensor.tensor,
    ]


def is_not_qdq_node(node: torch.fx.Node) -> bool:
    return not (_is_quant_node(node) or _is_dequant_node(node))


def requires_channels_first_format(cls):
    """Class decorator for NodeConverter subclasses.

    Marks a converter as requiring that both the node's main input and output
    use the channels-first data format (as inferred by NodeFormatInference).
    The check is automatically enforced via `NodeConverter.is_supported()`.

    Usage::

        @requires_channels_first_format
        class ConvConverter(NodeConverter):
            ...
    """
    cls._requires_channels_first_format = True
    return cls


class NodeConverter(ABC):
    """
    Classes which implement conversion of torch.Node to TFLite should inherit from this class and overwrite the
     'convert()' method.
    """

    context: ConversionContext

    # If `True`, the `is_supported()` method will disallow delegation if the node's main input/output doesn't have the
    #  channels first node format.
    # Subclasses decorated with @requires_channels_first_format will have this set to True.
    _requires_channels_first_format: bool = False

    def __init__(self, context: ConversionContext):
        self.context = context

    @abstractmethod
    def convert(self, node: Node):
        """Convert the torch.Node in 'node' to TFLite and append changes to ModelBuilder.

            Classes which implement conversion for individual operators must overwrite this method.

        :param node: torch.Node to convert.
        """
        pass

    # noinspection PyPep8Naming
    @staticmethod
    @abstractmethod
    def _is_supported_in_IR(
        node: Node,
        parameters_mapping: dict[str, Parameter],
        custom_delegation_options: CustomDelegationOptions,
    ) -> bool:
        """Check if the `node` can be converted to the intermediate representation.
            Classes which implement conversion for individual operators must overwrite this method.

        :param node: torch.Node to check.
        :param parameters_mapping: Dictionary mapping static parameter names to Parameter objects containing their data
                                    (if they have any). During partitioning, this data is extracted from the model right
                                    after quantization and before edge dialect passes. Therefore, it could potentially
                                    be outdated.
        :param custom_delegation_options: Custom options which affect delegation.
        """
        pass

    @classmethod
    def _is_supported_on_target(
        cls,
        node: Node,
        neutron_target_spec: NeutronTargetSpec,
        parameters_mapping: dict[str, Parameter],
        custom_delegation_options: CustomDelegationOptions,
    ) -> bool:
        """Check if the node is supported on the target platform.
            Child classes should overwrite this method to implement specific target checks. The default implementation
            can be used by operators with no target specific requirements.

        :param node: The node (edge operator) to check.
        :param neutron_target_spec: Object for querying the target platform to retrieve its properties.
        :param parameters_mapping: Dictionary mapping static parameter names to Parameter objects containing their data
                                    (if they have any). During partitioning, this data is extracted from the model right
                                    after quantization and before edge dialect passes. Therefore, it could potentially
                                    be outdated.
        :param custom_delegation_options: Custom options which affect delegation.
        """
        return True

    @classmethod
    def _node_format_is_supported(cls, node: Node) -> bool:
        """Check that the node's main input and output carry the channels-first data format, if the converter was
             decorated with `@requires_channels_first_format`.

        When the decorator is not present the check returns True.

        :param node: The node to inspect.
        :return: True when the format requirement is satisfied (or not applicable).
        """
        if not cls._requires_channels_first_format:
            return True

        def _is_channels_first(n: Node) -> bool:
            return (
                n.meta.get(NXP_NODE_FORMAT, DataFormat.NONE)
                is DataFormat.CHANNELS_FIRST
            )

        format_requirement_satisfied = _is_channels_first(node) and _is_channels_first(
            node.args[0]
        )
        if not format_requirement_satisfied:
            logging.warning(
                f"NXP backend: Node `{node}` requires channels-first format for its input and output, but the inferred "
                "format does not satisfy this requirement. The node will not be delegated. Please report this issue."
            )

        return format_requirement_satisfied

    @classmethod
    def is_supported(
        cls,
        node: Node,
        neutron_target_spec: NeutronTargetSpec,
        parameters_mapping: dict[str, Parameter],
        custom_delegation_options: CustomDelegationOptions,
    ) -> bool:
        """Check if the given `node` is supported in the IR and on the given `target` platform.

        :param node: torch.Node to check.
        :param neutron_target_spec: Object for querying the target platform to retrieve its properties.
        :param parameters_mapping: Dictionary mapping static parameter names to Parameter objects containing their data
                                    (if they have any). During partitioning, this data is extracted from the model right
                                    after quantization and before edge dialect passes. Therefore, it could potentially
                                    be outdated.
        :param custom_delegation_options: Custom user options which affect node delegation.
        """

        return (
            cls._node_format_is_supported(node)
            and cls._is_supported_in_IR(
                node, parameters_mapping, custom_delegation_options
            )
            and cls._is_supported_on_target(
                node, neutron_target_spec, parameters_mapping, custom_delegation_options
            )
        )

    @classmethod
    def supports_partitioning_result(
        cls,
        node: Node,
        partition_list: list[Partition],
        custom_delegation_options: CustomDelegationOptions,
        neutron_target_spec: NeutronTargetSpec,
        parameters_mapping: dict[str, Parameter],
    ) -> bool:
        """Check if the given `node` supports the assigned partitioning, which is stored  the `partition_list`. Child
            classes can overwrite this method in case they have delegation restrictions based on the context defined by
            the partitioning result.

        :param node: torch.Node to check.
        :param partition_list: List of proposed partitions.
        :param custom_delegation_options: Custom user options which affect node delegation.
        :param neutron_target_spec: NeutronTargetSpec instance.
        :param parameters_mapping: Dictionary mapping static parameter names to Parameter objects containing their data
                                    (if they have any). During partitioning, this data is extracted from the model right
                                    after quantization and before edge dialect passes. Therefore, it could potentially
                                    be outdated.
        :return: Boolean indicating whether the node supports the current partitioning.
        """
        return True

    @classmethod
    def satisfies_target_wide_requirements(
        cls,
        node: Node,
        neutron_target_spec: NeutronTargetSpec,
    ):
        """Check whether the node satisfies Neutron requirements that affect all operators for a given target or
            architecture.

        :param node: torch.Node to check.
        :param neutron_target_spec: NeutronTargetSpec instance.
        :return: Boolean indicating whether the node satisfies the target/architecture wide requirements.
        """
        if neutron_target_spec.is_subsystem():
            # All Neutron-S targets strictly require batch_size=1 for all operators.
            # The code here checks the batch size of the node's output and its first input.
            def _batch_size_is_one(node_: Node):
                val = node_.meta["val"]
                if isinstance(val, tuple):
                    val = val[0]
                return val.shape[0] == 1

            input_ = (
                node.args[0]
                if not isinstance(node.args[0], (list, tuple))
                else node.args[0][0]
            )
            input_batch_is_one = (
                _batch_size_is_one(input_) if isinstance(input_, Node) else True
            )
            output_batch_is_one = _batch_size_is_one(node)

            if not (input_batch_is_one and output_batch_is_one):
                return False

        return True

    @staticmethod
    def _has_shared_q_params_if_quantized(node: Node) -> bool:
        """Check if node has shared quantization parameters for first input and output if it's quantized.

        :param node: PyTorch fx Node with 'all_input_nodes' initialized.
        :return: True, if first input and output parameters have the same quantization parameters.
                 False otherwise.
        """
        if len(node.users) < 1 or len(node.all_input_nodes) < 1:
            # Some exotic operator (only consumer or only produces)
            return True

        pre_node = node.all_input_nodes[0]
        post_node = list(node.users)[0]

        if _is_dequant_node(pre_node) and _is_quant_node(post_node):
            # Node is quantized
            pre_scale = pre_node.args[1]
            pre_zp = pre_node.args[2]
            pre_type = pre_node.args[5]

            post_scale = post_node.args[1]
            post_zp = post_node.args[2]
            post_type = pre_node.args[5]

            # Q-params match?
            return (
                pre_scale == post_scale and pre_zp == post_zp and pre_type == post_type
            )

        # Node not quantized
        return True

    @staticmethod
    def is_node_alone_in_partition(
        node: Node,
        partition_list: list[Partition],
        filter_fn: Callable[[Node], bool] = is_not_qdq_node,
    ) -> bool:
        """Return True if `node` is the only node in its partition for which `filter_fn`
        returns True.

        The function finds the unique partition containing `node` and applies
        `filter_fn` to all nodes in that partition. If only one node passes the
        predicate — and that node is `node` — the function returns True.

        :param node: The torch.fx.Node to check.
        :param partition_list: List of proposed partitions.
        :param filter_fn: Predicate applied to nodes in the partition. `node` is considered alone if it is the only node
                           for which this predicate returns True. By default, Q/Dq nodes are ignored.
        """
        partitions = [p for p in partition_list if node in p.nodes]
        if len(partitions) != 1:
            raise ValueError(
                "Cannot find a partition of a node in graph. This should not occur."
            )

        partition = partitions[0]
        filtered_partition_nodes = list(filter(filter_fn, partition.nodes))
        return (
            len(filtered_partition_nodes) == 1 and filtered_partition_nodes[0] == node
        )

    def assert_convertible(self, node):
        """Assert that the call `is_supported()` returns `True`. Otherwise, raise an exception and print an
        error message.
        """

        is_supported = self.is_supported(
            node,
            self.neutron_target_spec,
            self.context.parameters_mapping,
            self.context.custom_delegation_options,
        )
        assert is_supported, (
            f"NXP backend: Node `{node}` was selected for delegation to Neutron, but it is not convertible to the "
            "intermediate representation. There is an error in the Neutron partitioner. Please report this."
        )

    @property
    def builder(self) -> AtenModelBuilderDirector:
        """
        Get instance of TFLite ModelBuilder from conversion context.
        :return: AtenModelBuilderDirector instance.
        """
        return self.context.tflite_builder

    @property
    def neutron_target_spec(self) -> NeutronTargetSpec:
        """
        Get an instance of NeutronTargetSpec from the conversion context.
        :return: NeutronTargetSpec instance.
        """
        return self.builder.neutron_target_spec

    def _create_tflite_op_with_io_tensors(self, node: Node) -> tflite_model.Operator:
        """
        Create TFLite op wrapper with input/output tensors added into 'tmp_inputs' and 'tmp_outputs'.

        :param node: Node instance.
        :return: TFLite operator with assigned input/output tensors.
        """
        t_operator = tflite_model.Operator()

        # Initialize node's inputs
        t_operator.inputs = tflite_model.OperatorInputs()

        if node.target == operator.getitem:
            # Special case of a builtin function, which can extract a specific output tensor from the previous node.
            previous_node = node.args[0]
            output_index = node.args[1]
            input_name = get_name_of_node_output(previous_node, output_index)
            assert self.builder.tensor_exists(input_name)
            t_operator.tmp_inputs.append(self.builder.tensor_for_name(input_name))

        else:
            # Regular operator.
            input_nodes = []
            for arg in node.args:
                match arg:
                    case Node():
                        input_nodes.append(arg)
                    case list() if all(isinstance(node_, Node) for node_ in arg):
                        input_nodes.extend(arg)

            for ancestor_node in input_nodes:
                assert self.builder.tensor_exists(ancestor_node.name)
                t_operator.tmp_inputs.append(
                    self.builder.tensor_for_name(ancestor_node.name)
                )

        # Add node's outputs as a new tensors
        num_outputs = (
            len(node.meta["val"]) if isinstance(node.meta["val"], tuple) else 1
        )
        if num_outputs == 1:
            # Single output node.
            assert self.builder.tensor_exists(node.name)
            t_operator.outputs = tflite_model.OperatorOutputs()
            t_operator.tmp_outputs.append(self.builder.tensor_for_name(node.name))
        else:
            # The node has multiple outputs.
            t_operator.outputs = tflite_model.OperatorOutputs()
            for output_index in range(num_outputs):
                tensor_name = get_name_of_node_output(node, output_index)
                assert self.builder.tensor_exists(tensor_name)
                t_operator.tmp_outputs.append(self.builder.tensor_for_name(tensor_name))

        return t_operator

    @staticmethod
    def uses_quantization_type_for_inputs(
        node: Node,
        supported_types: list[torch.dtype],
        input_indices: list[int | tuple[int, int]],
    ) -> bool:
        """Check if `node` uses the QDQ quantization schema and inputs on the provided indices use a quantization type
            that is in `supported_types`.

        :param node: The compute node.
        :param supported_types: List of supported quantization types.
        :param input_indices: List of indices into the `node.args`, or tuples of 2 indices into `node.args[idx1][idx2]`.
                               If empty, no type checking is performed and `True` is returned.
        :return: True, if the `node` is QDQ quantized and has quantization input types in `supported_types`.
        """
        return all(
            (params := input_quantization_parameters(node, input_index)) is not None
            and params[2] in supported_types
            for input_index in input_indices
        )

    @staticmethod
    def uses_quantization_type_for_outputs(
        node: Node,
        supported_types: list[torch.dtype],
        output_indices: list[int],
    ):
        """Check if `node` uses the QDQ quantization schema and outputs on the provided indices use a quantization type
            that is in `supported_types`.

        :param node: The compute node.
        :param supported_types: List of supported quantization types.
        :param output_indices: If the `node` has multiple outputs and therefore multiple `getitem` nodes follow it, the
                                indices select the outputs to be checked. If no `getitem` nodes follow it, the operator
                                produces only 1 output (most common case), and the value `[0]` must be used.
                                If empty, no type checking is performed and `True` is returned.
        :return: True, if the `node` is QDQ quantized and has quantization output types in `supported_types`.
        """
        return all(
            (q_params := output_quantization_parameters(node, output_index)) is not None
            and q_params[2] in supported_types
            for output_index in output_indices
        )

    @staticmethod
    def uses_quantization_type_for_io(
        node: Node,
        supported_types: list[torch.dtype],
        input_indices: list[int | tuple[int, int]],
        output_indices: list[int],
    ):
        """Check if `node` uses the QDQ quantization schema and inputs and outputs on the provided indices use a
            quantization type that is in `supported_types`.

        :param node: The compute node.
        :param supported_types: List of supported quantization types.
        :param input_indices: List of indices into the `node.args`, or tuples of 2 indices into `node.args[idx1][idx2]`.
                               If empty, no input type checking is performed.
        :param output_indices: If the `node` has multiple outputs and therefore multiple `getitem` nodes follow it, the
                                indices select the outputs to be checked. If no `getitem` nodes follow it, the operator
                                produces only 1 output (most common case), and the value `[0]` must be used.
                                If empty, no output type checking is performed.
        :return: True, if the `node` is QDQ quantized and has quantization input types in `supported_types`.
        """
        return NodeConverter.uses_quantization_type_for_inputs(
            node, supported_types, input_indices
        ) and NodeConverter.uses_quantization_type_for_outputs(
            node, supported_types, output_indices
        )

    @staticmethod
    def uses_shape_broadcasting(node: Node) -> bool:
        """Determine if given PyTorch fx Node uses shape broadcasting for it's input nodes or not.

        :param node: PyTorch fx Node with 'all_input_nodes' initialized.
        :return: True, if the node uses shape broadcasting for it's input nodes.
                 False otherwise.
        """

        if node.all_input_nodes is None:
            logger.e(
                logger.Code.INTERNAL_ERROR,
                "node_converter.uses_shape_broadcasting(): 'all_input_nodes' are None!",
            )

        if len(node.all_input_nodes) == 0:
            logger.e(
                logger.Code.INTERNAL_ERROR,
                "node_converter.uses_shape_broadcasting(): Operator has no inputs!",
            )

        first_input_shape = node.all_input_nodes[0].meta["val"].shape

        return any(
            input_tensor.meta["val"].shape != first_input_shape
            for input_tensor in node.all_input_nodes[1:]
        )

    @staticmethod
    def inputs_satisfy_broadcast_condition(node: Node) -> bool:
        """Determine if given PyTorch fx Node has inputs that satisfy broadcasting conditions for Neutron or not.

        :param node: PyTorch fx Node with 'all_input_nodes' initialized.
        :return: True, if at least one input has the same number of elements as the output node.
                 False otherwise.
        """

        if node.all_input_nodes is None:
            logger.e(
                logger.Code.INTERNAL_ERROR,
                "node_converter.inputs_satisfy_broadcast_condition(): 'all_input_nodes' are None!",
            )

        if len(node.all_input_nodes) == 0:
            logger.e(
                logger.Code.INTERNAL_ERROR,
                "node_converter.inputs_satisfy_broadcast_condition(): Operator has no inputs!",
            )

        output_shape = node.meta["val"].shape
        num_elements = prod(output_shape)

        return any(
            prod(input_tensor.meta["val"].shape) == num_elements
            for input_tensor in node.all_input_nodes
        )

    @staticmethod
    def _all_io_shares_quantization_parameters(node: Node) -> bool:
        """Determine if given PyTorch fx Node has all inputs and output with same quantization parameters.

        :param node: PyTorch fx Node with 'all_input_nodes' initialized.
        :return: True, if all input and output parameters have the same quantization parameters.
                 False otherwise.
        """
        post_node = list(node.users.keys())[0]
        if not _is_quant_node(post_node):
            return False
        output_scale, output_zp, output_type = (
            post_node.args[1],
            post_node.args[2],
            post_node.args[5],
        )

        for input_node in node.all_input_nodes:
            if not _is_dequant_node(input_node):
                return False

            input_scale, input_zp, input_type = (
                input_node.args[1],
                input_node.args[2],
                input_node.args[5],
            )
            if (input_scale, input_zp, input_type) != (
                output_scale,
                output_zp,
                output_type,
            ):
                return False

        return True
