# Copyright (c) Intel Corporation
#
# Licensed under the BSD License (the "License"); you may not use this file
# except in compliance with the License. See the license file found in the
# LICENSE file in the root directory of this source tree.

# mypy: disable-error-code=import-not-found

from typing import Callable, final, List, Optional, Tuple

import torch
from executorch.backends.openvino.preprocess import (
    _copy_source,
    _inference_precision,
    OpenvinoBackend,
)
from executorch.exir.backend.backend_details import CompileSpec
from executorch.exir.backend.canonical_partitioners.group_partitioner import (
    GroupBasedPartitioner,
)
from executorch.exir.backend.partitioner import (
    DelegationSpec,
    Partitioner,
    PartitionResult,
)
from executorch.exir.backend.utils import tag_constant_data
from openvino.frontend.pytorch.torchdynamo.op_support import (  # type: ignore[import-untyped]
    OperatorSupport,
)

from torch.export.exported_program import ExportedProgram
from torch.fx.passes.infra.partitioner import Partition
from torch.fx.passes.operator_support import OperatorSupportBase

# The runtime binds outputs of these types, and the CPU plugin computes 64-bit
# types in 32 bits, so only copies of these types can return a constant.
_CONSTANT_COPY_DTYPES = {
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.float16,
    torch.bfloat16,
    torch.float32,
}


class PatternNode:
    op_types: dict[str, Optional[list]] = {}

    def __init__(self):
        self.op_types = {}


def _is_skipped(node: torch.fx.Node, op_types: set, op_names: set) -> bool:
    return getattr(node.target, "__name__", None) in op_types or node.name in op_names


def _reads_only_bool(node: torch.fx.Node) -> bool:
    """Whether OpenVINO would compute the node in bool. It promotes mixed tensor
    inputs, so maximum(bool, float) is computed in float and converts fine."""
    vals = [n.meta.get("val") for n in node.all_input_nodes]
    tensors = [val for val in vals if isinstance(val, torch.Tensor)]
    return bool(tensors) and all(t.dtype == torch.bool for t in tensors)


def _constants(program: ExportedProgram) -> set[torch.fx.Node]:
    """The placeholders that each partition reading them stores as its own
    data (see tag_constant_data), so OpenVINO gets them as constants, not as
    inputs."""
    signature = program.graph_signature
    mutated = set(signature.buffers_to_mutate.values())
    names = {
        *signature.inputs_to_parameters,
        *signature.inputs_to_lifted_tensor_constants,
        *(
            name
            for name, buffer in signature.inputs_to_buffers.items()
            if buffer not in mutated
        ),
    }
    return {
        node
        for node in program.graph.nodes
        if node.op == "placeholder" and node.name in names
    }


def _remove_copies_of_inputs(
    partition: Partition, constants: set[torch.fx.Node], dtypes: set[torch.dtype]
) -> None:
    """Leave out of the partition each copy that would return, unchanged, one
    of the partition's inputs or a constant OpenVINO cannot return.

    OpenVINO would return the input itself, and when the runtime binds the
    output buffers after the inputs, its CPU plugin does not write such an
    output and can overwrite the input with the output buffer's old contents.
    A copy into another dim order leaves too. OpenVINO would return a
    transpose of the input instead, but that was checked only on the CPU.
    Copies used only inside the partition stay. A copy of a constant that only
    this partition reads stays too, since the constant is not a partition
    input. Such a copy still leaves when its type is not in dtypes, the types
    OpenVINO can return.
    """

    def copied(node: torch.fx.Node) -> Optional[torch.fx.Node]:
        while (source := _copy_source(node)) is not None:
            if source not in partition.nodes:
                return source
            node = source
        return None

    # Taking out a copy can make another copy leave.
    while True:
        outputs = {
            node: copied(node)
            for node in partition.nodes
            if any(user not in partition.nodes for user in node.users)
        }
        leaving = [
            node
            for node, source in outputs.items()
            if source is not None
            and not (
                source in constants
                and all(user in partition.nodes for user in source.users)
                and node.meta["val"].dtype in dtypes
            )
        ]
        if not leaving:
            return
        for node in leaving:
            # The copies it reads leave with it. A copy of a constant left inside
            # could feed it while the partition also reads it, a cycle.
            while (inner := _copy_source(node)) is not None and node in partition.nodes:
                partition.remove_node(node)
                node = inner


class OpenvinoOperatorsSupport(OperatorSupportBase):
    extended_support_dict = {
        "torch.ops.dim_order_ops._clone_dim_order.default": None,
        "torch.ops.dim_order_ops._to_dim_order_copy.default": None,
    }
    # OpenVINO converts these to ReduceMin, ReduceMax, Minimum, Maximum or Sign,
    # none of which take bool tensors.
    bool_unsupported_ops = {
        "aten.amax.default",
        "aten.amin.default",
        "aten.clamp.default",
        "aten.max.default",
        "aten.max.dim",
        "aten.maximum.default",
        "aten.min.default",
        "aten.min.dim",
        "aten.minimum.default",
        "aten.sign.default",
    }

    def __init__(
        self,
        op_types_to_skip: Optional[set] = None,
        op_names_to_skip: Optional[set] = None,
        enabled_ops_by_name: Optional[set] = None,
    ) -> None:
        """
        Initializes the OpenvinoOperatorsSupport class.

        :param op_types_to_skip: Set of edge op types to keep out of OpenVINO.
        :param op_names_to_skip: Set of edge node names to keep out of OpenVINO.
        :param enabled_ops_by_name: Set of edge node names to support, unless skipped.
        """
        if op_types_to_skip is None:
            op_types_to_skip = set()
        if op_names_to_skip is None:
            op_names_to_skip = set()
        if enabled_ops_by_name is None:
            enabled_ops_by_name = set()

        self._op_types_to_skip = op_types_to_skip
        self._op_names_to_skip = op_names_to_skip
        self._enabled_ops_by_name = enabled_ops_by_name
        self._supported: dict[torch.fx.Node, bool] = {}

    def is_node_supported(self, submodules, node: torch.fx.Node) -> bool:
        """
        Checks if a given node is supported by OpenVINO. A getitem follows its source.

        :param node: The FX graph node representing an operation.
        :return: True if the node is supported and not skipped, otherwise False.
        """
        # A getitem asks about its source, so each node is checked, and printed, once.
        if node not in self._supported:
            self._supported[node] = self._is_supported(submodules, node)
        return self._supported[node]

    def _is_supported(self, submodules, node: torch.fx.Node) -> bool:
        if node.op != "call_function":
            return False

        options: list[str] = []
        if not isinstance(node.target, str):
            op_type = node.target.__name__
        else:
            op_type = str(node.target)

        if op_type == "getitem":
            # No partition may take or return a tuple, and GroupBasedPartitioner
            # leaves a getitem in a partition even when its input stays out.
            inputs = node.all_input_nodes
            return bool(inputs) and self.is_node_supported(submodules, inputs[0])

        skips = self._op_types_to_skip, self._op_names_to_skip
        # OpenVINO's quantize returns real values and its dequantize does nothing, so a
        # dequantize op leaves with the skipped op whose codes it reads.
        if _is_skipped(node, *skips) or (
            "dequantize" in op_type and _is_skipped(node.all_input_nodes[0], *skips)
        ):
            print(
                f"[OpenVINO Backend] The {op_type} operator with name '{node.name}' is skipped."
            )
            return False

        if node.name in self._enabled_ops_by_name:
            return True

        supported_ops = (
            OperatorSupport(options)._support_dict | self.extended_support_dict
        )
        if op_type in self.bool_unsupported_ops and _reads_only_bool(node):
            print("Op not supported for bool tensors: ", "torch.ops." + str(op_type))
            return False

        if "torch.ops." + str(op_type) in supported_ops:
            return True
        else:
            print("Op not supported: ", "torch.ops." + str(op_type))

        return False


@final
class OpenvinoPartitioner(Partitioner):

    def __init__(
        self,
        compile_spec: List[CompileSpec],
        op_types_to_skip: Optional[set] = None,
        op_names_to_skip: Optional[set] = None,
    ) -> None:
        """
        Initializes the OpenvinoPartitioner class.

        A skip splits the graph, so other results can change. Math on weights can move
        from export to run time, where OpenVINO's CPU plugin saturates 8-bit math and
        computes int64 in 32 bits. Many skips break a quantized or channels_last model,
        which then fails or gives wrong values. Examples are a conv in a residual block,
        a softmax, and the cast or reshape of an unpacked int4 weight. Skipping
        quantize_per_channel can abort the program. Skip an op in ops_to_not_decompose
        by type, not by name.

        :param compile_spec: A list of compile specifications for OpenVINO.
        :param op_types_to_skip: Set of edge op types, such as {"aten.mul.Tensor"}, to
            keep out of OpenVINO.
        :param op_names_to_skip: Set of edge node names, as printed for a skipped type,
            such as {"aten_mul_tensor"}. A getitem follows its source.
        """
        self.delegation_spec = DelegationSpec(OpenvinoBackend.__name__, compile_spec)
        self._op_types_to_skip = op_types_to_skip or set()
        self._op_names_to_skip = op_names_to_skip or set()

    def ops_to_not_decompose(
        self,
        ep: ExportedProgram,
    ) -> Tuple[List[torch._ops.OpOverload], Optional[Callable[[torch.fx.Node], bool]]]:
        """
        Returns a tuple containing a list of operations that should not be decomposed
        and an optional function to filter nodes.

        :param ep: The exported program.
        :return: A tuple consisting of a list of ops to keep and an optional filtering function.
        """
        ops_not_decompose = [
            torch.ops.aten.upsample_bilinear2d.default,
            torch.ops.aten.upsample_bilinear2d.vec,
            torch.ops.aten.upsample_nearest2d.default,
            torch.ops.aten.upsample_nearest2d.vec,
            torch.ops.aten.stack.default,
        ]
        # exir fails when an op that it keeps whole is not delegated.
        skipped = self._op_types_to_skip
        return ([op for op in ops_not_decompose if str(op) not in skipped], None)

    def check_pattern(
        self, node: torch.fx.Node, pattern: type[PatternNode], enabled_ops: list
    ) -> bool:
        # OpenVINO takes the shift only in the whole pattern, so a skip ends the match.
        if _is_skipped(node, self._op_types_to_skip, self._op_names_to_skip):
            return False
        if node.op == "call_function":
            if ("call_function" + ":" + str(node.target.__name__)) in pattern.op_types:  # type: ignore[union-attr]
                pt_input_nodes = node.all_input_nodes
                pattern_input_ops = pattern.op_types[
                    "call_function" + ":" + str(node.target.__name__)  # type: ignore[union-attr]
                ]
                if pattern_input_ops is None:
                    enabled_ops.append(node)
                    return True
                if len(pt_input_nodes) != len(pattern_input_ops):
                    return False
                for i in range(len(pt_input_nodes)):
                    if not self.check_pattern(
                        pt_input_nodes[i], pattern_input_ops[i], enabled_ops
                    ):
                        return False
                enabled_ops.append(node)
                return True
        elif node.op == "get_attr":
            if "get_attr" in pattern.op_types:
                return True
            else:
                return False
        elif node.op == "placeholder":
            if "placeholder" in pattern.op_types:
                return True
            else:
                return False
        return False

    def capture_nncf_patterns(self, graph_module: torch.fx.GraphModule) -> set[str]:
        const_node = PatternNode
        const_node.op_types["get_attr"] = None
        const_node.op_types["placeholder"] = None
        bitwise_right_shift_node = PatternNode
        bitwise_right_shift_node.op_types[
            "call_function:aten.bitwise_right_shift.Tensor_Scalar"
        ] = [const_node]
        bitwise_and_node = PatternNode
        bitwise_and_node.op_types["call_function:aten.bitwise_and.Scalar"] = [
            const_node
        ]
        stack_node = PatternNode
        stack_node.op_types["call_function:aten.stack.default"] = [
            bitwise_and_node,
            bitwise_right_shift_node,
        ]

        enabled_ops_by_name: set[str] = set()
        for node in graph_module.graph.nodes:
            if (
                str(node.op) == "call_function"
                and str(node.target.__name__) == "aten.stack.default"
            ):
                enabled_ops: list = []
                if self.check_pattern(node, stack_node, enabled_ops):
                    enabled_ops_by_name.update(op.name for op in enabled_ops)
        return enabled_ops_by_name

    def partition(self, exported_program: ExportedProgram) -> PartitionResult:
        """
        Partitions an exported program into supported and unsupported segments.

        :param exported_program: The exported program.
        :return: A PartitionResult containing the partitioned graph and delegation tags.
        """
        partitioner = GroupBasedPartitioner(
            exported_program.graph_module,
            OpenvinoOperatorsSupport(
                self._op_types_to_skip,
                self._op_names_to_skip,
                enabled_ops_by_name=self.capture_nncf_patterns(
                    exported_program.graph_module
                ),
            ),
            allows_single_node_partition=True,
        )
        partition_list = partitioner.propose_partitions()

        partition_tags = {}
        constants = _constants(exported_program)
        options = {
            spec.key: spec.value.decode() for spec in self.delegation_spec.compile_specs
        }
        precision = _inference_precision(
            options.get("device", "CPU"), options.get("inference_precision")
        )
        # OpenVINO can round a float copy in any precision but f32, as an ARM
        # CPU does in f16.
        dtypes = {
            dtype
            for dtype in _CONSTANT_COPY_DTYPES
            if precision == "f32" or not dtype.is_floating_point
        }
        for partition in partition_list:
            _remove_copies_of_inputs(partition, constants, dtypes)
            for node in partition.nodes:
                tag = f"tag{partition.id}"
                node.meta["delegation_tag"] = tag
                partition_tags[tag] = self.delegation_spec

        tag_constant_data(exported_program)

        return PartitionResult(
            tagged_exported_program=exported_program, partition_tags=partition_tags
        )
