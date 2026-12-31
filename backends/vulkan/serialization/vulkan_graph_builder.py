# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import ctypes
import hashlib
import logging
import operator
from types import NoneType
from typing import Dict, List, Optional, Tuple, Union

import executorch.backends.vulkan.serialization.vulkan_graph_schema as vk_graph_schema
import torch
from executorch.backends.vulkan.serialization.vulkan_graph_schema import (
    VkMemoryLayout,
    VkStorageType,
)
from executorch.backends.vulkan.utils import (
    get_vk_datatype,
    is_constant,
    is_get_attr_node,
    is_param_node,
    is_symint_node,
    TensorRepr,
)
from executorch.exir._serialize._named_data_store import NamedDataStore
from executorch.exir.backend.utils import DelegateMappingBuilder
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.tensor import TensorSpec
from torch._export.utils import get_buffer, get_param, is_buffer, is_param
from torch.export import ExportedProgram
from torch.export.graph_signature import OutputKind
from torch.fx import Node

_ScalarType = Union[bool, int, float]
_Argument = Union[
    Node, NoneType, _ScalarType, TensorSpec, List[_ScalarType], List[Node], str
]

logger: logging.Logger = logging.getLogger("")
logger.setLevel(logging.INFO)


class VkGraphBuilder:
    def __init__(
        self,
        program: ExportedProgram,
        delegate_mapping_builder: DelegateMappingBuilder,
        downcast_64_bit: bool = True,
        force_fp16: bool = False,
        alias_buffer_mutations: bool = False,
    ) -> None:
        self.program = program
        self.delegate_mapping_builder = delegate_mapping_builder
        self.downcast_64_bit = downcast_64_bit
        self.force_fp16 = force_fp16
        self.persistent_tensors: set[Node] = set()
        self.alias_buffer_mutations = alias_buffer_mutations
        self.buffer_mutation_inputs: Dict[Node, Node] = {}
        self.buffer_mutation_user_outputs: set[str] = set()
        buffers_to_mutate = program.graph_signature.buffers_to_mutate
        if buffers_to_mutate:
            nodes_by_name = {
                node.name: node for node in program.graph_module.graph.nodes
            }
            mutated_targets = set(buffers_to_mutate.values())
            self.buffer_mutation_user_outputs = set(
                program.graph_signature.user_outputs
            )
            buffer_inputs_by_target: Dict[str, Node] = {}
            for name, target in program.graph_signature.inputs_to_buffers.items():
                if target not in mutated_targets or name not in nodes_by_name:
                    continue
                if name in self.buffer_mutation_user_outputs:
                    raise ValueError(
                        f"Vulkan cannot return the original value of mutated buffer {target}"
                    )
                buffer_input = nodes_by_name[name]
                prepack = next(
                    (
                        user
                        for user in buffer_input.users
                        if user.op == "call_function"
                        and user.target == exir_ops.edge.et_vk.prepack.default
                    ),
                    None,
                )
                if prepack is not None:
                    self.persistent_tensors.add(prepack)
                    buffer_inputs_by_target[target] = prepack
                elif alias_buffer_mutations:
                    buffer_inputs_by_target[target] = buffer_input
            self.buffer_mutation_inputs = {
                nodes_by_name[output_name]: buffer_inputs_by_target[target]
                for output_name, target in buffers_to_mutate.items()
                if target in buffer_inputs_by_target
                and output_name in nodes_by_name
                and nodes_by_name[output_name].op != "placeholder"
            }
        self.chain = []
        self.values = []
        self.input_ids = []
        self.output_ids = []
        self.const_tensors = []
        self.named_data_store = NamedDataStore()

        # Mapping from Node to VkValue id
        self.node_to_value_ids = {}
        # Mapping from const scalar value to created VkValue id
        self.const_scalar_to_value_ids = {}

        # For logging
        self.seen_ops = set()

    def get_constant(self, node: Node) -> Optional[torch.Tensor]:
        """
        Returns the constant associated with the given node in the exported program.
        Returns None if the node is not a constant within the exported program
        """
        if is_constant(self.program, node):
            constant_name = (
                self.program.graph_signature.inputs_to_lifted_tensor_constants[
                    node.name
                ]
            )
            if constant_name in self.program.constants:
                return self.program.constants[constant_name]
            else:
                return None

        return None

    def get_param_tensor(self, node: Node) -> torch.Tensor:
        tensor = None
        if node is None:
            raise RuntimeError("node is None")
        elif is_param(self.program, node):
            tensor = get_param(self.program, node)
        elif is_buffer(self.program, node):
            tensor = get_buffer(self.program, node)
        elif is_constant(self.program, node):
            tensor = self.get_constant(node)
        elif is_get_attr_node(node):
            # This is a hack to support both lifted and unlifted graph
            try:
                tensor = getattr(node.graph.owning_module, node.target)
            except AttributeError:
                tensor = getattr(self.program.graph_module, node.target)
        else:
            raise RuntimeError(f"unsupported param type, {node.op}.")

        assert tensor is not None
        return tensor

    def maybe_add_constant_tensor(self, node: Node) -> int:
        constant_id = -1
        if is_param_node(self.program, node):
            tensor = self.get_param_tensor(node)

            effective_dtype = self.get_effective_dtype(tensor.dtype)

            # Convert the tensor dtype if needed
            if tensor.dtype != effective_dtype:
                # Clamp float tensors to the representable range of the effective
                # dtype to avoid infinities. This is needed when force_fp16 converts
                # fp32 constants (e.g. -100000 attention mask values) to fp16 where
                # the max representable value is ~65504.
                if effective_dtype.is_floating_point:
                    dtype_info = torch.finfo(effective_dtype)
                    tensor = tensor.clamp(min=dtype_info.min, max=dtype_info.max)

                tensor = tensor.to(effective_dtype)

            # Serialize tensor data to bytes
            tensor = tensor.contiguous()
            # The bytes are read from the start of the storage, so a view of a
            # larger tensor needs its own copy.
            if tensor.nbytes != tensor.untyped_storage().nbytes():
                tensor = tensor.clone()
            size = tensor.untyped_storage().nbytes()

            if size > 0:
                array_type = ctypes.c_char * size
                array = ctypes.cast(
                    tensor.untyped_storage().data_ptr(),
                    ctypes.POINTER(array_type),
                ).contents

                # Generate SHA256 hash as the named key
                tensor_bytes = bytes(array)
                sha256_hash = hashlib.sha256(tensor_bytes)
                named_key = sha256_hash.hexdigest()

                # Add to named data store with 16-byte alignment (matching XNNPACK)
                self.named_data_store.add_named_data(
                    named_key, tensor_bytes, alignment=16
                )

                # Create VkBytes entry with named_key and set offset to indicate named data usage
                constant_id = len(self.const_tensors)
                self.const_tensors.append((named_key, size))
            else:
                # Handle empty tensors
                constant_id = len(self.const_tensors)
                self.const_tensors.append(None)

        return constant_id

    def create_node_value(self, node: Node) -> int:
        if self.alias_buffer_mutations and node in self.buffer_mutation_inputs:
            input_node = self.buffer_mutation_inputs[node]
            if input_node not in self.node_to_value_ids:
                raise AssertionError(
                    "Cannot alias a buffer mutation before its input is serialized"
                )
            value_id = self.node_to_value_ids[input_node]
            self.node_to_value_ids[node] = value_id
            return value_id

        # If the node has been marked as a scalar tensor, create a SymInt instead of a tensor
        if is_symint_node(node) or node.meta.get("etvk_is_scalar_tensor", False):
            new_id = self.create_symint_value()
            self.node_to_value_ids[node] = new_id
            return new_id

        spec = node.meta.get("spec")
        if isinstance(spec, TensorSpec):
            constant_id = self.maybe_add_constant_tensor(node)
            new_id = self.create_tensor_value(
                spec, constant_id, persistent=node in self.persistent_tensors
            )
            self.node_to_value_ids[node] = new_id
            return new_id
        elif isinstance(spec, list) or isinstance(spec, tuple):
            # pyre-ignore[6]: pyre having hard time to infer Node type inside
            # the container.
            new_id = self.create_value_list_value(spec)
            self.node_to_value_ids[node] = new_id
            return new_id
        else:
            raise RuntimeError(
                f"Cannot create value for node {node} with spec of type {type(spec)}"
            )

    def create_null_value(self) -> int:
        new_id = len(self.values)
        self.values.append(vk_graph_schema.VkValue(vk_graph_schema.Null()))
        return new_id

    def get_or_create_scalar_value(self, scalar: _ScalarType) -> int:
        scalar_key = (type(scalar), repr(scalar))
        if scalar_key in self.const_scalar_to_value_ids:
            return self.const_scalar_to_value_ids[scalar_key]

        new_id = len(self.values)
        if isinstance(scalar, bool):
            self.values.append(vk_graph_schema.VkValue(vk_graph_schema.Bool(scalar)))
        elif isinstance(scalar, int):
            self.values.append(vk_graph_schema.VkValue(vk_graph_schema.Int(scalar)))
        elif isinstance(scalar, float):
            self.values.append(vk_graph_schema.VkValue(vk_graph_schema.Double(scalar)))

        self.const_scalar_to_value_ids[scalar_key] = new_id
        return new_id

    def create_symint_value(self) -> int:
        new_id = len(self.values)
        self.values.append(vk_graph_schema.VkValue(vk_graph_schema.SymInt(0)))
        return new_id

    def get_effective_dtype(self, dtype: torch.dtype) -> torch.dtype:
        if self.downcast_64_bit and dtype == torch.float64:
            return torch.float32
        elif self.downcast_64_bit and dtype == torch.int64:
            return torch.int32
        elif self.force_fp16 and dtype == torch.float32:
            return torch.float16
        else:
            return dtype

    def get_staging_dtype(self, dtype: torch.dtype) -> torch.dtype:
        # Since 64 bit types are not guaranteed to be supported on all GPUs,
        # the conversion between 32 bit and 64 bit types is handled on the CPU
        # side. The conversion will occur when copying the staging buffer
        # contents to/from ETensor data pointers, rather than in the shader to
        # copy between GPU buffer/image to staging buffer.
        if self.downcast_64_bit and dtype == torch.float64:
            return torch.float32
        elif self.downcast_64_bit and dtype == torch.int64:
            return torch.int32
        else:
            return dtype

    def create_tensor_value(
        self, spec: TensorSpec, constant_id: int = -1, *, persistent: bool = False
    ) -> int:
        # Negative id indicates that this tensor will have its own dedicated memory.
        mem_obj_id = -1
        if spec.mem_obj_id is not None:
            mem_obj_id = spec.mem_obj_id

        storage_type = VkStorageType.DEFAULT_STORAGE
        memory_layout = VkMemoryLayout.DEFAULT_LAYOUT
        if hasattr(spec, "etvk_node_repr"):
            # pyre-ignore[16]
            assert isinstance(spec.etvk_node_repr, TensorRepr)
            storage_type = spec.etvk_node_repr.storage_type
            memory_layout = spec.etvk_node_repr.memory_layout
        elif constant_id < 0 and len(spec.shape) > 4:
            # The default crashes. In other dim orders, a buffer can give wrong values
            order = [dim for dim in spec.dim_order if spec.shape[dim] != 1]
            if order == sorted(order):
                storage_type = VkStorageType.BUFFER

        effective_dtype = self.get_effective_dtype(spec.dtype)
        # For constant tensors, the datatype of the original tensor will have been
        # converted to the effective dtype. Otherwise, the type of the staging buffer
        # for inputs/outputs should match the original tensor dtype.
        staging_dtype = (
            effective_dtype if constant_id >= 0 else self.get_staging_dtype(spec.dtype)
        )

        datatype = get_vk_datatype(effective_dtype)
        staging_datatype = get_vk_datatype(staging_dtype)

        new_id = len(self.values)
        self.values.append(
            vk_graph_schema.VkValue(
                value=vk_graph_schema.VkTensor(
                    datatype=datatype,
                    dims=spec.shape,
                    constant_id=constant_id,
                    mem_obj_id=mem_obj_id,
                    storage_type=storage_type,
                    memory_layout=memory_layout,
                    staging_datatype=staging_datatype,
                    persistent=persistent,
                )
            )
        )
        return new_id

    def create_scalar_list_value(self, arg: List[_ScalarType]) -> int:
        new_id = len(self.values)

        if len(arg) == 0:
            self.values.append(
                vk_graph_schema.VkValue(vk_graph_schema.IntList(items=[]))
            )
            return new_id

        all_bool = True
        all_int = True
        all_float = True
        all_int_or_symint = True

        for val in arg:
            if not isinstance(val, bool):
                all_bool = False
            if not isinstance(val, int):
                all_int = False
                if not (isinstance(val, Node) and is_symint_node(val)):
                    all_int_or_symint = False
            if not isinstance(val, float):
                all_float = False

        if all_bool:
            self.values.append(
                vk_graph_schema.VkValue(
                    vk_graph_schema.BoolList(items=[bool(e) for e in arg])
                )
            )
        elif all_int:
            self.values.append(
                vk_graph_schema.VkValue(
                    vk_graph_schema.IntList(items=[int(e) for e in arg])
                )
            )
        elif all_float:
            self.values.append(
                vk_graph_schema.VkValue(
                    vk_graph_schema.DoubleList(items=[float(e) for e in arg])
                )
            )
        elif all_int_or_symint:
            return self.create_value_list_value(arg)
        else:
            raise NotImplementedError(f"Cannot add value for list {arg}")

        return new_id

    def create_value_list_value(self, arg: tuple | list) -> int:
        self.values.append(
            vk_graph_schema.VkValue(
                vk_graph_schema.ValueList(
                    items=[self.get_or_create_value_for(e) for e in arg]
                )
            )
        )
        return len(self.values) - 1

    def create_string_value(self, string: str) -> int:
        new_id = len(self.values)
        self.values.append(
            vk_graph_schema.VkValue(vk_graph_schema.String(string_val=string))
        )
        return new_id

    def get_or_create_value_for(self, arg: _Argument):
        if isinstance(arg, Node):
            # If the Node has already been processed, return the existing id.
            if arg in self.node_to_value_ids:
                return self.node_to_value_ids[arg]
            return self.create_node_value(arg)
        elif (
            isinstance(arg, NoneType)
            or isinstance(arg, torch.device)
            or isinstance(arg, torch.dtype)
            or isinstance(arg, torch.layout)
            or isinstance(arg, torch.memory_format)
        ):
            return self.create_null_value()
        elif isinstance(arg, _ScalarType):
            return self.get_or_create_scalar_value(arg)
        elif isinstance(arg, TensorSpec):
            return self.create_tensor_value(arg)
        elif isinstance(arg, list) and (
            len(arg) == 0 or any(isinstance(val, _ScalarType) for val in arg)
        ):
            # pyre-ignore[6]
            return self.create_scalar_list_value(arg)
        elif isinstance(arg, list) and isinstance(arg[0], Node):
            return self.create_value_list_value(arg)
        elif isinstance(arg, torch.fx.immutable_collections.immutable_list):
            return self.create_value_list_value(arg)
        elif isinstance(arg, str):
            return self.create_string_value(arg)
        else:
            raise RuntimeError(f"Cannot create value for arg of type {type(arg)}")

    def process_placeholder_node(self, node: Node) -> None:
        # A non-param placeholder occupies a slot in the delegate call's
        # argument list whether or not this graph goes on to use it, and
        # VulkanBackend::execute matches `args` to graph inputs positionally.
        # Dropping an unused one from input_ids desynchronises the two, and the
        # runtime then rejects the call because it was handed more arguments
        # than the graph declares inputs and outputs. That happens in practice
        # when a placeholder's only consumers are folded away by the passes
        # that run after partitioning, so the graph the partitioner tagged and
        # the graph serialized here disagree about which inputs are live.
        if is_param_node(self.program, node):
            # Params are serialized into the blob rather than passed at call
            # time, so an unused one costs nothing to skip.
            if len(node.users) > 0:
                self.create_node_value(node)
            return None
        ids = self.create_node_value(node)
        if isinstance(ids, int):
            self.input_ids.append(ids)
        else:
            self.input_ids += ids

    def process_getitem_node(self, node: Node) -> None:
        # Find ValueList id from the collection node.
        collection_node = node.all_input_nodes[0]
        list_id = self.node_to_value_ids[collection_node]

        # Extract the target Value id from ValueList.
        valuelist_id = node.args[1]
        value_id = self.values[list_id].value.items[valuelist_id]

        # Map Node to Value id.
        self.node_to_value_ids[node] = value_id

    def process_call_function_node(self, node) -> None:
        operator_call_args = []

        self.seen_ops.add(node.target)

        if hasattr(node.target, "_schema"):
            for i, schema_arg in enumerate(node.target._schema.arguments):
                if not schema_arg.kwarg_only and i < len(node.args):
                    function_arg = node.args[i]
                elif schema_arg.name in node.kwargs:
                    function_arg = node.kwargs[schema_arg.name]
                else:
                    function_arg = schema_arg.default_value

                # Create a Value for each function argument. If the argument has been
                # previously encountered, then use the existing Value id.
                operator_call_args.append(self.get_or_create_value_for(function_arg))
        else:
            for _, arg_node in enumerate(node.args):
                operator_call_args.append(self.get_or_create_value_for(arg_node))

        # Add output node
        operator_call_args.append(self.create_node_value(node))
        operator_name = node.target.__name__
        if node.target == torch.ops.aten.scalar_tensor.default:
            operator_name = "aten.scalar_tensor.default"
        self._append_operator_call(node, operator_name, operator_call_args)

    def _append_operator_call(
        self, node: Node, operator_name: str, operator_call_args: List[int]
    ) -> None:
        operator_node_id = (
            0
            if not self.delegate_mapping_builder
            else self.delegate_mapping_builder.insert_delegate_mapping_entry(node)
        )
        self.chain.append(
            vk_graph_schema.OperatorCall(
                node_id=operator_node_id,  # pyre-ignore[6]: this is going to be an int
                name=operator_name,
                args=operator_call_args,
            ),
        )

    def process_getattr_node(self, node: Node) -> None:
        self.create_node_value(node)

    def _output_nodes_in_order(self, node: Node) -> List[Tuple[Optional[int], Node]]:
        """
        The graph outputs in order, duplicates included, each paired with its
        position in the output signature.

        `node.all_input_nodes` de-duplicates, so a graph that returns the same
        value twice (`return y, y`, or `return y, y.view(...)` once a redundant
        view is removed) would serialize one output id for two outputs and fail
        the runtime's argument count check.

        The position is what distinguishes those repeats from a buffer mutation
        that happens to alias a user output: both reference the same node, so
        only the signature can say which slot is which. It is None when the
        signature does not line up with the output args, in which case the
        caller falls back to matching by name.
        """
        args = node.args[0] if len(node.args) == 1 else node.args
        if isinstance(args, Node):
            args = (args,)
        output_specs = getattr(self.program.graph_signature, "output_specs", None)
        aligned = output_specs is not None and len(output_specs) == len(args)
        out_nodes: List[Tuple[Optional[int], Node]] = []
        for idx, arg in enumerate(args):
            if isinstance(arg, Node):
                out_nodes.append((idx if aligned else None, arg))
        return out_nodes

    def _is_user_output_slot(self, idx: Optional[int]) -> Optional[bool]:
        """
        Whether the output slot at `idx` is a user output, or None if unknown.
        """
        if idx is None:
            return None
        output_specs = getattr(self.program.graph_signature, "output_specs", None)
        if output_specs is None:
            return None
        return output_specs[idx].kind == OutputKind.USER_OUTPUT

    def process_output_node(self, node: Node) -> None:
        # Names already emitted for a buffer mutation that aliases a user
        # output; see the fallback branch below.
        emitted_mutation_aliases: set[str] = set()
        for idx, out_node in self._output_nodes_in_order(node):
            if out_node not in self.node_to_value_ids:
                raise AssertionError(
                    "Cannot find input to output node in node_to_value_ids. This means "
                    "the output node is being serialized before its corresponding "
                    "internal node which is not allowed."
                )
            # Delegate-owned mutations are applied by alias or writeback. Only
            # user output slots for the same node belong in the delegate call.
            if out_node in self.buffer_mutation_inputs:
                is_user_output = self._is_user_output_slot(idx)
                if is_user_output is not None:
                    if not is_user_output:
                        continue
                else:
                    if out_node.name not in self.buffer_mutation_user_outputs:
                        continue
                    # Without the signature to separate the slots, the mutation
                    # and the user output are indistinguishable occurrences of
                    # one node, and together they get a single slot.
                    if out_node.name in emitted_mutation_aliases:
                        continue
                    emitted_mutation_aliases.add(out_node.name)
            elif out_node.op == "placeholder":
                if idx is not None:
                    output_spec = self.program.graph_signature.output_specs[idx]
                    target = (
                        output_spec.target
                        if output_spec.kind == OutputKind.BUFFER_MUTATION
                        else None
                    )
                else:
                    target = self.program.graph_signature.buffers_to_mutate.get(
                        out_node.name
                    )
                if (
                    target is not None
                    and self.program.graph_signature.inputs_to_buffers.get(
                        out_node.name
                    )
                    == target
                ):
                    continue

            self.output_ids.append(self.node_to_value_ids[out_node])

    def process_node(self, node: Node, call_node_debug_hdl: int) -> None:
        if node.op == "placeholder":
            self.process_placeholder_node(node)
        elif node.op == "call_function":
            node.meta["debug_handle"] = call_node_debug_hdl
            if node.target == operator.getitem:
                self.process_getitem_node(node)
            else:
                self.process_call_function_node(node)
        elif node.op == "get_attr":
            self.process_getattr_node(node)
        elif node.op == "output":
            self.process_output_node(node)
        else:
            raise AssertionError(f"Unsupported node op: {node.op}")

    def build_graph(self) -> vk_graph_schema.VkGraph:
        call_node_debug_hdl = 0
        for node in self.program.graph_module.graph.nodes:
            self.process_node(node, call_node_debug_hdl)
            call_node_debug_hdl += 1

        # Write back only after all operators have read the previous state.
        if not self.alias_buffer_mutations:
            for mutation, state in self.buffer_mutation_inputs.items():
                self.seen_ops.add(exir_ops.edge.aten.clone.default)
                self._append_operator_call(
                    mutation,
                    "aten.clone.default",
                    [
                        self.node_to_value_ids[mutation],
                        self.create_null_value(),
                        self.node_to_value_ids[state],
                    ],
                )

        logger.info("Operators included in this Vulkan partition: ")
        for op in self.seen_ops:
            logger.info(f"    {op.__name__}")

        return vk_graph_schema.VkGraph(
            version="0",
            chain=self.chain,
            values=self.values,
            input_ids=self.input_ids,
            output_ids=self.output_ids,
            constants=[],
            shaders=[],
        )
