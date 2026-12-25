# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import hashlib
import logging
import operator
from collections import Counter, OrderedDict
from typing import Any, cast, Mapping, Optional

import torch
from executorch.exir import memory
from executorch.exir.constant_inputs import ConstantInputs
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.dialects.edge._ops import EdgeOpOverload
from executorch.exir.operator.util import _QUANT_PRIMITIVES
from executorch.exir.passes.insert_write_back_for_buffers_pass import (
    _schema_paired_args,
)
from executorch.exir.passes.replace_aten_with_edge_pass import aten_to_edge
from executorch.exir.tensor import placeholder_constant, TensorSpec
from torch._export.utils import is_lifted_tensor_constant, is_param
from torch._guards import detect_fake_mode
from torch.export import ExportedProgram
from torch.export.exported_program import InputKind, InputSpec, TensorArgument
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils import _pytree as pytree

try:
    from torch._subclasses.fake_tensor import (  # type: ignore[attr-defined]
        set_fake_constant,
    )
except ImportError:  # TODO: delete once executorch requires torch 2.17

    def set_fake_constant(x: Any, constant: torch.Tensor) -> None:
        x.constant = constant


# Avoid propagating constants for `exir.ops.edge.aten.full.default`.
# Propagating aten.full can significantly increase compiled model size.
_DEFAULT_SKIP_TARGETS_NO_QUANT = {exir_ops.edge.aten.full.default}
_DEFAULT_SKIP_TARGETS = set(_DEFAULT_SKIP_TARGETS_NO_QUANT)

# Do not const prop quantization primitives
_QUANT_PRIMITIVES_EDGE = [aten_to_edge(op) for op in _QUANT_PRIMITIVES]
_DEFAULT_SKIP_TARGETS.update(set(_QUANT_PRIMITIVES_EDGE))


_PRIMITIVE_TYPES = (
    float,
    int,
    bool,
    str,
    torch.Tensor,
    torch.device,
    torch.dtype,
    torch.layout,
    torch.memory_format,
)


_ATTENTION_TARGETS = {
    torch.ops.aten.scaled_dot_product_attention.default,
    exir_ops.edge.aten.scaled_dot_product_attention.default,
}


def get_default_skip_targets_no_quant() -> set[EdgeOpOverload]:
    return _DEFAULT_SKIP_TARGETS_NO_QUANT


def _is_attention_without_dropout(node: torch.fx.Node) -> bool:
    return node.target in _ATTENTION_TARGETS and all(
        arg == 0
        for arg, schema_arg in _schema_paired_args(node, node.target._schema)
        if schema_arg.name == "dropout_p"
    )


def is_const(
    arg,
    exported_program: ExportedProgram,
    const_node_to_tensor: Mapping[torch.fx.Node, torch.Tensor],
) -> bool:
    if isinstance(arg, (tuple, list)):
        return all(is_const(x, exported_program, const_node_to_tensor) for x in arg)
    elif isinstance(arg, dict):
        return all(
            is_const(x, exported_program, const_node_to_tensor) for x in arg.values()
        )
    elif isinstance(arg, _PRIMITIVE_TYPES):
        return True
    elif arg is None:
        return True
    elif not isinstance(arg, torch.fx.Node):
        return False
    elif arg in const_node_to_tensor:
        return True
    return False


def get_data(
    arg,
    exported_program: ExportedProgram,
    const_node_to_tensor: Mapping[torch.fx.Node, torch.Tensor],
):
    if isinstance(arg, (tuple, list)):
        return type(arg)(
            get_data(x, exported_program, const_node_to_tensor) for x in arg
        )
    elif isinstance(arg, _PRIMITIVE_TYPES):
        return arg
    elif arg in const_node_to_tensor:
        return const_node_to_tensor[arg]
    return None


def is_constant_buffer(program: "ExportedProgram", node: torch.fx.Node) -> bool:
    """Checks if the given node is a constant buffer."""
    return ConstantInputs.of(program).is_constant_buffer(node)


def _get_buffer(
    program: ExportedProgram, inputs: ConstantInputs, node: torch.fx.Node
) -> Optional[torch.Tensor]:
    fqn = inputs.buffers.get(node.name)
    if fqn is None:
        return None
    if fqn in inputs.non_persistent_buffers:
        return program.constants[fqn]
    return program.state_dict[fqn]


def get_constant_placeholder_dict(
    exported_program: ExportedProgram,
) -> OrderedDict[torch.fx.Node, torch.Tensor]:
    """
    Returns a dictionary of placeholder node -> constant tensor.
    """
    inputs = ConstantInputs.of(exported_program)
    const_node_to_tensor: OrderedDict[torch.fx.Node, torch.Tensor] = OrderedDict()
    # Before run_decompositions, buffers_to_mutate does not list a buffer that
    # is written in place, so it looks like a constant here.
    written = _nodes_written_in_place(exported_program.graph_module)
    for node in exported_program.graph.find_nodes(op="placeholder"):
        if node in written:
            continue
        if node.name in inputs.parameters:
            const_node_to_tensor[node] = exported_program.state_dict[
                inputs.parameters[node.name]
            ]
        elif inputs.is_constant_buffer(node):
            const_node_to_tensor[node] = cast(
                torch.Tensor, _get_buffer(exported_program, inputs, node)
            )
        elif node.name in inputs.lifted_tensor_constants:
            const_node_to_tensor[node] = exported_program.constants[
                inputs.lifted_tensor_constants[node.name]
            ]
    return const_node_to_tensor


# Higher order ops whose submodule takes, in order, the operands after it.
_WRAPPER_HOPS = (
    torch.ops.higher_order.wrap_with_set_grad_enabled,
    torch.ops.higher_order.wrap_with_autocast,
)


def _storages(node: torch.fx.Node) -> set[StorageWeakRef]:
    # Only strided tensors have a storage to share. Sparse ones raise here.
    return {
        StorageWeakRef(val.untyped_storage())
        for val in pytree.tree_leaves(node.meta.get("val"))
        if isinstance(val, torch.Tensor) and val.layout == torch.strided
    }


def _hop_written_operands(
    graph_module: torch.fx.GraphModule, node: torch.fx.Node
) -> list[torch.fx.Node]:
    """
    Returns the operands of a higher order op, such as a no_grad or autocast
    region, that an in-place op inside its submodules writes.
    """
    written = []
    for i, arg in enumerate(node.args):
        if not isinstance(arg, torch.fx.Node) or arg.op != "get_attr":
            continue
        # An unlifted graph reads a parameter through a qualified name.
        submodule = operator.attrgetter(arg.target)(graph_module)
        if not isinstance(submodule, torch.fx.GraphModule):
            continue
        submodule_written = _nodes_written_in_place(submodule)
        placeholders = submodule.graph.find_nodes(op="placeholder")
        if node.target in _WRAPPER_HOPS:
            written += [
                operand
                for placeholder, operand in zip(placeholders, node.args[i + 1 :])
                if placeholder in submodule_written
                and isinstance(operand, torch.fx.Node)
            ]
        elif any(p in submodule_written for p in placeholders):
            # The operand layout is op specific, so any operand may be written.
            written += [
                leaf
                for leaf in pytree.tree_leaves(node.args)
                if isinstance(leaf, torch.fx.Node)
            ]
    return written


def _nodes_written_in_place(
    graph_module: torch.fx.GraphModule,
) -> set[torch.fx.Node]:
    """
    Returns the nodes whose value an in-place op writes, directly, through a
    view or inside a higher order op. Such a value has to stay a runtime
    tensor, not a constant.
    """
    written = set()
    for node in graph_module.graph.nodes:
        if node.op != "call_function":
            continue
        schema = getattr(node.target, "_schema", None)
        if schema is None:
            written.update(_hop_written_operands(graph_module, node))
            continue
        for arg, schema_arg in _schema_paired_args(node, schema):
            alias_info = schema_arg.alias_info
            if alias_info is not None and alias_info.is_write:
                written.update(
                    leaf
                    for leaf in pytree.tree_leaves(arg)
                    if isinstance(leaf, torch.fx.Node)
                )
    if not written:
        return written
    # Every view of a written tensor shares its storage, including views that
    # composite ops like atleast_2d or meshgrid return before decomposition.
    written_storages = set().union(*(_storages(node) for node in written))
    written.update(
        node
        for node in graph_module.graph.nodes
        if not _storages(node).isdisjoint(written_storages)
    )
    # A deserialized program does not share storage between a view and its
    # base, so a write through a view also marks the tensor the view reads.
    pending = list(written)
    while pending:
        node = pending.pop()
        if node.op != "call_function" or not node.args:
            continue
        base = node.args[0]
        is_view = node.target is operator.getitem or getattr(
            node.target, "is_view", False
        )
        if is_view and isinstance(base, torch.fx.Node) and base not in written:
            written.add(base)
            pending.append(base)
    return written


def get_propagated_const_tensor_dict(
    exported_program: ExportedProgram,
    custom_skip_targets: Optional[set[EdgeOpOverload]],
) -> OrderedDict[torch.fx.Node, torch.Tensor]:
    """
    Propagates constants and returns a dictionary of node->constant tensors.
    """
    # Initialize dict with all constant placeholders.
    const_node_to_tensor = get_constant_placeholder_dict(exported_program)

    if custom_skip_targets is not None:
        all_skip_targets = custom_skip_targets
    else:
        # Default set of targets to skip.
        all_skip_targets = _DEFAULT_SKIP_TARGETS

    written_in_place = _nodes_written_in_place(exported_program.graph_module)
    buffers = ConstantInputs.of(exported_program).buffers
    # Attention without dropout, and everything that is computed from it.
    after_attention = set()

    for node in exported_program.graph.nodes:
        input_nodes = node.all_input_nodes
        attention_without_dropout = _is_attention_without_dropout(node)
        if attention_without_dropout or after_attention.intersection(input_nodes):
            after_attention.add(node)
        if (
            node.op != "call_function"
            or node in written_in_place
            or node.target is memory.alloc
            or node.target in all_skip_targets
            # Ops with side effects (RNG draws, mutation) have to run at
            # runtime. `aten.rand` has no tensor inputs, so without this check
            # it would be folded into a single frozen draw. Attention is impure only
            # because of its dropout option.
            or (node.is_impure() and not attention_without_dropout)
            # Another method can write this buffer, so it is still read at runtime.
            or (node in after_attention and any(n.name in buffers for n in input_nodes))
        ):
            continue

        if not is_const(
            node.args,
            exported_program,
            const_node_to_tensor,
        ) or not is_const(
            node.kwargs,
            exported_program,
            const_node_to_tensor,
        ):
            continue

        args_data, kwargs_data = pytree.tree_map(
            lambda x: get_data(x, exported_program, const_node_to_tensor),
            (node.args, node.kwargs),
        )
        # Disable grad for constant propagation, otherwise the generated tensor can't be copied
        # because of the grad_fn.
        with torch.no_grad():
            # Execute the `node.target` and create a new propagated constant tensor.
            prop_constant_tensor = node.target(*args_data, **kwargs_data)

            # to_edge keeps a channels-last constant. At runtime, the same result is
            # contiguous, unless the model converts it. A 1 x 1 map has this stride in both
            # layouts, so it stays too.
            if (
                node in after_attention
                and isinstance(prop_constant_tensor, torch.Tensor)
                and prop_constant_tensor.dim() > 3
                and prop_constant_tensor.stride(1) == 1
            ):
                continue

            # ExecuTorch doesn't support zero strides, so we need to ensure the tensor is contiguous
            # if it has any zero strides from broadcasting/expansion operations.
            # contiguous() is not enough: it keeps a zero stride on a size-1 dim.
            # This clone also makes a channels-last result with a zero stride contiguous. After
            # attention, such a result is not folded, so zero strides can stay for a later view, and
            # to_edge removes them. Only contiguous results get default strides, which to_edge needs.
            if isinstance(prop_constant_tensor, torch.Tensor) and (
                prop_constant_tensor.is_contiguous()
                if node in after_attention
                else 0 in prop_constant_tensor.stride()
            ):
                prop_constant_tensor = prop_constant_tensor.clone(
                    memory_format=torch.contiguous_format
                )

            # A folded constant must be a plain tensor that does not require
            # grad. no_grad is not enough when the op returns a view of a
            # parameter or the parameter itself.
            if isinstance(prop_constant_tensor, torch.Tensor):
                prop_constant_tensor = prop_constant_tensor.detach()
        const_node_to_tensor[node] = prop_constant_tensor

    # Only tensors can be lifted into placeholders. A non-tensor value read by
    # a node outside the fold stays a runtime op, together with the non-tensor
    # values it is computed from.
    for node in reversed(list(const_node_to_tensor)):
        if not isinstance(const_node_to_tensor[node], torch.Tensor) and any(
            user not in const_node_to_tensor for user in node.users
        ):
            del const_node_to_tensor[node]

    return const_node_to_tensor


def get_first_user_input(exported_program: ExportedProgram) -> torch.fx.Node:
    """Returns the first user input node in the graph."""
    user_inputs = set(exported_program.graph_signature.user_inputs)
    first_user_input = None
    for node in exported_program.graph.nodes:
        if node.op == "placeholder" and node.name in user_inputs:
            first_user_input = node
            break
    return first_user_input


def replace_with_constant_node(
    node: torch.fx.Node,
    prop_constant_tensor: torch.Tensor,
    first_user_input: torch.fx.Node,
    fake_mode,
    exported_program: ExportedProgram,
) -> tuple[torch.fx.Node, str]:
    # Add `prop_constant_tensor` to program.state_dict.
    prefix = "_prop_tensor_constant"
    prop_constant_tensor_fqn = f"{prefix}{len(exported_program.constants)}"
    # If prop_constant_tensor_fqn already exists in the state dict, we need
    # to create a new name. Find the largest suffix of "_prop_tensor_constant",
    # and increment it by 1 to form the new name.
    # A program re-entering this pass can already carry a
    # `_prop_tensor_constant*` in state_dict from an earlier run. Emission
    # resolves placeholders against state_dict before constants, so reusing
    # such a name lets the stale entry shadow the tensor written here. Both
    # the check and the suffix scan therefore span state_dict too.
    taken = exported_program.constants.keys() | exported_program.state_dict.keys()
    if prop_constant_tensor_fqn in taken:
        suffix = 1 + max(
            (
                int(name[len(prefix) :])
                for name in taken
                if name.startswith(prefix) and name[len(prefix) :].isdigit()
            ),
            default=-1,
        )
        prop_constant_tensor_fqn = f"{prefix}{suffix}"

    exported_program.constants[prop_constant_tensor_fqn] = prop_constant_tensor

    # Insert a new placeholder node for the propagated constant tensor.
    with exported_program.graph.inserting_before(first_user_input):
        const_placeholder_node = exported_program.graph.placeholder(
            prop_constant_tensor_fqn
        )

    # Update the meta data of the new placeholder (buffer) node.
    for k, v in node.meta.items():
        const_placeholder_node.meta[k] = v
    const_placeholder_node.meta["val"] = fake_mode.from_tensor(
        prop_constant_tensor, static_shapes=True
    )
    set_fake_constant(const_placeholder_node.meta["val"], prop_constant_tensor)

    # Replace the original node with the new constant node.
    node.replace_all_uses_with(const_placeholder_node)
    exported_program.graph.erase_node(node)

    return const_placeholder_node, prop_constant_tensor_fqn


def get_fake_mode(exported_program: ExportedProgram):
    fake_mode = detect_fake_mode(
        tuple(
            node.meta["val"]
            for node in exported_program.graph.nodes
            if node.op == "placeholder"
        )
    )
    assert fake_mode is not None
    return fake_mode


def erase_constant_node(
    exported_program: ExportedProgram,
    node: torch.fx.Node,
    inputs: Optional[ConstantInputs] = None,
) -> None:
    # Remove corresponding tensor from param/constants dict.
    inputs = inputs or ConstantInputs.of(exported_program)
    if name := inputs.parameters.get(node.name, None):
        exported_program.state_dict.pop(name, None)
    elif name := inputs.lifted_tensor_constants.get(node.name, None):
        exported_program.constants.pop(name, None)
    elif name := inputs.buffers.get(node.name, None):
        exported_program.constants.pop(name, None)
        exported_program.state_dict.pop(name, None)

    # Remove from graph.
    exported_program.graph.erase_node(node)


def create_constant_nodes_and_return_specs(
    const_node_to_tensor: Mapping[torch.fx.Node, torch.Tensor],
    exported_program: ExportedProgram,
) -> dict[str, InputSpec]:
    """
    Creates constant nodes for all entries in `const_node_to_tensor` and returns a node.name -> InputSpec dict.
    """
    name_to_spec_dict: dict[str, InputSpec] = {}

    fake_mode = get_fake_mode(exported_program)
    first_user_input = get_first_user_input(exported_program)
    # Erasing nodes leaves the graph signature untouched, so read it once.
    inputs = ConstantInputs.of(exported_program)

    # Iterate over nodes in reverse order.
    for node, prop_constant_tensor in reversed(const_node_to_tensor.items()):
        if all(x in const_node_to_tensor for x in node.users):
            # All users of this constant node are also constant, so we don't need to create a new constant node.
            erase_constant_node(exported_program, node, inputs)
            continue

        if node.op == "placeholder":
            continue

        const_placeholder_node, prop_constant_tensor_fqn = replace_with_constant_node(
            node, prop_constant_tensor, first_user_input, fake_mode, exported_program
        )

        # Create input spec for lifted constant.
        name_to_spec_dict[const_placeholder_node.name] = InputSpec(
            kind=InputKind.CONSTANT_TENSOR,
            arg=TensorArgument(name=const_placeholder_node.name),
            target=prop_constant_tensor_fqn,
            persistent=True,
        )
    return name_to_spec_dict


# add _skip_dim_order to ensure the introduced correct clone node for different dim order schema
# TODO(gasoonjia): only relying on _clone_dim_order once we remove _skip_dim_order option in the EdgeCompileConfig
def _update_output_node_and_specs(
    exported_program: ExportedProgram, _skip_dim_order: bool
) -> None:
    """
    Update the output node and output specs in the exported program.
    In case a constant node is used as output, we replace it with a clone of the constant node.
    """
    # Dict [node.name -> InputSpec]
    updated_constant_placeholders = get_constant_placeholder_dict(exported_program)
    output = exported_program.graph.find_nodes(op="output")[0]
    output_nodes = cast(list[torch.fx.Node], list(output.args[0]))
    output_specs = exported_program.graph_signature.output_specs
    assert len(output_nodes) == len(output_specs)

    if exported_program.dialect != "EDGE":
        clone_op = torch.ops.aten.clone.default
    elif _skip_dim_order:
        clone_op = exir_ops.edge.aten.clone.default
    else:
        clone_op = exir_ops.edge.dim_order_ops._clone_dim_order.default

    for i in range(len(output_specs)):
        out_node = output_nodes[i]
        if out_node not in updated_constant_placeholders:
            continue

        with exported_program.graph.inserting_after(out_node):
            new_node = exported_program.graph.call_function(clone_op, (out_node,))
        assert "val" in out_node.meta
        new_node.meta["val"] = out_node.meta["val"]
        output_nodes[i] = new_node

        # Update the constant-propagated output node.
        output_specs[i].arg = TensorArgument(name=output_nodes[i].name)

    output.args = (output_nodes,)


def constant_prop_pass(
    exported_program: ExportedProgram,
    custom_skip_targets: Optional[set[EdgeOpOverload]] = None,
    _skip_dim_order: bool = True,
) -> ExportedProgram:
    """
    This pass is for constant propagation for Exported Program with lifted parameters,
    as the parameters will not be shown up as `get_attr` but as `placeholder` to the graph.
    `scaled_dot_product_attention` without dropout is folded, and so is what is computed from it.
    The attention, or an operator computed from it, stays at runtime if it reads a buffer directly,
    or if its result has 4 or more dims and `stride(1) == 1` (channels-last).
    Dropout layers and `torch.no_grad()` or `torch.autocast` blocks stop the folding.
    `run_decompositions({})` before this pass removes these blocks. In eval mode, it also removes
    the dropout layers.
    A graph output that is a constant gets a clone in front of it: an Edge clone when
    exported_program.dialect is "EDGE", and torch.ops.aten.clone.default otherwise.

    Args:
        exported_program: The ExportedProgram to perform constant propagation on.
        custom_skip_targets: Optional set of EdgeOpOverload targets to skip during constant propagation.

    Returns:
        The modified ExportedProgram with constant propagation applied.
    """
    if (
        len([node for node in exported_program.graph.nodes if node.op == "placeholder"])
        == 0
    ):
        return exported_program

    has_control_flow = [
        node
        for node in exported_program.graph.nodes
        if node.target == torch.ops.higher_order.cond
    ]
    if len(has_control_flow) > 0:
        logging.warning(
            "constant_prop_pass does not constant propagate in control flow modules"
        )

    const_node_to_tensor = get_propagated_const_tensor_dict(
        exported_program, custom_skip_targets
    )

    # Get old input specs.
    name_to_spec_dict = {
        s.arg.name: s for s in exported_program.graph_signature.input_specs
    }
    # Add the new constants to input specs dict.
    name_to_spec_dict.update(
        create_constant_nodes_and_return_specs(const_node_to_tensor, exported_program)
    )

    # Generate new input spec.
    new_input_specs = []
    for node in exported_program.graph.find_nodes(op="placeholder"):
        new_input_specs.append(name_to_spec_dict[node.name])
    exported_program.graph_signature.input_specs = new_input_specs

    _update_output_node_and_specs(exported_program, _skip_dim_order=_skip_dim_order)

    # Cleanup the graph. A higher order op that writes its operands has no
    # users, yet it has to stay. Graph.eliminate_dead_code also cleans
    # submodules without this rule, which would drop a nested region, so only
    # the top-level graph is cleaned here.
    graph_module = exported_program.graph_module
    for node in reversed(graph_module.graph.nodes):
        if (
            node.op not in ("placeholder", "output")
            and not node.users
            and not node.is_impure()
            and not _hop_written_operands(graph_module, node)
        ):
            graph_module.graph.erase_node(node)
    graph_module.recompile()

    return exported_program


# Ops that only reorder the elements of their input. Applied to a weight, they
# are what a Linear layer or an explicit `weight.t()` leaves in the graph.
_TRANSPOSE_TARGETS = {
    exir_ops.edge.aten.permute_copy.default,
    exir_ops.edge.aten.t_copy.default,
    exir_ops.edge.aten.transpose_copy.int,
}


def _storage_hash(storage: torch.UntypedStorage) -> str:
    data = torch.empty(0, dtype=torch.uint8).set_(storage)
    return hashlib.sha256(data.numpy()).hexdigest()


def _placeholder_hash(tensor: torch.Tensor) -> str:
    """Hashes the bytes the emitter stores for this constant placeholder."""
    return _storage_hash(placeholder_constant(tensor).untyped_storage())


def _fold_into_copy(
    program: ExportedProgram, folds: list[tuple[torch.fx.Node, torch.Tensor]]
) -> ExportedProgram:
    """
    Returns a copy of the program in which each (transpose, result) pair is
    replaced by a constant placeholder that holds the result. The copy has its
    own graph, signature, state_dict and constants, so the program passed in
    and every program that shares its dictionaries stay unchanged.
    """
    # A deepcopy skips the verifier, which needs meta["val"] on every node.
    # In-place edits such as strip_taps_ leave it out until to_executorch
    # re-traces the graph. The memo shares the weights and the example inputs
    # instead of copying them. A non-leaf example input cannot be deep-copied.
    shared = [*program.state_dict.values(), *program.constants.values()]
    shared.append(program.example_inputs)
    program = copy.deepcopy(program, {id(value): value for value in shared})
    nodes = {node.name: node for node in program.graph.nodes}
    first_user_input = get_first_user_input(program)
    fake_mode = get_fake_mode(program)
    new_specs: dict[str, InputSpec] = {}
    for transpose, result in folds:
        transpose = nodes[transpose.name]
        source = transpose.args[0]
        placeholder, fqn = replace_with_constant_node(
            transpose, result, first_user_input, fake_mode, program
        )
        erase_constant_node(program, source)
        new_specs[placeholder.name] = InputSpec(
            kind=InputKind.CONSTANT_TENSOR,
            arg=TensorArgument(name=placeholder.name),
            target=fqn,
            persistent=True,
        )
    new_specs.update(
        {spec.arg.name: spec for spec in program.graph_signature.input_specs}
    )
    program.graph_signature.input_specs = [
        new_specs[node.name] for node in program.graph.find_nodes(op="placeholder")
    ]
    program.graph_module.recompile()
    return program


def _split_constants(
    programs: Mapping[str, ExportedProgram],
) -> tuple[list[torch.Tensor], list[tuple[str, torch.fx.Node, torch.Tensor]]]:
    """
    Returns the constants that are not fold candidates, and the (program name,
    transpose, weight) triples whose transpose may be folded.
    """
    kept: list[torch.Tensor] = []
    candidates: list[tuple[str, torch.fx.Node, torch.Tensor]] = []
    for name, program in programs.items():
        trainable = program.graph_signature.backward_signature is not None
        written = _nodes_written_in_place(program.graph_module)
        for node, tensor in get_constant_placeholder_dict(program).items():
            users = list(node.users)
            if (
                not trainable
                # The emitter rejects a constant that is not in host memory.
                and tensor.device.type == "cpu"
                and (
                    is_param(program, node) or is_lifted_tensor_constant(program, node)
                )
                and len(users) == 1
                and users[0].target in _TRANSPOSE_TARGETS
                and users[0] not in written
                # Users without a schema include the graph output, delegate
                # calls, where PropagateDevicePass can fail on a constant
                # input, and auto_functionalized, which to_executorch turns
                # into an in-place write that _nodes_written_in_place misses.
                and all(
                    getattr(user.target, "_schema", None) is not None
                    for user in users[0].users
                )
            ):
                candidates.append((name, users[0], tensor))
            else:
                kept.append(tensor)
    return kept, candidates


def fold_constant_transposes(
    programs: Mapping[str, ExportedProgram],
    constant_methods: Optional[Mapping[str, Any]] = None,
) -> dict[str, ExportedProgram]:
    """
    Returns the programs with each transpose of a parameter or a lifted tensor
    constant replaced by a constant that holds the transposed values, so the
    transpose does not run at every inference. A program that changes is
    returned as a copy, and the programs passed in are not modified.

    A transpose is folded only when the weight has no other user, no constant
    placeholder that stays in any of the programs and no tensor that a constant
    method returns holds the same bytes, and every weight with those bytes
    folds to the same result. The emitter stores equal bytes once, so this
    keeps the program from growing in the usual case; get_attr tensors,
    mutated buffers and weights written in place are not compared. Buffers,
    training programs, graph outputs, delegate inputs and transposes that an op
    writes in place are left unchanged.
    """
    kept, candidates = _split_constants(programs)
    method_tensors = [
        t
        for t in pytree.tree_leaves(dict(constant_methods or {}))
        if isinstance(t, torch.Tensor)
    ]

    # Only tensors of the same size can have the same bytes, so a candidate
    # whose size is unique is folded without hashing anything.
    candidate_sizes = Counter(tensor.nbytes for _, _, tensor in candidates)
    kept_sizes = {t.nbytes for t in kept + method_tensors}
    kept_hashes = {
        _placeholder_hash(t)
        for t in kept
        if t.device.type == "cpu" and t.nbytes in candidate_sizes
    } | {
        # The emitter stores what a constant method returns this way.
        _storage_hash(TensorSpec.from_tensor(t, const=True).storage)
        for t in method_tensors
        if t.device.type == "cpu" and t.nbytes in candidate_sizes
    }
    accepted: list[int] = []
    same_bytes: dict[str, list[int]] = {}
    for i, (_, _, tensor) in enumerate(candidates):
        if candidate_sizes[tensor.nbytes] == 1 and tensor.nbytes not in kept_sizes:
            accepted.append(i)
        else:
            same_bytes.setdefault(_placeholder_hash(tensor), []).append(i)
    # Methods that share a weight share its transposed copy too.
    transposed: dict[tuple[Any, ...], torch.Tensor] = {}

    def result(i: int) -> torch.Tensor:
        _, transpose, tensor = candidates[i]
        key = (
            id(tensor),
            transpose.target,
            repr(transpose.args[1:]),
            repr(transpose.kwargs),
        )
        if key not in transposed:
            with torch.no_grad():
                transposed[key] = transpose.target(
                    tensor, *transpose.args[1:], **transpose.kwargs
                )
        return transposed[key]

    for source_hash, group in same_bytes.items():
        if source_hash in kept_hashes:
            continue
        if len(group) > 1 and len({_placeholder_hash(result(i)) for i in group}) > 1:
            continue
        accepted.extend(group)

    folds: dict[str, list[tuple[torch.fx.Node, torch.Tensor]]] = {}
    for i in accepted:
        name, transpose, _ = candidates[i]
        folds.setdefault(name, []).append((transpose, result(i)))
    folded = dict(programs)
    for name, program_folds in folds.items():
        folded[name] = _fold_into_copy(programs[name], program_folds)
    return folded
