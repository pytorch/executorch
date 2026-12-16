# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
from typing import Optional

import torch
from executorch.exir import ExportedProgram
from torch._export.utils import (
    _detect_fake_mode_from_gm,
    get_buffer,
    get_lifted_tensor_constant,
    get_param,
    is_buffer,
    is_lifted_tensor_constant,
    is_param,
)
from torch._subclasses.fake_tensor import (
    FakeTensor,
    FakeTensorConverter,
    FakeTensorMode,
)

try:
    from torch._subclasses.fake_tensor import (  # type: ignore[attr-defined]
        get_fake_mode,
    )
except ImportError:  # TODO: delete once executorch requires torch 2.17
    from torch._subclasses.fake_tensor import maybe_get_fake_mode

    def get_fake_mode(t: object) -> FakeTensorMode:
        mode = maybe_get_fake_mode(t)
        if mode is None:
            raise AttributeError(f"{type(t).__name__} is not a fake tensor")
        return mode


from torch.export.graph_signature import (
    ExportGraphSignature,
    InputKind,
    InputSpec,
    OutputKind,
    OutputSpec,
    TensorArgument,
)
from torch.fx import map_arg


def inherit_decomposition_provenance(
    parent: torch.fx.Node, child: torch.fx.Node
) -> None:
    """Attach the model origin to a child copied from a make_fx decomposition."""
    for key in (
        "debug_handle",
        "stack_trace",
        "nn_module_stack",
        "torch_fn",
        "from_node",
    ):
        value = parent.meta.get(key)
        if value is not None:
            child.meta[key] = copy.copy(value)
    child.meta["source_fn_stack"] = [
        *parent.meta.get("source_fn_stack", []),
        (parent.name, parent.target),
        (child.name, child.target),
    ]


def _fake_mode_from_node(node: torch.fx.Node) -> FakeTensorMode:
    """Pull the graph's FakeTensorMode off a node's meta['val'], which is a
    FakeTensor for single-output nodes and a tuple/list of them otherwise."""
    val = node.meta["val"]
    if isinstance(val, (tuple, list)):
        val = next(v for v in val if isinstance(v, FakeTensor))
    return get_fake_mode(val)


def _get_fake_tensor_mode(graph: torch.fx.Graph, data: torch.Tensor) -> torch.Tensor:
    """
    Helper function to create a fake tensor using the fake_mode from existing nodes in the graph.

    Args:
        graph: The graph to get fake_mode from
        data: The tensor data to create fake tensor for

    Returns:
        A fake tensor with the appropriate fake_mode

    Raises:
        RuntimeError: If the graph has no nodes to extract fake_mode from
    """
    nodes = list(graph.nodes)
    if not nodes:
        raise RuntimeError(
            "Cannot create fake tensor: graph has no nodes to extract fake_mode from"
        )

    return FakeTensorConverter().from_real_tensor(
        _fake_mode_from_node(nodes[0]), t=data
    )


def reserve_node_names(graph_module: torch.fx.GraphModule) -> None:
    """
    Records every node name of the top-level graph in its namespace, so that
    nodes a pass adds there later get names that are not already taken.
    """
    # TODO: Remove once torch.export records the names it gives inputs and the
    # ops it renames for them (https://github.com/pytorch/pytorch/issues/202927).
    # torch.fx has no public way to reserve a name.
    namespace = graph_module.graph._graph_namespace
    for node in graph_module.graph.nodes:
        namespace._used_names.add(node.name)


def would_alias_graph_io(node: torch.fx.Node, replacement: torch.fx.Node) -> bool:
    """Whether folding node would make its output reuse a graph input or another output."""
    output = node.graph.output_node()
    return output in node.users and (
        replacement.op == "placeholder" or output in replacement.users
    )


def is_get_attr_node(node: torch.fx.Node) -> bool:
    """
    Returns true if the given node is a get attr node for a tensor of the model
    """
    return isinstance(node, torch.fx.Node) and node.op == "get_attr"


def is_param_node(exp_prog: ExportedProgram, node: torch.fx.Node) -> bool:
    return (
        is_get_attr_node(node)
        or is_param(exp_prog, node)
        or is_buffer(exp_prog, node)
        or is_lifted_tensor_constant(exp_prog, node)
    )


def get_param_tensor(
    exp_prog: ExportedProgram, node: torch.fx.Node
) -> Optional[torch.Tensor]:
    if node is None:
        return None
    elif is_param(exp_prog, node):
        return get_param(exp_prog, node)
    elif is_buffer(exp_prog, node):
        return get_buffer(exp_prog, node)
    elif is_lifted_tensor_constant(exp_prog, node):
        return get_lifted_tensor_constant(exp_prog, node)
    elif is_get_attr_node(node):
        # This is a hack to support both lifted and unlifted graph
        try:
            return getattr(node.graph.owning_module, node.target)
        except AttributeError:
            return getattr(exp_prog.graph_module, node.target)
    raise RuntimeError(f"unsupported param type, {node.op}.")


def get_constant(ep: ExportedProgram, node: torch.fx.Node) -> Optional[torch.Tensor]:
    """Return the tensor backing a lifted constant placeholder, or None.

    Unlike get_param_tensor, non-constant nodes yield None instead of raising, and
    parameters are unwrapped to plain tensors.
    """
    if node.op != "placeholder" or not is_param_node(ep, node):
        return None
    tensor = get_param_tensor(ep, node)
    return tensor.data if isinstance(tensor, torch.nn.Parameter) else tensor


def get_input_kind(ep: ExportedProgram, node: torch.fx.Node) -> Optional[InputKind]:
    """Return the InputKind of a constant placeholder node, or None."""
    if node.op != "placeholder":
        return None

    sig = ep.graph_signature
    if node.name in sig.inputs_to_parameters:
        return InputKind.PARAMETER
    if node.name in sig.inputs_to_buffers:
        return InputKind.BUFFER
    if node.name in sig.inputs_to_lifted_tensor_constants:
        return InputKind.CONSTANT_TENSOR
    return None


def get_fqn(ep: ExportedProgram, node: torch.fx.Node) -> Optional[str]:
    """Return the fqn backing a constant placeholder, or None.

    The fqn is the key into ``ep.state_dict`` / ``ep.constants`` and the
    ``InputSpec.target`` -- the un-prefixed logical name (node ``p_a_b`` -> fqn
    ``a.b``), i.e. the inverse of export's ``c_``/``b_``/``p_`` node-name prefixing.
    """
    if node.op != "placeholder":
        return None

    sig = ep.graph_signature
    for mapping in (
        sig.inputs_to_parameters,
        sig.inputs_to_buffers,
        sig.inputs_to_lifted_tensor_constants,
    ):
        if node.name in mapping:
            return mapping[node.name]
    return None


def compute_meta_val(node: torch.fx.Node) -> object:
    """Compute ``meta['val']`` for a new or mutated call_function node by running
    its target on its inputs' fake vals under the graph's fake mode.

    Handles single-output, multi-output, and literal-only ops (e.g. ``aten.full``,
    which is faked only because it runs under the fake mode).
    """
    gm = node.graph.owning_module
    assert gm is not None, "node's graph has no owning module"
    fake_mode = _detect_fake_mode_from_gm(gm)
    assert fake_mode is not None, "graph has no fake tensor mode"
    target = node.target
    assert callable(target), f"expected a callable target, got {target}"
    args = map_arg(node.args, lambda n: n.meta["val"])
    kwargs = map_arg(node.kwargs, lambda n: n.meta["val"])
    with fake_mode:
        return target(*args, **kwargs)


def set_param_tensor(
    exp_prog: ExportedProgram, node: torch.fx.Node, data: torch.Tensor
) -> None:
    """Replace the tensor represented by a parameter-like graph node."""
    if is_param(exp_prog, node):
        target = exp_prog.graph_signature.inputs_to_parameters[node.name]
        parameter = exp_prog.state_dict[target]
        exp_prog.state_dict[target] = torch.nn.Parameter(
            data, requires_grad=parameter.requires_grad
        )
    elif is_buffer(exp_prog, node):
        target = exp_prog.graph_signature.inputs_to_buffers[node.name]
        if target in exp_prog.graph_signature.non_persistent_buffers:
            exp_prog.constants[target] = data
        else:
            exp_prog.state_dict[target] = data
    elif is_lifted_tensor_constant(exp_prog, node):
        target = exp_prog.graph_signature.inputs_to_lifted_tensor_constants[node.name]
        exp_prog.constants[target] = data
    elif is_get_attr_node(node):
        module = node.graph.owning_module
        try:
            current = getattr(module, node.target)
        except (AttributeError, TypeError):
            module = exp_prog.graph_module
            current = getattr(module, node.target)
        if isinstance(current, torch.nn.Parameter):
            data = torch.nn.Parameter(data, requires_grad=current.requires_grad)
        setattr(module, node.target, data)
    else:
        raise RuntimeError(f"unsupported param type, {node.op}.")


def _buffer_target(node_name: str) -> str:
    """Map a placeholder name to its state_dict target per the export
    convention: placeholder "b_foo" corresponds to buffer target "foo"."""
    return node_name[2:] if node_name.startswith("b_") else node_name


def _find_placeholder(graph: torch.fx.Graph, name: str) -> Optional[torch.fx.Node]:
    """Return the placeholder previously created for this requested name, if any."""
    for n in graph.nodes:
        if n.op == "placeholder" and n.meta.get("requested_name") == name:
            return n
    return None


def _create_placeholder_node(graph: torch.fx.Graph, name: str) -> torch.fx.Node:
    """Create a placeholder at the current insertion point.

    torch.fx may rename the node (invalid identifier or collision); the target,
    state_dict key and graph signature must follow the assigned name, so the
    target is set to node.name and the requested name is kept in node.meta.
    """
    node = graph.create_node(op="placeholder", name=name, target=name)
    node.target = node.name
    node.meta["requested_name"] = name
    return node


def create_constant_placeholder(
    exp_program: ExportedProgram,
    graph: torch.fx.Graph,
    name: str,
    kind: InputKind,
    data: torch.Tensor,
    persistent_buffer: Optional[bool] = None,
) -> torch.fx.Node:
    """
    Creates and returns a constant placeholder node, meaning that it is of type parameter, buffer,
    or lifted constant tensor. graph.inserting_before/after() should be used before the call to
    decide where to insert the node, at an insertion point before the first input node.
    """

    # Multiple pattern replacements may request the same shared weight; return
    # the existing node to avoid duplicate parameter names on recompile. A
    # mutable buffer of the same name is not a constant and cannot be shared.
    existing = _find_placeholder(graph, name)
    if existing is not None:
        if existing.name in exp_program.graph_signature.buffers_to_mutate:
            raise RuntimeError(
                f"Placeholder '{name}' already exists as a mutable buffer"
            )
        return existing

    fake_tensor = _get_fake_tensor_mode(graph, data)

    node = _create_placeholder_node(graph, name)
    target = node.name
    node.meta["val"] = fake_tensor

    # Add data to state_dict/ constants
    match kind:
        case InputKind.PARAMETER:
            exp_program.state_dict[target] = torch.nn.Parameter(
                data, requires_grad=False
            )
        case InputKind.BUFFER:
            if persistent_buffer is None:
                raise RuntimeError(
                    "Must set persistent_buffer when creating a new buffer."
                )
            elif persistent_buffer:
                exp_program.state_dict[target] = data
            else:
                exp_program.constants[target] = data
        case InputKind.CONSTANT_TENSOR:
            exp_program.constants[target] = data
        case _:
            raise RuntimeError("Can only create constant input nodes.")

    # Add tensor to graph_signature in the same order as nodes in the graph
    node_names = [n.name for n in graph.nodes if n.op == "placeholder"]
    node_index = node_names.index(node.name)

    input_specs = exp_program.graph_signature.input_specs
    user_input_indices = [
        i for i, spec in enumerate(input_specs) if spec.kind == InputKind.USER_INPUT
    ]
    if not all(
        (user_input_index >= node_index for user_input_index in user_input_indices)
    ):
        raise RuntimeError(
            f"Failed to insert {name}; Const placeholder nodes must be inserted before user input nodes in the graph."
        )

    arg_spec = TensorArgument(node.name)
    input_spec = InputSpec(kind, arg_spec, target, persistent_buffer)
    input_specs.insert(node_index, input_spec)

    new_graph_signature = ExportGraphSignature(
        input_specs, exp_program.graph_signature.output_specs
    )
    exp_program._graph_signature = new_graph_signature

    return node


# The node-name prefix export gives each lifted input kind. Mirroring it keeps
# add_constant's placeholders indistinguishable from export's own and makes
# node-name uniqueness imply fqn uniqueness (fqn == node name minus prefix).
_INPUT_KIND_PREFIX: dict[InputKind, str] = {
    InputKind.PARAMETER: "p_",
    InputKind.BUFFER: "b_",
    InputKind.CONSTANT_TENSOR: "c_",
}


def add_constant(
    ep: ExportedProgram,
    name: str,
    tensor: torch.Tensor,
    before_node: torch.fx.Node,
    kind: InputKind,
) -> torch.fx.Node:
    """Add a new constant placeholder, placed ahead of the user inputs.

    Unlike create_constant_placeholder, the caller does not pick the insertion
    point and every call mints a fresh constant (no sharing by name).

    ``name`` must be a logical (unprefixed) base -- add_constant owns the
    prefixing. The node name is the export-style ``<prefix><fqn>`` (``c_``
    constant, ``b_`` buffer, ``p_`` parameter) and the fqn is that node name with
    the prefix stripped. The fqn is ``name``, suffixed if needed so that it backs
    nothing yet and no placeholder already has its node name: export renames
    placeholders without registering the names with fx, so fx's node-name
    uniquification alone can hand out an existing one. The assert guards a clash
    that would otherwise surface later as a KeyError in constant_prop's
    get_lifted_tensor_constant.

    ``before_node`` supplies the fake mode for the new placeholder's meta['val'].
    """
    graph = ep.graph_module.graph
    placeholders = graph.find_nodes(op="placeholder")

    # Placeholder order and input_specs order must stay in lockstep, with
    # constants ahead of user inputs (create_constant_placeholder enforces this).
    user_inputs = {
        spec.arg.name
        for spec in ep.graph_signature.input_specs
        if spec.kind == InputKind.USER_INPUT and hasattr(spec.arg, "name")
    }
    insert_at = len(ep.graph_signature.input_specs)
    anchor = None
    for index, candidate in enumerate(placeholders):
        if candidate.name in user_inputs:
            anchor = candidate
            insert_at = index
            break

    assert (
        kind in _INPUT_KIND_PREFIX
    ), f"add_constant supports {set(_INPUT_KIND_PREFIX)}, got {kind}"
    prefix = _INPUT_KIND_PREFIX[kind]
    assert not name.startswith(
        prefix
    ), f"add_constant expects a logical (unprefixed) name for {kind}, got {name!r}"

    taken = {
        *ep.constants,
        *ep.state_dict,
        *(p.name[len(prefix) :] for p in placeholders if p.name.startswith(prefix)),
    }
    fqn = name
    suffix = 0
    while fqn in taken:
        suffix += 1
        fqn = f"{name}_{suffix}"

    if anchor is not None:
        position = graph.inserting_before(anchor)
    elif placeholders:
        position = graph.inserting_after(placeholders[-1])
    else:
        position = graph.inserting_before(next(iter(graph.nodes)))
    with position:
        placeholder = graph.placeholder(prefix + fqn)
        placeholder.target = placeholder.name
        fake_mode = _fake_mode_from_node(before_node)
        placeholder.meta["val"] = fake_mode.from_tensor(tensor, static_shapes=True)

    fqn = placeholder.name[len(prefix) :]
    assert (
        fqn not in ep.constants and fqn not in ep.state_dict
    ), f"add_constant: fqn {fqn!r} already backed; prefix invariant violated"

    input_specs = list(ep.graph_signature.input_specs)
    input_specs.insert(
        insert_at,
        InputSpec(
            kind=kind,
            arg=TensorArgument(name=placeholder.name),
            target=fqn,
            persistent=True,
        ),
    )
    ep._graph_signature = ExportGraphSignature(
        input_specs=input_specs,
        output_specs=list(ep.graph_signature.output_specs),
    )

    match kind:
        case InputKind.PARAMETER:
            ep.state_dict[fqn] = torch.nn.Parameter(tensor, requires_grad=False)
        case InputKind.BUFFER:
            ep.state_dict[fqn] = tensor
        case _:
            ep.constants[fqn] = tensor

    return placeholder


def delete_constant_placeholder(exp_program: ExportedProgram, node: torch.fx.Node):
    """
    Deletes a node of type parameter, buffer, or lifted constant tensor and its related
    graph signature and state_dict/constant entries. The node may not have any users.
    """
    if not len(node.users) == 0:
        raise RuntimeError(
            f"Cannot delete input node {node.name} since it has users in the graph."
        )

    # Find the state_dict/ constants entry holding the tensor
    if node.name in exp_program.graph_signature.inputs_to_parameters:
        target = exp_program.graph_signature.inputs_to_parameters[node.name]
        tensors = exp_program.state_dict

    elif node.name in exp_program.graph_signature.inputs_to_buffers:
        target = exp_program.graph_signature.inputs_to_buffers[node.name]

        if target in exp_program.graph_signature.non_persistent_buffers:
            tensors = exp_program.constants
        else:
            tensors = exp_program.state_dict

    elif node.name in exp_program.graph_signature.inputs_to_lifted_tensor_constants:
        target = exp_program.graph_signature.inputs_to_lifted_tensor_constants[
            node.name
        ]
        tensors = exp_program.constants
    else:
        raise RuntimeError(
            f"Cannot delete input node {node.name} since it is not a parameter, a buffer, nor a lifted tensor constant."
        )

    # Edit the spec list in place: ExportedProgramPassManager runs passes on a
    # shallow copy of the program, which would not see a replaced signature.
    input_specs = exp_program.graph_signature.input_specs
    input_specs[:] = [spec for spec in input_specs if spec.arg.name != node.name]

    # Copies made by duplicate_constant_node keep the original target, so keep
    # the tensor while another placeholder still refers to it.
    if all(spec.target != target for spec in input_specs):
        del tensors[target]

    # Remove node from graph
    node.graph.erase_node(node)


def _validate_graph_signature(exp_program: ExportedProgram):
    """
    Validates that the graph signature is up to date with the graph.
    """
    placeholders = [n for n in exp_program.graph.nodes if n.op == "placeholder"]
    if len(placeholders) != len(exp_program.graph_signature.input_specs):
        raise RuntimeError(
            f"Graph has {len(placeholders)} placeholder nodes but signature has "
            f"{len(exp_program.graph_signature.input_specs)} input specs"
        )
    for node, input_spec in zip(placeholders, exp_program.graph_signature.input_specs):
        if node.name != input_spec.arg.name:
            raise RuntimeError(
                f"Input node {node.name} does not match input spec {input_spec.arg.name}"
            )
    outputs = exp_program.graph.output_node().args[0]
    if len(outputs) != len(exp_program.graph_signature.output_specs):
        raise RuntimeError(
            f"Graph has {len(outputs)} output nodes but signature has "
            f"{len(exp_program.graph_signature.output_specs)} output specs"
        )
    for node, output_spec in zip(outputs, exp_program.graph_signature.output_specs):
        if node.name != output_spec.arg.name:
            raise RuntimeError(
                f"Output node {node.name} does not match output spec {output_spec.arg.name}"
            )


def _spec_to_node(
    exp_program: ExportedProgram, spec: InputSpec | OutputSpec
) -> torch.fx.Node:
    """
    Converts an InputSpec or OutputSpec to its corresponding node in the graph.
    """
    # Extract the argument name from the spec
    if hasattr(spec, "arg") and hasattr(spec.arg, "name"):
        arg_name = spec.arg.name
    else:
        raise RuntimeError(f"Invalid spec format: {spec}")

    # Find the corresponding node in the graph
    for node in exp_program.graph.nodes:
        if node.name == arg_name:
            return node

    raise RuntimeError(f"Could not find node with name '{arg_name}' in the graph")


def create_mutable_buffer(
    exp_program: ExportedProgram,
    name: str,
    data: torch.Tensor,
) -> torch.fx.Node:
    """
    Creates and returns a mutable buffer placeholder node. This is similar to
    create_constant_placeholder but specifically for creating mutable buffers that
    can be modified during execution.

    The difference between this and create_constant_placeholder is that this doesn't
    expect user to set the correct position for the placeholder node to be inserted,
    it finds the correct position automatically.

    It also updates the graph outputs to include the mutable buffer.

    Args:
        exp_program: The exported program to modify
        name: The name for the new buffer node (should start with "b_" prefix by convention)
        data: The initial tensor data for the buffer

    Returns:
        The created placeholder node to be used in the graph
    """
    # Input validation
    if not name or not name.strip():
        raise ValueError("Buffer name cannot be empty")

    if not isinstance(data, torch.Tensor):
        raise ValueError("Data must be a torch.Tensor")

    target = _buffer_target(name)

    # Check if target already exists
    if target in exp_program.state_dict:
        raise RuntimeError(f"Buffer target '{target}' already exists in state_dict")

    _validate_graph_signature(exp_program)

    persistent_buffer = True

    graph = exp_program.graph_module.graph

    # Unlike create_constant_placeholder, a mutable buffer cannot be silently
    # shared, so a repeated request is an error rather than a dedup hit.
    if _find_placeholder(graph, name) is not None:
        raise RuntimeError(f"Placeholder for '{name}' already exists in the graph")

    # Create fake tensor using helper function
    fake_tensor = _get_fake_tensor_mode(graph, data)

    # Signature ordering is as follows:
    # Inputs = [*parameters_buffers_constant_tensors, *flattened_user_inputs]
    #                       ^^^^^^^
    #                       insert here (at the end of buffers)
    # Outputs = [*mutated_inputs, *flattened_user_outputs]
    #            ^^^^^^^^^^^^^^^
    #            insert here (at the end of mutated inputs)

    # Inputs
    # Find const or user input node if any, and insert before it
    node_index = 0
    node = None

    input_specs = exp_program.graph_signature.input_specs
    if len(input_specs) == 0 or all(
        spec.kind not in [InputKind.CONSTANT_TENSOR, InputKind.USER_INPUT]
        for spec in input_specs
    ):
        # No const or user input nodes
        node_index = len(input_specs)
        node = _create_placeholder_node(graph, name)
    else:
        # Find the first constant or user input node
        for i, spec in enumerate(input_specs):
            if spec.kind in [InputKind.CONSTANT_TENSOR, InputKind.USER_INPUT]:
                node_index = i
                with graph.inserting_before(_spec_to_node(exp_program, spec)):
                    node = _create_placeholder_node(graph, name)
                break

    assert node is not None, "node should be created at this point"

    # If fx renamed the node, the caller's name is stale; re-apply the target
    # convention to the assigned name.
    if node.name != name:
        target = _buffer_target(node.name)
        if target in exp_program.state_dict:
            graph.erase_node(node)
            raise RuntimeError(f"Buffer target '{target}' already exists in state_dict")
    exp_program.state_dict[target] = data

    node.meta["val"] = fake_tensor
    buffer_input_spec = InputSpec(
        InputKind.BUFFER, TensorArgument(node.name), target, persistent_buffer
    )
    input_specs.insert(node_index, buffer_input_spec)

    # Outputs
    # Create output spec for the mutable buffer, and insert it at the beginning of output specs
    user_output_indices = [
        i
        for i, spec in enumerate(exp_program.graph_signature.output_specs)
        if spec.kind == OutputKind.USER_OUTPUT
    ]

    output_index = user_output_indices[0] if user_output_indices else 0

    output_specs = exp_program.graph_signature.output_specs
    mutation_output_spec = OutputSpec(
        OutputKind.BUFFER_MUTATION, TensorArgument(node.name), target
    )
    output_specs.insert(output_index, mutation_output_spec)

    # Update the outputs to include the mutable buffer
    output_node = graph.output_node()
    args = list(output_node.args[0])
    args.insert(output_index, node)
    output_node.args = (args,)

    # Update graph signature in the exported program
    new_graph_signature = ExportGraphSignature(input_specs, output_specs)
    exp_program._graph_signature = new_graph_signature

    return node
