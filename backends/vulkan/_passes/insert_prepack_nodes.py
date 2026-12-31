# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

from copy import deepcopy

from executorch.backends.vulkan.op_registry import handles_own_prepacking
from executorch.backends.vulkan.utils import is_mutable_buffer_node, is_param_node

from executorch.exir._program_utils import _get_updated_graph_signature
from executorch.exir.dialects._ops import ops as exir_ops

from torch.export import ExportedProgram


def insert_prepack_nodes(program: ExportedProgram) -> ExportedProgram:  # noqa: C901
    """
    Insert `et_vk.prepack` nodes for constant tensors in the graph. The prepack operator
    is responsible for transferring the tensor data, which is serialized with the model,
    to a GPU tensor object during the prepacking stage of model execution.

    Some operators are performance sensitive and will prefer to handle prepacking within
    the operator. For these ops, the constant tensor data will be passed directly as an
    argument into the operator implementation.
    """

    for node in program.graph_module.graph.nodes:
        # Prepacking is only needed for constant tensors. Only nodes corresponding to
        # constant tensors will proceed beyond this point.
        if not is_param_node(program, node):
            continue

        # Mark that this node is going to be represented as a TensorRef type in the
        # Vulkan compute graph. This annotation is used in later graph passes.
        node.meta["etvk_tensorref"] = True

        # Get the list of node users that need a prepack node inserted. This
        # includes ops that don't handle their own prepacking, as well as ops
        # that do handle their own prepacking but use this constant tensor as
        # the primary input (since the op expects the primary input to be a GPU
        # tensor, not a TensorRef).
        nodes_to_replace_input = []
        for user in node.users:
            if user.op != "call_function":
                # The runtime cannot return a constant. States and constants that a
                # quantized op packs or pads stay as they are
                if not (
                    "etvk_packed" in node.meta
                    or is_mutable_buffer_node(node, program)
                    or node.name in program.graph_signature.buffers_to_mutate
                ):
                    nodes_to_replace_input.append(user)
                continue

            if not handles_own_prepacking(user.target):
                nodes_to_replace_input.append(user)
                continue

            # Most prepacking ops have the primary input at arg 0, but
            # embedding is embedding(weight, indices, ...) where the
            # primary input (indices) is at arg 1.
            # For embedding_q4gsw, args are (weight, weight_scales, group_size,
            # indices) so the primary input (indices) is at arg 3.
            primary_arg_idx = 0
            if user.target == exir_ops.edge.aten.embedding.default:
                primary_arg_idx = 1
            elif user.target == exir_ops.edge.et_vk.embedding_q4gsw.default:
                primary_arg_idx = 3

            if node in user.args and user.args.index(node) == primary_arg_idx:
                nodes_to_replace_input.append(user)
            elif is_mutable_buffer_node(node, program):
                # An operator's private prepack would miss subsequent updates.
                raise ValueError(
                    f"Vulkan cannot prepack mutable buffer {node.name} as a "
                    f"constant for {user.target}"
                )

        if len(nodes_to_replace_input) == 0:
            continue

        replace_all_uses = len(nodes_to_replace_input) == len(node.users)

        with program.graph_module.graph.inserting_after(node):
            prepack_node = program.graph_module.graph.create_node(
                "call_function",
                exir_ops.edge.et_vk.prepack.default,
                (node,),
            )
            # This pass assumes that the SpecPropPass() has already been applied
            assert "spec" in node.meta
            # Mutable buffers will not be marked as constant, but it might as well be
            # for the purposes of memory planning. Mark it as a constant tensor so that
            # it is handled correctly by the memory planning pass.
            if not node.meta["spec"].const:
                assert is_param_node(program, node)
                node.meta["spec"].const = True
            # Validate that the original node is marked as a constant. Constant tensors
            # do not participate in memory planning.
            assert node.meta["spec"].const
            prepack_node.meta["val"] = node.meta["val"]
            prepack_node.meta["spec"] = deepcopy(node.meta["spec"])
            # Set the mem_obj_id to -1 to indicate that this node requires a dedicated
            # memory object.
            prepack_node.meta["spec"].mem_obj_id = -1
            if replace_all_uses:
                node.replace_all_uses_with(
                    prepack_node,
                    lambda x, y=prepack_node: x != y,
                )
            else:
                for user_node in nodes_to_replace_input:
                    user_node.replace_input_with(node, prepack_node)

    program.graph.eliminate_dead_code()
    program._graph_signature = _get_updated_graph_signature(
        program.graph_signature, program.graph_module
    )
    return program
