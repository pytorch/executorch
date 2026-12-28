# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
from collections.abc import Mapping
from typing import Sequence, Set, Type

import torch._export.utils
import torch.fx
from executorch.backends.arm._passes.arm_pass import ArmPass
from executorch.backends.arm._passes.arm_pass_utils import (
    create_constant_placeholder_from_node,
    get_constant_placeholder_kind,
    get_first_fake_tensor,
    get_param_tensor,
    is_mutable_buffer,
    is_persistent_buffer,
)
from executorch.backends.arm._passes.fuse_equal_placeholders_pass import (
    FuseEqualPlaceholdersPass,
)
from executorch.backends.arm._passes.match_arg_dtype_pass import MatchArgDtypePass
from executorch.backends.arm.tosa.dialect.shape import meta_has_shape_mark
from executorch.backends.arm.tosa.mapping import TosaSpecialDtype
from executorch.backends.transforms.utils import delete_constant_placeholder
from executorch.exir import ExportedProgram
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportPass, PassResult
from torch.export.graph_signature import ExportGraphSignature, InputKind

logger = logging.getLogger(__name__)


class FuseConstantArgsPass(ArmPass):
    """Fuses ops with only placeholder parameters into one placeholder parameter
    node with the op pre-calulcated on its data.

    Original:
        state_dict = {x_tensor_name : data}
        def f():
            return x.view(...)

    After pass:
        state_dict = {x_tensor_name_fused_const : data.view(...)}
        def f():
            return x

    """

    _passes_required_after: Set[Type[ExportPass]] = {MatchArgDtypePass}

    def __init__(self, exported_program: ExportedProgram, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.exported_program = exported_program

    def _delete_placeholder_input(self, node: torch.fx.Node) -> None:
        if len(node.users) != 0:
            raise RuntimeError(
                f"Cannot delete input node {node.name} since it has users in the graph."
            )

        input_specs = [
            spec
            for spec in self.exported_program.graph_signature.input_specs
            if spec.arg.name != node.name
        ]
        self.exported_program._graph_signature = ExportGraphSignature(
            input_specs, self.exported_program.graph_signature.output_specs
        )
        node.graph.erase_node(node)

    def _delete_constant_placeholder(self, node: torch.fx.Node) -> None:
        graph_signature = self.exported_program.graph_signature
        if node.name in graph_signature.inputs_to_parameters:
            target = graph_signature.inputs_to_parameters[node.name]
            if target not in self.exported_program.state_dict:
                # Tied parameters can share a state_dict entry across placeholders;
                # another dead placeholder may have already removed the tensor, so
                # only remove this placeholder from the graph signature.
                self._delete_placeholder_input(node)
                return

        delete_constant_placeholder(self.exported_program, node)

    @staticmethod
    def _is_tosa_dialect_op(target) -> bool:
        target_str = str(target)
        return (
            "executorch.exir.dialects.backend._ops.tosa." in target_str
            or "<EdgeOpOverload: tosa." in target_str
        )

    @staticmethod
    def _has_real_tosa_dialect_impl(target) -> bool:
        schema = getattr(target, "_schema", None)
        op_name = getattr(schema, "name", None)
        if op_name is None:
            return False

        try:
            return torch._C._dispatch_has_kernel_for_dispatch_key(
                op_name, "CompositeExplicitAutograd"
            )
        except RuntimeError:
            return False

    @staticmethod
    def _arg_contains_symbolic_shape(arg) -> bool:
        if isinstance(arg, torch.fx.Node):
            if meta_has_shape_mark(arg.meta):
                return True
            return FuseConstantArgsPass._arg_contains_symbolic_shape(
                arg.meta.get("val")
            )
        if isinstance(arg, torch.SymInt):
            return True
        if isinstance(arg, Mapping):
            return any(
                FuseConstantArgsPass._arg_contains_symbolic_shape(k)
                or FuseConstantArgsPass._arg_contains_symbolic_shape(v)
                for k, v in arg.items()
            )
        if isinstance(arg, Sequence) and not isinstance(arg, (str, bytes)):
            return any(
                FuseConstantArgsPass._arg_contains_symbolic_shape(v) for v in arg
            )
        return False

    def _propagate_special_dtype(self, from_nodes, to_node, data):
        """Propagate special dtype meta if it exists."""
        special_dtypes = set()
        for input_node in from_nodes:
            special_type = input_node.meta.get(TosaSpecialDtype.meta_key(), None)
            if special_type and special_type != TosaSpecialDtype.SHAPE:
                special_dtypes.add(special_type)
        if len(special_dtypes) > 1:
            logger.warning(
                "Propagating mixed special dtypes is not implemented, skipping."
            )
        elif len(special_dtypes) == 1:
            special_dtype = list(special_dtypes)[0]
            # Make sure data is still within special dtype range.
            if data.abs().max() <= special_dtype.max():
                to_node.meta[TosaSpecialDtype.meta_key()] = special_dtype

    def _fuse_nodes(self, node, widening_casts) -> bool:
        """Takes a node with only parameter inputs and replaces it with one
        constant tensor node with the operations already carried out on the
        data.
        """

        if node.meta.get(TosaSpecialDtype.meta_key(), None) == TosaSpecialDtype.SHAPE:
            # Skip fusing if special dtype is SHAPE
            return False

        input_nodes = list(node.all_input_nodes)
        qparams = node.meta.get("input_qparams", None)

        def resolve_arg(arg, arg_index=None):
            qparam = (
                qparams.get(arg_index) if qparams and arg_index is not None else None
            )
            if isinstance(arg, torch.fx.Node) and arg in input_nodes:
                t = get_param_tensor(
                    self.exported_program, widening_casts.get(arg, arg)
                )
                if arg in widening_casts:
                    t = arg.target(t, *arg.args[1:], **arg.kwargs)
                if qparam is not None:
                    t = qparam.dequantize_value(t)
                return t
            if isinstance(arg, tuple):
                return tuple(resolve_arg(x, arg_index) for x in arg)
            if isinstance(arg, list):
                return [resolve_arg(x, arg_index) for x in arg]
            return arg

        new_args = tuple(
            resolve_arg(arg, arg_index) for arg_index, arg in enumerate(node.args)
        )
        new_kwargs = {k: resolve_arg(v) for k, v in node.kwargs.items()}

        data = node.target(*new_args, **new_kwargs)

        # Only fuse if the tensor does not get bigger.
        if data.numel() > get_first_fake_tensor(node).numel():
            return False

        if "output_qparams" in node.meta and len(node.meta["output_qparams"]) > 0:
            q_params = node.meta["output_qparams"][0]
            data = q_params.quantize_value(data)

        insert_pos = widening_casts.get(input_nodes[0], input_nodes[0])

        # Make new node the same kind as the first constant input
        input_kind = get_constant_placeholder_kind(self.exported_program, insert_pos)
        persistent_buffer = is_persistent_buffer(self.exported_program, insert_pos)

        # Create new node
        with node.graph.inserting_before(insert_pos):
            const_node = create_constant_placeholder_from_node(
                exp_program=self.exported_program,
                graph=node.graph,
                kind=input_kind,
                name=node.name + "_fused_const",
                data=data,
                persistent_buffer=persistent_buffer,
                from_node=node,
            )

        self._propagate_special_dtype(input_nodes, const_node, data)

        node.replace_all_uses_with(const_node)

        return True

    def maybe_delete(self, input_nodes_to_maybe_delete):
        for input_node in input_nodes_to_maybe_delete:
            if input_node.meta.get("is_input", False):
                # Never delete submodule inputs, they need to match the parameters from the outer module.
                continue
            if len(input_node.users) == 0:
                self._delete_constant_placeholder(input_node)

    @staticmethod
    def _log_summary(fused: int) -> None:
        if fused:
            logger.debug("FuseConstantArgsPass: fused %d constant operator(s).", fused)

    @staticmethod
    def _is_widening_float_cast(node: torch.fx.Node) -> bool:
        if (
            node.target != exir_ops.edge.dim_order_ops._to_dim_order_copy.default
            or node.meta.get("input_qparams")
            or node.meta.get("output_qparams")
        ):
            return False
        src = get_first_fake_tensor(node.all_input_nodes[0]).dtype
        dst = get_first_fake_tensor(node).dtype
        return (
            src.is_floating_point
            and dst.is_floating_point
            and src.itemsize < dst.itemsize
        )

    def _can_fuse(self, node: torch.fx.Node) -> bool:
        if node.op != "call_function":
            return False
        if node.target == exir_ops.backend.tosa.RESCALE.default:
            # Leave fusing of RESCALES to the compiler.
            return False
        if self._is_tosa_dialect_op(
            node.target
        ) and not self._has_real_tosa_dialect_impl(node.target):
            return False
        return not self._arg_contains_symbolic_shape((node.args, node.kwargs))

    def call(self, graph_module):
        modified = False
        fused = 0
        widening_casts: dict[torch.fx.Node, torch.fx.Node] = {}
        input_nodes_to_maybe_delete = set()
        for node in graph_module.graph.nodes:
            if not self._can_fuse(node):
                continue

            operands = node.all_input_nodes
            input_nodes = [widening_casts.get(arg, arg) for arg in operands]
            if len(input_nodes) == 0:
                continue
            # A mutable buffer is streaming state, not a constant: folding it
            # would freeze its initial value, and deleting its now-unused
            # placeholder would strand its BUFFER_MUTATION output.
            input_nodes_constant = (
                (
                    torch._export.utils.is_param(self.exported_program, input_node)
                    or torch._export.utils.is_lifted_tensor_constant(
                        self.exported_program, input_node
                    )
                    or torch._export.utils.is_buffer(self.exported_program, input_node)
                )
                and not is_mutable_buffer(self.exported_program, input_node)
                for input_node in input_nodes
            )
            if not all(input_nodes_constant):
                continue
            # Keep constants compact, but evaluate the cast if its consumer
            # can be folded entirely at compile time.
            if operands[0] not in widening_casts and self._is_widening_float_cast(node):
                widening_casts[node] = operands[0]
                continue
            if (
                node.target == exir_ops.edge.aten.slice_copy.Tensor
                and operands[0] in widening_casts
            ):
                # Keep slices of widened weights in their original precision.
                continue
            try:
                did_fuse = self._fuse_nodes(node, widening_casts)
                if did_fuse:
                    modified |= did_fuse
                    fused += 1
                    input_nodes_to_maybe_delete.update(input_nodes)
            except Exception as e:
                logger.warning(
                    f"\nFailed to fuse constant op {node.name} due to exception:\n{str(e)}"
                )

        if modified:
            graph_module.graph.eliminate_dead_code()
            self.maybe_delete(input_nodes_to_maybe_delete)
            graph_module = super().call(graph_module).graph_module

        self._log_summary(fused)

        return PassResult(graph_module, modified)


class ComputeConstantOpsAOTPass(ArmPass):
    """Evaluates call_functions that produce constant tensor outputs and
    replaces them with placeholders.

    Original:
        state_dict = {}
        def f():
            return torch.arange(0,10)
    After pass:
        state_dict = {node_name_pre_computed : torch.arange(0,10)}
        def f(node_name_pre_computed):
            return node_name_pre_computed

    """

    _passes_required_after: Set[Type[ExportPass]] = {
        FuseEqualPlaceholdersPass,
        FuseConstantArgsPass,
    }

    targeted_ops = [
        exir_ops.edge.aten.full.default,
        exir_ops.edge.aten.arange.start_step,
        exir_ops.edge.aten.eye.default,
        exir_ops.edge.aten.linspace.default,
        torch.ops.aten.scalar_tensor.default,
    ]

    def __init__(self, exported_program: ExportedProgram, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.exported_program = exported_program

    def compute_node_aot(self, node: torch.fx.Node) -> bool:
        """Takes a node with only parameter inputs and replaces it with one
        constant tensor node with the operations already carried out on the
        data.
        """

        # Create data from args
        output_qparams = node.meta.get("output_qparams", None)
        if output_qparams:
            # If we have output_qparams, compute data in fp and quantize
            data = node.target(  #  type: ignore
                *node.args, **{**node.kwargs, "dtype": torch.float32}
            )
            output_qparams = output_qparams[0]
            data = output_qparams.quantize_value(data)
        else:
            # If we don't have output_qparams, compute data using kwarg-specified dtype
            data = node.target(*node.args, **node.kwargs)  #  type: ignore

        # Create new node
        insert_pos = list(node.graph.nodes)[0]
        input_kind = InputKind.BUFFER
        persistent_buffer = True

        with node.graph.inserting_before(insert_pos):
            const_node = create_constant_placeholder_from_node(
                exp_program=self.exported_program,
                graph=node.graph,
                kind=input_kind,
                name=node.name + "_pre_computed",
                data=data,
                persistent_buffer=persistent_buffer,
                from_node=node,
            )
        node.replace_all_uses_with(const_node)

        return True

    def call(self, graph_module):
        modified = False
        for node in graph_module.graph.nodes:
            if node.op != "call_function":
                continue
            if node.target not in self.targeted_ops:
                continue
            try:
                modified |= self.compute_node_aot(node)
            except Exception as e:
                logger.warning(
                    f"\nFailed to pre-compute op {node.name} due to exception:\n{str(e)}"
                )

        if modified:
            graph_module.graph.eliminate_dead_code()
            graph_module.recompile()
            graph_module = super().call(graph_module).graph_module

        return PassResult(graph_module, modified)
