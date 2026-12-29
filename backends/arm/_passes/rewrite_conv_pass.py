# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import itertools
from functools import partial
from typing import Any, cast, Set, Type

import torch
from executorch.backends.arm._passes import ArmPass
from executorch.backends.arm._passes.arm_pass_utils import (
    create_constant_placeholder_from_node,
    create_node,
    expand_around_channel,
    get_constant_placeholder_kind,
    get_first_fake_tensor,
    get_param_tensor,
    is_mutable_buffer,
    is_param_node,
    is_persistent_buffer,
    permute_fake_tensor_metadata,
)
from executorch.backends.arm._passes.fold_qdq_with_annotated_qparams_pass import (
    get_input_qparams,
    get_output_qparams,
)
from executorch.backends.arm._passes.symbolic_value_range import (
    evaluate_symbolic_expr_values,
)
from executorch.backends.arm._passes.tosa_lowering_utils import (
    create_rescale_node,
    get_zero_points,
    rescale_parameters,
    rescale_tensor,
    set_rescale_args,
)
from executorch.backends.arm.common.type import ensure_type
from executorch.backends.arm.constants import (
    HWCM_ORDER,
    NHWC_INVERSE_ORDER,
    NHWC_ORDER,
    ODHWI_INVERSE_ORDER,
    ODHWI_ORDER,
    OHWI_ORDER,
)
from executorch.backends.arm.tosa.cast_support import supported_tosa_casts
from executorch.backends.arm.tosa.mapping import (
    TOSA_CONTROL_FLOW_SOURCE_NODE_META,
    TosaSpecialDtype,
)
from executorch.backends.arm.tosa.specification import (
    get_context_shape_env,
    get_context_spec,
    Tosa_1_1,
)
from executorch.backends.transforms.fuse_duplicate_users_pass import (
    build_node_signature,
    DO_NOT_FUSE_DUPLICATE_META_KEY,
)
from executorch.backends.transforms.symbolic_shape_utils import materialize_symints
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.dialects.edge._ops import EdgeOpOverload
from executorch.exir.pass_base import ExportPass, PassResult

from torch._ops import OpOverload
from torch._subclasses.fake_tensor import FakeTensor
from torch.export.graph_signature import InputKind


class RewriteConvPass(ArmPass):
    """Rewrites aten.convolution to TOSA conv ops
    (CONV2D/DEPTHWISE/TRANSPOSE/CONV3D).
    """

    _FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)

    def __init__(self, exported_program: torch.export.ExportedProgram, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.exported_program = exported_program

    _passes_required_after: Set[Type[ExportPass]] = set()

    # torch.nn.Conv2d does not require the result of
    # `(input + 2 * pad - dilation * (weight - 1) - 1) / stride`
    # to be an integer, but tosa currently strictly require this property.
    # This function adjusts the pad value to meet the requirement.
    def _adjust_pad_if_needed(
        self,
        input_len: int | torch.SymInt,
        input_weight: int,
        stride: int,
        pad: int | torch.SymInt,
        dilation: int,
    ) -> int | torch.SymInt:
        """Adjust padding to satisfy TOSA's integer output-size requirement.

        Torch ``Conv2d`` does not require the result of
        ``(input + 2 * pad - dilation * (weight - 1) - 1) / stride`` to be an
        integer, but TOSA does. This helper reduces the provided padding so
        that the expression becomes divisible by ``stride``.

        Args:
            input_size (int): Spatial input size along the dimension (H or W).
            input_weight (int): Kernel size along the same dimension.
            stride (int): Stride along the same dimension.
            pad (int): Padding value to adjust (bottom or right after duplication).
            dilation (int): Dilation along the same dimension.

        Returns:
            int: Adjusted padding value that yields an integer output size.

        Raises:
            RuntimeError: If the required adjustment exceeds the provided
                padding, which should be handled by the ``SizeAdjustInputPass``
                pass instead.

        """
        mod_remainder: int | torch.SymInt = (
            input_len + 2 * pad - dilation * (input_weight - 1) - 1
        ) % stride

        if isinstance(mod_remainder, torch.SymInt):
            shape_env = get_context_shape_env()
            exact_values = evaluate_symbolic_expr_values(mod_remainder, shape_env)
            if exact_values is not None:
                mod_remainder_upper = max(exact_values)
                if len(exact_values) == 1:
                    mod_remainder = int(next(iter(exact_values)))
                elif mod_remainder_upper == 0:
                    mod_remainder = 0
                else:
                    return pad - mod_remainder
            else:
                # SizeAdjustInputPass already trims symbolic remainder classes
                # that would force negative padding. Keep the symbolic
                # expression here instead of asking ShapeEnv to normalize it.
                return pad - mod_remainder
        if mod_remainder > pad:
            raise RuntimeError(
                "This case should be handled by SizeAdjustInputPass, is it enabled?\n"
            )

        return pad - mod_remainder

    def _is_depthwise_conv(self, node: torch.fx.Node) -> bool:
        if (
            node.op != "call_function"
            or node.target != exir_ops.edge.aten.convolution.default
        ):
            return False
        input_tensor = get_first_fake_tensor(node.all_input_nodes[0])
        if len(input_tensor.shape) not in (3, 4):
            return False
        groups = node.args[-1]
        in_channels = input_tensor.shape[1]
        out_channels = get_first_fake_tensor(node).shape[1]
        return (in_channels == groups) and (out_channels % in_channels) == 0

    def _is_conv3d(self, rank, groups) -> bool:
        if rank == 5:
            # Both grouped and depthwise Conv3D are decomposed into groups==1
            # convolutions by DecomposeGroupedConvPass before reaching here.
            # This guard is defense-in-depth for paths that bypass that pass.
            if groups != 1:
                raise RuntimeError(
                    "CONV3D with groups != 1 reached unexpectedly; "
                    "DecomposeGroupedConvPass should have decomposed it first."
                )
            return True
        return False

    def _add_bias(
        self,
        graph_module: torch.fx.GraphModule,
        node: torch.fx.Node,
        output_dtype: torch.dtype,
    ) -> torch.fx.Node:
        output_channels = get_first_fake_tensor(node).shape[1]
        bias_data = torch.zeros(size=(output_channels,), dtype=output_dtype)

        # Constant placeholders must appear before user-input placeholders in
        # the graph. Insert the synthetic bias at the first placeholder slot
        # instead of near the conv node.
        first_placeholder = next(
            n for n in graph_module.graph.nodes if n.op == "placeholder"
        )
        with graph_module.graph.inserting_before(first_placeholder):
            bias_node = create_constant_placeholder_from_node(
                self.exported_program,
                graph=graph_module.graph,
                kind=InputKind.PARAMETER,
                data=bias_data,
                persistent_buffer=True,
                name=f"{node.name}_bias",
                from_node=node,
            )
            self._mark_bias_as_int48_if_needed(node, bias_node)
        node.update_arg(2, bias_node)
        return bias_node

    def _rewrite_fp8_bias(
        self,
        graph_module: torch.fx.GraphModule,
        node: torch.fx.Node,
        bias_node: torch.fx.Node,
        output_dtype: torch.dtype,
    ) -> torch.fx.Node:
        if get_first_fake_tensor(bias_node).dtype == output_dtype:
            return bias_node
        bias_tensor = get_param_tensor(  # type: ignore[arg-type]
            self.exported_program, bias_node
        )
        if bias_tensor is None:
            raise RuntimeError(
                f"Bias node {bias_node.name} is not a parameter or buffer"
            )

        kind = get_constant_placeholder_kind(self.exported_program, bias_node)
        persistent_buffer = is_persistent_buffer(self.exported_program, bias_node)
        with graph_module.graph.inserting_after(bias_node):
            return create_constant_placeholder_from_node(
                self.exported_program,
                graph=graph_module.graph,
                name=f"{node.name}_bias",
                kind=kind,
                data=bias_tensor.to(output_dtype),
                persistent_buffer=persistent_buffer,
                from_node=bias_node,
            )

    def _resolve_control_flow_constant(
        self, node: torch.fx.Node
    ) -> tuple[torch.fx.Node, torch.Tensor, list[torch.fx.Node]]:
        """Resolve a child input back to a constant in an enclosing graph."""
        source = node
        visited = set()
        rescales = []
        while source not in visited:
            visited.add(source)
            # A captured constant can be requantized at every control-flow
            # boundary. Save those operations so the rewritten constant can
            # later be put through the same chain in its new layout.
            if source.target == exir_ops.backend.tosa.RESCALE.default:
                if not isinstance(source.args[0], torch.fx.Node):
                    raise RuntimeError(
                        f"Rescale node {source.name} has no tensor input"
                    )
                rescales.append(source)
                source = source.args[0]
                continue
            try:
                tensor = get_param_tensor(self.exported_program, source)
            except RuntimeError:
                # Branch placeholders are not constants themselves. The TOSA
                # backend records the corresponding operand in the parent
                # graph, which may itself be a placeholder in another branch.
                parent_source = source.meta.get(TOSA_CONTROL_FLOW_SOURCE_NODE_META)
                if not isinstance(parent_source, torch.fx.Node):
                    raise
                source = parent_source
                continue
            # get_param_tensor returns None only for a None input. Keep this
            # guard for its Optional return type; source is always an FX node.
            if tensor is None:
                raise RuntimeError(
                    f"Node {source.name} is not a parameter, buffer, or constant"
                )
            return source, tensor, rescales
        raise RuntimeError(f"Cycle while resolving control-flow input {node.name}")

    def _rewrite_control_flow_bias(
        self,
        graph_module: torch.fx.GraphModule,
        conv_node: torch.fx.Node,
        bias_node: torch.fx.Node,
        input_node: torch.fx.Node,
        weight_node: torch.fx.Node,
    ) -> torch.fx.Node:
        """Create an INT32 bias from a rescaled constant control-flow input."""
        if bias_node.target != exir_ops.backend.tosa.RESCALE.default or not isinstance(
            bias_node.args[0], torch.fx.Node
        ):
            return bias_node

        constant_source, quantized_bias, parent_rescales = (
            self._resolve_control_flow_constant(bias_node.args[0])
        )
        conv_qparams = get_input_qparams(conv_node)
        input_qparams = conv_qparams[0]
        weight_qparams = conv_qparams[1]
        bias_qparams = conv_qparams[2]

        # Recover the scale at which the captured bias was originally stored.
        # The rescales are discovered from the innermost graph outwards, hence
        # the reversal before composing their scale ratios.
        rescale_chain = [*reversed(parent_rescales), bias_node]
        boundary_scale = 1.0
        for rescale in rescale_chain:
            boundary_scales = rescale_parameters(rescale)[0]
            boundary_scale *= boundary_scales[0]
        boundary_zp = rescale_parameters(rescale_chain[0])[1]
        source_scale = boundary_scale * bias_qparams.get_scale_per_tensor()
        float_bias = (quantized_bias.to(torch.float32) - boundary_zp) * source_scale

        # TOSA convolution accumulates into INT32. Its bias therefore uses the
        # product of the activation and weight scales, rather than the scale
        # assigned to a captured control-flow operand by the quantizer.
        activation_scale = input_qparams.get_scale_per_tensor()
        weight_scales = (
            torch.tensor(weight_qparams.get_scale_per_channel())
            if weight_qparams.per_channel
            else torch.tensor(weight_qparams.get_scale_per_tensor())
        )
        bias_scales = activation_scale * weight_scales
        rewritten_bias = torch.round(float_bias / bias_scales).to(torch.int64)
        rewritten_bias = rewritten_bias.clamp(
            torch.iinfo(torch.int32).min, torch.iinfo(torch.int32).max
        ).to(torch.int32)

        kind = get_constant_placeholder_kind(self.exported_program, constant_source)
        persistent_buffer = is_persistent_buffer(self.exported_program, constant_source)
        with graph_module.graph.inserting_after(bias_node):
            rewritten_bias_node = create_constant_placeholder_from_node(
                self.exported_program,
                graph=graph_module.graph,
                name=f"{conv_node.name}_bias_int32",
                kind=kind,
                data=rewritten_bias,
                persistent_buffer=persistent_buffer,
                from_node=bias_node,
            )
        # A16W8 stores the bias in an INT32 tensor but TOSA interprets it as
        # the INT48 accumulator type.
        self._mark_bias_as_int48_if_needed(conv_node, rewritten_bias_node)
        return rewritten_bias_node

    def _fold_widening_casts(
        self, node: torch.fx.Node, x: torch.fx.Node, weight: torch.fx.Node
    ) -> tuple[torch.fx.Node, torch.fx.Node, torch.Tensor | None]:
        """Use the original weight when both operands were widened to FP32."""
        cast = exir_ops.edge.dim_order_ops._to_dim_order_copy.default
        slice_op = exir_ops.edge.aten.slice_copy.Tensor
        weight_cast = weight.all_input_nodes[0] if weight.target == slice_op else weight
        if weight_cast.target != cast:
            return x, weight, None
        target_dtype = get_first_fake_tensor(weight_cast).dtype
        if target_dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return x, weight, None
        constant = weight_cast.all_input_nodes[0]
        if not is_param_node(self.exported_program, constant) or is_mutable_buffer(
            self.exported_program, constant
        ):
            return x, weight, None
        original = get_param_tensor(self.exported_program, constant)
        if original is None or original.dtype not in (
            *self._FP8_DTYPES,
            torch.float16,
            torch.bfloat16,
        ):
            return x, weight, None
        value = original
        if weight.target == slice_op:
            value = torch.ops.aten.slice_copy.Tensor(
                original, *weight.args[1:], **weight.kwargs
            )

        # Preserve the exported convolution precision for 16-bit destinations.
        if target_dtype != torch.float32:
            return x, constant, value.to(target_dtype)

        slices = []
        operand = x
        while operand.target == slice_op:
            slices.append(operand)
            operand = operand.all_input_nodes[0]
        dtype = value.dtype
        spec = get_context_spec()
        if (
            operand.target != cast
            or operand.kwargs.get("dtype") != torch.float32
            or get_first_fake_tensor(operand.all_input_nodes[0]).dtype != dtype
            or not isinstance(spec, Tosa_1_1)
            or (dtype, torch.float32) not in supported_tosa_casts(spec)
            or (
                dtype in (torch.float16, torch.bfloat16)
                and not node.args[6]
                and self._is_depthwise_conv(node)
            )
            or not torch.isfinite(value.float()).all()
        ):
            return x, constant, value.float()

        source = operand.all_input_nodes[0]
        # Replay grouping and cropping only on this convolution's input.
        with node.graph.inserting_before(node):
            for old in reversed(slices):
                new = node.graph.node_copy(old)
                new.update_arg(0, source)
                new.meta["val"] = get_first_fake_tensor(old).to(dtype)
                source = new
        return source, constant, value

    def _rewrite_weight(
        self,
        graph_module: torch.fx.GraphModule,
        weight_node: torch.fx.Node,
        conv_node: torch.fx.Node,
        permute_dims: tuple[int, ...],
        name_suffix: str,
        deferred_weight: torch.Tensor | None,
        reshape_dims: tuple[int, ...] | None = None,
    ) -> torch.fx.Node:
        """Create a convolution-local weight in the layout required by TOSA."""
        source_node = weight_node
        rescale_node = None
        if (
            weight_node.target == exir_ops.edge.aten.view_copy.default
            and isinstance(weight_node.args[0], torch.fx.Node)
            and weight_node.args[0].target == exir_ops.backend.tosa.RESCALE.default
        ):
            rescale_node = weight_node.args[0]
            if not isinstance(rescale_node.args[0], torch.fx.Node):
                raise RuntimeError(
                    f"Rescaled weight node {rescale_node.name} has no tensor input"
                )
            source_node = rescale_node.args[0]

        if deferred_weight is None:
            constant_source, weight_tensor, parent_rescales = (
                self._resolve_control_flow_constant(source_node)
            )
        else:
            constant_source, weight_tensor, parent_rescales = (
                weight_node,
                deferred_weight,
                [],
            )

        if rescale_node is not None:
            # RESCALE is elementwise, so reshape the constant before it instead
            # of trying to evaluate the quantized rescale during compilation.
            weight_shape = cast(list[int], weight_node.args[1])
            weight_tensor = weight_tensor.reshape(weight_shape)
        rewritten_weight_value = weight_tensor.permute(permute_dims)
        if reshape_dims is not None:
            rewritten_weight_value = rewritten_weight_value.reshape(*reshape_dims)
        rewritten_weight_value = rewritten_weight_value.contiguous()
        kind = get_constant_placeholder_kind(self.exported_program, constant_source)
        persistent_buffer = is_persistent_buffer(self.exported_program, constant_source)

        with graph_module.graph.inserting_after(weight_node):
            rewritten_weight_node = create_constant_placeholder_from_node(
                self.exported_program,
                graph=graph_module.graph,
                name=f"{conv_node.name}_weight_{name_suffix}",
                kind=kind,
                data=rewritten_weight_value,
                persistent_buffer=persistent_buffer,
                from_node=weight_node,
            )
        if special_dtype := source_node.meta.get(TosaSpecialDtype.meta_key()):
            rewritten_weight_node.meta[TosaSpecialDtype.meta_key()] = special_dtype

        # Layout changes commute with elementwise RESCALE operations. Rebuild
        # the saved outer-to-inner chain after the permuted constant so nested
        # branches retain exactly the quantization boundaries they started with.
        rescale_chain = [*reversed(parent_rescales)]
        if rescale_node is not None:
            rescale_chain.append(rescale_node)
        rewritten_weight: torch.fx.Node = rewritten_weight_node
        for original_rescale in rescale_chain:
            with graph_module.graph.inserting_after(rewritten_weight):
                scales, input_zp, output_zp, output_dtype = rescale_parameters(
                    original_rescale
                )
                rewritten_rescale = create_rescale_node(
                    graph_module.graph,
                    (rewritten_weight, output_dtype, scales, input_zp, output_zp),
                    kwargs={
                        key: original_rescale.kwargs[key]
                        for key in ("input_unsigned", "output_unsigned")
                    },
                    from_node=original_rescale,
                )
            rewritten_weight = rewritten_rescale

        return rewritten_weight

    def _is_quantized_conv(self, node: torch.fx.Node) -> bool:
        return bool(node.meta.get("input_qparams", {}))

    def _is_int16_activation_conv(self, node: torch.fx.Node) -> bool:
        input_qparams = node.meta.get("input_qparams", {})
        if 0 in input_qparams:
            return input_qparams[0].dtype == torch.int16
        return get_first_fake_tensor(node.all_input_nodes[0]).dtype == torch.int16

    def _mark_bias_as_int48_if_needed(
        self, node: torch.fx.Node, bias_node: torch.fx.Node
    ) -> None:
        if self._is_int16_activation_conv(node):
            bias_node.meta[TosaSpecialDtype.meta_key()] = TosaSpecialDtype.INT48

    def _get_effective_output_qparams(self, node: torch.fx.Node):
        """Return the quantized output domain for a conv node.

        Quantization annotation may place output qparams on a following
        activation instead of on the conv itself. If that activation is not
        fuseable, it survives as a quantized ``clamp`` and still owns the
        branch output qparams needed for the conv output rescale.

        """
        output_qparams = node.meta.get("output_qparams", {})
        if output_qparams:
            return output_qparams

        users = list(node.users)
        if len(users) != 1:
            raise ValueError(
                f"RewriteConvPass: No output quantization parameter found in node {node}\n"
                f"original_aten={node.meta.get('original_aten', 'None')}"
            )

        activation = users[0]
        if activation.target == exir_ops.edge.aten.view_copy.default:
            view_output_qparams = activation.meta.get("output_qparams", {})
            if view_output_qparams:
                return view_output_qparams
        if activation.target == exir_ops.edge.aten.clamp.default:
            activation_output_qparams = activation.meta.get("output_qparams", {})
            if activation_output_qparams:
                return activation_output_qparams

        return get_output_qparams(node)

    def _get_effective_conv_input_qparams(self, node: torch.fx.Node):
        """Return conv qparams, including those attached to input views."""
        input_qparams = dict(node.meta.get("input_qparams", {}))
        for index in (0, 1):
            arg = node.args[index]
            if index in input_qparams or not isinstance(arg, torch.fx.Node):
                continue
            arg_qparams = arg.meta.get("input_qparams", {})
            if 0 in arg_qparams:
                input_qparams[index] = arg_qparams[0]
        return input_qparams

    def insert_output_rescale(
        self,
        graph_module,
        source_node,
        conv_node,
        conv_fake_tensor: torch.Tensor,
    ):
        input_qparams = self._get_effective_conv_input_qparams(source_node)
        output_qparams = self._get_effective_output_qparams(source_node)[0]
        weight_qparams = input_qparams[1]
        input_qparams = input_qparams[0]
        is_per_channel = weight_qparams.per_channel
        if is_per_channel:
            weight_scale = weight_qparams.get_scale_per_channel()
        else:
            weight_scale = [weight_qparams.get_scale_per_tensor()]
        input_scale = input_qparams.get_scale_per_tensor()
        post_conv2d_scale = [
            (inp * w) / out
            for inp, w, out in zip(
                itertools.cycle([input_scale]),
                weight_scale,
                itertools.cycle([output_qparams.get_scale_per_tensor()]),
            )
        ]
        with graph_module.graph.inserting_after(conv_node):
            rescale_node = create_rescale_node(
                graph=graph_module.graph,
                args=(
                    conv_node,
                    output_qparams.dtype,
                    post_conv2d_scale,
                    0,
                    output_qparams.get_zp_per_tensor(),
                ),
                from_node=source_node,
            )
        rescale_fake_tensor = rescale_tensor(
            conv_fake_tensor,
            output_qparams.dtype,
            post_conv2d_scale,
            0,
            output_qparams.get_zp_per_tensor(),
        )
        return rescale_node, rescale_fake_tensor

    @staticmethod
    def _combine_rescale_scales(
        lhs_scales: list[float], rhs_scales: list[float]
    ) -> list[float]:
        """Multiply scalar or equally sized per-channel rescale factors."""
        if not lhs_scales or not rhs_scales:
            raise ValueError("Cannot combine empty rescale factors.")
        if (
            len(lhs_scales) != 1
            and len(rhs_scales) != 1
            and len(lhs_scales) != len(rhs_scales)
        ):
            raise ValueError(
                "Cannot combine rescales with incompatible scale counts: "
                f"{len(lhs_scales)} and {len(rhs_scales)}."
            )
        scale_count = max(len(lhs_scales), len(rhs_scales))
        return [
            lhs_scales[index % len(lhs_scales)] * rhs_scales[index % len(rhs_scales)]
            for index in range(scale_count)
        ]

    @staticmethod
    def _is_direct_int32_rescale(node: torch.fx.Node) -> bool:
        """Return whether a node directly rescales its input to INT32."""
        return bool(
            node.op == "call_function"
            and node.target == exir_ops.backend.tosa.RESCALE.default
            and len(node.args) > 1
            and node.kwargs.get("dtype") is torch.int32
        )

    def _get_direct_int32_rescale_users(
        self, node: torch.fx.Node
    ) -> list[torch.fx.Node]:
        """Return consumers that directly request an INT32 value."""
        return [user for user in node.users if self._is_direct_int32_rescale(user)]

    def _get_permute_int32_rescale_users(
        self, node: torch.fx.Node
    ) -> dict[torch.fx.Node, list[torch.fx.Node]]:
        """Return permutations and their direct INT32 rescale consumers."""
        result: dict[torch.fx.Node, list[torch.fx.Node]] = {}
        for user in node.users:
            if (
                user.op == "call_function"
                and user.target == exir_ops.edge.aten.permute_copy.default
            ):
                if int32_users := self._get_direct_int32_rescale_users(user):
                    result[user] = int32_users
        return result

    @staticmethod
    def _insert_layout_permute(
        graph_module: torch.fx.GraphModule,
        source_node: torch.fx.Node,
        input_node: torch.fx.Node,
        input_fake_tensor: FakeTensor,
        dims: tuple[int, ...],
    ) -> tuple[torch.fx.Node, FakeTensor]:
        """Insert the mandatory TOSA-to-Edge output layout permutation."""
        with graph_module.graph.inserting_after(input_node):
            output = create_node(
                graph=graph_module.graph,
                op_target=exir_ops.edge.aten.permute_copy.default,
                args=(input_node, list(dims)),
                from_node=source_node,
            )
        output_fake_tensor = permute_fake_tensor_metadata(input_fake_tensor, dims)
        output.meta["val"] = output_fake_tensor
        return output, output_fake_tensor

    @classmethod
    def _deduplicate_a16w8_output_rescales(
        cls,
        graph_module: torch.fx.GraphModule,
        tosa_op: torch.fx.Node,
        node_order: dict[torch.fx.Node, int],
    ) -> list[torch.fx.Node] | None:
        """Merge only complete, canonical RESCALE-to-PERMUTE heads."""
        if any(user not in node_order for user in tosa_op.users):
            return None
        rescale_users = sorted(tosa_op.users, key=node_order.__getitem__)
        if any(
            user.target != exir_ops.backend.tosa.RESCALE.default
            for user in rescale_users
        ):
            # RewriteConvPass creates only RESCALE users for this accumulator;
            # preserve an unfamiliar future shape instead of partially rewriting it.
            return None

        unique_rescales: dict[tuple[Any, ...], torch.fx.Node] = {}
        deduplicated_rescales: list[torch.fx.Node] = []
        for rescale in rescale_users:
            rescale_outputs = list(rescale.users)
            if (
                len(rescale_outputs) != 1
                or rescale_outputs[0].target != exir_ops.edge.aten.permute_copy.default
            ):
                deduplicated_rescales.append(rescale)
                continue
            layout_permute = rescale_outputs[0]
            rescale_signature = build_node_signature(rescale, positional_arg_start=1)
            permute_signature = build_node_signature(
                layout_permute, positional_arg_start=1
            )
            if rescale_signature is None or permute_signature is None:
                deduplicated_rescales.append(rescale)
                continue
            signature = (
                rescale_signature,
                permute_signature,
            )
            canonical_permute = unique_rescales.get(signature)
            if canonical_permute is not None:
                # Layout permutes are inserted directly after their RESCALE,
                # so the earliest RESCALE also provides a dominating permute.
                layout_permute.replace_all_uses_with(canonical_permute)
                graph_module.graph.erase_node(layout_permute)
                graph_module.graph.erase_node(rescale)
            else:
                unique_rescales[signature] = layout_permute
                deduplicated_rescales.append(rescale)

        return deduplicated_rescales

    def _separate_u55_a16w8_output_rescales(
        self,
        graph_module: torch.fx.GraphModule,
        tosa_op: torch.fx.Node,
        node_order: dict[torch.fx.Node, int],
    ) -> None:
        if len(tosa_op.users) < 2:
            return

        rescale_users = self._deduplicate_a16w8_output_rescales(
            graph_module, tosa_op, node_order
        )
        if rescale_users is None or len(rescale_users) < 2:
            return
        tosa_op.meta[DO_NOT_FUSE_DUPLICATE_META_KEY] = True
        for rescale in rescale_users[1:]:
            with graph_module.graph.inserting_before(rescale):
                cloned_tosa_op = create_node(
                    graph=graph_module.graph,
                    op_target=cast(OpOverload | EdgeOpOverload, tosa_op.target),
                    args=tosa_op.args,
                    kwargs=tosa_op.kwargs,
                    from_node=tosa_op,
                    inherit_qparams=True,
                )
            cloned_tosa_op.meta[DO_NOT_FUSE_DUPLICATE_META_KEY] = True
            rescale.replace_input_with(tosa_op, cloned_tosa_op)

    def _insert_a16w8_output_branches(
        self,
        graph_module: torch.fx.GraphModule,
        node: torch.fx.Node,
        tosa_op: torch.fx.Node,
        tosa_node_fake_tensor: torch.Tensor,
        default_rescale: torch.fx.Node,
        post_permute_dims: tuple[int, ...],
    ) -> None:
        """Route A16W8 convolution users through the required output types.

        A declared narrow output is a quantization boundary, including its
        rounding and saturation. INT32 consumers must read that output rather
        than bypassing it through the convolution accumulator.

        """
        if default_rescale.kwargs["dtype"] in (torch.int8, torch.int16):
            return

        direct_int32_users = self._get_direct_int32_rescale_users(node)
        permute_int32_users = self._get_permute_int32_rescale_users(node)
        if not direct_int32_users and not permute_int32_users:
            return

        conv_scales = rescale_parameters(default_rescale)[0]
        conv_output_zp = rescale_parameters(default_rescale)[2]

        # The layout permutation cannot consume the INT48 accumulator. Fork
        # before narrowing. A direct INT32 rescale can be combined with the
        # convolution rescale:
        #
        #                         CONV (INT48)
        #                               |
        #                    +----------+---------+
        #                    |                    |
        #          RESCALE (INT16)     RESCALE (INT32, combined)
        #                    |                    |
        #                 PERMUTE              PERMUTE
        #                    |                    |
        #             INT16 consumer        INT32 consumer
        #
        # Direct consumers have no axis-changing operation between the
        # convolution and rescale, so both scale factors can be combined.
        for int32_user in direct_int32_users:
            # Retarget the existing consumer rescale to the TOSA convolution;
            # its previous consumers will be moved after the layout permute.
            user_scales = rescale_parameters(int32_user)[0]
            user_input_zp = rescale_parameters(int32_user)[1]
            user_output_zp = rescale_parameters(int32_user)[2]
            if conv_output_zp != user_input_zp:
                raise ValueError(
                    "Cannot combine convolution and INT32 rescales with "
                    f"different intermediate zero points: {conv_output_zp} "
                    f"and {user_input_zp}."
                )

            # The intermediate zero points cancel, so the direct path can
            # combine both scales without rounding through INT16.
            combined_scales = self._combine_rescale_scales(conv_scales, user_scales)
            # Capture the old consumers before adding the layout permute. A
            # blanket replace afterward would also rewrite the new permute's
            # input and create a cycle.
            previous_users = list(int32_user.users)
            set_rescale_args(
                int32_user,
                *(
                    tosa_op,
                    torch.int32,
                    combined_scales,
                    0,
                    user_output_zp,
                ),
            )
            int32_fake_tensor = rescale_tensor(
                tosa_node_fake_tensor,
                torch.int32,
                combined_scales,
                0,
                user_output_zp,
            )
            int32_user.meta["val"] = int32_fake_tensor
            int32_output, _ = self._insert_layout_permute(
                graph_module,
                node,
                int32_user,
                cast(FakeTensor, int32_fake_tensor),
                post_permute_dims,
            )
            for user in previous_users:
                user.replace_input_with(int32_user, int32_output)

        # A source permutation may change the per-channel axis, so keep both
        # rescales on a separate widened branch instead of combining them:
        #
        #              CONV (INT48)
        #                   |
        #           RESCALE (INT32)
        #                   |
        #           layout PERMUTE
        #                   |
        #           source PERMUTE
        #                   |
        #           RESCALE (INT32)
        #                   |
        #           INT32 consumer
        #
        # This also avoids an intermediate INT16 rounding step.
        for permute, int32_users in permute_int32_users.items():
            # Convert the accumulator to the declared convolution domain, but
            # use INT32 storage to avoid clamping values to the INT16 range.
            with graph_module.graph.inserting_after(tosa_op):
                widened_rescale = create_rescale_node(
                    graph=graph_module.graph,
                    args=(tosa_op, torch.int32, conv_scales, 0, conv_output_zp),
                    from_node=node,
                )
            widened_fake_tensor = rescale_tensor(
                tosa_node_fake_tensor,
                torch.int32,
                conv_scales,
                0,
                conv_output_zp,
            )
            widened_rescale.meta["val"] = widened_fake_tensor
            widened_output, widened_output_fake_tensor = self._insert_layout_permute(
                graph_module,
                node,
                widened_rescale,
                cast(FakeTensor, widened_fake_tensor),
                post_permute_dims,
            )

            # Clone the source permutation for the widened branch. The
            # original may still have sibling consumers that require INT16.
            source_permute_dims = cast(list[int], permute.args[1])
            with graph_module.graph.inserting_after(widened_output):
                widened_permute = create_node(
                    graph=graph_module.graph,
                    op_target=exir_ops.edge.aten.permute_copy.default,
                    args=(widened_output, source_permute_dims),
                    from_node=permute,
                )
            widened_permute.meta["val"] = permute_fake_tensor_metadata(
                widened_output_fake_tensor,
                tuple(source_permute_dims),
            )
            for int32_user in int32_users:
                scales, input_zp, output_zp, dtype = rescale_parameters(int32_user)
                set_rescale_args(
                    int32_user,
                    widened_permute,
                    dtype,
                    scales,
                    input_zp,
                    output_zp,
                    input_unsigned=cast(bool, int32_user.kwargs["input_unsigned"]),
                    output_unsigned=cast(bool, int32_user.kwargs["output_unsigned"]),
                )

            if not permute.users:
                graph_module.graph.erase_node(permute)

    def _insert_output_conversion(
        self,
        graph_module: torch.fx.GraphModule,
        node: torch.fx.Node,
        tosa_op: torch.fx.Node,
        input_fake_tensor: torch.Tensor,
        tosa_node_fake_tensor: torch.Tensor,
    ) -> tuple[torch.fx.Node, FakeTensor]:
        # Convolutions that match none of the special cases below require no
        # output conversion and keep the original TOSA node.
        node_replacement: torch.fx.Node = tosa_op
        node_replacement_fake_tensor = tosa_node_fake_tensor
        is_a8w8_conv = (
            tosa_node_fake_tensor.dtype == torch.int32
            and input_fake_tensor.dtype == torch.int8
        )
        is_a16w8_conv = (
            tosa_node_fake_tensor.dtype == torch.int32
            and input_fake_tensor.dtype == torch.int16
        )
        is_fp8_conv = (
            input_fake_tensor.dtype in self._FP8_DTYPES
            and tosa_node_fake_tensor.dtype != get_first_fake_tensor(node).dtype
        )
        if is_a8w8_conv:
            node_replacement, node_replacement_fake_tensor = self.insert_output_rescale(
                graph_module, node, tosa_op, tosa_node_fake_tensor
            )
        elif is_a16w8_conv:
            # Explicit layout paths require a post-conv permute, which cannot
            # consume INT48. Return the declared INT16 rescale so the caller
            # can create its standard layout permute first, then add parallel
            # INT32 branches with their own layout permutations. If every
            # consumer moves to INT32, the caller removes the unused INT16
            # rescale and permutation.
            tosa_op.meta[TosaSpecialDtype.meta_key()] = TosaSpecialDtype.INT48
            node_replacement, node_replacement_fake_tensor = self.insert_output_rescale(
                graph_module, node, tosa_op, tosa_node_fake_tensor
            )
        elif is_fp8_conv:
            node_output_fake_tensor = get_first_fake_tensor(node)
            # TOSA FP8 conv widens the output. Cast back to the exported
            # graph dtype before the post-layout permute.
            node_replacement_fake_tensor = (
                exir_ops.edge.dim_order_ops._to_dim_order_copy.default(
                    tosa_node_fake_tensor,
                    dtype=node_output_fake_tensor.dtype,
                )
            )
            with graph_module.graph.inserting_after(tosa_op):
                node_replacement = create_node(
                    graph=graph_module.graph,
                    op_target=exir_ops.edge.dim_order_ops._to_dim_order_copy.default,
                    args=(tosa_op,),
                    kwargs={"dtype": node_output_fake_tensor.dtype},
                    from_node=tosa_op,
                )
            node_replacement.meta["val"] = node_replacement_fake_tensor

        return node_replacement, cast(FakeTensor, node_replacement_fake_tensor)

    def call(self, graph_module: torch.fx.GraphModule) -> PassResult:  # noqa: C901
        modified = False
        a16w8_tosa_ops: list[torch.fx.Node] = []
        for node in graph_module.graph.nodes:
            if (
                node.op != "call_function"
                or node.target != exir_ops.edge.aten.convolution.default
            ):
                continue

            modified = True

            (
                x,
                weight,
                bias,
                stride,
                pad,
                dilation,
                transposed,
                output_padding,
                group,
            ) = node.args

            if self._is_quantized_conv(node):
                node.meta["input_qparams"] = self._get_effective_conv_input_qparams(
                    node
                )

            x, weight, deferred_weight = self._fold_widening_casts(node, x, weight)
            rewrite_weight = partial(
                self._rewrite_weight,
                graph_module,
                weight,
                node,
                deferred_weight=deferred_weight,
            )

            input_fake_tensor = ensure_type(FakeTensor, get_first_fake_tensor(x))
            input_shape = input_fake_tensor.shape
            weight_shape = get_first_fake_tensor(node.args[1]).shape
            spatial_rank = len(input_shape) - 2
            stride_list = expand_around_channel(stride, spatial_rank)
            dilation_list = expand_around_channel(dilation, spatial_rank)
            pad_list = expand_around_channel(pad, spatial_rank)

            stride = tuple(stride_list)

            input_dtype = input_fake_tensor.dtype
            if input_dtype in self._FP8_DTYPES:
                if isinstance(get_context_spec(), Tosa_1_1):
                    acc_type, output_dtype = "FP32", torch.float32
                else:
                    acc_type, output_dtype = "FP16", torch.float16
            elif input_dtype.is_floating_point:
                acc_type = "FP32"
                output_dtype = get_first_fake_tensor(node).dtype
            else:
                acc_type = "INT48" if input_dtype == torch.int16 else "INT32"
                output_dtype = torch.int32

            if bias is None:
                bias = self._add_bias(graph_module, node, output_dtype)
            elif isinstance(bias, torch.fx.Node):
                if input_dtype in self._FP8_DTYPES:
                    bias = self._rewrite_fp8_bias(
                        graph_module, node, bias, output_dtype
                    )
                elif (
                    self._is_quantized_conv(node)
                    and get_first_fake_tensor(bias).dtype != torch.int32
                ):
                    bias = self._rewrite_control_flow_bias(
                        graph_module, node, bias, x, weight
                    )
                else:
                    self._mark_bias_as_int48_if_needed(node, bias)

            conv_args: tuple[Any, ...]
            input_tensor_for_tosa_fake: torch.Tensor = input_fake_tensor
            pre_permute_dims: tuple[int, ...]
            post_permute_dims: tuple[int, ...]
            if transposed:
                if spatial_rank not in (1, 2):
                    raise RuntimeError(
                        "Only 1D and 2D transpose convolutions are supported in the Arm backend."
                    )
                if any(d != 1 for d in dilation_list):
                    raise RuntimeError(
                        "Transpose convolutions with dilation are not supported in the Arm backend."
                    )
                output_padding_list = expand_around_channel(
                    output_padding, spatial_rank
                )
                target_op = exir_ops.backend.tosa.TRANSPOSE_CONV2D.default
                weight_permute_dims: tuple[int, ...]
                weight_reshape_dims: tuple[int, ...] | None
                if spatial_rank == 1:
                    # NCL -> NLC -> N1LC, as for ordinary Conv1d.
                    # PyTorch transpose weights are [IC, OC, K]; TOSA
                    # requires [OC, KH, KW, IC].
                    pre_permute_dims = post_permute_dims = (0, 2, 1)
                    weight_permute_dims = (1, 2, 0)
                    weight_reshape_dims = (
                        weight_shape[1],
                        1,
                        weight_shape[2],
                        weight_shape[0],
                    )
                    stride = (1, stride[0])
                    pad_list = [0, *pad_list]
                    output_padding_list = [0, *output_padding_list]
                else:
                    pre_permute_dims = NHWC_ORDER
                    post_permute_dims = NHWC_INVERSE_ORDER
                    weight_permute_dims = OHWI_ORDER
                    weight_reshape_dims = None

                out_pad = [
                    -pad_list[0],
                    -pad_list[0] + output_padding_list[0],
                    -pad_list[1],
                    -pad_list[1] + output_padding_list[1],
                ]
                with graph_module.graph.inserting_before(node):
                    x = create_node(
                        graph=graph_module.graph,
                        op_target=exir_ops.edge.aten.permute_copy.default,
                        args=(x, list(pre_permute_dims)),
                        from_node=node,
                    )
                    input_tensor_for_tosa_fake = permute_fake_tensor_metadata(
                        input_fake_tensor, pre_permute_dims
                    )
                    x.meta["val"] = input_tensor_for_tosa_fake
                    if spatial_rank == 1:
                        input_tensor_for_tosa_fake = (
                            input_tensor_for_tosa_fake.unsqueeze(1)
                        )
                        x = create_node(
                            graph=graph_module.graph,
                            op_target=exir_ops.edge.aten.view_copy.default,
                            args=(x, list(input_tensor_for_tosa_fake.shape)),
                            from_node=node,
                        )
                        x.meta["val"] = input_tensor_for_tosa_fake
                weight = rewrite_weight(
                    permute_dims=weight_permute_dims,
                    name_suffix="ohwi",
                    reshape_dims=weight_reshape_dims,
                )
                weight_fake_tensor = get_first_fake_tensor(weight)
                conv_args = (
                    x,
                    weight,
                    bias,
                    out_pad,
                    stride,
                )
            else:
                pad_attr: list[int | torch.SymInt] = []
                for value in pad_list:
                    pad_attr.extend(
                        [value, value]
                    )  # duplicate pad before/after per axis

                for axis_index in range(spatial_rank):
                    pad_index = axis_index * 2 + 1  # adjust trailing pad entry
                    pad_attr[pad_index] = self._adjust_pad_if_needed(
                        input_shape[axis_index + 2],
                        weight_shape[axis_index + 2],
                        stride_list[axis_index],
                        pad_attr[pad_index],
                        dilation_list[axis_index],
                    )

                dilation = tuple(dilation_list)
                pad = pad_attr

                if spatial_rank == 1:
                    target_op = (
                        exir_ops.backend.tosa.DEPTHWISE_CONV2D.default
                        if self._is_depthwise_conv(node)
                        else exir_ops.backend.tosa.CONV2D.default
                    )
                    pre_permute_dims = (0, 2, 1)
                    post_permute_dims = (0, 2, 1)
                    with graph_module.graph.inserting_before(node):
                        x = create_node(
                            graph=graph_module.graph,
                            op_target=exir_ops.edge.aten.permute_copy.default,
                            args=(x, list(pre_permute_dims)),
                            from_node=node,
                        )
                        permuted_input_fake = permute_fake_tensor_metadata(
                            input_fake_tensor, pre_permute_dims
                        )
                        x.meta["val"] = permuted_input_fake
                        input_tensor_for_tosa_fake = permuted_input_fake.unsqueeze(1)
                        x = create_node(
                            graph=graph_module.graph,
                            op_target=exir_ops.edge.aten.view_copy.default,
                            args=(x, list(input_tensor_for_tosa_fake.shape)),
                            from_node=node,
                        )
                        x.meta["val"] = input_tensor_for_tosa_fake

                    kernel_width = weight_shape[2]
                    if target_op == exir_ops.backend.tosa.DEPTHWISE_CONV2D.default:
                        in_channels = input_fake_tensor.shape[1]
                        channel_multiplier = weight_shape[0] // in_channels
                        weight = rewrite_weight(
                            permute_dims=(1, 2, 0),
                            name_suffix="hwicm",
                            reshape_dims=(
                                1,
                                kernel_width,
                                in_channels,
                                channel_multiplier,
                            ),
                        )
                    else:
                        weight = rewrite_weight(
                            permute_dims=(0, 2, 1),
                            name_suffix="ohwi",
                            reshape_dims=(
                                weight_shape[0],
                                1,
                                kernel_width,
                                weight_shape[1],
                            ),
                        )
                    weight_fake_tensor = get_first_fake_tensor(weight)
                    stride = (1, stride[0])
                    dilation = (1, dilation[0])
                    pad = [0, 0, pad[0], pad[1]]
                elif self._is_conv3d(len(input_shape), group):
                    target_op = exir_ops.backend.tosa.CONV3D.default
                    pre_permute_dims = ODHWI_ORDER
                    post_permute_dims = ODHWI_INVERSE_ORDER
                    with graph_module.graph.inserting_before(node):
                        x = create_node(
                            graph=graph_module.graph,
                            op_target=exir_ops.edge.aten.permute_copy.default,
                            args=(x, list(pre_permute_dims)),
                            from_node=node,
                        )
                    input_tensor_for_tosa_fake = permute_fake_tensor_metadata(
                        input_fake_tensor, pre_permute_dims
                    )
                    x.meta["val"] = input_tensor_for_tosa_fake
                    weight = rewrite_weight(
                        permute_dims=ODHWI_ORDER,
                        name_suffix="odhwi",
                    )
                    weight_fake_tensor = get_first_fake_tensor(weight)
                elif self._is_depthwise_conv(node):
                    target_op = exir_ops.backend.tosa.DEPTHWISE_CONV2D.default
                    pre_permute_dims = NHWC_ORDER
                    post_permute_dims = NHWC_INVERSE_ORDER
                    with graph_module.graph.inserting_before(node):
                        x = create_node(
                            graph=graph_module.graph,
                            op_target=exir_ops.edge.aten.permute_copy.default,
                            args=(x, list(pre_permute_dims)),
                            from_node=node,
                        )
                    input_tensor_for_tosa_fake = permute_fake_tensor_metadata(
                        input_fake_tensor, pre_permute_dims
                    )
                    x.meta["val"] = input_tensor_for_tosa_fake
                    kh, kw = weight_shape[2], weight_shape[3]
                    in_channels = input_fake_tensor.shape[1]
                    m_length = weight_shape[0] // in_channels
                    weight = rewrite_weight(
                        permute_dims=HWCM_ORDER,
                        name_suffix="hwicm",
                        reshape_dims=(kh, kw, in_channels, m_length),
                    )
                    weight_fake_tensor = get_first_fake_tensor(weight)
                else:
                    target_op = exir_ops.backend.tosa.CONV2D.default
                    pre_permute_dims = NHWC_ORDER
                    post_permute_dims = NHWC_INVERSE_ORDER
                    with graph_module.graph.inserting_before(node):
                        x = create_node(
                            graph=graph_module.graph,
                            op_target=exir_ops.edge.aten.permute_copy.default,
                            args=(x, list(pre_permute_dims)),
                            from_node=node,
                        )
                    input_tensor_for_tosa_fake = permute_fake_tensor_metadata(
                        input_fake_tensor, pre_permute_dims
                    )
                    x.meta["val"] = input_tensor_for_tosa_fake
                    weight = rewrite_weight(
                        permute_dims=NHWC_ORDER,
                        name_suffix="ohwi",
                    )
                    weight_fake_tensor = get_first_fake_tensor(weight)

                conv_args = (
                    x,
                    weight,
                    bias,
                    pad,
                    stride,
                    dilation,
                )

            input_zp, weight_zp = get_zero_points(node, (x, weight))
            conv_kwargs = {"local_bound": False, "acc_type": acc_type}

            # Compute fake tensor BEFORE materializing SymInts into FX nodes,
            # since the underlying op expects ints/SymInts (not FX Nodes).
            bias_fake_tensor = get_first_fake_tensor(bias) if bias else None
            tosa_node_fake_tensor = target_op(
                input_tensor_for_tosa_fake,
                weight_fake_tensor,
                bias_fake_tensor,
                *conv_args[3:],
                input_zp,
                weight_zp,
                **conv_kwargs,
            )

            if tosa_node_fake_tensor.dtype != output_dtype:
                raise ValueError(
                    f"{node.name} expected {output_dtype} convolution output, "
                    f"got {tosa_node_fake_tensor.dtype}"
                )

            # ``Graph.create_node`` rejects raw SymInts in call_function args.
            # If ``pad`` contains symbolic entries, materialize them into FX
            # nodes so the TOSA conv node references the producing graph
            # subgraph instead of holding raw SymInts.
            if isinstance(pad, (list, tuple)) and any(
                isinstance(p, torch.SymInt) for p in pad
            ):
                with graph_module.graph.inserting_before(node):
                    materialized_pad = materialize_symints(graph_module.graph, pad)
                new_conv_args = list(conv_args)
                new_conv_args[3] = materialized_pad
                conv_args = tuple(new_conv_args)

            with graph_module.graph.inserting_after(node):
                tosa_op = create_node(
                    graph=graph_module.graph,
                    op_target=target_op,
                    args=conv_args,
                    kwargs=conv_kwargs,
                    from_node=node,
                    inherit_qparams=True,
                )
            tosa_op.meta["val"] = tosa_node_fake_tensor
            tosa_op.args = (*tosa_op.args, input_zp, weight_zp)

            node_replacement, node_replacement_fake_tensor = (
                self._insert_output_conversion(
                    graph_module,
                    node,
                    tosa_op,
                    input_fake_tensor,
                    tosa_node_fake_tensor,
                )
            )

            if post_permute_dims is None:
                raise RuntimeError("Expected post permute dims for explicit layout")
            output_conversion_node = node_replacement
            post_permute_input = node_replacement
            squeeze_view: torch.fx.Node | None = None
            if spatial_rank == 1:
                squeezed_output_fake = cast(
                    FakeTensor, node_replacement_fake_tensor.squeeze(1)
                )
                special_dtype = node_replacement.meta.get(TosaSpecialDtype.meta_key())
                with graph_module.graph.inserting_after(node_replacement):
                    node_replacement = create_node(
                        graph=graph_module.graph,
                        op_target=exir_ops.edge.aten.view_copy.default,
                        args=(node_replacement, list(squeezed_output_fake.shape)),
                        from_node=node,
                    )
                node_replacement.meta["val"] = squeezed_output_fake
                if special_dtype:
                    node_replacement.meta[TosaSpecialDtype.meta_key()] = special_dtype
                squeeze_view = node_replacement
                post_permute_input = node_replacement
                node_replacement_fake_tensor = squeezed_output_fake

            with graph_module.graph.inserting_after(node_replacement):
                node_replacement = create_node(
                    graph=graph_module.graph,
                    op_target=exir_ops.edge.aten.permute_copy.default,
                    args=(node_replacement, list(post_permute_dims)),
                    from_node=node,
                )
            if special_dtype := post_permute_input.meta.get(
                TosaSpecialDtype.meta_key()
            ):
                node_replacement.meta[TosaSpecialDtype.meta_key()] = special_dtype
            node_replacement.meta["val"] = permute_fake_tensor_metadata(
                node_replacement_fake_tensor, post_permute_dims
            )

            is_a16w8_conv = (
                tosa_node_fake_tensor.dtype == torch.int32
                and input_fake_tensor.dtype == torch.int16
            )
            if is_a16w8_conv and spatial_rank != 1:
                # Preserve declared narrow quantization boundaries even when a
                # consumer subsequently rescales the result to INT32.
                #
                # Rank-three convolutions are excluded. The legacy Conv1d
                # expansion placed a rank-changing view between the convolution
                # and its INT32 consumers, so the convolution narrowed to its
                # exported output domain instead of forking. Forking here would
                # give each branch its own boundary rescale and permute, which
                # Vela materialises as a second full transpose of the output.
                self._insert_a16w8_output_branches(
                    graph_module,
                    node,
                    tosa_op,
                    tosa_node_fake_tensor,
                    output_conversion_node,
                    post_permute_dims,
                )
                # Only users not moved to widened branches remain on the
                # source node. Route those through the declared INT16 output,
                # or remove that branch when every consumer was moved.
                if node.users:
                    node.replace_all_uses_with(node_replacement)
                else:
                    graph_module.graph.erase_node(node_replacement)
                    if squeeze_view is not None:
                        graph_module.graph.erase_node(squeeze_view)
                    graph_module.graph.erase_node(output_conversion_node)
                a16w8_tosa_ops.append(tosa_op)
            else:
                node.replace_all_uses_with(node_replacement)

            graph_module.graph.erase_node(node)

        if a16w8_tosa_ops and get_context_spec().is_U55_subset:
            node_order = {
                node: index for index, node in enumerate(graph_module.graph.nodes)
            }
            for tosa_op in a16w8_tosa_ops:
                self._separate_u55_a16w8_output_rescales(
                    graph_module, tosa_op, node_order
                )

        if modified:
            graph_module.recompile()
            graph_module = super().call(graph_module).graph_module
        return PassResult(graph_module, modified)
