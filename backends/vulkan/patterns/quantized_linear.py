# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import operator
from typing import Any, Optional, Tuple

import executorch.backends.vulkan.utils as utils
import torch
import torch.nn.functional as F
from executorch.backends.transforms.utils import (
    create_constant_placeholder,
    get_param_tensor,
)
from executorch.backends.vulkan.patterns.pattern_registry import (
    PatternMatch,
    register_pattern_detector,
    register_pattern_replacement,
)
from executorch.backends.vulkan.patterns.weight_packing_utils import (
    pack_4bit_weight_tensor,
)
from executorch.exir import ExportedProgram
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.dialects.edge._ops import EdgeOpOverload
from torch.export.graph_signature import InputKind


def _keeps_last_dim(view_node: torch.fx.Node) -> bool:
    """True if `view_node` leaves its input's last dim unchanged."""
    src = view_node.args[0]
    assert isinstance(src, torch.fx.Node)
    return str(src.meta["val"].shape[-1]) == str(view_node.meta["val"].shape[-1])


Q4GSW_GROUP_SIZE_META = "vk_q4gsw_group_size"


class QuantizedLinearMatch(PatternMatch):
    def __init__(self, mm_node: torch.fx.Node) -> None:  # noqa: C901
        self.anchor_node = mm_node
        self.match_found = False
        self.all_nodes = [self.anchor_node]

        # addmm(bias, mat1, mat2) has a different arg layout than
        # mm(mat1, mat2) and linear(input, weight, bias?)
        is_addmm = self.anchor_node.target == exir_ops.edge.aten.addmm.default
        weight_arg_idx = 2 if is_addmm else 1
        input_arg_idx = 1 if is_addmm else 0

        const_node, arg_chain = utils.trace_args_until_placeholder(
            self.anchor_node.args[weight_arg_idx]
        )

        # mat2 is not a constant tensor - no match
        if const_node is None:
            return

        dequantize_weight_node = None
        # Search for a dequantize node in the arg chain of weight
        for node in arg_chain:
            if isinstance(node, torch.fx.Node) and utils.is_dequant_node(node):
                dequantize_weight_node = node
        # weight is not quantized - no match
        if dequantize_weight_node is None:
            return

        self.weight_node = const_node
        self.dequantize_weight_node = dequantize_weight_node
        self.all_nodes.extend(arg_chain)

        # By default, assume dequant node is from quantized_decomposed namespace
        scales_arg_idx = 1
        zeros_arg_idx = 2
        # torchao dequantize has a different function schema than quantized_decomposed
        if (
            self.dequantize_weight_node.target
            == exir_ops.edge.torchao.dequantize_affine.default
        ):
            scales_arg_idx = 2
            zeros_arg_idx = 3

        # Identify weight quantization parameter nodes
        self.weight_scales_node, arg_chain = utils.trace_args_until_placeholder(
            self.dequantize_weight_node.args[scales_arg_idx]
        )
        assert self.weight_scales_node is not None
        self.all_nodes.extend(arg_chain)

        self.weight_zeros_node, arg_chain = utils.trace_args_until_placeholder(
            self.dequantize_weight_node.args[zeros_arg_idx]
        )
        assert self.weight_zeros_node is not None
        self.all_nodes.extend(arg_chain)

        # Identify output node
        self.output_node = self.anchor_node

        # bmm with batch dim > 1 is not supported
        is_bmm = self.anchor_node.target == exir_ops.edge.aten.bmm.default
        if is_bmm and self.output_node.meta["val"].shape[0] != 1:
            return

        # Identify primary input node of the anchor. Due to decomposition of aten.linear
        # there may be a view_copy node between the original input tensor to the linear
        # op and the actual linear op node.
        anchor_primary_input_node = self.anchor_node.args[input_arg_idx]
        assert isinstance(anchor_primary_input_node, torch.fx.Node)

        # Skip potential view_copy between dq and linear. Only the view that
        # flattens the leading dims of a decomposed N-D linear may be skipped: the
        # fused op takes the N-D input and contracts its last dim, so a reshape that
        # changes the last dim (e.g. merging heads, [S, H, D] -> [S, H * D]) must
        # stay in the graph.
        if utils.is_view_copy_node(anchor_primary_input_node) and _keeps_last_dim(
            anchor_primary_input_node
        ):
            self.all_nodes.append(anchor_primary_input_node)
            anchor_primary_input_node = anchor_primary_input_node.args[
                0
            ]  # pyre-ignore[16]
            assert isinstance(anchor_primary_input_node, torch.fx.Node)

        # By default, assume that the input tensor is not quantized in any way
        self.quantize_input_node = None
        self.dequantize_input_node = None
        self.pattern_input_node = anchor_primary_input_node

        self.input_scales_node = None
        self.input_zeros_node = None

        scales_arg_idx = 1
        zeros_arg_idx = 2

        # If the primary input node comes from a dequantize node, that implies the input
        # input tensor is quantized (either statically or dynamically).
        if utils.is_dequant_node(anchor_primary_input_node):
            # Assume that this is a static quantization pattern; the input to the
            # pattern is a statically quantized int8 tensor.
            self.dequantize_input_node = anchor_primary_input_node
            self.all_nodes.append(self.dequantize_input_node)
            input_to_dq_node = self.dequantize_input_node.args[0]
            self.pattern_input_node = input_to_dq_node

            # torchao dequantize has a slightly different function schema
            if (
                self.dequantize_input_node.target
                == exir_ops.edge.torchao.dequantize_affine.default
            ):
                scales_arg_idx = 2
                zeros_arg_idx = 3

            self.input_scales_node = self.dequantize_input_node.args[scales_arg_idx]
            self.input_zeros_node = self.dequantize_input_node.args[zeros_arg_idx]

            # Check for dynamic quantization: input scales are dynamically
            # computed via a choose_qparams op
            if utils.is_quant_node(input_to_dq_node) and utils.is_dynamic_qscale(
                self.input_scales_node
            ):
                self.quantize_input_node = input_to_dq_node
                self.all_nodes.append(self.quantize_input_node)
                self.pattern_input_node = self.quantize_input_node.args[0]

        # The implementation has a limitation that input channels must be a
        # multiple of 4. This is to ensure that data loads are aligned well with
        # texel boundaries. If this is not true, then don't match the pattern.
        in_channels = self.pattern_input_node.meta["val"].shape[-1]
        if in_channels % 4 != 0:
            return

        # Identify bias node, if applicable
        self.bias_node = None
        if self.anchor_node.target == exir_ops.edge.aten.addmm.default:
            self.bias_node, arg_chain = utils.trace_args_until_placeholder(
                self.anchor_node.args[0]
            )
            assert self.bias_node is not None
            self.all_nodes.extend(arg_chain)
        elif self.anchor_node.target == exir_ops.edge.aten.linear.default:
            if len(self.anchor_node.args) > 2 and self.anchor_node.args[2] is not None:
                self.bias_node, arg_chain = utils.trace_args_until_placeholder(
                    self.anchor_node.args[2]
                )
                if self.bias_node is not None:
                    self.all_nodes.extend(arg_chain)

        # If input is not quantized, then we are done
        if self.dequantize_input_node is None:
            self.match_found = True
            return

        # Check if the output is also quantized (q → dq → linear → q pattern)
        # Also handle fused linear+relu (q → dq → linear → relu → q pattern)
        # Due to decomposition of aten.linear for 3D+ inputs, there may be a
        # view_copy between the mm output and the quantize node.
        self.quantize_output_node = None
        self.output_scales_node = None
        self.output_zeros_node = None
        self.relu_node = None
        self.output_view_copy_node = None
        if len(self.output_node.users) == 1:
            cur_node = list(self.output_node.users)[0]
            # Skip potential view_copy between linear and output quantize. Only
            # the view that restores the leading dims of a decomposed N-D linear
            # belongs to the pattern: the fused op replaces `output_node` and
            # produces input.shape[:-1] + [N], so any other reshape that follows
            # the linear must stay in the graph.
            if (
                utils.is_view_copy_node(cur_node)
                and len(cur_node.users) == 1
                and self._is_restoring_view(cur_node)
            ):
                self.output_view_copy_node = cur_node
                self.all_nodes.append(self.output_view_copy_node)
                self.output_node = self.output_view_copy_node
                cur_node = list(cur_node.users)[0]
            if cur_node.target == exir_ops.edge.aten.relu.default:
                self.relu_node = cur_node
                if len(cur_node.users) == 1:
                    cur_node = list(cur_node.users)[0]
                else:
                    cur_node = None
            if cur_node is not None and utils.is_quant_node(cur_node):
                self.quantize_output_node = cur_node
                self.output_scales_node = self.quantize_output_node.args[1]
                self.output_zeros_node = self.quantize_output_node.args[2]

        self.match_found = True

    def _is_restoring_view(self, view_node: torch.fx.Node) -> bool:
        """True if `view_node` has the fused op's output shape, input.shape[:-1] + [N]."""
        in_shape = self.pattern_input_node.meta["val"].shape
        out_shape = self.anchor_node.meta["val"].shape
        expected = list(in_shape[:-1]) + [out_shape[-1]]
        actual = list(view_node.meta["val"].shape)
        return len(expected) == len(actual) and all(
            str(a) == str(b) for a, b in zip(expected, actual)
        )

    def is_weight_only_quantized(self) -> bool:
        return self.dequantize_input_node is None

    def has_output_quantization(self) -> bool:
        return (
            hasattr(self, "quantize_output_node")
            and self.quantize_output_node is not None
        )

    def is_weight_pergroup_quantized(self) -> bool:
        weight_shape = self.weight_node.meta["val"].shape
        scales_shape = self.weight_scales_node.meta["val"].shape
        if len(scales_shape) != 2:
            return False

        # Check that:
        # height dim of scales is same as height dim of weight (N / output channels dim)
        # width dim of weight (K / in channels dim) is divisible by width dim of scales
        # (number of quantization groups)
        return scales_shape[-2] == weight_shape[-2] and (
            weight_shape[-1] % scales_shape[-1] == 0
        )

    def is_weight_perchannel_quantized(self, allow_keepdim: bool = False) -> bool:
        """`allow_keepdim` also accepts torchao's [N, 1] scales. It is off by
        default because the static input routes would pad those along the wrong
        dim."""
        weight_shape = self.weight_node.meta["val"].shape
        scales_shape = self.weight_scales_node.meta["val"].shape
        if allow_keepdim and len(scales_shape) == 2 and scales_shape[-1] == 1:
            scales_shape = scales_shape[:1]
        if len(scales_shape) != 1:
            return False

        # scales should have same size as weight's output channels dim
        return scales_shape[0] == weight_shape[-2]

    def is_weight_4bit_quantized(self) -> bool:
        # Read the quant range from the dequantize node's arguments, since the
        # detector has no access to the weight data.
        node = self.dequantize_weight_node
        arg_names = [arg.name for arg in node.target._schema.arguments]
        args = {**dict(zip(arg_names, node.args)), **node.kwargs}
        quant_min, quant_max = args.get("quant_min"), args.get("quant_max")
        if quant_min is None or quant_max is None:
            return False
        return quant_min >= -8 and quant_max <= 7

    def has_fused_op(self) -> bool:
        """Whether this match becomes an op the runtime can run, through
        replace_quantized_linear_patterns or FuseQuantizedOpsTransform. The
        partitioner delegates every node of a match, so a match without one
        would leave its dequantize nodes, which have no Vulkan implementation,
        in the delegate."""
        if Q4GSW_GROUP_SIZE_META in self.weight_node.meta:
            # Already packed by an earlier match of the same weight.
            return self.is_weight_only_quantized()
        if self.is_input_static_per_tensor_quantized():
            return self.is_weight_perchannel_quantized()
        if self.is_weight_only_quantized() and utils.is_dequant_per_channel_node(
            self.dequantize_weight_node
        ):
            # FuseQuantizedOpsTransform: _weight_int8pack_mm or linear_qcs4w.
            return self.is_weight_perchannel_quantized()
        if not (
            self.is_weight_pergroup_quantized() and self.is_weight_4bit_quantized()
        ):
            return False
        if self.is_weight_only_quantized():
            # linear_q4gsw packs the weights in blocks of 4 output channels.
            return self.weight_node.meta["val"].shape[-2] % 4 == 0
        return self.is_input_dynamic_perchannel_quantized()

    def is_linear_q8csw(self) -> bool:
        """Whether this is a torchao 8-bit per-channel weight-only linear, which
        the quantized_linear_q8csw pattern fuses into linear_q8csw. Disjoint
        from has_fused_op(): PT2E dequantize_per_channel weight-only linears are
        left to FuseQuantizedOpsTransform, and torchao 4-bit ones to linear_q4gsw.
        """
        return (
            self.is_weight_only_quantized()
            and self.dequantize_weight_node.target
            == exir_ops.edge.torchao.dequantize_affine.default
            and self.weight_node.meta["val"].dtype == torch.int8
            and not self.is_weight_4bit_quantized()
            and self.is_weight_perchannel_quantized(allow_keepdim=True)
        )

    def is_input_static_per_tensor_quantized(self) -> bool:
        if self.dequantize_input_node is None:
            return False

        # For static quantization per tensor quantization, the scales and zeros
        # are scalars.
        return isinstance(self.input_scales_node, float)

    def is_input_dynamic_perchannel_quantized(self) -> bool:
        if self.dequantize_input_node is None:
            return False

        if not isinstance(self.input_scales_node, torch.fx.Node):
            return False

        # For dynamic quantization, input scale node should be a getitem operator
        # retrieving the output of a choose_qparams op
        if self.input_scales_node.target != operator.getitem:
            return False

        # The getitem node should be retrieving from a choose_qparams op
        if not utils.is_choose_qparams_node(self.input_scales_node.args[0]):
            return False

        scales_shape = self.input_scales_node.meta["val"].shape
        input_shape = self.pattern_input_node.meta["val"].shape

        return input_shape[-2] == scales_shape[-1]


def choose_qparams_used_only_by_dq8ca_linear(node: torch.fx.Node) -> bool:
    if node.target != exir_ops.edge.torchao.choose_qparams_affine.default:
        return False
    if not node.users or not node.args or node.kwargs:
        return False
    input_node = node.args[0]
    if not isinstance(input_node, torch.fx.Node):
        return False
    for getitem in node.users:
        if (
            getitem.target != operator.getitem
            or len(getitem.args) != 2
            or not isinstance(getitem.args[1], int)
            or getitem.args[1] not in (0, 1)
            or not getitem.users
        ):
            return False
        qparam_arg_idx = 1 + getitem.args[1]
        for consumer in getitem.users:
            if (
                consumer.target != exir_ops.edge.et_vk.linear_dq8ca_q4gsw.default
                or len(consumer.args) < 3
                or consumer.args[0] is not input_node
                or consumer.args[qparam_arg_idx] is not getitem
                or consumer.args.count(getitem) != 1
                or consumer.kwargs
            ):
                return False
    return True


def mark_choose_qparams_for_linear(graph_module: torch.fx.GraphModule) -> int:
    marked = 0
    for node in graph_module.graph.nodes:
        if choose_qparams_used_only_by_dq8ca_linear(node):
            node.target = exir_ops.edge.et_vk.choose_qparams_affine_for_linear.default
            marked += 1
    return marked


linear_anchor_nodes = {
    exir_ops.edge.aten.linear.default,
    exir_ops.edge.aten.mm.default,
    exir_ops.edge.aten.addmm.default,
    exir_ops.edge.aten.bmm.default,
}


@register_pattern_detector("quantized_linear")
def find_quantized_linear_patterns(
    node: torch.fx.Node,
) -> Optional[QuantizedLinearMatch]:
    if node.target not in linear_anchor_nodes:
        return None

    matched_pattern = QuantizedLinearMatch(node)
    if matched_pattern.match_found and matched_pattern.has_fused_op():
        return matched_pattern

    return None


# A separate pattern so that backends without a linear_q8csw kernel (WebGPU) can
# skip it while keeping the other quantized linear routes.
@register_pattern_detector("quantized_linear_q8csw")
def find_linear_q8csw_patterns(
    node: torch.fx.Node,
) -> Optional[QuantizedLinearMatch]:
    if node.target not in linear_anchor_nodes:
        return None

    matched_pattern = QuantizedLinearMatch(node)
    if matched_pattern.match_found and matched_pattern.is_linear_q8csw():
        return matched_pattern

    return None


##
## Constant tensor manipulation
##


def compute_per_group_sums(weight_tensor: torch.Tensor, group_size: int):
    """
    Compute the sum of weights per quantization group.

    Args:
        weight_tensor (torch.Tensor): Tensor of shape [out_channels, in_channels], dtype int8.
        group_size (int): Number of input channels per quantization group.

    Returns:
        torch.Tensor: Tensor of shape [num_groups, out_channels], where num_groups = in_channels // group_size.
    """
    out_channels, in_channels = weight_tensor.shape
    num_groups = in_channels // group_size
    # Reshape to [out_channels, num_groups, group_size]
    reshaped = weight_tensor.view(out_channels, num_groups, group_size)
    # Sum over group_size dimension to get [out_channels, num_groups]
    sums = reshaped.sum(dim=2)
    # Transpose to [num_groups, out_channels]
    sums = sums.transpose(0, 1).contiguous()
    # Pad out_channels dim (dim=1) to be a multiple of 8 if needed
    out_channels = sums.shape[1]
    if out_channels % 8 != 0:
        num_pad = 8 - (out_channels % 8)
        sums = F.pad(sums, (0, num_pad))

    return sums.to(torch.int32).contiguous()


##
## Pattern Replacement
##


def insert_weight_only_linear_op(
    ep: ExportedProgram,
    graph_module: torch.fx.GraphModule,
    match: QuantizedLinearMatch,
    target: EdgeOpOverload,
    args: Tuple[Any, ...],
):
    """Pads the bias to a multiple of 4, then replaces the match's output with
    a call to `target`."""
    if match.bias_node is not None:
        bias_tensor = get_param_tensor(ep, match.bias_node)
        if bias_tensor is not None:
            utils.align_width_and_update_state_dict(ep, match.bias_node, bias_tensor)

    with graph_module.graph.inserting_before(match.output_node):
        linear_node = graph_module.graph.create_node("call_function", target, args=args)

    linear_node.meta["val"] = match.output_node.meta["val"]
    match.output_node.replace_all_uses_with(linear_node)


def dequantize_weight_to_constant(
    ep: ExportedProgram,
    graph_module: torch.fx.GraphModule,
    match: QuantizedLinearMatch,
):
    """Replaces the weight's dequantize node with its result as a float
    constant, leaving a float linear."""
    dq_node = match.dequantize_weight_node
    args, kwargs = torch.fx.map_arg(
        (dq_node.args, dq_node.kwargs),
        lambda n: get_param_tensor(ep, n),
    )
    data = dq_node.target(*args, **kwargs)

    first_graph_node = list(graph_module.graph.nodes)[0]
    with graph_module.graph.inserting_before(first_graph_node):
        name = utils.get_tensor_name(ep, match.weight_node) + "_dequantized"
        weight_node = create_constant_placeholder(
            exp_program=ep,
            graph=graph_module.graph,
            kind=InputKind.PARAMETER,
            name=name.replace(".", "_"),
            data=data,
        )
    dq_node.replace_all_uses_with(weight_node)


@register_pattern_replacement("quantized_linear_q8csw")
def replace_linear_q8csw_patterns(
    ep: ExportedProgram,
    graph_module: torch.fx.GraphModule,
    match: QuantizedLinearMatch,
):
    weight_zeros_tensor = get_param_tensor(ep, match.weight_zeros_node)
    assert weight_zeros_tensor is not None
    # The detector cannot read the zero points. linear_q8csw is symmetric, so a
    # linear with non-zero ones runs as a float linear instead.
    if not bool(torch.all(weight_zeros_tensor == 0)):
        dequantize_weight_to_constant(ep, graph_module, match)
        return

    weight_scales_tensor = get_param_tensor(ep, match.weight_scales_node)
    assert weight_scales_tensor is not None
    # The kernel takes [N] scales; torchao stores them as [N, 1]. Pad to a
    # multiple of 4 so GPU shader reads don't go OOB.
    if utils.register_param_mutation(
        ep, match.weight_scales_node, "8 bit per-channel linear scales"
    ):
        utils.align_width_and_update_state_dict(
            ep,
            match.weight_scales_node,
            weight_scales_tensor.reshape(-1).contiguous(),
            force_update=True,
        )

    insert_weight_only_linear_op(
        ep,
        graph_module,
        match,
        exir_ops.edge.et_vk.linear_q8csw.default,
        (
            match.pattern_input_node,
            match.weight_node,
            match.weight_scales_node,
            match.bias_node,
        ),
    )


def make_linear_q4gsw_op(
    ep: ExportedProgram,
    graph_module: torch.fx.GraphModule,
    match: QuantizedLinearMatch,
    weight_tensor: torch.Tensor,
    weight_scales_tensor: torch.Tensor,
    group_size: Optional[int] = None,
):
    if group_size is None:
        num_groups = weight_scales_tensor.shape[-1]
        in_channels = weight_tensor.shape[-1]
        group_size = in_channels // num_groups
    # A weight used by several linears (e.g. a module called more than once) is
    # packed on its first match; later matches see the packed tensor, so remember
    # the group size on the weight for them.
    match.weight_node.meta[Q4GSW_GROUP_SIZE_META] = group_size

    if utils.register_param_mutation(ep, match.weight_node, "4 bit linear weight"):
        weight_tensor = pack_4bit_weight_tensor(weight_tensor)
        # Use this function for convenience to update the state dict with the packed
        # weight tensor. Alignment will already have been done in the above function.
        weight_tensor = utils.align_width_and_update_state_dict(
            ep, match.weight_node, weight_tensor, align_to=1, force_update=True
        )

    # Also transpose the weight scales tensor to shape [num_groups, N]
    if utils.register_param_mutation(
        ep, match.weight_scales_node, "4 bit linear scales"
    ):
        weight_scales_tensor = weight_scales_tensor.transpose(0, 1).contiguous()
        utils.align_width_and_update_state_dict(
            ep,
            match.weight_scales_node,
            weight_scales_tensor,
            force_update=True,
        )

    insert_weight_only_linear_op(
        ep,
        graph_module,
        match,
        exir_ops.edge.et_vk.linear_q4gsw.default,
        (
            match.pattern_input_node,
            match.weight_node,
            match.weight_scales_node,
            group_size,
            match.bias_node,
        ),
    )


def make_linear_dq8ca_q4gsw_op(
    ep: ExportedProgram,
    graph_module: torch.fx.GraphModule,
    match: QuantizedLinearMatch,
    weight_tensor: torch.Tensor,
    weight_scales_tensor: torch.Tensor,
):
    num_groups = weight_scales_tensor.shape[-1]
    in_channels = weight_tensor.shape[-1]
    group_size = in_channels // num_groups

    # Compute per quant group sums before packing the weight tensor
    sum_per_quant_group = compute_per_group_sums(weight_tensor, group_size)

    if utils.register_param_mutation(ep, match.weight_node, "4 bit linear weight"):
        weight_tensor = pack_4bit_weight_tensor(weight_tensor)
        # Use this function for convenience to update the state dict with the packed
        # weight tensor. Alignment will already have been done in the above function.
        weight_tensor = utils.align_width_and_update_state_dict(
            ep, match.weight_node, weight_tensor, align_to=1, force_update=True
        )

    # Also transpose the weight scales tensor to shape [num_groups, N]
    if utils.register_param_mutation(
        ep, match.weight_scales_node, "4 bit linear scales"
    ):
        weight_scales_tensor = weight_scales_tensor.transpose(0, 1).contiguous()
        utils.align_width_and_update_state_dict(
            ep,
            match.weight_scales_node,
            weight_scales_tensor,
            force_update=True,
        )

    # Pad bias to multiple of 4 if present
    if match.bias_node is not None:
        bias_tensor = get_param_tensor(ep, match.bias_node)
        if bias_tensor is not None:
            utils.align_width_and_update_state_dict(ep, match.bias_node, bias_tensor)

    first_graph_node = list(graph_module.graph.nodes)[0]
    with graph_module.graph.inserting_before(first_graph_node):
        weight_tensor_name = utils.get_tensor_name(ep, match.weight_node)
        # Pre-compute the weight sums which are needed to apply activation zero point
        # when using integer accumulation.
        sums_name = weight_tensor_name + "_sums"
        # Sanitize the name
        sums_name = sums_name.replace(".", "_")

        weight_sums_node = create_constant_placeholder(
            exp_program=ep,
            graph=graph_module.graph,
            kind=InputKind.PARAMETER,
            name=sums_name,
            data=sum_per_quant_group,
        )

    with graph_module.graph.inserting_before(match.output_node):
        qlinear_node = graph_module.graph.create_node(
            "call_function",
            exir_ops.edge.et_vk.linear_dq8ca_q4gsw.default,
            args=(
                match.pattern_input_node,
                match.input_scales_node,
                match.input_zeros_node,
                match.weight_node,
                weight_sums_node,
                match.weight_scales_node,
                group_size,
                match.bias_node,
            ),
        )

    qlinear_node.meta["val"] = match.output_node.meta["val"]
    match.output_node.replace_all_uses_with(qlinear_node)


def make_linear_q8ta_q8csw_custom_op(
    ep: ExportedProgram,
    graph_module: torch.fx.GraphModule,
    match: QuantizedLinearMatch,
    weight_tensor: torch.Tensor,
):
    # Pad weight_scales to multiple of 4 so GPU shader reads don't go OOB
    weight_scales_tensor = get_param_tensor(ep, match.weight_scales_node)
    assert weight_scales_tensor is not None
    utils.align_width_and_update_state_dict(
        ep, match.weight_scales_node, weight_scales_tensor
    )

    # Pad bias to multiple of 4 if present
    if match.bias_node is not None:
        bias_tensor = get_param_tensor(ep, match.bias_node)
        if bias_tensor is not None:
            utils.align_width_and_update_state_dict(ep, match.bias_node, bias_tensor)

    first_graph_node = list(graph_module.graph.nodes)[0]
    with graph_module.graph.inserting_before(first_graph_node):
        weight_tensor_name = utils.get_tensor_name(ep, match.weight_node)
        # Pre-compute the weight sums which are needed to apply activation zero point
        # when using integer accumulation.
        sum_per_output_channel = weight_tensor.sum(dim=1).to(torch.int32).contiguous()

        # Pad weight sums to align OC to multiple of 4
        oc = sum_per_output_channel.shape[0]
        if oc % 4 != 0:
            num_padding = 4 - (oc % 4)
            sum_per_output_channel = F.pad(
                sum_per_output_channel, (0, num_padding)
            ).contiguous()

        sums_name = weight_tensor_name + "_sums"
        # Sanitize the name
        sums_name = sums_name.replace(".", "_")

        weight_sums_node = create_constant_placeholder(
            exp_program=ep,
            graph=graph_module.graph,
            kind=InputKind.PARAMETER,
            name=sums_name,
            data=sum_per_output_channel,
        )

    with graph_module.graph.inserting_before(match.output_node):
        qlinear_node = graph_module.graph.create_node(
            "call_function",
            exir_ops.edge.et_vk.linear_q8ta_q8csw.default,
            args=(
                match.pattern_input_node,
                match.input_scales_node,
                match.input_zeros_node,
                match.weight_node,
                weight_sums_node,
                match.weight_scales_node,
                match.bias_node,
            ),
        )

    qlinear_node.meta["val"] = match.output_node.meta["val"]
    match.output_node.replace_all_uses_with(qlinear_node)


def make_q8ta_linear_custom_op(
    ep: ExportedProgram,
    graph_module: torch.fx.GraphModule,
    match: QuantizedLinearMatch,
    weight_tensor: torch.Tensor,
):
    # Pad weight_scales to multiple of 4 so GPU shader reads don't go OOB
    weight_scales_tensor = get_param_tensor(ep, match.weight_scales_node)
    assert weight_scales_tensor is not None
    utils.align_width_and_update_state_dict(
        ep, match.weight_scales_node, weight_scales_tensor
    )

    # Pad bias to multiple of 4 if present
    if match.bias_node is not None:
        bias_tensor = get_param_tensor(ep, match.bias_node)
        if bias_tensor is not None:
            utils.align_width_and_update_state_dict(ep, match.bias_node, bias_tensor)

    first_graph_node = list(graph_module.graph.nodes)[0]
    with graph_module.graph.inserting_before(first_graph_node):
        weight_tensor_name = utils.get_tensor_name(ep, match.weight_node)
        sum_per_output_channel = weight_tensor.sum(dim=1).to(torch.int32).contiguous()

        # Pad weight sums to align OC to multiple of 4
        oc = sum_per_output_channel.shape[0]
        if oc % 4 != 0:
            num_padding = 4 - (oc % 4)
            sum_per_output_channel = F.pad(
                sum_per_output_channel, (0, num_padding)
            ).contiguous()

        sums_name = weight_tensor_name + "_sums"
        sums_name = sums_name.replace(".", "_")

        weight_sums_node = create_constant_placeholder(
            exp_program=ep,
            graph=graph_module.graph,
            kind=InputKind.PARAMETER,
            name=sums_name,
            data=sum_per_output_channel,
        )

    # Use gemv variant when batch size is 1
    input_shape = match.pattern_input_node.meta["val"].shape
    batch_size = input_shape[-2] if len(input_shape) >= 2 else 1
    if batch_size == 1:
        op_target = exir_ops.edge.et_vk.q8ta_linear_gemv.default
    else:
        op_target = exir_ops.edge.et_vk.q8ta_linear.default

    with graph_module.graph.inserting_before(match.output_node):
        qlinear_node = graph_module.graph.create_node(
            "call_function",
            op_target,
            args=(
                match.pattern_input_node,
                match.input_scales_node,
                match.input_zeros_node,
                match.weight_node,
                weight_sums_node,
                match.weight_scales_node,
                match.output_scales_node,
                match.output_zeros_node,
                match.bias_node,
                "relu" if match.relu_node is not None else "none",
            ),
        )

    qlinear_node.meta["val"] = match.quantize_output_node.meta["val"]
    match.quantize_output_node.replace_all_uses_with(qlinear_node)


@register_pattern_replacement("quantized_linear")
def replace_quantized_linear_patterns(
    ep: ExportedProgram,
    graph_module: torch.fx.GraphModule,
    match: QuantizedLinearMatch,
):
    # Extract relevant tensors
    weight_tensor = get_param_tensor(ep, match.weight_node)
    assert weight_tensor is not None

    assert match.weight_scales_node is not None
    weight_scales_tensor = get_param_tensor(ep, match.weight_scales_node)
    assert weight_scales_tensor is not None

    assert match.weight_zeros_node is not None
    weight_zeros_tensor = get_param_tensor(ep, match.weight_zeros_node)
    assert weight_zeros_tensor is not None

    # Route to appropriate custom op.
    seen_group_size = match.weight_node.meta.get(Q4GSW_GROUP_SIZE_META)
    if seen_group_size is not None and match.is_weight_only_quantized():
        make_linear_q4gsw_op(
            ep,
            graph_module,
            match,
            weight_tensor,
            weight_scales_tensor,
            seen_group_size,
        )
        return
    if (
        match.is_input_static_per_tensor_quantized()
        and match.is_weight_perchannel_quantized()
        and match.has_output_quantization()
    ):
        make_q8ta_linear_custom_op(ep, graph_module, match, weight_tensor)
        return

    if (
        match.is_weight_only_quantized()
        and match.is_weight_pergroup_quantized()
        and utils.is_in_4bit_range(weight_tensor)
    ):
        make_linear_q4gsw_op(
            ep, graph_module, match, weight_tensor, weight_scales_tensor
        )
    elif (
        match.is_input_dynamic_perchannel_quantized()
        and match.is_weight_pergroup_quantized()
        and utils.is_in_4bit_range(weight_tensor)
    ):
        make_linear_dq8ca_q4gsw_op(
            ep, graph_module, match, weight_tensor, weight_scales_tensor
        )
    elif (
        match.is_input_static_per_tensor_quantized()
        and match.is_weight_perchannel_quantized()
    ):
        make_linear_q8ta_q8csw_custom_op(ep, graph_module, match, weight_tensor)
