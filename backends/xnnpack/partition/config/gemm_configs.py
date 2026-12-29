# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
from itertools import chain
from typing import cast, Dict, List, Optional, Tuple

import torch
from executorch.backends.transforms import get_shape
from executorch.backends.xnnpack.operators.quant_params import QuantParams
from executorch.backends.xnnpack.partition.config.xnnpack_config import (
    ConfigPrecisionType,
    XNNPartitionerConfig,
)
from executorch.backends.xnnpack.utils.quant_utils import (
    extract_qdq_affine_op_args_for_decomposed_ops,
    is_affine_qdq,
    is_dequant,
    is_dynamic_qdq,
    is_per_channel,
    is_per_channel_group,
    is_per_tensor,
    is_qparam,
    is_quant,
)
from executorch.backends.xnnpack.utils.utils import (
    COMPUTED_PARAM_TAG,
    conv3d_rejection_reason,
    get_input_node,
    is_depthwise_conv,
    is_full_volume_conv3d,
    is_getitem,
    is_node,
    is_param_node,
)
from executorch.exir.backend.canonical_partitioners.config_partitioner import (
    format_target_name,
)
from executorch.exir.backend.utils import WhyNoPartition
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.dialects.edge._ops import EdgeOpOverload
from torch._prims_common import suggest_memory_format
from torch.export import ExportedProgram
from torch.fx.experimental.symbolic_shapes import free_symbols, statically_known_true
from torch.fx.passes.utils.fuser_utils import validate_partition
from torch.fx.passes.utils.source_matcher_utils import (
    get_source_partitions,
    SourcePartition,
)

logger = logging.getLogger(__name__)
why = WhyNoPartition(logger=logger)


def get_static_param_deps(  # noqa: C901
    ep: ExportedProgram, node: torch.fx.Node, user: torch.fx.Node
) -> Optional[List[torch.fx.Node]]:
    """
    Returns the nodes to partition with user for node to be a static param, or
    None. That is node itself if it is a param. Otherwise it is node and the
    unmutated params it is computed from with pure ATen ops, such as the weight
    of a conv under weight_norm. Preprocess folds node into a param that
    replaces them without growing the program, so only node and the params may
    have users outside of the computation, and only user, and node may not be
    larger than the params it frees. The computing nodes add user's name to
    their COMPUTED_PARAM_TAG set.

    The other outputs of a multi-output op in the computation, such as the
    split of nn.MultiheadAttention's packed in_proj_weight, may also be used,
    as the same argument of GEMMs like user. They count toward the size, and
    GEMMConfig.check_constraints accepts user only together with those GEMMs.
    """
    if is_param_node(ep, node):
        return [node]

    signature = ep.graph_signature
    mutated_buffers = set(signature.buffers_to_mutate.values())
    deps = {}
    pending = [node]
    while pending:
        dep = pending.pop()
        if dep in deps:
            continue
        deps[dep] = None
        if dep.op == "placeholder" and is_param_node(ep, dep):
            if signature.inputs_to_buffers.get(dep.name) in mutated_buffers:
                why(user, f"{dep} is a mutated buffer")
                return None
            # Folding would move data tagged for an external file into the PTE.
            if dep.meta.get("custom", {}).get("delegate_constant_tag") is not None:
                why(user, f"{dep} is tagged for an external data file")
                return None
            continue
        # Preprocess runs these ops on CPU, and a custom op may only have a fake kernel.
        if (
            dep.op != "call_function"
            or dep.is_impure()
            or is_quant(dep)
            or is_dequant(dep)
            or is_qparam(dep)
            or not (
                is_getitem(dep)
                or (
                    isinstance(dep.target, (torch._ops.OpOverload, EdgeOpOverload))
                    and dep.target.namespace in ("aten", "dim_order_ops")
                )
            )
        ):
            why(user, f"{dep} is neither a param nor an op that can be folded into one")
            return None
        pending.extend(dep.all_input_nodes)

    # By name, as to_edge_transform_and_lower renames the GEMMs it keeps from
    # decomposing while it checks them.
    kind = format_target_name(user.target.__name__)
    positions = [arg is node for arg in user.args]
    shared = []
    for dep in deps:
        for u in dep.users:
            if u in deps or (u is user and (dep is node or dep.op == "placeholder")):
                continue
            if (
                is_getitem(u)
                and u.users
                and all(
                    gemm.op == "call_function"
                    and format_target_name(gemm.target.__name__) == kind
                    and [arg is u for arg in gemm.args] == positions
                    for gemm in u.users
                )
            ):
                shared.append(u)
                continue
            why(user, f"{dep} is also used by {u}")
            return None
    removed = [dep for dep in deps if dep.op == "placeholder" and user not in dep.users]
    folded = sum(n.meta["val"].nbytes for n in [node, *shared])
    if folded > sum(param.meta["val"].nbytes for param in removed):
        why(user, f"folding {node} would grow the program")
        return None

    for dep in deps:
        if dep.op == "call_function":
            dep.meta.setdefault(COMPUTED_PARAM_TAG, set()).add(user.name)
    return list(deps)


class GEMMConfig(XNNPartitionerConfig):
    """
    GEMM-like ops like Convolution, Addmm, Linear, mostly behave in the same way, in which we
    have some weight, bias, and activation node. The only difference between these types
    of ops are that the weight, bias, and activations are in different indicies of the
    nodes arguments, this class helps to generalize the logic needed to partition these
    different ops
    """

    def __init__(self, weight_idx, bias_idx, act_idx, fused_acts, **kwargs):
        super().__init__(**kwargs)
        self.weight_idx = weight_idx
        self.bias_idx = bias_idx
        self.act_idx = act_idx
        self.fused_acts = fused_acts

    def check_constraints(self, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        """
        GEMMs whose weights or biases are outputs of one multi-output op end up
        in one partition, where preprocess folds the op. So node is accepted
        only together with all of them, and only if that partition has no node
        with too many dims and creates no cycle.
        """
        group: Dict[torch.fx.Node, List[torch.fx.Node]] = {}
        pending = [node]
        while pending:
            gemm = pending.pop()
            if gemm in group:
                continue
            deps = self._check_gemm(gemm, ep)
            if deps is None:
                if gemm is not node:
                    why(
                        node,
                        f"{gemm}, which shares a weight or bias computation with it, is not partitioned",
                    )
                return False
            group[gemm] = deps
            for dep in deps:
                for item in dep.users:
                    if is_getitem(item) and item not in deps:
                        pending.extend(
                            user
                            for user in item.users
                            if user.op == "call_function"
                            and format_target_name(user.target.__name__)
                            == self.target_name
                        )
        if len(group) == 1:
            return True

        partition = list(chain(group, *group.values()))
        # get_partition rejects a GEMM whose partition has a node with too many dims.
        for n in partition:
            if not self._check_tensor_ranks(n):
                why(
                    node,
                    f"merged with the GEMMs that share its weight or bias computation, its partition takes {n}, which has too many dims",
                )
                return False
        if not validate_partition([n for n in partition if n.op != "placeholder"]):
            why(
                node,
                "merging it with the GEMMs that share its weight or bias computation creates a cycle",
            )
            return False
        return True

    def _check_gemm(
        self, node: torch.fx.Node, ep: ExportedProgram
    ) -> Optional[List[torch.fx.Node]]:
        """
        Returns the dependencies of a single GEMM, or None if it is rejected.
        check_constraints runs this on every GEMM of a group, so subclasses add
        their checks here.
        """
        if not self.check_common_constraints(node, ep):
            # short circuit if we don't pass common constraints
            return None

        is_valid, deps = self.get_deps(node, ep)
        return deps if is_valid else None

    def get_node_and_deps(
        self, node: torch.fx.Node, ep: ExportedProgram
    ) -> List[torch.fx.Node]:
        partition = [node]
        _, deps = self.get_deps(node, ep)
        partition.extend(deps)

        return partition

    def get_partition(
        self, node: torch.fx.Node, ep: ExportedProgram
    ) -> List[torch.fx.Node]:
        partition = super().get_partition(node, ep)
        if (
            partition
            and self.force_non_static_weights_for_f32_linear
            and self.target_name in ("linear.default", "addmm.default", "mm.default")
            and node.meta["val"].dtype == torch.bfloat16
            and self._detect_precision(node) == ConfigPrecisionType.FP32
        ):
            logger.warning(
                "%s keeps its parameters constant despite force_non_static_weights_for_f32_linear "
                "because XNNPACK requires static BF16 fully connected weights and bias.",
                node,
            )
        return partition

    def get_original_aten(self) -> Optional[torch._ops.OpOverload]:
        return None

    def _detect_precision(self, node: torch.fx.Node) -> ConfigPrecisionType:
        weight = get_input_node(node, self.weight_idx)

        if not is_dequant(weight):
            return ConfigPrecisionType.FP32

        activation = get_input_node(node, self.act_idx)
        if is_dynamic_qdq(activation):
            return ConfigPrecisionType.DYNAMIC_QUANT

        return ConfigPrecisionType.STATIC_QUANT

    def _use_non_static_linear_params(
        self, node: torch.fx.Node, precision: ConfigPrecisionType
    ) -> bool:
        # XNNPACK accepts non-static fully connected weights in fp16 and fp32.
        return (
            self.force_non_static_weights_for_f32_linear
            and precision == ConfigPrecisionType.FP32
            and node.meta["val"].dtype in (torch.float16, torch.float32)
        )

    def _overwrite_precision(self, node: torch.fx.Node):
        precision = self._detect_precision(node)
        if precision not in self.enabled_precision_types:
            # detected precision is not enabled, try to partition it as fp32
            if self.enabled_precision_types == [ConfigPrecisionType.FP32]:
                # when only fp32 is enabled, then we can still partition fp32 gemms
                # even with in a quantized graph
                if precision in [
                    ConfigPrecisionType.STATIC_QUANT,
                    ConfigPrecisionType.DYNAMIC_QUANT,
                ]:
                    precision = ConfigPrecisionType.FP32
                    logging.info(f"Overwriting precision, partitioning {node} as FP32")
                    return True, precision

        return False, precision

    def get_deps(
        self,
        node: torch.fx.Node,
        ep: ExportedProgram,
    ) -> Tuple[bool, List[torch.fx.Node]]:
        """
        Gets all dependencies for this gemm partition. Returns a tuple of
        a bool indicating if the deps are valid and a list of all the
        dep nodes
        """
        precision = self._detect_precision(node)
        if precision not in self.supported_precision_types():
            # detected precision but it is either disabled or not supported
            why(node, f"Unsupported precision type {precision}")
            return (False, [])
        _, precision = self._overwrite_precision(node)
        valid_bias, bias_deps = self._get_bias_deps(node, ep, precision)
        valid_weight, weight_deps = self._get_weight_deps(node, ep, precision)
        valid_act, act_deps = self._get_act_deps(node, ep, precision)
        valid_output, output_deps = self._get_output_deps(node, ep, precision)

        valid_deps = valid_bias and valid_weight and valid_act and valid_output
        deps = list(chain(bias_deps, weight_deps, act_deps, output_deps))

        return valid_deps, deps

    def _get_weight_deps(
        self, node: torch.fx.Node, ep: ExportedProgram, precision: ConfigPrecisionType
    ) -> Tuple[bool, List[torch.fx.Node]]:
        gemm_deps = []
        if precision == ConfigPrecisionType.FP32:
            # First find the weight
            weight_node = get_input_node(node, self.weight_idx)
            weight_deps = get_static_param_deps(ep, weight_node, node)
            if weight_deps is None:
                return (False, [])
            gemm_deps.extend(weight_deps)

            return (True, gemm_deps)
        else:
            # Quantized Weight deps
            dequant_node = get_input_node(node, self.weight_idx)
            if not is_dequant(dequant_node):
                why(node, "Expected  weight to have a dequantized node")
                return False, []
            gemm_deps.append(dequant_node)
            weight = get_input_node(dequant_node, 0)
            if not is_param_node(ep, weight):
                why(node, "Expected weight to be a static param")
                return False, []
            gemm_deps.append(weight)

            if (
                is_per_tensor(dequant_node)
                and precision == ConfigPrecisionType.DYNAMIC_QUANT
            ):
                why(
                    node,
                    "XNNPACK does not support per tensor quantized weights for dynamic quantization of activations",
                )
                return False, []

            if is_per_channel(dequant_node) or is_per_channel_group(dequant_node):
                if len(dequant_node.all_input_nodes) < 2:
                    # Expected channel quantized to have scale/zp nodes
                    why(node, "Expected channel quantized to have scale/zp nodes")
                    return False, []

                gemm_deps.extend(dequant_node.all_input_nodes[1:3])

            return (True, gemm_deps)

    def _get_output_deps(
        self, node: torch.fx.Node, ep: ExportedProgram, precision: ConfigPrecisionType
    ) -> Tuple[bool, List[torch.fx.Node]]:
        gemm_deps = []
        if precision == ConfigPrecisionType.STATIC_QUANT:
            # Look for fused activations and tail end quant node
            node_users = list(node.users.keys())
            if len(node_users) != 1:
                why(node, "Expected quantized node to have a single output")
                return False, []

            # Check if the quantized pattern has a fused activation
            n_output = node_users[0]
            if (
                n_output.op == "call_function"
                and format_target_name(n_output.target.__name__) in self.fused_acts
            ):
                gemm_deps.append(n_output)
                fused_out_users = list(n_output.users.keys())
                if len(fused_out_users) == 1:
                    n_output = fused_out_users[0]

            if not is_quant(n_output):
                # Expected gemm_node --> fused_act (optional) --> dequant
                why(node, "Expected output node to have a dequantized node")
                return (False, [])
            gemm_deps.append(n_output)
        elif precision == ConfigPrecisionType.FP32:
            # Look for fused activations only, and partition with fp32 op
            node_users = list(node.users.keys())
            if len(node_users) == 1:
                n_output = node_users[0]
                # After a decomposed linear, the activation can have more dims than
                # XNNPACK allows even when the 2-D matmul does not. Leave it out then.
                # Also leave out a hardtanh whose bounds the graph computes.
                if (
                    n_output.op == "call_function"
                    and format_target_name(n_output.target.__name__) in self.fused_acts
                    and self._check_tensor_ranks(n_output)
                    and len(n_output.all_input_nodes) == 1
                ):
                    gemm_deps.append(n_output)

        # FP32 and Dynamic Quant have no output dependencies
        return (True, gemm_deps)

    def _get_bias_deps(
        self, node: torch.fx.Node, ep: ExportedProgram, precision: ConfigPrecisionType
    ) -> Tuple[bool, List[torch.fx.Node]]:
        gemm_deps = []
        if len(node.all_input_nodes) > 2 and self.bias_idx is not None:
            bias_node = get_input_node(node, self.bias_idx)
            if bias_node:
                bias_deps = get_static_param_deps(ep, bias_node, node)
                if bias_deps is None:
                    return (False, [])
                gemm_deps.extend(bias_deps)

        return (True, gemm_deps)

    def _get_act_deps(
        self, node: torch.fx.Node, ep: ExportedProgram, precision: ConfigPrecisionType
    ) -> Tuple[bool, List[torch.fx.Node]]:
        gemm_deps = []
        if precision == ConfigPrecisionType.FP32:
            return (True, [])
        else:
            dq_input = get_input_node(node, self.act_idx)
            if not is_dequant(dq_input):
                why(node, "Expected act input to be dequant node")
                return False, []
            gemm_deps.append(dq_input)
            if precision == ConfigPrecisionType.STATIC_QUANT:
                # if static quant we are done after finding first dq_input
                return (True, gemm_deps)

            # q input node
            q_input = get_input_node(dq_input, 0)
            if not is_quant(q_input):
                why(node, "Expected  dequant input to be quant node")
                return (False, [])
            gemm_deps.append(q_input)
            q_input_args = q_input.args
            if is_affine_qdq(q_input):
                q_input_args = extract_qdq_affine_op_args_for_decomposed_ops(q_input)
            if not (is_node(q_input_args[1]) and is_node(q_input_args[2])):
                why(node, "expected to find getitem node from choose qparam")
                return (False, [])

            getitem1 = q_input_args[1]
            getitem2 = q_input_args[2]

            if not (is_getitem(getitem1) and is_getitem(getitem2)):
                why(node, "expected getitem node from choose qparam")
                return (False, [])

            gemm_deps.extend([getitem1, getitem2])
            choose_qparam = get_input_node(getitem1, 0)
            if not is_qparam(choose_qparam):
                why(node, "expected to find choose_qparam node")
                return (False, [])
            gemm_deps.append(choose_qparam)
            return (True, gemm_deps)


class LinearConfig(GEMMConfig):
    target_name = "linear.default"

    def __init__(self, **kwargs):
        super().__init__(
            weight_idx=1,
            bias_idx=2,
            act_idx=0,
            fused_acts=["relu.default", "hardtanh.default"],
            **kwargs,
        )

    def get_original_aten(self) -> Optional[torch._ops.OpOverload]:
        return torch.ops.aten.linear.default

    def _get_bias_deps(
        self, node: torch.fx.Node, ep: ExportedProgram, precision: ConfigPrecisionType
    ) -> Tuple[bool, List[torch.fx.Node]]:
        if self._use_non_static_linear_params(node, precision):
            return True, []
        return super()._get_bias_deps(node, ep, precision)

    def _get_weight_deps(
        self, node: torch.fx.Node, ep: ExportedProgram, precision: ConfigPrecisionType
    ) -> Tuple[bool, List[torch.fx.Node]]:
        if self._use_non_static_linear_params(node, precision):
            return (True, [])

        overwritten, _ = self._overwrite_precision(node)
        if overwritten:
            # Dequantization stays outside this floating-point partition.
            if (
                get_input_node(node, self.weight_idx).meta["val"].dtype
                == torch.bfloat16
            ):
                why(node, "XNNPACK requires a static bf16 fully connected weight")
                return False, []
            return True, []

        return super()._get_weight_deps(node, ep, precision)

    def supported_precision_types(self):
        return [
            ConfigPrecisionType.DYNAMIC_QUANT,
            ConfigPrecisionType.FP32,
            ConfigPrecisionType.STATIC_QUANT,
        ]


class ConvolutionConfig(GEMMConfig):
    target_name = "convolution.default"

    def __init__(self, **kwargs):
        super().__init__(
            weight_idx=1,
            bias_idx=2,
            act_idx=0,
            fused_acts=["relu.default", "hardtanh.default"],
            **kwargs,
        )

    def _check_gemm(
        self, node: torch.fx.Node, ep: ExportedProgram
    ) -> Optional[List[torch.fx.Node]]:
        deps = super()._check_gemm(node, ep)
        if deps is None:
            return None

        kernel_node = get_input_node(node, 1)
        kernel_shape = get_shape(kernel_node)
        # The weight rank is the only reliable indicator of the conv dimensionality.
        # stride, padding and dilation may each be a single value that ATen
        # broadcasts over every spatial dim.
        conv_dim = len(kernel_shape) - 2
        if conv_dim > 3:
            why(node, "Only 1D, 2D and 3D convolutions are supported")
            return None

        # Conv1d lowering inserts reshapes with at most one inferred dimension.
        if (
            conv_dim == 1
            and sum(
                bool(free_symbols(d)) for d in get_input_node(node, 0).meta["val"].shape
            )
            > 1
        ):
            why(node, "Conv1d reshapes only support one dynamic dimension")
            return None

        weight_quant_params = QuantParams.from_weights(kernel_node, ep)
        groups = cast(int, node.args[8])
        is_transpose = node.args[6]

        precision = self._detect_precision(node)
        if kernel_node.meta["val"].dtype == torch.bfloat16:
            if is_transpose:
                why(node, "XNNPACK does not support bf16 transposed convolution")
                return None
            if precision != ConfigPrecisionType.FP32:
                why(
                    node,
                    "The partitioner does not delegate quantized convolution with bf16 dequantization",
                )
                return None

        if weight_quant_params is not None and weight_quant_params.is_qc2w:
            why(node, "XNNPACK only supports 2-bit weights in fully connected layers")
            return None

        # XNNPACK does not support dynamic quantization convs that are not 2D or are depthwise
        if precision == ConfigPrecisionType.DYNAMIC_QUANT and (
            conv_dim != 2 or is_depthwise_conv(kernel_shape, groups, is_transpose)
        ):
            why(
                node,
                "XNNPACK only supports standard 2D convolutions for dynamic quantization",
            )
            return None

        if (
            is_transpose
            and weight_quant_params is not None
            and weight_quant_params.per_channel
            and (groups > 1 or weight_quant_params.axis != 1)
        ):
            why(
                node,
                "XNNPACK does not support per input channel quantization"
                "for transpose convolutions with groups > 1",
            )
            return None
        return deps

    def get_deps(
        self, node: torch.fx.Node, ep: ExportedProgram
    ) -> Tuple[bool, List[torch.fx.Node]]:
        weight, bias = node.args[1:3]
        if weight.meta["val"].dim() != 5:
            return super().get_deps(node, ep)

        if ConfigPrecisionType.FP32 not in self.enabled_precision_types:
            why(node, "Conv3d requires the unquantized partition precision")
            return False, []
        reason = conv3d_rejection_reason(node, ep)
        if reason is not None:
            why(node, reason)
            return False, []
        # torch.export traces with oneDNN and NNPACK off, the passes after it with
        # both on. Either one can limit the dynamic batch of a delegate to 15. oneDNN
        # also passes a channels-last layout on from Conv3d to Conv3d. A delegate built
        # for contiguous tensors then fails at run time, for example Conv3d(4, 6, 3) with
        # a channels-last input. Full-volume projections can fail in both ways too, but
        # most of them work.
        if not is_full_volume_conv3d(node) and (
            not isinstance(get_input_node(node, 0).meta["val"].shape[0], int)
            or any(
                isinstance(val := n.meta.get("val"), torch.Tensor)
                and val.dim() == 5
                and suggest_memory_format(val) == torch.channels_last_3d
                for n in ep.graph.nodes
            )
        ):
            why(node, "Dynamic batch or channels-last 5-D tensors in the program")
            return False, []
        _, deps = self._get_output_deps(node, ep, ConfigPrecisionType.FP32)
        for param in (weight, bias):
            if param is not None:
                static_deps = get_static_param_deps(ep, param, node)
                if static_deps is None:
                    return False, []
                deps.extend(static_deps)
        return True, deps

    def _get_act_deps(
        self, node: torch.fx.Node, ep: ExportedProgram, precision: ConfigPrecisionType
    ) -> Tuple[bool, List[torch.fx.Node]]:
        act_input = get_input_node(node, self.act_idx)
        is_transpose = node.args[6]
        if (
            precision != ConfigPrecisionType.FP32
            and not is_transpose
            and is_node(act_input)
            and act_input.target == exir_ops.edge.aten.constant_pad_nd.default
            and len(act_input.users) == 1
        ):
            conv_dim = len(get_shape(get_input_node(node, 1))) - 2
            is_1d = conv_dim == 1
            is_2d = conv_dim == 2

            pad_value = (
                cast(float, act_input.args[2]) if len(act_input.args) > 2 else 0.0
            )
            pad_amounts = cast(List[int], act_input.args[1])
            spatial_only = (
                is_1d
                and (len(pad_amounts) <= 2 or all(a == 0 for a in pad_amounts[2:]))
            ) or (
                is_2d
                and (len(pad_amounts) <= 4 or all(a == 0 for a in pad_amounts[4:]))
            )

            if pad_value == 0.0 and all(a >= 0 for a in pad_amounts) and spatial_only:
                valid, deps = super()._get_act_deps(act_input, ep, precision)
                if valid:
                    return (True, [act_input, *deps])

        return super()._get_act_deps(node, ep, precision)

    def supported_precision_types(self):
        return [
            ConfigPrecisionType.FP32,
            ConfigPrecisionType.STATIC_QUANT,
            ConfigPrecisionType.DYNAMIC_QUANT,
        ]


class AddmmConfig(GEMMConfig):
    """
    We will handle the legacy form of addmm partitioning which will include
    partitioning using source partitions.
    """

    target_name = "addmm.default"

    def __init__(self, **kwargs):
        super().__init__(
            weight_idx=2,
            bias_idx=0,
            act_idx=1,
            fused_acts=["relu.default", "hardtanh.default"],
            **kwargs,
        )
        self.src_partitions = None
        self.linear_modules = [torch.nn.functional.linear, torch.nn.Linear]

    def _get_bias_deps(
        self, node: torch.fx.Node, ep: ExportedProgram, precision: ConfigPrecisionType
    ) -> Tuple[bool, List[torch.fx.Node]]:
        if self._use_non_static_linear_params(node, precision):
            return True, []
        return super()._get_bias_deps(node, ep, precision)

    def _get_weight_deps(
        self, node: torch.fx.Node, ep: ExportedProgram, precision: ConfigPrecisionType
    ) -> Tuple[bool, List[torch.fx.Node]]:
        if self._use_non_static_linear_params(node, precision):
            return (True, [])

        return super()._get_weight_deps(node, ep, precision)

    def _check_gemm(
        self, node: torch.fx.Node, ep: ExportedProgram
    ) -> Optional[List[torch.fx.Node]]:
        # XNNPACK's fully connected op cannot scale the bias or the product.
        if node.kwargs.get("beta", 1) != 1 or node.kwargs.get("alpha", 1) != 1:
            why(node, "Addmm with beta or alpha other than 1 is not supported")
            return None
        # The fully connected op also takes 1 bias value per output channel.
        # MMConfig inherits this check, and an mm has no bias argument.
        if self.bias_idx is not None:
            bias = get_input_node(node, self.bias_idx).meta["val"]
            channels = node.meta["val"].shape[-1]
            # A bias whose size is not known when lowering is kept out as well.
            if not statically_known_true(bias.numel() == channels) or (
                bias.dim() > 0 and not statically_known_true(bias.shape[-1] == channels)
            ):
                why(node, "Addmm bias must have 1 value per output channel")
                return None
        return super()._check_gemm(node, ep)

    def get_deps(
        self,
        node: torch.fx.Node,
        ep: ExportedProgram,
    ) -> Tuple[bool, List[torch.fx.Node]]:
        """
        Gets all dependencies for this gemm partition. Returns a tuple of
        a bool indicating if the deps are valid and a list of all the
        dep nodes. This handles the src partition for
        """
        self.src_partitions = get_source_partitions(ep.graph, self.linear_modules)

        # src_partition is None if node is not in source partition,
        # otherwise gives us the linear source partition it belongs to
        src_partition = None
        for partition_list in self.src_partitions.values():
            for partition in partition_list:
                if node in partition.nodes:
                    src_partition = partition

        if src_partition:
            # if addmm belongs to linear src partition, then partition the
            # src partition and get its deps
            return self.get_deps_from_src_partition(node, ep, src_partition)

        return super().get_deps(node, ep)

    def get_deps_from_src_partition(
        self, node: torch.fx.Node, ep: ExportedProgram, src_partition: SourcePartition
    ):
        """
        Gets all the dependencies for the src partition. This is done by simulating the
        linear node from the src partition. We find the associated weights, act, bias
        from the linear src partition, and plug those in as the addmm node's args. We also
        take the users of the src partitions output node as the addmm node's users. Finally
        we just run the GEMMConfig's get_deps method no this faked linear node. After
        getting the deps, we return the addmm nodes users and args back.
        """

        def find_partition_args(input_node):
            # A quantized tensor subclass dequantizes inside the linear call.
            # Stop at that dequant, or its integer input is taken for a float
            # weight.
            while (
                len(input_node.all_input_nodes) != 0
                and input_node not in src_partition.input_nodes
                and not is_dequant(input_node)
            ):
                input_node = input_node.all_input_nodes[0]
            return input_node

        old_args, old_users = node.args, node.users

        fake_args = []
        for arg in node.args:
            # map addmm's args to the source partition's inputs
            # basically simulating what the args of the linear node would be
            fake_args.append(find_partition_args(arg))

        # validate source partition
        if (
            # bias must be in source partition
            (self.bias_idx and fake_args[self.bias_idx] not in src_partition.nodes)
            # activation input must be an input node to partition
            or fake_args[self.act_idx] not in src_partition.input_nodes
            # weight can either be in the nodes or input_nodes
            or fake_args[self.weight_idx]
            not in (src_partition.nodes + src_partition.input_nodes)
            # there can only be a single output node in partition
            or len(src_partition.output_nodes) != 1
        ):
            why(node, "invalid source partition")
            return (False, [])

        # map addmm's args to the source partition linear's inputs and users
        node.args = tuple(fake_args)
        node.users = src_partition.output_nodes[0].users
        valid_deps, deps = super().get_deps(node, ep)
        _, precision = self._overwrite_precision(node)

        # Reset addmm node back to old args and users
        node.args = old_args
        node.users = old_users

        # With non-static parameters, keep dependencies outside the source partition
        # as delegate inputs. Otherwise include all views that fit in XNNPACK.
        ret_deps = (
            list(set(deps) & set(src_partition.nodes))
            if self._use_non_static_linear_params(node, precision)
            else list(
                set(deps)
                | {n for n in src_partition.nodes if self._check_tensor_ranks(n)}
            )
        )

        return valid_deps, ret_deps

    def supported_precision_types(self):
        return [
            ConfigPrecisionType.FP32,
            ConfigPrecisionType.STATIC_QUANT,
            ConfigPrecisionType.DYNAMIC_QUANT,
        ]


class MMConfig(AddmmConfig):
    target_name = "mm.default"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.bias_idx = None
        self.weight_idx = 1
        self.act_idx = 0

    def supported_precision_types(self):
        return [
            ConfigPrecisionType.FP32,
            ConfigPrecisionType.STATIC_QUANT,
            ConfigPrecisionType.DYNAMIC_QUANT,
        ]
