# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import operator

import torch
from executorch.backends.arm._passes.arm_pass_utils import get_first_fake_tensor
from executorch.backends.arm.quantizer.arm_quantizer_utils import PatternCheck
from executorch.backends.arm.quantizer.quantization_config import QuantizationConfig
from executorch.backends.cortex_m.quantizer.quantization_configs import (
    CMSIS_SOFTMAX_SCALE,
    CMSIS_SOFTMAX_ZERO_POINT,
)
from executorch.backends.cortex_m.utils import (
    arithmetic_output_template,
    coerce_int_pair,
    is_channels_last,
    is_foldable_alpha,
)
from torch.fx import Node
from torchao.quantization.pt2e.quantizer import (
    FixedQParamsQuantizationSpec,
    QuantizationSpec,
    SharedQuantizationSpec,
)


def _layout_depends_on_view(producer: Node) -> bool:
    """Trace layout-preserving inputs to views that Edge materializes as copies."""
    order = get_first_fake_tensor(producer).dim_order()
    pending = [producer]
    seen: set[Node] = set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.target in (
            torch.ops.aten.conv2d.default,
            torch.ops.aten.convolution.default,
        ):
            # Channels-last weights establish the output layout independently.
            weight = get_first_fake_tensor(node.all_input_nodes[1])
            if weight.dim() == 4 and weight.is_contiguous(
                memory_format=torch.channels_last
            ):
                continue
        if node.target == operator.getitem:
            pending.append(node.all_input_nodes[0])
            continue
        if isinstance(node.target, torch._ops.OpOverload) and node.target.is_view:
            return True
        for source in node.all_input_nodes:
            value = source.meta.get("val")
            if isinstance(value, torch.Tensor) and value.dim_order() == order:
                pending.append(source)
    return False


def _supports_arithmetic_layout(node: Node, *, allow_channel_broadcast: bool) -> bool:
    lhs, rhs = node.all_input_nodes
    left, right = get_first_fake_tensor(lhs), get_first_fake_tensor(rhs)
    template = arithmetic_output_template(
        left, right, allow_channel_broadcast=allow_channel_broadcast
    )
    if left.shape == right.shape:
        if template is not None:
            return True
        output = get_first_fake_tensor(node)
        return output.dim_order() in (tuple(range(output.dim())), (0, 2, 3, 1))
    if template is None:
        return False
    return not _layout_depends_on_view(lhs if template is left else rhs)


class CortexMAddMulCheck(PatternCheck):
    allow_channel_broadcast = True

    @classmethod
    def check_pattern(cls, pattern):
        """
        Checks that the pattern does not perform unsupported broadcasting, and
        that any alpha on an add/sub is one quantized_add can fold.
        """
        for node in pattern:
            if not is_foldable_alpha(node.kwargs.get("alpha", 1)):
                return False
            if len(node.all_input_nodes) == 2 and not _supports_arithmetic_layout(
                node, allow_channel_broadcast=cls.allow_channel_broadcast
            ):
                return False

        return True

    @classmethod
    def check_quantization_config(
        cls, pattern: list[Node], quantization_config: QuantizationConfig
    ) -> bool:
        """
        Checks that the quantization config uses per-tensor int8 quantization.
        """
        is_per_tensor = PatternCheck.is_per_tensor(
            quantization_config.get_input_act_qspec()
        ) and PatternCheck.is_per_tensor(quantization_config.get_output_act_qspec())
        is_int8 = cls.is_int8_activations(quantization_config)
        return is_per_tensor and is_int8


class CortexMExplicitAddMulCheck(CortexMAddMulCheck):
    # Explicit NHWC moves channels to axis 3, but the flat kernels use size(1).
    allow_channel_broadcast = False


class CortexMDivCheck(PatternCheck):

    @classmethod
    def check_pattern(cls, pattern):
        """
        Reject any broadcasting. Division is not commutative, so the operand
        swapping used to support channel broadcast in add/mul does not apply;
        only identically shaped inputs are supported.
        """
        for node in pattern:
            if len(node.all_input_nodes) == 2 and not _supports_arithmetic_layout(
                node, allow_channel_broadcast=False
            ):
                return False

        return True

    @classmethod
    def check_quantization_config(
        cls, pattern: list[Node], quantization_config: QuantizationConfig
    ) -> bool:
        """
        Checks that the quantization config uses per-tensor int8 or int16
        quantization (the div kernel supports both).
        """
        input_qspec = quantization_config.get_input_act_qspec()
        output_qspec = quantization_config.get_output_act_qspec()
        is_per_tensor = PatternCheck.is_per_tensor(
            input_qspec
        ) and PatternCheck.is_per_tensor(output_qspec)
        allowed_dtypes = (torch.int8, torch.int16)
        is_valid_dtype = (
            isinstance(input_qspec, QuantizationSpec)
            and isinstance(output_qspec, QuantizationSpec)
            and input_qspec.dtype in allowed_dtypes
            and output_qspec.dtype in allowed_dtypes
            and input_qspec.dtype == output_qspec.dtype
        )
        return is_per_tensor and is_valid_dtype


class CortexMConv2DCheck(PatternCheck):
    @classmethod
    def check_pattern(cls, pattern):
        """
        Checks that all nodes of the pattern use channels_last memory format.
        """
        for node in pattern:
            tensor = get_first_fake_tensor(node)
            if not is_channels_last(tensor):
                return False

        return True

    @classmethod
    def check_quantization_config(
        cls, pattern: list[Node], quantization_config: QuantizationConfig
    ) -> bool:
        """
        Checks that the quantization config uses per-tensor int8 quantization.
        """
        is_int8 = cls.is_int8_activations(quantization_config)
        conv_node = pattern[0] if pattern else None
        weight_qspec = quantization_config.get_weight_qspec(conv_node)
        if not isinstance(weight_qspec, QuantizationSpec):
            return False
        is_ch_axis_0 = weight_qspec.ch_axis == 0 or weight_qspec.ch_axis is None
        return is_int8 and is_ch_axis_0


class CortexMExplicitConv2DCheck(CortexMConv2DCheck):
    @classmethod
    def check_pattern(cls, pattern):
        return all(get_first_fake_tensor(node).dim() == 4 for node in pattern)


class CortexMExplicitConv1DCheck(CortexMConv2DCheck):
    @classmethod
    def check_pattern(cls, pattern):
        return all(get_first_fake_tensor(node).dim() == 3 for node in pattern)


class CortexMLinearCheck(PatternCheck):
    @classmethod
    def check_quantization_config(
        cls, pattern: list[Node], quantization_config: QuantizationConfig
    ) -> bool:
        """
        Checks that the quantization config uses int8 activations, and that
        per-channel weights are quantized per output feature (axis 0).
        """
        is_int8 = cls.is_int8_activations(quantization_config)
        weight_qspec = quantization_config.get_weight_qspec(
            pattern[0] if pattern else None
        )
        if cls.is_per_channel(weight_qspec):
            return (
                is_int8
                and isinstance(weight_qspec, QuantizationSpec)
                and weight_qspec.ch_axis == 0
            )
        return is_int8


class CortexMActivationCheck(PatternCheck):
    """Accept the standalone elementwise activations that the LUT-based
    cortex_m.quantized_activation op handles uniformly.

    The kernel is shape-agnostic and the LUT is computed AoT from per-tensor
    qparams, so the only thing to enforce is int8 per-tensor quantization.
    """

    @classmethod
    def check_quantization_config(
        cls, pattern: list[Node], quantization_config: QuantizationConfig
    ) -> bool:
        is_int8 = cls.is_int8_activations(quantization_config)
        is_per_tensor = cls.is_per_tensor(
            quantization_config.get_input_act_qspec()
        ) and cls.is_per_tensor(quantization_config.get_output_act_qspec())
        return is_int8 and is_per_tensor


class CortexMSoftmaxCheck(PatternCheck):

    @classmethod
    def check_pattern(cls, pattern):
        """
        Checks that given the tensor must either
        - be contiguous (default layout) with softmax dim == last logical dim, or
        - be channels_last with softmax dim == channel dim.
        """
        assert len(pattern) == 1
        node = pattern[0]

        tensor = get_first_fake_tensor(node)
        rank = len(tensor.shape)
        dim = node.args[1] % rank if len(node.args) > 1 else -1 % rank

        is_nhwc = is_channels_last(tensor)
        if is_nhwc:
            channel_dim = 1 if rank >= 2 else rank - 1
            if dim != channel_dim:
                return False
        else:
            if dim != rank - 1:
                return False

        return True

    @classmethod
    def check_quantization_config(
        cls, pattern: list[Node], quantization_config: QuantizationConfig
    ) -> bool:
        """
        Checks that the quantization config uses a valid configuration for CMSIS-NN softmax.
        """
        output_node = pattern[-1] if pattern else None
        input_qspec = quantization_config.get_input_act_qspec()
        output_qspec = quantization_config.get_output_act_qspec(output_node)

        is_int8 = cls.is_int8_activations(quantization_config, output_node)
        is_per_tensor = cls.is_per_tensor(input_qspec) and cls.is_per_tensor(
            output_qspec
        )
        if not isinstance(output_qspec, FixedQParamsQuantizationSpec):
            return False
        correct_output_scale = output_qspec.scale == CMSIS_SOFTMAX_SCALE
        correct_output_zero_point = output_qspec.zero_point == CMSIS_SOFTMAX_ZERO_POINT

        return (
            is_int8
            and is_per_tensor
            and correct_output_scale
            and correct_output_zero_point
        )


class CortexMConvTranspose2DCheck(PatternCheck):

    require_channels_last = True

    @classmethod
    def _check_node(cls, node: Node) -> bool:
        if node is None:
            return False  # Reject if node is None

        tensor = get_first_fake_tensor(node)
        if tensor is None:
            return False  # Reject if no tensor found

        if cls.require_channels_last and not is_channels_last(tensor):
            return False  # Reject NCHW

        # For aten.conv_transpose2d.input:
        #   (input, weight, bias, stride, padding, output_padding, groups, dilation)
        # Args: 5 = output_padding, 6 = groups, 7 = dilation
        if len(node.args) >= 6:
            output_padding = node.args[5]
            if isinstance(output_padding, (list, tuple)):
                if any(p != 0 for p in output_padding):
                    return False

        if len(node.args) >= 7:
            groups = node.args[6]
            if isinstance(groups, int) and groups > 1:
                return False

        if len(node.args) >= 8:
            dilation = node.args[7]
            if isinstance(dilation, (list, tuple)):
                if any(d != 1 for d in dilation):
                    return False
        return True

    @classmethod
    def check_pattern(cls, pattern):
        """
        Positive filter function for transpose conv to REJECT:
        1. NCHW memory format (we only support channels_last/NHWC)
        2. Grouped convolutions (groups > 1) - not supported by CMSIS-NN
        3. Non-zero output_padding - not supported by CMSIS-NN
        4. Dilation != 1 - produces incorrect results with CMSIS-NN

        Returns True to ACCEPT the node, False to REJECT.
        """
        for node in pattern:
            if not cls._check_node(node):
                return False  # REJECT invalid transpose conv

        return True  # ACCEPT channels_last transpose conv

    @classmethod
    def check_quantization_config(
        cls, pattern: list[Node], quantization_config: QuantizationConfig
    ) -> bool:
        """
        Checks that the quantization config uses per-tensor int8 quantization.
        """
        is_int8 = cls.is_int8_activations(quantization_config)

        transpose_conv_node = pattern[0] if pattern else None
        weight_qspec = quantization_config.get_weight_qspec(transpose_conv_node)
        if not isinstance(weight_qspec, QuantizationSpec):
            return False
        is_ch_axis_1 = weight_qspec.ch_axis == 1 or weight_qspec.ch_axis is None

        return is_int8 and is_ch_axis_1


class CortexMExplicitConvTranspose2DCheck(CortexMConvTranspose2DCheck):
    require_channels_last = False


class CortexMAvgPool2DCheck(PatternCheck):
    @classmethod
    def check_pattern(cls, pattern):
        if not pattern:
            return False
        node = pattern[0]
        divisor_override = node.args[6] if len(node.args) > 6 else None
        return divisor_override is None

    @classmethod
    def check_quantization_config(
        cls, pattern: list[Node], quantization_config: QuantizationConfig
    ) -> bool:
        output_node = pattern[-1] if pattern else None
        input_qspec = quantization_config.get_input_act_qspec()
        output_qspec = quantization_config.get_output_act_qspec(output_node)
        if isinstance(output_qspec, SharedQuantizationSpec):
            output_qspec = input_qspec
        if input_qspec is None or output_qspec is None:
            return False
        if not isinstance(
            input_qspec, (QuantizationSpec, FixedQParamsQuantizationSpec)
        ):
            return False
        if not isinstance(
            output_qspec, (QuantizationSpec, FixedQParamsQuantizationSpec)
        ):
            return False
        is_int8 = input_qspec.dtype == torch.int8 and output_qspec.dtype == torch.int8
        is_per_tensor = cls.is_per_tensor(input_qspec) and cls.is_per_tensor(
            output_qspec
        )
        return is_int8 and is_per_tensor


class CortexMBmmCheck(PatternCheck):

    @classmethod
    def check_pattern(cls, pattern):
        for node in pattern:
            if len(node.all_input_nodes) == 2:
                t1 = get_first_fake_tensor(node.all_input_nodes[0])
                t2 = get_first_fake_tensor(node.all_input_nodes[1])
                if t1.dim() != 3 or t2.dim() != 3:
                    return False
                if t1.shape[0] != t2.shape[0]:
                    return False
                if t1.shape[2] != t2.shape[1]:
                    return False
        return True

    @classmethod
    def check_quantization_config(
        cls, pattern: list[Node], quantization_config: QuantizationConfig
    ) -> bool:
        is_per_tensor = PatternCheck.is_per_tensor(
            quantization_config.get_input_act_qspec()
        ) and PatternCheck.is_per_tensor(quantization_config.get_output_act_qspec())
        is_int8 = cls.is_int8_activations(quantization_config)
        return is_per_tensor and is_int8


class CortexMMaxPool2DCheck(PatternCheck):
    @classmethod
    def _pool_arg_as_bool(cls, node: Node, index: int, default: bool) -> bool:
        raw = node.args[index] if len(node.args) > index else default
        if raw is None:
            return default
        return bool(raw)

    @classmethod
    def check_pattern(cls, pattern):
        if not pattern:
            return False
        node = pattern[0]
        raw_dilation = node.args[4] if len(node.args) > 4 else (1, 1)
        dilation = coerce_int_pair(raw_dilation, (1, 1))
        ceil_mode = cls._pool_arg_as_bool(node, 5, False)
        if dilation != (1, 1) or ceil_mode:
            meta_custom = node.meta.get("custom", {})
            cortex_m_meta = meta_custom.get("cortex_m", {})
            cortex_m_meta["skip_quantized_max_pool2d"] = True
            meta_custom["cortex_m"] = cortex_m_meta
            node.meta["custom"] = meta_custom
        return True

    @classmethod
    def check_quantization_config(
        cls, pattern: list[Node], quantization_config: QuantizationConfig
    ) -> bool:
        maxpool_node = pattern[0]
        input_qspec = quantization_config.get_input_act_qspec()
        output_qspec = quantization_config.get_output_act_qspec(maxpool_node)
        if not isinstance(output_qspec, SharedQuantizationSpec):
            return False
        if not isinstance(
            input_qspec, (QuantizationSpec, FixedQParamsQuantizationSpec)
        ):
            return False
        is_int8 = input_qspec.dtype == torch.int8
        is_per_tensor = cls.is_per_tensor(input_qspec)
        return is_int8 and is_per_tensor
