# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Declare operator support for ``aten.convolution`` in TOSA.

Provide general checks and hardware-specific constraints (e.g., U55 subset) for
convolution nodes prior to delegation to the TOSA backend.

"""

from typing import cast

import torch
import torch.fx as fx
from executorch.backends.arm._passes.arm_pass_utils import (
    expand_around_channel,
    get_first_fake_tensor,
)
from executorch.backends.arm._passes.quant_args import QuantArgs
from executorch.backends.arm.operator_support.tosa_supported_operators import (
    CheckResolvedTensorShapes,
    is_quantized,
    register_tosa_support_check,
    SupportedTOSAOperatorCheck,
)
from executorch.backends.arm.tosa import TosaSpecification

from executorch.exir.dialects._ops import ops as exir_ops


@register_tosa_support_check
class ConvolutionSupported(SupportedTOSAOperatorCheck):
    """Provide TOSA support check for convolutions."""

    targets = [
        exir_ops.edge.aten.convolution.default,
        torch.ops.aten.conv_transpose2d.input,
    ]

    def is_node_tosa_supported(
        self, node: fx.Node, tosa_spec: TosaSpecification
    ) -> bool:
        """Return True if the node is supported by TOSA.

        Reject transposed convolutions and convolutions with non-zero output
        padding. Apply additional hardware-specific constraints for U55.

        """
        transposed, output_padding, groups = self._get_conv_params(node)

        if transposed:
            if not self._check_transposed_support(node, groups, output_padding):
                return False
        else:
            if not self._check_output_padding(output_padding, node):
                return False

        # Hardware specific constraints
        if tosa_spec.is_U55_subset:
            return self._is_node_supported_u55(node)
        else:
            return True

    def _get_weight_qargs(self, node: fx.Node) -> QuantArgs | None:
        input_qparams = node.meta.get("input_qparams")
        if isinstance(input_qparams, dict):
            return input_qparams.get(1)
        if isinstance(input_qparams, list) and len(input_qparams) > 1:
            return input_qparams[1]
        return None

    def _has_per_channel_weight(self, node: fx.Node) -> bool:
        weight_node = cast(fx.Node, node.args[1])
        return weight_node.target in (
            torch.ops.quantized_decomposed.dequantize_per_channel.default,
            exir_ops.edge.quantized_decomposed.dequantize_per_channel.default,
        )

    def _check_output_padding(self, output_padding: list[int], node: fx.Node) -> bool:
        for output_pad in output_padding:
            if output_pad != 0:
                self.reporter.report_reject(
                    node,
                    "Convolutions with non-zero output padding not implemented.",
                )
                return False
        return True

    def _get_conv_params(self, node: fx.Node) -> tuple[bool, list[int], int]:
        """Return transposed, output_padding, and groups for supported conv
        targets.
        """

        if node.target == torch.ops.aten.conv_transpose2d.input:
            return True, cast(list[int], node.args[5]), cast(int, node.args[6])
        return (
            cast(bool, node.args[6]),
            cast(list[int], node.args[7]),
            cast(int, node.args[8]),
        )

    def _get_transposed_conv_dilation(self, node: fx.Node) -> list[int]:
        if node.target == torch.ops.aten.conv_transpose2d.input:
            return cast(list[int], node.args[7])
        return cast(list[int], node.args[5])

    def _check_transposed_support(
        self, node: fx.Node, groups: int, output_padding: list[int]
    ) -> bool:
        weight_shape = get_first_fake_tensor(cast(fx.Node, node.args[1])).shape
        spatial_rank = len(weight_shape) - 2
        if spatial_rank not in (1, 2):
            self.reporter.report_reject(
                node, "Only 1D and 2D transpose convolutions are supported."
            )
            return False

        dilation = expand_around_channel(
            self._get_transposed_conv_dilation(node), spatial_rank
        )
        if any(d != 1 for d in dilation):
            self.reporter.report_reject(
                node, "Transpose convolutions with dilation are not supported."
            )
            return False

        if groups != 1:
            weight_qargs = self._get_weight_qargs(node)
            has_per_channel_qargs = (
                isinstance(weight_qargs, QuantArgs) and weight_qargs.per_channel
            )
            if has_per_channel_qargs or self._has_per_channel_weight(node):
                self.reporter.report_reject(
                    node,
                    "Grouped transpose convolutions with per-channel weight "
                    "quantization are not supported.",
                )
                return False

        pad = expand_around_channel(cast(list[int], node.args[4]), spatial_rank)
        out_pad = expand_around_channel(output_padding, spatial_rank)
        if spatial_rank == 1:
            # Match RewriteConvPass: insert a unit-height spatial dimension.
            pad = [0, *pad]
            out_pad = [0, *out_pad]
            kernel_h, kernel_w = 1, weight_shape[2]
        else:
            kernel_h, kernel_w = weight_shape[2], weight_shape[3]

        out_pad_top = -pad[0]
        out_pad_bottom = -pad[0] + out_pad[0]
        out_pad_left = -pad[1]
        out_pad_right = -pad[1] + out_pad[1]

        if out_pad_top <= -kernel_h or out_pad_bottom <= -kernel_h:
            self.reporter.report_reject(
                node, "Transpose convolution out_pad exceeds kernel height."
            )
            return False
        if out_pad_left <= -kernel_w or out_pad_right <= -kernel_w:
            self.reporter.report_reject(
                node, "Transpose convolution out_pad exceeds kernel width."
            )
            return False
        return True

    def _check_transposed_conv_u55(self, node: fx.Node) -> bool:
        """Implement the condition checks specified in
        https://gitlab.arm.com/artificial-intelligence/ethos-u/ethos-u-vela/-/blob/main/SUPPORTED_OPS.md?ref_type=heads#ethos-u55-and-ethos-u65-tosa-transpose_conv2d-constraints
        for the TransposeConv2D for Ethos-U55.
        """
        input_fake_tensor = get_first_fake_tensor(cast(fx.Node, node.args[0]))
        if input_fake_tensor.dim() != 4:
            self.reporter.report_reject(
                node,
                f"TransposeConv2d requires 4D input, got rank {input_fake_tensor.dim()}.",
            )
            return False
        # For TransposeConv2D, the input tensor can only be 4D, hence we don't expect 3D input tensor.
        # In case of a 3D input tensor, the user should first unsqueeze the tensor and then pass it
        # to the TransposeConv2D, otherwise PyTorch throws an error.
        input_C = input_fake_tensor.shape[1]
        input_H = input_fake_tensor.shape[2]
        input_W = input_fake_tensor.shape[3]

        kernel = cast(fx.Node, node.args[1]).meta["val"].shape
        kernel_h = kernel[2]
        kernel_w = kernel[3] if len(kernel) > 3 else 1
        if (
            input_C > 65536
            or input_C < 1
            or input_H > 65536
            or input_H < 1
            or input_W > 65536
            or input_W < 1
        ):
            self.reporter.report_reject(
                node,
                f"HWC must be in the range [1;65536] but got {input_C} {input_H} {input_W}",
            )
            return False

        if (
            kernel_h * kernel_w > 4096
            or kernel_h * kernel_w < 1
            or kernel_h > 64
            or kernel_h < 1
        ):
            self.reporter.report_reject(
                node,
                f"Kernel Height * Kernel Width must be in the range [1;4096] but got {kernel_h * kernel_w}",
            )
            return False
        strides = expand_around_channel(cast(list[int], node.args[3]), 2)
        stride = (strides[0], strides[1])
        ok = False
        if stride in ((1, 1), (2, 2)):
            ok = True
        elif stride == (1, 2):
            ok = input_H == 1 and kernel_h == 1
        elif stride == (2, 1):
            ok = input_W == 1 and kernel_w == 1
        if not ok:
            self.reporter.report_reject(
                node,
                f"Unsupported stride of {stride} for Ethos-U55. You can use stride of (1,1) or (2,2), stride (1,2) for IFM height kernel height of 1 and stride(2,1) for IFM width and kernel width of 1",
            )
            return False
        return True

    def _is_node_supported_u55(self, node: fx.Node) -> bool:
        """Enforce Ethos-U55-specific constraints (Vela 5.0.0).

        Check channel dimensions, kernel sizes, and stride/pad/dilation
        combinations permitted on U55.

        Args:
            node (fx.Node): Convolution node to validate.

        Returns:
            bool: True if supported; otherwise, False.

        """
        transposed = cast(bool, node.args[6])
        if transposed:
            return self._check_transposed_conv_u55(node)

        shape_in = cast(torch.Tensor, node.all_input_nodes[0].meta["val"]).shape
        shape_out = node.meta["val"].shape
        kernel = cast(fx.Node, node.args[1]).meta["val"].shape
        group = cast(int, node.args[8])

        C_in = shape_in[1]
        C_out = shape_out[1]
        if (C_in == group) and (C_out % C_in) == 0 and len(shape_in) <= 4:
            # Depthwise convolution
            for dim in shape_in[1:]:
                if not 1 <= dim <= 65536:
                    self.reporter.report_reject(
                        node,
                        f"Depthwise convolution must have CWH <= 65536, got {dim})",
                    )
                    return False
        else:
            # Convolution
            if not 1 <= C_in <= 65536:
                self.reporter.report_reject(
                    node, f"Convolution must have C <= 65536, got {C_in})"
                )
                return False

        kernel_w = kernel[2]
        kernel_h = kernel[3] if len(kernel) > 3 else 1
        kernel_z = kernel[4] if len(kernel) > 4 else 1
        # Kernel condition misses constraint on sum of absolute weights
        if not 1 <= kernel_h <= 64 or not 1 <= kernel_w * kernel_h <= 4096:
            self.reporter.report_reject(
                node,
                f"Convolution needs to have kernel_y<=64, kernel_x*kernel_y<=4096, got kernel ({kernel_w}, {kernel_h})",
            )
            return False
        if kernel_z != 1:
            self.reporter.report_reject(
                node, f"Convolution3d needs to have kernel_z==1, got {kernel_z}."
            )
            return False

        if not self._stride_condition(node):
            self.reporter.report_reject(
                node, "Failed condition on stride, pad and dilation combination."
            )
            return False

        return True

    def _stride_condition(self, node: fx.Node) -> bool:
        """Check a simplified stride/padding/dilation constraint.

        Disallow strides greater than 3 unless there is no padding and the
        dilation is 1. For 3D convolutions, enforce ``stride_z <= 1``.

        Args:
            node (fx.Node): Convolution node to evaluate.

        Returns:
            bool: True if the condition is satisfied.

        """
        strides = cast(list[int], node.args[3])
        has_padding = any(pad > 0 for pad in cast(list[int], node.args[4]))
        dilations = cast(list[int], node.args[5])
        if len(dilations) == 1:
            dilations = [dilations[0]] * 2
        if len(strides) == 1:
            strides = [strides[0]] * 2

        if len(strides) > 2:
            stride_z = strides[2]
            if stride_z > 1:
                self.reporter.report_reject(
                    node, f"Convolution3d only supports stride_z<=1, got {stride_z}."
                )
                return False

        for stride, dilation in zip(strides, dilations):
            stride_condition = 1 <= stride <= 3
            dilation_condition = (not has_padding) and (dilation == 1)
            if (not stride_condition) and (not dilation_condition):
                self.reporter.report_reject(
                    node,
                    "Convolution stride must be in [1, 3] unless padding is zero "
                    "and dilation is 1.",
                )
                return False

        return True


def matches_vgf_depthwise_conv1d_pattern(value, weight, args):
    """Match floating-point depthwise Conv1d for VGF decomposition.

    Args:
        value (torch.Tensor): Convolution input metadata.
        weight (torch.Tensor): Convolution weight metadata.
        args (tuple): Arguments to aten.convolution.

    Returns:
        bool: Whether the convolution matches the decomposition pattern.

    """
    _, _, _, stride, padding, dilation, transposed, _, groups = args
    shape, weight_shape = value.shape, weight.shape
    return (
        len(shape) == 3
        and len(weight_shape) == 3
        and value.dtype in (torch.float16, torch.float32)
        and weight.dtype == value.dtype
        and not transposed
        and list(stride) == [1]
        and list(padding) == [0]
        and list(dilation) == [1]
        and groups == shape[1]
        and weight_shape[0] == groups
        and weight_shape[1] == 1
        and isinstance(weight_shape[2], int)
        and weight_shape[2] > 1
    )


class VgfDepthwiseConv1dSupported(CheckResolvedTensorShapes):
    """Reject symbolic shapes when VGF needs to decompose depthwise Conv1d."""

    def is_node_supported(self, submodules, node):
        """Check whether VGF can delegate this node."""
        if node.target != exir_ops.edge.aten.convolution.default or is_quantized(node):
            return True
        value = get_first_fake_tensor(node.args[0])
        weight = get_first_fake_tensor(node.args[1])
        if matches_vgf_depthwise_conv1d_pattern(value, weight, node.args):
            return super().is_node_supported(submodules, node)
        return True
