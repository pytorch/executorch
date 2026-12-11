# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Apply backend rewrites to the FlowLM step and streaming Mimi convolutions."""

from collections.abc import Sequence

from torch import nn

from ..components.mimi import StreamingConvTranspose1d
from ..transforms import (
    ConvTranspose1dAs2d,
    ConvTranspose1dAsConv1d,
    DepthwiseConvTranspose1dAsMul,
    LayerNormFromRMSNorm,
    decompose_elu,
    decompose_silu,
)
from .step import FlowLMStep


def conv_transpose1d_as_2d(programs: Sequence[nn.Module]) -> int:
    count = 0
    for program in programs:
        for module in program.modules():
            if isinstance(module, StreamingConvTranspose1d) and isinstance(
                module.convtr, nn.ConvTranspose1d
            ):
                module.convtr = ConvTranspose1dAs2d(module.convtr)
                count += 1
    return count


def conv_transpose1d_as_conv1d(programs: Sequence[nn.Module]) -> int:
    count = 0
    for program in programs:
        for module in program.modules():
            if not isinstance(module, StreamingConvTranspose1d):
                continue
            convtr = module.convtr
            if (
                isinstance(convtr, nn.ConvTranspose1d)
                and convtr.groups == 1
                and convtr.kernel_size[0] == 2 * convtr.stride[0]
            ):
                module.convtr = ConvTranspose1dAsConv1d(convtr)
                count += 1
    return count


def depthwise_conv_transpose_as_mul(programs: Sequence[nn.Module]) -> int:
    count = 0
    for program in programs:
        for module in program.modules():
            convtr = (
                getattr(module, "convtr", None)
                if isinstance(module, StreamingConvTranspose1d)
                else None
            )
            if (
                isinstance(convtr, nn.ConvTranspose1d)
                and convtr.bias is None
                and convtr.groups == convtr.in_channels == convtr.out_channels
                and convtr.kernel_size[0] == 2 * convtr.stride[0]
            ):
                module.convtr = DepthwiseConvTranspose1dAsMul(convtr)
                count += 1
    return count


def decompose_dynamic_layer_norm(programs: Sequence[nn.Module]) -> int:
    """Only the flow LM norms that see the dynamic sequence length."""
    count = 0
    for program in programs:
        if isinstance(program, FlowLMStep):
            for layer in program.layers:
                layer.norm1 = LayerNormFromRMSNorm(layer.norm1)
                layer.norm2 = LayerNormFromRMSNorm(layer.norm2)
                count += 2
    return count


def use_webgpu_compat_ops(programs: Sequence[nn.Module]) -> int:
    return sum(
        swap(programs)
        for swap in (
            decompose_dynamic_layer_norm,
            decompose_elu,
            decompose_silu,
            conv_transpose1d_as_2d,
        )
    )
