# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass

import torch
from executorch.backends.transforms.aten_affine_utils import (
    get_fp32_parameter,
    insert_frozen_parameter,
)
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx import GraphModule, Node
from torch.fx.node import Argument

_CONVS = {
    torch.ops.aten.conv1d.default,
    torch.ops.aten.conv2d.default,
    torch.ops.aten.convolution.default,
}


@dataclass(frozen=True)
class _Conv:
    node: Node
    input: Node
    weight: torch.Tensor
    bias: torch.Tensor | None
    groups: int
    args: dict[str, Argument]
    val: FakeTensor

    def has_no_padding(self) -> bool:
        return _uniform(self.args["padding"], 0)

    def is_channel_affine(self) -> bool:
        return (
            self.weight.shape[:2] == (self.groups, 1)
            and all(k == 1 for k in self.weight.shape[2:])
            and _uniform(self.args["stride"], 1)
            and self.has_no_padding()
        )


def _uniform(arg: Argument, expected: int) -> bool:
    if isinstance(arg, int):
        return arg == expected
    return isinstance(arg, (list, tuple)) and all(dim == expected for dim in arg)


def _conv(module: GraphModule, node: Node) -> _Conv | None:
    if node.op != "call_function" or node.target not in _CONVS:
        return None
    bound = node.normalized_arguments(module, normalize_to_only_use_kwargs=True)
    if bound is None:
        return None
    args = dict(bound.kwargs)
    x, bias_arg, groups = args["input"], args["bias"], args["groups"]
    w = get_fp32_parameter(module, args["weight"])
    b = get_fp32_parameter(module, bias_arg)
    val = node.meta.get("val")
    if (
        not isinstance(x, Node)
        or not isinstance(groups, int)
        or not isinstance(val, FakeTensor)
        or val.dtype != torch.float32
        or args.get("transposed", False) is not False
        or w is None
        or w.ndim not in (3, 4)
        or (bias_arg is not None and b is None)
        or (b is not None and b.shape != (w.shape[0],))
    ):
        return None
    return _Conv(node, x, w, b, groups, args, val)


def _fold_after(conv: _Conv, affine: _Conv) -> tuple[torch.Tensor, torch.Tensor | None]:
    scale = affine.weight.flatten()
    weight = conv.weight * scale.reshape((-1,) + (1,) * (conv.weight.ndim - 1))
    bias = conv.bias * scale if conv.bias is not None else None
    if affine.bias is not None:
        bias = affine.bias if bias is None else bias + affine.bias
    return weight, bias


def _fold_before(
    affine: _Conv, conv: _Conv
) -> tuple[torch.Tensor, torch.Tensor | None]:
    shape = (1, -1) + (1,) * (conv.weight.ndim - 2)
    weight = conv.weight * affine.weight.reshape(shape)
    bias = conv.bias
    if affine.bias is not None:
        shift = (conv.weight * affine.bias.reshape(shape)).flatten(1).sum(1)
        bias = shift if bias is None else bias + shift
    return weight, bias


@torch.no_grad()
def _fold_pair(module: GraphModule, node: Node) -> bool:
    last = _conv(module, node)
    if last is None or len(last.input.users) != 1:
        return False
    first = _conv(module, last.input)
    if first is None or first.weight.ndim != last.weight.ndim:
        return False

    if last.is_channel_affine() and first.weight.shape[0] == last.groups:
        conv = first
        weight, bias = _fold_after(conv, last)
    elif (
        first.is_channel_affine()
        and last.groups == 1
        and last.has_no_padding()
        and first.groups == last.weight.shape[1]
    ):
        # Padding would see zero instead of the affine shift at the borders.
        conv = last
        weight, bias = _fold_before(first, conv)
    else:
        return False

    with module.graph.inserting_before(node):
        weight_node = insert_frozen_parameter(
            module, f"{node.name}_weight", weight, last.val
        )
        bias_node = (
            insert_frozen_parameter(module, f"{node.name}_bias", bias, last.val)
            if bias is not None
            else None
        )
    node.target = conv.node.target
    geometry: tuple[Argument, ...] = (
        conv.args["stride"],
        conv.args["padding"],
        conv.args["dilation"],
    )
    if node.target == torch.ops.aten.convolution.default:
        geometry += (False, conv.args["output_padding"])
    node.args = (first.input, weight_node, bias_node, *geometry, conv.groups)
    node.kwargs = {}
    module.graph.erase_node(first.node)
    return True


def fuse_depthwise_conv_affine(module: GraphModule) -> GraphModule:
    """Fold a channelwise 1x1 convolution into an adjacent FP32 convolution.

    Run on an unlifted exported inference graph before quantization. The scaling
    convolution must have unit stride and no padding. Folding it into a consumer
    also requires the consumer to be unpadded and ungrouped.
    """
    changed = False
    for node in list(module.graph.nodes):
        while _fold_pair(module, node):
            changed = True
    if changed:
        module.graph.eliminate_dead_code()
        module.graph.lint()
        module.recompile()
    return module
