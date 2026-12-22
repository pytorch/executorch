# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx import GraphModule, Node
from torch.fx.node import Argument


def _parameter(module: GraphModule, arg: Argument) -> torch.Tensor | None:
    if not isinstance(arg, Node) or arg.op != "get_attr":
        return None
    try:
        tensor = module.get_parameter(str(arg.target))
    except AttributeError:
        return None
    return tensor if tensor.dtype == torch.float32 else None


def _insert_parameter(
    module: GraphModule, name: str, value: torch.Tensor, reference: FakeTensor
) -> Node:
    base = name
    suffix = 0
    while hasattr(module, name):
        suffix += 1
        name = f"{base}_{suffix}"
    module.register_parameter(name, torch.nn.Parameter(value, requires_grad=False))
    node = module.graph.get_attr(name)
    node.meta["val"] = reference.fake_mode.from_tensor(value, static_shapes=True)
    return node


def _linear_args(module: GraphModule, node: Node):
    if node.op != "call_function" or node.target != torch.ops.aten.linear.default:
        return None
    bound = node.normalized_arguments(module, normalize_to_only_use_kwargs=True)
    if bound is None:
        return None
    args = bound.kwargs
    x, weight_arg, bias_arg = args["input"], args["weight"], args["bias"]
    weight, bias = _parameter(module, weight_arg), _parameter(module, bias_arg)
    val = node.meta.get("val")
    if (
        not isinstance(x, Node)
        or not isinstance(val, FakeTensor)
        or val.dtype != torch.float32
        or weight is None
        or weight.ndim != 2
        or (bias_arg is not None and bias is None)
        or (bias is not None and bias.shape != (weight.shape[0],))
    ):
        return None
    return x, weight, bias_arg, bias, val


def _fold_pair(module: GraphModule, last: Node) -> bool:
    outer = _linear_args(module, last)
    if outer is None:
        return False
    first, weight2, bias2_arg, bias2, val = outer
    if len(first.users) != 1 or (inner := _linear_args(module, first)) is None:
        return False
    x, weight1, _, bias1, _ = inner
    mid_features, in_features = weight1.shape
    out_features, input_width = weight2.shape
    if mid_features != input_width or in_features * out_features > (
        mid_features * (in_features + out_features)
    ):
        return False

    with module.graph.inserting_before(last), torch.no_grad():
        weight = _insert_parameter(
            module, f"{last.name}_weight", weight2 @ weight1, val
        )
        bias = bias2_arg
        if bias1 is not None:
            folded_bias = weight2 @ bias1
            if bias2 is not None:
                folded_bias = folded_bias + bias2
            bias = _insert_parameter(module, f"{last.name}_bias", folded_bias, val)

    last.args = (x, weight, bias)
    last.kwargs = {}
    module.graph.erase_node(first)
    return True


def fuse_consecutive_linears(module: GraphModule) -> GraphModule:
    """Fold pairs of adjacent FP32 linears in an exported inference graph.

    Call on the unlifted graph before quantization. Runtime weights, non-vector
    biases and pairs with a more expensive fused matrix are left unchanged.
    The original parameters are not modified.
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
