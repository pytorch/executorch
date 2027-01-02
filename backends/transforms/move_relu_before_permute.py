# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx import GraphModule, Node

_ATEN = torch.ops.aten
_PRODUCERS = {
    _ATEN.conv1d.default,
    _ATEN.conv2d.default,
    _ATEN.convolution.default,
    _ATEN.linear.default,
}


def _move_relu(relu: Node) -> bool:
    if (
        relu.op != "call_function"
        or relu.target != _ATEN.relu.default
        or len(relu.args) != 1
    ):
        return False
    (permute,) = relu.args
    if (
        not isinstance(permute, Node)
        or permute.target != _ATEN.permute.default
        or len(permute.users) != 1
        or len(permute.args) != 2
    ):
        return False
    producer, dims = permute.args
    if (
        not isinstance(producer, Node)
        or producer.target not in _PRODUCERS
        or len(producer.users) != 1
    ):
        return False
    source, output = producer.meta.get("val"), relu.meta.get("val")
    if (
        not isinstance(source, FakeTensor)
        or not isinstance(output, FakeTensor)
        or not isinstance(dims, (tuple, list))
        or any(type(dim) is not int for dim in dims)
        or any(type(dim) is not int for dim in output.stride())
    ):
        return False
    before_permute = _ATEN.relu.default(source)
    after_permute = _ATEN.permute.default(before_permute, dims)
    if any(type(dim) is not int for dim in after_permute.stride()):
        return False
    if after_permute.stride() != output.stride():
        return False

    relu.args = (producer,)
    relu.meta["val"] = before_permute
    relu.replace_all_uses_with(permute)
    permute.args = (relu, dims)
    permute.meta["val"] = after_permute
    relu.append(permute)
    return True


def move_relu_before_permute(module: GraphModule) -> GraphModule:
    """Expose Conv/Linear -> ReLU for PT2E without changing output strides.

    Only functional ReLU across a single-use ATen permute is eligible. No
    observers or quantized operations are crossed.
    """
    changed = False
    for node in list(module.graph.nodes):
        changed |= _move_relu(node)
    if changed:
        module.graph.lint()
        module.recompile()
    return module
