# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx import GraphModule, Node
from torch.fx.node import Argument


def get_fp32_parameter(module: GraphModule, arg: Argument) -> torch.Tensor | None:
    if not isinstance(arg, Node) or arg.op != "get_attr":
        return None
    try:
        tensor = module.get_parameter(str(arg.target))
    except AttributeError:
        return None
    return tensor if tensor.dtype == torch.float32 else None


def insert_frozen_parameter(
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
