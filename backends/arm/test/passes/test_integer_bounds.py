# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from executorch.backends.arm._passes.integer_bounds import get_int32_bounds
from executorch.exir.dialects._ops import ops

aten = ops.edge.aten
limits = torch.iinfo(torch.int32)


@pytest.mark.parametrize(
    "upper, expected",
    [(7, (1, 8)), (limits.max, (limits.min, limits.max))],
)
def test_int32_bounds_after_clamp_and_add(upper, expected):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    zero = graph.call_function(aten.full.default, ([1], 0), {"dtype": torch.int32})
    cap = graph.call_function(aten.full.default, ([1], upper), {"dtype": torch.int32})
    one = graph.call_function(aten.full.default, ([1], 1), {"dtype": torch.int32})
    low = graph.call_function(aten.maximum.default, (x, zero))
    clamped = graph.call_function(aten.minimum.default, (low, cap))
    result = graph.call_function(aten.add.Tensor, (clamped, one))
    for node in graph.nodes:
        node.meta["val"] = torch.empty(1, dtype=torch.int32)
    graph.output(result)
    torch.fx.GraphModule({}, graph)
    assert get_int32_bounds(result) == expected


def test_int32_bounds_ignore_mutable_buffers():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("state", torch.tensor([1, 2], dtype=torch.int32))
            self.register_buffer("offset", torch.tensor([-3, 4], dtype=torch.int32))

        def forward(self):
            self.state.add_(self.offset)
            return self.state.clone()

    program = torch.export.export(Model(), ()).run_decompositions()
    buffers = {
        program.graph_signature.inputs_to_buffers[n.name]: n
        for n in program.graph.nodes
        if n.op == "placeholder"
    }
    assert get_int32_bounds(buffers["state"], program) == (limits.min, limits.max)
    assert get_int32_bounds(buffers["offset"], program) == (-3, 4)
