# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from contextlib import nullcontext

import pytest
import torch
from executorch.backends.mlx.builder.program_builder import MLXProgramBuilder
from executorch.backends.mlx.custom_kernel_ops.packed_int4_linear import (
    packed_8da4w_linear,
    packed_int4_linear,
)
from torch._subclasses.fake_tensor import FakeTensorMode


@pytest.fixture(
    params=[packed_int4_linear, packed_8da4w_linear], ids=["post_qdq", "raw"]
)
def op(request):
    return request.param


def inputs():
    x = torch.ones(3, 64, dtype=torch.bfloat16)
    codes = torch.ones(2, 32, dtype=torch.uint8)
    scale = torch.ones(2, 2, dtype=torch.float16)
    return x, codes, scale, torch.zeros_like(scale)


def test_opcheck(op):
    torch.library.opcheck(op, inputs())


@pytest.mark.parametrize("fake", [False, True], ids=["eager", "fake"])
def test_invalid_inputs(op, fake):
    with FakeTensorMode() if fake else nullcontext():
        x, codes, scale, offset = inputs()
        for arguments, message in (
            ((x.float(), codes, scale, offset), "BF16"),
            ((x, codes.to(torch.int8), scale, offset), "uint8"),
            ((x, codes, scale.float(), offset), "FP16"),
            ((x, codes, scale, offset.float()), "FP16"),
            ((x[0, 0], codes, scale, offset), "expected x"),
            ((x, codes[0], scale, offset), "expected x"),
            ((x[:, :-1], codes, scale, offset), "match the packed codes"),
            ((x, codes, scale[:1], offset[:1]), "expected scale and offset"),
            ((x, codes, scale, offset[:, :1]), "expected scale and offset"),
            ((x, codes, scale[:, :0], offset[:, :0]), "expected scale and offset"),
            ((x, codes, scale.repeat(1, 2), offset.repeat(1, 2)), "group size"),
            ((x, codes, scale.repeat(1, 3), offset.repeat(1, 3)), "group size"),
        ):
            with pytest.raises(ValueError, match=message):
                op(*arguments)


@pytest.mark.parametrize("dynamic_weights", [False, True], ids=["static", "dynamic"])
def test_weight_dimensions_for_delegation(op, dynamic_weights):
    class Linear(torch.nn.Module):
        def forward(self, x, codes, scale, offset):
            return op(x, codes, scale, offset)

    rows = {0: torch.export.Dim("output_channels", min=1, max=16)}
    shapes = (None, rows, rows, rows) if dynamic_weights else None
    program = torch.export.export(Linear(), inputs(), dynamic_shapes=shapes)
    builder = MLXProgramBuilder(program)
    builder.check_support_only()
    (node,) = (
        node
        for node in program.graph.nodes
        if node.target
        in (
            torch.ops.mlx.packed_int4_linear.default,
            torch.ops.mlx.packed_8da4w_linear.default,
        )
    )
    assert builder.node_info[node].supported == (not dynamic_weights)
