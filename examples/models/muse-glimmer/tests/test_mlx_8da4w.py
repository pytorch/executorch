# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Export-only 8da4w modules preserve the stock decoder's weight semantics."""

import pytest
import torch
from executorch.examples.models.muse_glimmer._quantize_ptq import (
    Int4WeightInt8ActTensor,
)
from executorch.examples.models.muse_glimmer.source_transformations.mlx_8da4w import (
    replace_8da4w_weights,
)
from torch import nn


class _Ops(nn.Module):
    def __init__(self, w):
        super().__init__()
        n, k = w.shape
        self.embed_tokens = nn.Embedding(n, k)
        self.linear = nn.Linear(k, n, bias=False)
        self.embed_tokens.weight = nn.Parameter(w, requires_grad=False)
        self.linear.weight = nn.Parameter(w, requires_grad=False)

    def forward(self, x, ids):
        return self.linear(x), self.embed_tokens(ids)


@pytest.mark.parametrize("group", [32, 64, 128, 256])
def test_packed_export(group):
    """Check fractional offsets, all supported groups, A8 rounding, and repeated IDs."""
    g = torch.Generator().manual_seed(554)
    n, k = 11, 3 * group
    packed = torch.randint(256, (n, k // 2), dtype=torch.uint8, generator=g)
    scales = (torch.rand(n, 3, generator=g) + 0.001).half()
    offsets = (torch.rand(n, 3, generator=g) * -11).half()
    w = Int4WeightInt8ActTensor(packed, scales, offsets, group)
    model = _Ops(w).eval()
    x = torch.randn(1, 3, k, generator=g).bfloat16()
    ids = torch.tensor([[9, 0, 9]])
    _, eager_embedding = model(x, ids)
    # The native affine matmul consumes unrounded weights and BF16-rounded A8 inputs.
    q = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(n, 3, group)
    weight = (
        (q.float() + offsets.float()[:, :, None]) * scales.float()[:, :, None]
    ).reshape(n, k)
    s = (x.float().abs().amax(-1, keepdim=True) / 127).clamp_min(2**-24).half().float()
    xq = (torch.clamp(torch.round(x.float() / s), -127, 127) * s).bfloat16()
    reference = nn.functional.linear(xq.float(), weight).bfloat16()
    replace_8da4w_weights(model)
    assert not list(model.parameters())
    for m in (model.linear, model.embed_tokens):
        assert m.codes is not w and m.codes.data_ptr() == packed.data_ptr()
        torch.testing.assert_close(m.scale, scales.T.float(), rtol=0, atol=0)
        torch.testing.assert_close(m.zero_point, -offsets.T.float(), rtol=0, atol=0)
    with torch.no_grad():
        ep = torch.export.export(model, (x, ids), strict=True)
        calls = [s.target for s in ep.graph.nodes if s.op == "call_function"]
        assert calls.count(torch.ops.torchao.dequantize_int4_tensor.default) == 2
        assert torch.ops.aten.round.default in calls
        linear, embedding = ep.module()(x, ids)
    torch.testing.assert_close(linear, reference, rtol=0, atol=0)
    torch.testing.assert_close(embedding, eager_embedding, rtol=0, atol=0)
