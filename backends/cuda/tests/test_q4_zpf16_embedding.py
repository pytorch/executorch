# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""The q4_zpf16 embedding gather."""

import pytest
import torch
from executorch.backends.cuda.tests.q4_zpf16_test_utils import (
    q4_zpf16_dequantize,
    q4_zpf16_quantize,
    random_q4_zpf16_weight,
)
from executorch.backends.cuda.triton.kernels.q4_zpf16_a8_quantized_gemm import (
    Q4_ZPF16_GROUP_SIZES,
)
from executorch.backends.cuda.triton.kernels.q4_zpf16_embedding import (
    _embedding,
    q4_zpf16_embedding,
)
from executorch.extension.llm.export.int4 import dequantize_int4_tensor

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("v,k", [(97, 256), (300, 6656)])
def test_embedding_is_bit_exact(v, k, id_dtype, dtype):
    w = random_q4_zpf16_weight(v, k, seed=v)
    ids = torch.randint(0, v, (3, 5), device="cuda", dtype=id_dtype)
    ids[0, :2] = torch.tensor([0, v - 1])
    out = q4_zpf16_embedding(ids, *w, dtype)
    assert out.shape == (3, 5, k) and out.dtype == dtype
    assert torch.equal(out, q4_zpf16_dequantize(*w)[ids].to(dtype))


@pytest.mark.parametrize("group_size", Q4_ZPF16_GROUP_SIZES)
def test_embedding_every_group_size(group_size):
    w = random_q4_zpf16_weight(97, 1280, seed=group_size, group_size=group_size)
    assert w[1].shape == (97, 1280 // group_size)
    ids = torch.randint(0, 97, (2, 9), device="cuda")
    for dtype in (torch.bfloat16, torch.float32):
        out = q4_zpf16_embedding(ids, *w, dtype)
        assert torch.equal(out, q4_zpf16_dequantize(*w)[ids].to(dtype))


@pytest.mark.parametrize("group_size", Q4_ZPF16_GROUP_SIZES)
def test_embedding_matches_int4_tensor_dequant(group_size):
    """The affine Int4 dequant with zero_point = -offset, (q - zero_point) *
    scale in FP32, then an embedding rounded to BF16."""
    q, s, o = random_q4_zpf16_weight(
        97, 1280, seed=group_size + 1, group_size=group_size
    )
    table = dequantize_int4_tensor(
        q,
        s.t().float().contiguous(),
        -o.t().float().contiguous(),
        group_size,
        torch.float32,
    )
    ids = torch.randint(0, 97, (4, 7), device="cuda")
    expected = torch.nn.functional.embedding(ids, table).bfloat16()
    assert torch.equal(q4_zpf16_embedding(ids, q, s, o), expected)


def test_embedding_defaults_to_bf16_and_takes_any_id_shape():
    w = random_q4_zpf16_weight(64, 512)
    table = q4_zpf16_dequantize(*w).bfloat16()
    for ids in (
        torch.tensor(5, device="cuda"),
        torch.arange(8, device="cuda").view(2, 2, 2),
        torch.tensor([[1, 3, 2, 1], [63, 0, 51, 7]], device="cuda").T,
        torch.empty(0, 3, dtype=torch.long, device="cuda"),
    ):
        out = q4_zpf16_embedding(ids, *w)
        assert out.dtype == torch.bfloat16
        assert torch.equal(out, table[ids])


def test_embedding_extreme_offsets():
    """Constant groups, a large positive low end (offset far above 15) and
    subnormal scales."""
    g = torch.Generator(device="cuda").manual_seed(1)
    w = torch.randn(16, 1024, device="cuda", generator=g)
    w[0] = 3.0
    w[1, :256] = 1000.0 + torch.rand(256, device="cuda", generator=g) * 1e-3
    w[2, 256:512] = torch.rand(256, device="cuda", generator=g) * 1e-6
    w[3, 512:768] = -7.5
    qw = q4_zpf16_quantize(w)
    ids = torch.arange(16, device="cuda")
    assert torch.equal(
        q4_zpf16_embedding(ids, *qw), q4_zpf16_dequantize(*qw)[ids].bfloat16()
    )


def test_embedding_kernel_returns_zero_rows_for_invalid_ids():
    # Compiled graphs skip the host check; the kernel must not read past the table.
    w = random_q4_zpf16_weight(97, 512)
    ids = torch.tensor([3, -1, 97], device="cuda")
    out = torch.empty((3, 512), device="cuda", dtype=torch.float32)
    _embedding[(3, 1)](ids, *w, out, 97, 512, 256, 1024)
    assert torch.equal(out[0], q4_zpf16_dequantize(*w)[3])
    assert not out[1:].any()


@pytest.mark.parametrize("bad", [-1, 97])
def test_embedding_rejects_out_of_range_ids(bad):
    w = random_q4_zpf16_weight(97, 256)
    with pytest.raises(IndexError, match="out of range"):
        q4_zpf16_embedding(torch.tensor([0, bad], device="cuda"), *w)


def test_embedding_in_cuda_graph_returns_zero_rows_for_invalid_ids():
    w = random_q4_zpf16_weight(97, 256)
    ids = torch.tensor([4, 97], device="cuda")
    q4_zpf16_embedding(ids[:1], *w)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = q4_zpf16_embedding(ids, *w)
    graph.replay()
    assert torch.equal(out[0], q4_zpf16_dequantize(*w)[4].bfloat16())
    assert not out[1].any()


def test_embedding_rejects_malformed_weights():
    q, s, o = random_q4_zpf16_weight(8, 512)
    ids = torch.zeros(2, dtype=torch.long, device="cuda")
    with pytest.raises(ValueError, match="scale"):
        q4_zpf16_embedding(ids, q, s[:, :1], o)
    # Groups of 16 or 512 elements are not a q4_zpf16 group size.
    for groups in (32, 1):
        bad = torch.ones(8, groups, dtype=torch.float16, device="cuda")
        with pytest.raises(ValueError, match="group size of 32, 64, 128, 256"):
            q4_zpf16_embedding(ids, q, bad, bad)
    with pytest.raises(ValueError, match=r"offset \(8, 4\)"):
        q4_zpf16_embedding(
            ids, q, s, torch.ones(8, 4, dtype=torch.float16, device="cuda")
        )
    with pytest.raises(ValueError, match="float16"):
        q4_zpf16_embedding(ids, q, s.float(), o)
    with pytest.raises(ValueError, match="multiple of 256"):
        q4_zpf16_embedding(ids, q[:, :100], s, o)
    with pytest.raises(ValueError, match="int32 or int64"):
        q4_zpf16_embedding(ids.float(), q, s, o)
    with pytest.raises(ValueError, match="BF16/FP16/FP32"):
        q4_zpf16_embedding(ids, q, s, o, torch.int8)


def test_embedding_export_and_compile():
    class Embed(torch.nn.Module):
        def __init__(self, w):
            super().__init__()
            for name, t in zip(("qdata", "scale", "offset"), w):
                self.register_buffer(name, t)

        def forward(self, ids):
            return torch.ops.triton.q4_zpf16_embedding(
                ids, self.qdata, self.scale, self.offset, torch.bfloat16
            )

    w = random_q4_zpf16_weight(97, 512, seed=2)
    module = Embed(w)
    ids = torch.tensor([[1, 2, 3]], device="cuda")
    tokens = torch.export.Dim("tokens", max=1024)
    ep = torch.export.export(module, (ids,), dynamic_shapes=({1: tokens},))
    other = torch.tensor([[96, 0, 5, 7, 11]], device="cuda")
    expected = q4_zpf16_dequantize(*w)[other].bfloat16()
    assert torch.equal(ep.module()(other), expected)
    compiled = torch.compile(module)
    assert torch.equal(compiled(other), expected)
    # Compiled graphs do not validate ids: out-of-range rows are zero.
    out = compiled(torch.tensor([[96, 97]], device="cuda"))
    assert torch.equal(out[0, 0], expected[0, 0]) and not out[0, 1].any()
