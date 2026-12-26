# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""q4_zpf16_a8 dp4a decode GEMV (per-token INT8 activations) over the linear kernel
layout."""

from unittest import mock

import pytest
import torch
import triton
from executorch.backends.cuda.autotune.launch_params import (
    autotune_launch_params,
    clear_launch_param_cache,
    InvalidLaunchParam,
)
from executorch.backends.cuda.tests.q4_zpf16_test_utils import (
    int8_act_quant,
    q4_zpf16_a8_exact,
    q4_zpf16_a8_fake_quant_linear,
    q4_zpf16_a8_term_sum,
    q4_zpf16_codes,
    q4_zpf16_quantize,
    random_q4_zpf16_weight,
    shifted_activations,
    SWEPT_GROUP_SIZES,
)
from executorch.backends.cuda.triton.kernels import q4_zpf16_a8_gemv as gemv
from executorch.backends.cuda.triton.kernels.int8_act_quant import (
    int8_act_quant as int8_act_quant_op,
)
from executorch.backends.cuda.triton.kernels.q4_zpf16_a8_quantized_gemm import (
    pack_q4_zpf16_linear,
    Q4_ZPF16_GROUP_SIZES,
)
from executorch.backends.cuda.triton.kernels.quantized_gemm_utils import (
    SPLIT_K_CANDIDATES,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)

SHAPES = {
    "qkv": (8704, 6656),
    "o_proj": (6656, 4096),
    "fc1": (39936, 6656),
    "fc2": (6656, 19968),
    "lm_head": (202048, 6656),
}


def activations(x, group_size=256):
    codes, a_scale = int8_act_quant(x)
    group_sum = codes.view(x.shape[0], -1, group_size).sum(-1, dtype=torch.int32)
    return codes, a_scale, group_sum


def random_activations(m, k, seed=0, group_size=256):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, k, device="cuda", generator=g).bfloat16()
    return activations(x, group_size)


def assert_bf16_exact(y, triple, q, s, o):
    """Only FP32 accumulation order and the BF16 output rounding differ:
    within 2^-8 of each output's magnitude (at most one BF16 ulp) plus 2^-20
    of the sum of the magnitudes of its FP32 group terms."""
    expected = q4_zpf16_a8_exact(*triple[:2], q, s, o)
    assert y.dtype == torch.bfloat16 and y.shape == expected.shape
    err = (y.float() - expected).abs()
    bound = expected.abs() * 2**-8 + q4_zpf16_a8_term_sum(*triple[:2], q, s, o) * 2**-20
    assert bool((err <= bound).all()), float((err - bound).max())
    assert float((y.float() - expected).norm() / expected.norm()) < 3e-3


def test_linear_layout():
    g = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randint(0, 256, (5, 384), device="cuda", dtype=torch.uint8, generator=g)
    packed = pack_q4_zpf16_linear(q)
    assert packed.shape == q.shape and packed.dtype == torch.uint8
    codes = q4_zpf16_codes(q).view(5, 3, 256)
    blocks = packed.view(5, 3, 128)
    assert torch.equal(blocks & 15, codes[..., :128])
    assert torch.equal(blocks >> 4, codes[..., 128:])
    unpacked = torch.cat((blocks & 15, blocks >> 4), -1).view(5, -1)
    assert torch.equal(unpacked[:, 0::2] | (unpacked[:, 1::2] << 4), q)
    with pytest.raises(ValueError, match="multiple of 256"):
        pack_q4_zpf16_linear(q[:, :64])
    with pytest.raises(ValueError, match="2-D uint8"):
        pack_q4_zpf16_linear(q.view(torch.int8))


@pytest.mark.parametrize(
    "m, group_size",
    [(1, 256), (2, 256), (3, 256), (4, 256), (6, 256)]
    + [(m, gs) for gs in SWEPT_GROUP_SIZES[:-1] for m in (1, 3)],
)
def test_every_split_matches_exact_reference(m, group_size):
    # 11 blocks of 256 along K and N = 300: every K-chunk width and row tile
    # has tails.
    n, k = 300, 2816
    q, s, o = random_q4_zpf16_weight(n, k, group_size=group_size)
    p = pack_q4_zpf16_linear(q)
    triple = random_activations(m, k, seed=m, group_size=group_size)
    for split_k in SPLIT_K_CANDIDATES:
        args = (*triple, p, s, o, m)
        if split_k > k // 256:
            with pytest.raises(InvalidLaunchParam):
                gemv.launch_q4_zpf16_a8_gemv(*args, split_k=split_k)
            continue
        y = gemv.launch_q4_zpf16_a8_gemv(*args, split_k=split_k)
        assert_bf16_exact(y, triple, q, s, o)


@pytest.mark.parametrize("name", list(SHAPES))
def test_model_shapes_with_reduced_k(name):
    n, _ = SHAPES[name]
    k = 1280
    q, s, o = random_q4_zpf16_weight(n, k, seed=1)
    p = pack_q4_zpf16_linear(q)
    for m in (1, 3):
        triple = random_activations(m, k, seed=m)
        for split_k in (1, 2, 4):
            y = gemv.q4_zpf16_a8_gemv(*triple, p, s, o, split_k)
            assert_bf16_exact(y, triple, q, s, o)


def test_full_shape_is_closer_to_exact_than_fake_quant():
    n, k = SHAPES["o_proj"]
    q, s, o = random_q4_zpf16_weight(n, k, seed=2)
    p = pack_q4_zpf16_linear(q)
    g = torch.Generator(device="cuda").manual_seed(2)
    x = torch.randn(4, k, device="cuda", generator=g).bfloat16()
    codes, a_scale, gsum = activations(x)
    expected = q4_zpf16_a8_exact(codes, a_scale, q, s, o)
    fake = q4_zpf16_a8_fake_quant_linear(x, q, s, o).float()
    fake_error = (fake - expected).norm() / expected.norm()
    for m in (1, 2, 3, 4):
        for split_k in SPLIT_K_CANDIDATES:
            triple = (codes[:m], a_scale[:m], gsum[:m])
            y = gemv.q4_zpf16_a8_gemv(*triple, p, s, o, split_k)
            assert_bf16_exact(y, triple, q, s, o)
            error = (y.float() - expected[:m]).norm() / expected[:m].norm()
            assert error <= fake_error


@pytest.mark.parametrize("group_size", SWEPT_GROUP_SIZES)
@pytest.mark.parametrize("name", ["mean_1", "abs", "rms_norm"])
def test_shifted_activations(name, group_size):
    """Each group's (dot + offset * asum) * scale is one FP32 FMA chain, so
    large cancelling offset terms stay within the BF16 output rounding."""
    n, k = 512, 6656
    q, s, o = random_q4_zpf16_weight(n, k, seed=11, group_size=group_size)
    p = pack_q4_zpf16_linear(q)
    triple = activations(shifted_activations(4, k, seed=12)[name], group_size)
    for split_k in (1, 4):
        assert_bf16_exact(
            gemv.q4_zpf16_a8_gemv(*triple, p, s, o, split_k), triple, q, s, o
        )


@pytest.mark.parametrize("group_size", Q4_ZPF16_GROUP_SIZES)
def test_takes_the_activation_quant_op_outputs(group_size):
    """Codes, scales and group sums of triton::int8_act_quant at the weight's
    group size go into the GEMV as they are."""
    n, k = 256, 2048
    q, s, o = random_q4_zpf16_weight(n, k, seed=13, group_size=group_size)
    p = pack_q4_zpf16_linear(q)
    g = torch.Generator(device="cuda").manual_seed(13)
    x = torch.randn(3, k, device="cuda", generator=g).bfloat16()
    triple = int8_act_quant_op(x, group_size)
    for split_k in (1, 4):
        assert_bf16_exact(
            gemv.q4_zpf16_a8_gemv(*triple, p, s, o, split_k), triple, q, s, o
        )


def test_split_k_in_cuda_graph():
    """A split-K launch, its workspace and reduce included, replays from a
    CUDA graph on new activations."""
    n, k = 300, 2816
    q, s, o = random_q4_zpf16_weight(n, k, seed=7)
    p = pack_q4_zpf16_linear(q)
    static = [t.clone() for t in random_activations(3, k, seed=7)]
    gemv.q4_zpf16_a8_gemv(*static, p, s, o, 4)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = gemv.q4_zpf16_a8_gemv(*static, p, s, o, 4)
    for seed in (8, 9):
        triple = random_activations(3, k, seed=seed)
        for target, source in zip(static, triple):
            target.copy_(source)
        graph.replay()
        assert torch.equal(y, gemv.q4_zpf16_a8_gemv(*triple, p, s, o, 4))
        assert_bf16_exact(y, triple, q, s, o)


@pytest.mark.parametrize(
    "split, rows, group_size",
    [(split, rows, 256) for split in (1, 4) for rows in (1, 2, 4)]
    + [(split, 4, gs) for split in (1, 4) for gs in SWEPT_GROUP_SIZES[:-1]],
)
def test_every_config_matches_exact_reference(split, rows, group_size):
    # The autotuned launcher runs one config per key; pin each one here.
    n, k = 100, 2816
    m = 3
    q, s, o = random_q4_zpf16_weight(n, k, seed=3, group_size=group_size)
    p = pack_q4_zpf16_linear(q)
    codes, a_scale, gsum = random_activations(m, k, seed=4, group_size=group_size)
    expected = q4_zpf16_a8_exact(codes, a_scale, q, s, o)
    unscaled = expected / a_scale.float()[:, None]
    for config in gemv._q4_zpf16_a8_gemv.configs:
        y = torch.zeros((split, m, n), device="cuda", dtype=torch.float32)
        gemv._q4_zpf16_a8_gemv.fn[
            (triton.cdiv(n, config.kwargs["BN"]), triton.cdiv(m, rows), split)
        ](
            codes,
            a_scale,
            gsum,
            p,
            s,
            o,
            y,
            m,
            n,
            k,
            split,
            rows,
            group_size,
            num_warps=config.num_warps,
            num_stages=config.num_stages,
            **config.kwargs,
        )
        if split == 1:
            torch.testing.assert_close(
                y[0], expected, rtol=1e-5, atol=1e-5 * float(expected.abs().max())
            )
        else:
            torch.testing.assert_close(
                y.sum(0), unscaled, rtol=1e-5, atol=1e-5 * float(unscaled.abs().max())
            )


@pytest.mark.parametrize("group_size", SWEPT_GROUP_SIZES)
def test_edge_case_weights_and_activations(group_size):
    n, k = 64, 4096
    g = torch.Generator(device="cuda").manual_seed(5)
    w = torch.randn(n, k, device="cuda", generator=g) * 0.02
    # Constant groups (span 0), narrow groups far from zero (large offsets),
    # all-zero groups, and the largest codes everywhere.
    w[0] = 0.25
    w[1] = 1.0 + torch.rand(k, device="cuda", generator=g) * 1e-3
    w[2] = -3.0 - torch.rand(k, device="cuda", generator=g) * 1e-3
    w[3] = 0.0
    q, s, o = q4_zpf16_quantize(w, group_size)
    assert float(o[1:3].abs().min()) > 1000
    q[4] = 0xFF
    s[4] = 1.0
    o[4] = 0.0
    p = pack_q4_zpf16_linear(q)
    x = torch.randn(4, k, device="cuda", generator=g).bfloat16()
    x[1] = 0.0
    x[2] = torch.where(torch.arange(k, device="cuda") % 2 == 0, 1.0, -1.0)
    x[3] = 3.0
    codes, a_scale, gsum = activations(x, group_size)
    assert int(codes[2].abs().min()) == 127 and int(codes[3].min()) == 127
    expected = q4_zpf16_a8_exact(codes, a_scale, q, s, o)
    # Row 4 reaches the largest group dot, group_size * 15 * 127, in every
    # group.
    assert float(expected[3, 4]) == 127 * 15 * k * float(a_scale[3])
    for split_k in (1, 4):
        y = gemv.q4_zpf16_a8_gemv(codes, a_scale, gsum, p, s, o, split_k)
        assert bool((y[1] == 0).all())
        assert y[3, 4] == expected[3, 4].bfloat16()
        nonzero = torch.tensor([0, 2, 3], device="cuda")
        triple = (codes[nonzero], a_scale[nonzero], gsum[nonzero])
        assert_bf16_exact(y[nonzero], triple, q, s, o)


def test_op_validates_operands():
    n, k = 64, 512
    q, s, o = random_q4_zpf16_weight(n, k)
    p = pack_q4_zpf16_linear(q)
    codes, a_scale, gsum = random_activations(2, k)
    op = gemv.q4_zpf16_a8_gemv
    with pytest.raises(ValueError, match="K % 256"):
        op(codes[:, :-128], a_scale, gsum, p, s, o)
    with pytest.raises(ValueError, match="scale"):
        op(codes, a_scale, gsum, p, s.float(), o)
    with pytest.raises(ValueError, match="a_scale"):
        op(codes, a_scale[:1], gsum, p, s, o)
    with pytest.raises(ValueError, match="one device"):
        op(codes, a_scale, gsum, p, s, o.cpu())
    with pytest.raises(ValueError, match="group_sum"):
        op(codes, a_scale, gsum[:, :1], p, s, o)
    # The group size comes from the weight; group sums of another size and
    # groups of 16 or 512 elements are rejected.
    s64, o64 = s.repeat_interleave(4, 1), o.repeat_interleave(4, 1)
    with pytest.raises(ValueError, match="group_sum"):
        op(codes, a_scale, gsum, p, s64, o64)
    gsum64 = codes.view(2, -1, 64).sum(-1, dtype=torch.int32)
    y = op(codes, a_scale, gsum64, p, s64, o64)
    assert_bf16_exact(y, (codes, a_scale, gsum64), q, s64, o64)
    for groups in (32, 1):
        bad = s.new_ones(n, groups)
        with pytest.raises(ValueError, match="group size of 32, 64, 128, 256"):
            op(codes, a_scale, gsum, p, bad, bad)
    with pytest.raises(ValueError, match="qdata"):
        op(codes, a_scale, gsum, p[:, :-1], s, o)
    with pytest.raises(ValueError, match="contiguous"):
        op(codes, a_scale, gsum, p.t().contiguous().t(), s, o)
    # Contiguous views that do not start on a word.
    shifted = torch.empty(p.numel() + 2, device="cuda", dtype=torch.uint8)
    shifted = shifted[2:].view(p.shape)
    shifted.copy_(p)
    with pytest.raises(ValueError, match="4-byte word"):
        op(codes, a_scale, gsum, shifted, s, o)
    shifted = torch.empty(codes.numel() + 1, device="cuda", dtype=torch.int8)
    shifted = shifted[1:].view(codes.shape)
    shifted.copy_(codes)
    with pytest.raises(ValueError, match="4-byte word"):
        op(shifted, a_scale, gsum, p, s, o)
    with pytest.raises(ValueError, match="bounded M"):
        op(
            codes.new_zeros(65535 * 4 + 1, k),
            a_scale.new_zeros(65535 * 4 + 1),
            gsum.new_zeros(65535 * 4 + 1, 2),
            p,
            s,
            o,
        )
    with mock.patch.object(torch.version, "hip", "6.2"):
        with pytest.raises(RuntimeError, match="NVIDIA GPU"):
            op(codes, a_scale, gsum, p, s, o)
    assert op(codes[:0], a_scale[:0], gsum[:0], p, s, o).shape == (0, n)


def test_split_workspace_uses_the_row_bound():
    # A split whose (split, M, N) FP32 workspace fits only the runtime M is
    # rejected against the bound the op passes.
    n, k = 4096, 4096
    q, s, o = random_q4_zpf16_weight(n, k)
    p = pack_q4_zpf16_linear(q)
    codes, a_scale, gsum = random_activations(1, k)
    args = (codes, a_scale, gsum, p, s, o)
    max_rows = torch.cuda.get_device_properties(0).total_memory // (16 * n * 4)
    gemv.launch_q4_zpf16_a8_gemv(*args, 1, split_k=16)
    with pytest.raises(InvalidLaunchParam):
        gemv.launch_q4_zpf16_a8_gemv(*args, max_rows, split_k=16)


def test_autotuned_split_times_every_legal_candidate():
    n, k = 160, 1024
    q, s, o = random_q4_zpf16_weight(n, k, seed=6)
    p = pack_q4_zpf16_linear(q)
    codes, a_scale, gsum = random_activations(2, k, seed=6)
    clear_launch_param_cache()
    with autotune_launch_params() as stats:
        y = gemv.q4_zpf16_a8_gemv(codes, a_scale, gsum, p, s, o)
    (pick,) = stats.picks
    assert set(pick.times_us) == {c for c in SPLIT_K_CANDIDATES if c <= k // 256}
    assert set(pick.rejected) == {c for c in SPLIT_K_CANDIDATES if c > k // 256}
    assert_bf16_exact(y, (codes, a_scale, gsum), q, s, o)


def test_fake_and_export():
    from torch._subclasses.fake_tensor import FakeTensorMode

    n, k = 96, 512
    q, s, o = random_q4_zpf16_weight(n, k)
    p = pack_q4_zpf16_linear(q)
    codes, a_scale, gsum = random_activations(3, k)
    with FakeTensorMode() as mode:
        fake = [mode.from_tensor(t) for t in (codes, a_scale, gsum, p, s, o)]
        y = torch.ops.triton.q4_zpf16_a8_gemv(*fake)
        assert y.shape == (3, n) and y.dtype == torch.bfloat16

    class Linear(torch.nn.Module):
        def forward(self, codes, a_scale, gsum, p, s, o):
            return torch.ops.triton.q4_zpf16_a8_gemv(codes, a_scale, gsum, p, s, o)

    args = (codes, a_scale, gsum, p, s, o)
    ep = torch.export.export(Linear(), args)
    assert "q4_zpf16_a8_gemv" in str(ep.graph)
    for bound in (64, None):
        rows = (
            torch.export.Dim("rows", min=1, max=bound)
            if bound
            else torch.export.Dim("rows")
        )
        dynamic = ({0: rows}, {0: rows}, {0: rows}, None, None, None)
        if bound is None:
            with pytest.raises(Exception, match="bounded M"):
                torch.export.export(Linear(), args, dynamic_shapes=dynamic)
            continue
        ep = torch.export.export(Linear(), args, dynamic_shapes=dynamic)
        (out,) = [n.args[0] for n in ep.graph.nodes if n.op == "output"][0]
        assert isinstance(out.meta["val"].shape[0], torch.SymInt)
    compiled = torch.compile(Linear(), fullgraph=True)
    torch.testing.assert_close(compiled(*args), Linear()(*args), rtol=0, atol=0)
