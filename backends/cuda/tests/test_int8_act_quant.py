# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Per-token INT8 activation quantization op."""

import pytest
import torch
from executorch.backends.cuda.tests.q4_zpf16_test_utils import (
    int8_act_quant as reference_quant,
)
from executorch.backends.cuda.triton.kernels.int8_act_quant import int8_act_quant

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)


def group_sums(codes, group_size=256):
    return codes.view(codes.shape[0], -1, group_size).sum(-1, dtype=torch.int32)


def assert_triples_equal(actual, expected):
    for a, e in zip(actual, expected):
        assert a.dtype == e.dtype and a.shape == e.shape
        assert torch.equal(a, e)


def tie_rows(m, k, seed=0):
    """BF16 rows whose values are exact halves of their FP16 scale: rows
    alternate 2^e scales with subnormal 3, 5 or 7 * 2^-24 scales (BF16 cannot
    hold 127 times a normal non-power-of-two scale), whose reciprocals are
    inexact."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    rows = torch.arange(m, device="cuda")[:, None]
    pow2 = rows % 2 == 0
    odd = torch.where(pow2, 1, 3 + 2 * (rows // 2 % 3))
    exp = torch.randint(-20, 8, (m, 1), device="cuda", generator=g)
    exp = torch.where(pow2, exp, -24)
    jmax = torch.where(pow2, 127, (255 // odd - 1) // 2)
    scale = odd * torch.exp2(exp.float())
    j = (torch.rand(m, k, device="cuda", generator=g) * 2 * jmax - jmax).floor()
    x = (j + 0.5) * scale
    x[:, 0] = (127 * scale[:, 0]).bfloat16().float() * (2 * (exp[:, 0] % 2) - 1)
    return x.bfloat16()


def special_rows(k):
    x = torch.randn(
        8, k, device="cuda", generator=torch.Generator("cuda").manual_seed(3)
    )
    x[0] = 0
    x[1] = 1e-30
    x[1, :7] = torch.tensor([2**-24, -(2**-25), 3e-6, -1e-7, 0, 1e-8, -6e-8])
    x[2] *= 1e-6
    x[3] = 0.25
    x[4] *= 300
    x[5, 1::2] *= 1e3
    x[6] = -x[6].abs()
    x[7, 5] = -x[7].abs().max() * 4
    return x.bfloat16()


@pytest.mark.parametrize(
    "m,k",
    [
        (m, k)
        for m in (1, 2, 3, 8, 37, 64, 127, 128, 129, 130, 512)
        for k in (256, 4096, 6656, 19968, 39936)
    ],
)
def test_matches_reference_bitwise(m, k):
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * torch.logspace(
        -3, 2, m, device="cuda", dtype=torch.bfloat16
    ).unsqueeze(1)
    codes, scale = reference_quant(x)
    expected = (codes, scale, group_sums(codes))
    assert_triples_equal(int8_act_quant(x), expected)


@pytest.mark.parametrize(
    "make", [lambda: tie_rows(64, 4096), lambda: special_rows(4096)]
)
def test_ties_and_special_rows(make):
    x = make()
    codes, scale = reference_quant(x)
    expected = (codes, scale, group_sums(codes))
    assert_triples_equal(int8_act_quant(x), expected)


def test_tie_rows_are_ties():
    """And a plain reciprocal multiply misrounds some of them."""
    x = tie_rows(64, 512)
    codes, scale = reference_quant(x)
    quotient = x.double() / scale.double()[:, None]
    assert bool((quotient[:, 1:] - quotient[:, 1:].floor() == 0.5).all())
    naive = torch.round(x.float() * (1 / scale.float())[:, None])
    assert bool((naive != codes.float()).any())


@pytest.mark.parametrize("group_size", [32, 64, 128, 256])
@pytest.mark.parametrize("m,k", [(7, 2048), (130, 6656)])
def test_group_sizes(m, k, group_size):
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    codes, scale = reference_quant(x)
    expected = (codes, scale, group_sums(codes, group_size))
    assert_triples_equal(int8_act_quant(x, group_size), expected)


def test_strided_rows():
    wide = torch.randn(11, 9000, device="cuda", dtype=torch.bfloat16)
    for x in (wide[:, 100:6756], wide[:, :4096].T.contiguous().T):
        codes, scale = reference_quant(x)
        assert_triples_equal(int8_act_quant(x), (codes, scale, group_sums(codes)))


def test_clamped_rows():
    """Rows whose amax * fp32(1/127) rounds down to the smallest FP16
    subnormal, so their largest quotients exceed 127 and clamp."""
    j = torch.arange(-190, 191, device="cuda", dtype=torch.float32)
    rows = (j, j[110:271] * 2, -j[30:-30])
    x = torch.zeros(len(rows), 512, device="cuda")
    for row, values in zip(x, rows):
        row[: values.numel()] = values * 2.0**-24
    x = x.bfloat16()
    codes, scale = reference_quant(x)
    assert bool((scale == 2**-24).all())
    assert bool((x.float().abs().amax(-1) / scale.float() > 127.5).all())
    assert_triples_equal(int8_act_quant(x), (codes, scale, group_sums(codes)))


def test_non_finite_rows():
    """Scales follow the reference's amax: a NaN makes the row's scale NaN, an
    inf or an FP16-overflowing amax makes it inf. Those rows get zero codes and
    group sums, so they dequantize to NaN. Other rows are unaffected."""
    x = torch.randn(5, 512, device="cuda", dtype=torch.bfloat16)
    x[0, 7] = torch.nan
    x[1, 3] = torch.inf
    x[2, 0] = -torch.inf
    x[3, 9] = 1e7
    codes, scale, group_sum = int8_act_quant(x)
    expected_codes, expected_scale = reference_quant(x)
    torch.testing.assert_close(scale, expected_scale, rtol=0, atol=0, equal_nan=True)
    assert scale[0].isnan() and bool((scale[1:4] == torch.inf).all())
    assert not codes[:4].any() and not group_sum[:4].any()
    assert torch.equal(codes[4:], expected_codes[4:])


def test_empty_rows():
    x = torch.empty(0, 512, device="cuda", dtype=torch.bfloat16)
    expected = (
        torch.empty(0, 512, device="cuda", dtype=torch.int8),
        torch.empty(0, device="cuda", dtype=torch.float16),
        torch.empty(0, 2, device="cuda", dtype=torch.int32),
    )
    assert_triples_equal(int8_act_quant(x), expected)


def test_rejects_bad_arguments():
    x = torch.zeros(2, 512, device="cuda", dtype=torch.bfloat16)
    for group_size in (16, 384, 512):
        with pytest.raises(ValueError, match="32, 64, 128, 256"):
            int8_act_quant(x, group_size)
    for cols in (300, 0):
        with pytest.raises(ValueError, match="divide K"):
            int8_act_quant(x[:, :cols], 256)
    for bad in (x.half(), x.float(), x[0]):
        with pytest.raises(ValueError, match="2-D BF16"):
            int8_act_quant(bad, 256)


def test_export_and_aoti_with_dynamic_rows(tmp_path):
    class Quant(torch.nn.Module):
        def forward(self, x):
            return torch.ops.triton.int8_act_quant(x, 256)

    x = torch.randn(4, 1024, device="cuda", dtype=torch.bfloat16)
    rows = torch.export.Dim("rows", max=4096)
    ep = torch.export.export(Quant(), (x,), dynamic_shapes=({0: rows},))
    codes, scale, group_sum = (n.meta["val"] for n in ep.graph.output_node().args[0])
    assert codes.dtype == torch.int8 and tuple(codes.shape[1:]) == (1024,)
    assert scale.dtype == torch.float16 and group_sum.dtype == torch.int32
    assert tuple(group_sum.shape[1:]) == (4,)
    y = torch.randn(300, 1024, device="cuda", dtype=torch.bfloat16)
    assert_triples_equal(ep.module()(y), int8_act_quant(y))
    path = torch._inductor.aoti_compile_and_package(
        ep, package_path=str(tmp_path / "int8_act_quant.pt2")
    )
    from executorch.export.utils import is_fbcode

    if is_fbcode():
        # Running the program is skipped in fbcode.
        return
    compiled = torch._inductor.aoti_load_package(path)
    # A dynamic M picks the split (M <= 128) or whole-row launch at run time.
    for rows in (1, 128, 129, 300):
        assert_triples_equal(compiled(y[:rows]), int8_act_quant(y[:rows]))
