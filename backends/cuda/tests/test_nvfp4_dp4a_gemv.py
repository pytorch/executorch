# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""NVFP4-activation dp4a decode GEMV for GPUs without native FP4."""

from unittest import mock

import pytest
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from executorch.backends.cuda.autotune.launch_params import InvalidLaunchParam
from executorch.backends.cuda.nvfp4_tensor import CudaNVFP4Tensor
from executorch.backends.cuda.tests.nvfp4_test_utils import (
    folded_activations,
    overflow_case,
    single_product_case,
    sweep,
)
from executorch.backends.cuda.triton.kernels import (
    nvfp4_dp4a_gemv as dp4a,
    nvfp4_quantized_gemm as kernels,
)
from executorch.backends.cuda.triton.kernels.nvfp4_dp4a_gemv import _e2m1x8_to_s8
from executorch.backends.cuda.triton.kernels.nvfp4_quantized_gemm import (
    nvfp4_quantize_activation,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
E2M1 = E2M1 + [-v for v in E2M1]


def weight(n, k, seed=0):
    """Random codes; row r has the (r % 254)-th finite E4M3 byte as its only
    scale, so 254 rows cover both signs and every subnormal."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randint(
        0, 256, (n, k // 2), device="cuda", dtype=torch.uint8, generator=g
    )
    b = torch.arange(256, device="cuda")
    finite = b[(b & 0x7F) != 0x7F].to(torch.uint8)
    s = finite[torch.arange(n, device="cuda") % finite.numel(), None]
    return q, s.expand(n, k // 16).contiguous()


def codes(q):
    return torch.stack((q & 15, q >> 4), -1).reshape(q.shape[0], -1).long()


def nvfp4_reference(x, q, s, pts, static=None):
    """FP64 product of the quantizer's NVFP4 activations and the exact NVFP4
    weights, global scales applied last."""
    a, sa, g = nvfp4_quantize_activation(x, static)
    lut = torch.tensor(E2M1, device="cuda", dtype=torch.float64)
    av = lut[codes(a)] * sa.view(torch.float8_e4m3fn).double().repeat_interleave(16, 1)
    wv = lut[codes(q)] * s.view(torch.float8_e4m3fn).double().repeat_interleave(16, 1)
    return (av @ wv.T) * g.double()[:, None] * pts.double().reshape(1, -1)


def relative_error(actual, expected):
    return float((actual.float() - expected).abs().max() / expected.abs().max())


def relative_error_per_row(actual, expected, x, q, s, pts):
    """Error of each output column relative to that weight row's magnitude, so
    a wrong small or subnormal scale cannot hide behind larger rows."""
    lut = torch.tensor(E2M1, device="cuda")
    scale = s.view(torch.float8_e4m3fn).float().repeat_interleave(16, 1)
    w = lut[codes(q)] * scale * pts.reshape(-1, 1)
    err = (actual.float() - expected).abs().amax(0)
    size = (x.float().abs() @ w.abs().T).amax(0)
    return torch.where(size > 0, err / size, err)


@triton.jit
def _unpack_kernel(Q, LO, HI, N: tl.constexpr):
    i = tl.arange(0, N)
    lo, hi = _e2m1x8_to_s8(tl.load(Q + i))
    tl.store(LO + i, lo)
    tl.store(HI + i, hi)


def test_e2m1_to_int8_permute_is_exact():
    """Every code at every nibble position becomes int8 2 * E2M1, in K order."""
    nibbles = (torch.arange(16)[:, None] + torch.arange(8)[None, :]) % 16
    words = (nibbles << (4 * torch.arange(8))[None, :]).sum(1)
    q = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32).cuda()
    lo = torch.empty(16, device="cuda", dtype=torch.int32)
    hi = torch.empty_like(lo)
    _unpack_kernel[(1,)](q, lo, hi, 16)
    actual = torch.cat(
        (lo.view(torch.int8).reshape(16, 4), hi.view(torch.int8).reshape(16, 4)), 1
    )
    lut2 = torch.tensor([int(2 * v) for v in E2M1], dtype=torch.int8)
    assert torch.equal(actual.cpu(), lut2[nibbles])


@pytest.mark.parametrize(
    "dtype,row_pts,static",
    sweep(
        [
            (d, r, a)
            for d in (torch.bfloat16, torch.float16)
            for r in (False, True)
            for a in (None, 0.002)
        ],
        [(torch.bfloat16, False, None), (torch.float16, True, 0.002)],
    ),
)
@pytest.mark.parametrize("split_k", sweep([1, 2, 4, 8], [1, 4]))
def test_dp4a_gemv_matches_nvfp4_reference(dtype, row_pts, static, split_k):
    # K = 2880 is not a multiple of any BK: the tail masks run.
    n, k = 254, 2880
    q, s = weight(n, k)
    pts = (
        torch.rand(n, device="cuda") + 0.5
        if row_pts
        else torch.tensor([0.37], device="cuda")
    )
    act = None if static is None else torch.full((1, 1), static, device="cuda")
    for m in sweep((1, 2, 4), (1, 4)):
        torch.manual_seed(m)
        # Scaled so FP16 outputs of the 448-scale rows stay finite.
        x = (torch.randn(m, k, device="cuda") * 0.0625).to(dtype)
        y = dp4a.launch_dp4a_gemv(x, q, s, pts, act, m, split_k=split_k)
        assert y.shape == (m, n) and y.dtype == x.dtype
        # Only FP32 accumulation order and the output rounding differ.
        expected = nvfp4_reference(x, q, s, pts, act)
        exact = relative_error_per_row(y, expected, x, q, s, pts)
        assert bool((exact < 2e-3).all())


@pytest.mark.parametrize("split", [1, 4])
def test_every_dp4a_config_matches_nvfp4_reference(split):
    # The autotuned launcher runs one config per key; pin each one here.
    n, k = 254, 2880
    q, s = weight(n, k, seed=9)
    pts = torch.tensor([0.37], device="cuda")
    x = (torch.randn(2, k, device="cuda") * 0.0625).to(torch.bfloat16)
    a, sa, g = nvfp4_quantize_activation(x)
    expected = nvfp4_reference(x, q, s, pts)
    for config in dp4a._dp4a_gemv.configs:
        y = torch.zeros((split, 2, n), device="cuda", dtype=torch.float32)
        dp4a._dp4a_gemv.fn[(triton.cdiv(n, config.kwargs["BN"]), 2, split)](
            a,
            sa,
            g,
            q,
            s,
            pts,
            y,
            2,
            n,
            k,
            split,
            num_warps=config.num_warps,
            num_stages=config.num_stages,
            **config.kwargs,
        )
        out = y.sum(0) * (g[:, None] * pts if split > 1 else 1.0)
        error = relative_error_per_row(out, expected, x, q, s, pts)
        assert bool((error < 1e-4).all()), config


def test_dp4a_rejects_illegal_split_and_unaligned_weights():
    q, s = weight(64, 256)
    x = torch.randn(1, 256, device="cuda", dtype=torch.bfloat16)
    pts = torch.ones(1, device="cuda")
    with pytest.raises(InvalidLaunchParam):
        dp4a.launch_dp4a_gemv(x, q, s, pts, None, 1, split_k=3)
    with pytest.raises(InvalidLaunchParam):
        dp4a.launch_dp4a_gemv(x, q, s, pts, None, 1, split_k=2)
    unaligned = torch.empty(64 * 128 + 1, device="cuda", dtype=torch.uint8)[1:]
    unaligned = unaligned.view(64, 128)
    with pytest.raises(InvalidLaunchParam, match="aligned"):
        dp4a.launch_dp4a_gemv(x, unaligned, s, pts, None, 1, split_k=1)


def test_dp4a_gemv_block_scales_vary_along_k():
    # Every K16 block of a row has its own scale, so a wrong scale column
    # cannot hide behind the activation scale indexing.
    from executorch.backends.cuda.tests.nvfp4_test_utils import weight as nvfp4_weight

    w = nvfp4_weight(160, 2880)
    q, s, pts = w.qdata, w.scale, w.per_tensor_scale
    x = torch.randn(2, 2880, device="cuda", dtype=torch.bfloat16)
    expected = nvfp4_reference(x, q, s, pts)
    for split_k in (1, 4):
        y = dp4a.launch_dp4a_gemv(x, q, s, pts, None, 2, split_k=split_k)
        assert bool((relative_error_per_row(y, expected, x, q, s, pts) < 2e-3).all())


def test_dp4a_split_workspace_uses_the_row_bound():
    # A split whose (split, M, N) FP32 workspace fits only the runtime M is
    # rejected against the bound the op passes.
    q, s = weight(4096, 4096)
    x = torch.randn(1, 4096, device="cuda", dtype=torch.bfloat16)
    pts = torch.ones(1, device="cuda")
    max_rows = torch.cuda.get_device_properties(0).total_memory // (16 * 4096 * 4)
    dp4a.launch_dp4a_gemv(x, q, s, pts, None, 1, split_k=16)
    with pytest.raises(InvalidLaunchParam):
        dp4a.launch_dp4a_gemv(x, q, s, pts, None, max_rows, split_k=16)


@pytest.mark.parametrize("aligned,rocm", [(True, False), (False, False), (True, True)])
def test_decode_without_native_fp4_runs_dp4a_on_aligned_weights(
    aligned, rocm, monkeypatch
):
    # ROCm (simulated) and unaligned weight views run quantize-dequantize + GEMV.
    monkeypatch.setattr(kernels, "_has_native_fp4_conversion", lambda: False)
    if rocm:
        # Triton picks its driver from torch.version.hip on first use.
        triton.runtime.driver.active.get_current_device()
        monkeypatch.setattr(torch.version, "hip", "6.0")
    n, k = 160, 2048
    q, s = weight(n, k, seed=7)
    if not aligned:
        view = torch.empty(q.numel() + 1, device="cuda", dtype=torch.uint8)[1:]
        q = view.view(q.shape).copy_(q)
    pts = torch.tensor([0.37], device="cuda")
    x = torch.randn(2, k, device="cuda", dtype=torch.bfloat16)
    calls = mock.Mock(wraps=dp4a.launch_dp4a_gemv)
    with mock.patch.object(dp4a, "launch_dp4a_gemv", calls):
        y = kernels.nvfp4_nvfp4_decode(x, q, s, pts, split_k=1)
    assert calls.call_count == int(aligned and not rocm)
    expected = nvfp4_reference(x, q, s, pts)
    assert bool((relative_error_per_row(y, expected, x, q, s, pts) < 2e-3).all())


def unit_weight(n, k, scale_byte=0x38):
    """Every weight is E2M1 1.0 (code 2) with one E4M3 block scale byte."""
    q = torch.full((n, k // 2), 0x22, device="cuda", dtype=torch.uint8)
    s = torch.full((n, k // 16), scale_byte, device="cuda", dtype=torch.uint8)
    return q, s


def test_dp4a_all_nan_block_reads_as_zeros():
    # NaN counts as 0 before the block amax, so an all-NaN block gets a zero
    # scale instead of a NaN one that would poison the whole row.
    q, s = unit_weight(64, 32)
    x = torch.zeros(1, 32, device="cuda", dtype=torch.bfloat16)
    x[0, 0] = 1
    x[0, 16:] = float("nan")
    y = dp4a.launch_dp4a_gemv(x, q, s, torch.ones(1, device="cuda"), None, 1, split_k=1)
    assert torch.equal(y, torch.ones_like(y))


def test_dp4a_global_scales_apply_after_the_exact_block_products():
    # Weight 1 * 256 (block scale) * 2**-8 (global scale) = 1: the output is
    # the activation, even where the product without the global scale is
    # far beyond the BF16 activation's magnitude.
    q, s = unit_weight(8, 512, scale_byte=0x78)
    pts = torch.tensor([2.0**-8], device="cuda")
    x = torch.zeros(1, 512, device="cuda", dtype=torch.bfloat16)
    x[0, 0] = 2.0**120
    for split_k in (1, 2):
        y = dp4a.launch_dp4a_gemv(x, q, s, pts, None, 1, split_k=split_k)
        assert torch.equal(y, torch.full_like(y, 2.0**120))


def test_linear_dispatch_without_native_fp4_runs_dp4a(monkeypatch):
    from executorch.backends.cuda.quantize_op_dispatch import nvfp4_dispatch

    monkeypatch.delenv("ET_CUDA_NVFP4_PREFILL_OUTPUT", raising=False)
    n, k = 96, 512
    q, s = weight(n, k, seed=6)
    w = CudaNVFP4Tensor(q, s, torch.tensor(0.5, device="cuda"))
    x = torch.randn(1, 1, k, device="cuda", dtype=torch.bfloat16)
    calls = mock.Mock(wraps=dp4a.launch_dp4a)
    with mock.patch.object(
        nvfp4_dispatch, "_has_native_fp4", return_value=False
    ), mock.patch.object(
        kernels, "_has_native_fp4_conversion", return_value=False
    ), mock.patch.object(
        dp4a, "launch_dp4a", calls
    ):
        y = F.linear(x, w)
    assert calls.call_count == 1
    expected = nvfp4_reference(x.reshape(1, k), q, s, w.per_tensor_scale)
    assert relative_error(y.reshape(1, n), expected) < 8e-3


def reference_bf16(x, w):
    """A fake-quantized reference in FP64: the folded BF16 activations times
    ``dequantize()``'s BF16 weights, and its BF16 output."""
    exact = folded_activations(x).double() @ w.dequantize(torch.bfloat16).double().T
    return exact, exact.to(torch.bfloat16)


@pytest.mark.parametrize("m,k", [(1, 6656), (4, 6656), (1, 19968)])
def test_dp4a_error_envelope_against_the_folded_reference(m, k):
    # Native-FP4 arithmetic, not the reference's BF16 rounding: about half of
    # the outputs differ by an ulp. Bound the relative L2 error at 0.5%
    # (0.29-0.31% measured) and each output at 2**-7 of the row's |a| . |w|.
    gs = torch.tensor([0x45E2ECDA], dtype=torch.int32, device="cuda")
    gs = gs.view(torch.float32)
    g = torch.Generator(device="cuda").manual_seed(k + m)
    n = 96
    q = torch.randint(
        0, 256, (n, k // 2), device="cuda", dtype=torch.uint8, generator=g
    )
    s = torch.randint(
        0x28, 0x58, (n, k // 16), device="cuda", dtype=torch.uint8, generator=g
    )
    w = CudaNVFP4Tensor(q, s, torch.ones_like(gs) / gs, global_scale=gs)
    x = torch.randn(m, k, device="cuda", generator=g)
    x = (x * torch.arange(1, m + 1, device="cuda")[:, None]).to(torch.bfloat16)
    y = dp4a.launch_dp4a_gemv(x, q, s, w.per_tensor_scale, None, m, split_k=1)
    exact, rounded = reference_bf16(x, w)
    error = y.double() - exact
    assert float(error.norm() / exact.norm()) < 5e-3
    size = (
        folded_activations(x).double().abs()
        @ w.dequantize(torch.bfloat16).double().abs().T
    )
    assert bool((error.abs() <= 2.0**-7 * size).all())
    identical = float((y == rounded).double().mean())
    assert identical > 0.3, identical


def test_dp4a_documented_differences_from_the_folded_reference():
    # A single nonzero product: 0.1611328125 here, 0.16015625 in the
    # reference (one BF16 ulp); the weight witness E2M1 1 x 0x05 at gs bits
    # 0x45E2ECDA: bits 0x35B5 here, 0x35B4 in the reference.
    w, x, value = single_product_case(1)
    y = dp4a.launch_dp4a_gemv(
        x, w.qdata, w.scale, w.per_tensor_scale, None, 1, split_k=1
    )
    assert y[0, 0].item() == 0.1611328125
    assert reference_bf16(x, w)[1][0, 0].item() == value == 0.16015625
    gs = torch.tensor([0x45E2ECDA], dtype=torch.int32, device="cuda")
    gs = gs.view(torch.float32)
    q = torch.zeros(4, 128, device="cuda", dtype=torch.uint8)
    q[0, 0] = 0x02
    s = torch.full((4, 16), 0x05, device="cuda", dtype=torch.uint8)
    w = CudaNVFP4Tensor(q, s, torch.ones_like(gs) / gs, global_scale=gs)
    x = torch.zeros(1, 256, device="cuda", dtype=torch.bfloat16)
    x[0, 0] = 1
    y = dp4a.launch_dp4a_gemv(x, q, s, w.per_tensor_scale, None, 1, split_k=1)
    assert y[0, 0].view(torch.int16).item() == 0x35B5
    assert reference_bf16(x, w)[1][0, 0].view(torch.int16).item() == 0x35B4


@pytest.mark.parametrize("split_k", [1, 2])
def test_dp4a_finite_operands_cannot_overflow(split_k):
    # All-ones activations against weights decoding to 2**112: 2**120 at
    # K = 256 (the reference's value) and 2**121 at K = 512, finite at every
    # split, because the global scales apply after the scale-free dot.
    for k in (256, 512):
        if split_k > triton.cdiv(k, 256):
            continue
        w, x, _ = overflow_case(1)
        q = w.qdata[:, :1].expand(4, k // 2).contiguous()
        s = w.scale[:, :1].expand(4, k // 16).contiguous()
        x = torch.ones(1, k, device="cuda", dtype=torch.bfloat16)
        y = dp4a.launch_dp4a_gemv(x, q, s, w.per_tensor_scale, None, 1, split_k=split_k)
        assert torch.equal(y, torch.full_like(y, k * 2.0**112))
    w, x, value = overflow_case(1)
    with mock.patch.object(kernels, "_has_native_fp4_conversion", return_value=False):
        y = kernels.nvfp4_nvfp4_decode(
            x, w.qdata, w.scale, w.per_tensor_scale, global_scale=w.global_scale
        )
    assert torch.equal(y, torch.full_like(y, value))
