# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Whole-weight NVFP4 dequantization and the dequant + matmul prefill path."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from executorch.backends.cuda.nvfp4_tensor import CudaNVFP4Tensor
from executorch.backends.cuda.quantize_op_dispatch import nvfp4_dispatch
from executorch.backends.cuda.tests.nvfp4_test_utils import sweep
from executorch.backends.cuda.triton.kernels import nvfp4_quantized_gemm as kernels
from executorch.backends.cuda.triton.kernels.nvfp4_dequant import nvfp4_dequant

CUDA = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)


@pytest.fixture(autouse=True)
def default_policy(monkeypatch):
    for name in (
        "ET_CUDA_NVFP4_PREFILL_OUTPUT",
        "ET_CUDA_NVFP4_PREFILL_IMPL",
        "ET_CUDA_NVFP4_SMALL_M",
    ):
        monkeypatch.delenv(name, raising=False)


E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
E2M1 = E2M1 + [-v for v in E2M1]


def weight(n, k, seed=0, scales=(0, 0x7F)):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randint(
        0, 256, (n, k // 2), device="cuda", dtype=torch.uint8, generator=g
    )
    s = torch.randint(
        *scales, (n, k // 16), device="cuda", dtype=torch.uint8, generator=g
    )
    return q, s


def kernel_order_reference(q, s, pts, dtype):
    """e2m1 x (e4m3 x global scale) in FP32, rounded once: dequantize()'s order
    and the fused kernels' weights."""
    codes = torch.stack((q & 15, q >> 4), -1).reshape(q.shape[0], -1).long()
    lut = torch.tensor(E2M1, device=q.device)
    scale = s.view(torch.float8_e4m3fn).float().repeat_interleave(16, 1)
    return (lut[codes] * (scale * pts.reshape(-1, 1))).to(dtype)


def nvfp4_act_reference(x, act):
    """The activations a linear of ``act_dtype`` multiplies, in FP64."""
    if act == "bf16":
        return x.double()
    a, g = kernels.nvfp4_act_qdq(x)
    return a.double() * g.double()[:, None]


def relative_error(actual, expected):
    return float((actual.float() - expected).abs().max() / expected.abs().max())


PTS = {
    "unit": lambda n: torch.ones(1, device="cuda"),
    "scalar": lambda n: torch.tensor([0.37], device="cuda"),
    "row": lambda n: torch.rand(n, device="cuda") + 0.5,
}


@CUDA
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("pts_kind", ["unit", "scalar", "row"])
@pytest.mark.parametrize("n,k", [(1, 32), (37, 272), (520, 1024), (300, 6656)])
def test_dequant_is_bit_exact(n, k, pts_kind, dtype):
    # Products stay below 6 * 448 * 1.5 = 4032: every scale fits FP16 too.
    q, s = weight(n, k)
    pts = PTS[pts_kind](n)
    actual = nvfp4_dequant(q, s, pts, output_dtype=dtype)
    expected = kernel_order_reference(q, s, pts, dtype)
    assert actual.shape == (n, k) and actual.dtype == dtype
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@CUDA
@pytest.mark.parametrize(
    "pts_kind,dtype",
    sweep(
        [
            (p, d)
            for p in ("unit", "scalar", "row")
            for d in (torch.bfloat16, torch.float16)
        ],
        [("unit", torch.bfloat16), ("row", torch.float16)],
    ),
)
def test_dequant_matches_fused_w4a16_weights_bitwise(pts_kind, dtype):
    """The fused W4A16 kernel times the identity is its in-register weight
    (one product per output, accumulated in FP32), bit for bit up to the sign
    of zero: the GEMM sums -0 weights with +0 terms."""
    n, k = 300, 1040
    q, s = weight(n, k, seed=1)
    pts = PTS[pts_kind](n)
    eye = torch.eye(k, device="cuda", dtype=dtype)
    fused = kernels.nvfp4_bf16_gemm(eye, q, s, pts, split_k=1).T
    dense = nvfp4_dequant(q, s, pts, output_dtype=dtype)
    assert torch.equal(fused, dense)


def test_dequant_rejects_malformed_operands():
    q = torch.zeros(4, 16, dtype=torch.uint8)
    s = torch.zeros(4, 2, dtype=torch.uint8)
    pts = torch.ones(1)
    with pytest.raises(ValueError, match="scale"):
        nvfp4_dequant(q, s[:, :1], pts, torch.bfloat16)
    with pytest.raises(ValueError, match="per_tensor_scale"):
        nvfp4_dequant(q, s, torch.ones(3), torch.bfloat16)
    with pytest.raises(ValueError, match="BF16/FP16"):
        nvfp4_dequant(q, s, pts, output_dtype=torch.float32)


@pytest.mark.parametrize(
    "impl,native,rows,fp32,expected",
    [
        # auto: only without native FP4, and past a static M of 128.
        ("auto", False, 129, False, True),
        ("auto", False, 128, False, False),
        ("auto", True, 129, False, False),
        ("kernel", False, 129, False, False),
        ("dequant", True, 5, False, True),
        # Decode and the FP32 prefill policy keep the fused kernels.
        ("dequant", True, 4, False, False),
        ("dequant", False, 129, True, False),
    ],
)
def test_dequant_prefill_selection(impl, native, rows, fp32, expected):
    flat = torch.empty(rows, 32)
    with mock.patch.object(nvfp4_dispatch, "_has_native_fp4", return_value=native):
        output_dtype = torch.float32 if fp32 else None
        nvfp4 = SimpleNamespace(act_dtype="nvfp4")
        assert (
            nvfp4_dispatch._dequant_prefill(flat, nvfp4, output_dtype, impl) == expected
        )


@pytest.mark.parametrize("impl", ["auto", "dequant"])
def test_fp16_nvfp4_activations_keep_the_fused_kernels(impl):
    flat = torch.empty(256, 32, dtype=torch.float16)
    with mock.patch.object(nvfp4_dispatch, "_has_native_fp4", return_value=False):
        for act, expected in (("nvfp4", False), ("bf16", True)):
            w = SimpleNamespace(act_dtype=act)
            assert nvfp4_dispatch._dequant_prefill(flat, w, None, impl) == expected


@CUDA
@pytest.mark.parametrize(
    "impl,row_pts,act",
    sweep(
        [
            (i, r, a)
            for i in ("dequant", "kernel")
            for r in (False, True)
            for a in ("bf16", "nvfp4")
        ],
        [("dequant", True, "nvfp4"), ("kernel", False, "bf16")],
    ),
)
def test_linear_prefill_dispatch(impl, row_pts, act, monkeypatch):
    monkeypatch.setenv("ET_CUDA_NVFP4_PREFILL_IMPL", impl)
    m, n, k = 37, 192, 512
    q, s = weight(n, k, seed=2, scales=(0x30, 0x40))
    pts = (
        torch.rand(n, device="cuda") + 0.5
        if row_pts
        else torch.tensor(0.37, device="cuda")
    )
    w = CudaNVFP4Tensor(q, s, pts, act_dtype=act)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    spy = mock.Mock(wraps=nvfp4_dispatch._dequant_linear)
    with mock.patch.object(nvfp4_dispatch, "_dequant_linear", spy):
        y = F.linear(x, w)
    assert spy.call_count == (1 if impl == "dequant" else 0)
    expected = (
        nvfp4_act_reference(x, act)
        @ kernel_order_reference(q, s, pts, x.dtype).double().T
    )
    assert relative_error(y, expected) < 1e-2


@CUDA
@pytest.mark.parametrize("static", [None, 0.002])
def test_nvfp4_dequant_route_scales_the_quantized_activations(static):
    """The dequant route multiplies the reference's dequantized activations
    (``e2m1 * fl(block scale / gs)`` in BF16, the global scale folded in) by
    the dequantized weights, one output rounding."""
    m, n, k = 70, 96, 512
    q, s = weight(n, k, seed=4, scales=(0x30, 0x40))
    pts = torch.tensor(0.37, device="cuda")
    act = None if static is None else static
    w = CudaNVFP4Tensor(q, s, pts, act_per_tensor_scale=act)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    y = nvfp4_dispatch._dequant_linear(x, w)
    a, _ = kernels.nvfp4_act_qdq(x, w.act_per_tensor_scale, True)
    dense = kernel_order_reference(q, s, pts, x.dtype).float()
    expected = (a.float() @ dense.T).to(x.dtype)
    assert y.dtype == x.dtype
    torch.testing.assert_close(y, expected, rtol=1e-2, atol=1e-2)


@CUDA
@pytest.mark.parametrize("impl", ["auto", "dequant"])
def test_fp16_nvfp4_prefill_applies_the_row_scale_before_rounding(impl, monkeypatch):
    """|x @ w.T| is about 40x the row amax: an FP16 product of the unscaled
    quantized activations (row max 2688) would overflow."""
    monkeypatch.setenv("ET_CUDA_NVFP4_PREFILL_IMPL", impl)
    monkeypatch.setattr(nvfp4_dispatch, "_has_native_fp4", lambda: False)
    m, n, k = 256, 64, 4096
    q = torch.full((n, k // 2), 0x22, device="cuda", dtype=torch.uint8)
    s = torch.full((n, k // 16), 0x38, device="cuda", dtype=torch.uint8)
    w = CudaNVFP4Tensor(q, s, torch.tensor(0.05, device="cuda"))
    torch.manual_seed(0)
    x = (torch.randn(m, k, device="cuda").abs() * 0.5).half()
    y = F.linear(x, w)
    a, g = kernels.nvfp4_act_qdq(x, None)
    expected = (a.double() @ w.dequantize(x.dtype).double().T) * g[:, None]
    assert y.dtype == x.dtype and bool(y.isfinite().all())
    assert relative_error(y, expected) < 1e-2


@CUDA
def test_dequant_linear_chunks_huge_weights():
    """N above the chunk size dequantizes and multiplies slice by slice."""
    from executorch.backends.cuda.quantize_op_dispatch import _gemm_family_dispatch
    from executorch.backends.cuda.triton.kernels import nvfp4_dequant as dequant

    m, n, k = 9, _gemm_family_dispatch._DEQUANT_N_THRESHOLD + 1000, 256
    q, s = weight(n, k, seed=3, scales=(0x30, 0x40))
    pts = torch.rand(n, device="cuda") + 0.5
    w = CudaNVFP4Tensor(q, s, pts, act_dtype="bf16")
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    spy = mock.Mock(wraps=dequant.nvfp4_dequant)
    with mock.patch.object(dequant, "nvfp4_dequant", spy):
        y = nvfp4_dispatch._dequant_linear(x, w)
    chunk = _gemm_family_dispatch._DEQUANT_N_CHUNK
    assert spy.call_count == -(-n // chunk)
    expected = x.float() @ kernel_order_reference(q, s, pts, x.dtype).float().T
    assert relative_error(y, expected) < 1e-2
