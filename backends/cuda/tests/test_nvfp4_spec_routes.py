# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Weight decode with ``global_scale`` on every route that builds 16-bit
weights, and single-rounding SiLU-gating on every gated route.

Decode: each route must produce ``bf16(e2m1 * fp32(e4m3 / gs))`` bit for bit
(the dequant kernel, the embedding gather, the GEMV, the W4A16 tile, the
small-M ``w4a16`` (byte-permute and FP32-decode) and ``rows`` kernels). One-hot activation rows read each
decoded weight back exactly: one nonzero product per output, accumulated in
FP32 (signed zeros aside, which a +0 accumulator turns into +0). Routes that
keep ``e2m1 * e4m3`` exact and scale the FP32 accumulator by
``per_tensor_scale`` (native NVFP4 x NVFP4, the dp4a GEMV, the fused gate/up
GEMM) materialize no weights and are not covered here.

Gating: every gated route returns ``bf16(silu(gate) * up)`` computed in FP32
from the same route's FP32 projections (``_nvfp4_linear(..., fp32_output=True)``
runs the same kernels), with torch's SiLU on FP32 CUDA tensors.
"""

import executorch.backends.cuda.quantize_op_dispatch  # noqa: F401  (registers the dispatch)
import pytest
import torch
import torch.nn.functional as F
from executorch.backends.cuda.nvfp4_tensor import CudaNVFP4Tensor
from executorch.backends.cuda.tests.nvfp4_test_utils import EXHAUSTIVE

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)

# 2688 / 0.370166: block scale byte 5 decodes differently as s / gs and
# s * (1 / gs), so the tests tell the two orders apart.
GS = torch.tensor(0x45E2ECDA, dtype=torch.int32).view(torch.float32).item()


def gs_weight(n, k, row_gs=False, seed=0, device="cuda"):
    g = torch.Generator().manual_seed(seed)
    q = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=g)
    s = torch.randint(0x08, 0x60, (n, k // 16), dtype=torch.uint8, generator=g)
    s[:, ::3] = 5
    if row_gs:
        gs = GS * (1 + torch.rand(n, generator=g))
    else:
        gs = torch.tensor([GS])
    pts = torch.ones_like(gs) / gs
    return CudaNVFP4Tensor(
        q.to(device),
        s.to(device),
        pts.to(device),
        orig_dtype=torch.bfloat16,
        global_scale=gs.to(device),
    )


def spec_decode(w):
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
        + [-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=w.qdata.device,
    )
    q = w.qdata
    codes = torch.stack((q & 15, q >> 4), -1).reshape(q.shape[0], -1).long()
    sf = w.scale.view(torch.float8_e4m3fn).float().repeat_interleave(16, 1)
    gs = w.global_scale.reshape(-1, 1).expand_as(sf)
    return (lut[codes] * (sf / gs)).to(torch.bfloat16)


def legacy_decode(w):
    return CudaNVFP4Tensor(
        w.qdata, w.scale, w.per_tensor_scale, orig_dtype=torch.bfloat16
    ).dequantize()


def bits(t):
    return t.contiguous().view(torch.int16)


def same_values(actual, expected):
    """Bit equality, with -0 compared as +0 (one-hot readouts lose the sign)."""
    a = torch.where(actual == 0, torch.zeros_like(actual), actual)
    e = torch.where(expected == 0, torch.zeros_like(expected), expected)
    return torch.equal(bits(a), bits(e))


@pytest.mark.parametrize("row_gs", [False, True])
def test_dequant_and_embedding_decode_in_the_spec_order(row_gs):
    from executorch.backends.cuda.triton.kernels.nvfp4_dequant import nvfp4_dequant
    from executorch.backends.cuda.triton.kernels.nvfp4_quantized_gemm import (
        nvfp4_embedding,
    )

    w = gs_weight(96, 512, row_gs)
    expected = spec_decode(w)
    if not row_gs:
        assert not torch.equal(bits(legacy_decode(w)), bits(expected))
    dense = nvfp4_dequant(
        w.qdata, w.scale, w.per_tensor_scale, torch.bfloat16, w.global_scale
    )
    assert torch.equal(bits(dense), bits(expected))
    assert torch.equal(bits(w.dequantize()), bits(expected))
    ids = torch.randperm(96, device="cuda")[:40]
    rows = nvfp4_embedding(
        ids, w.qdata, w.scale, w.per_tensor_scale, torch.bfloat16, w.global_scale
    )
    assert torch.equal(bits(rows), bits(expected[ids]))
    # The dispatch carries it too (F.embedding on the subclass).
    assert torch.equal(bits(F.embedding(ids, w)), bits(expected[ids]))


def one_hot_rows(k, cols, device="cuda"):
    x = torch.zeros(len(cols), k, device=device, dtype=torch.bfloat16)
    x[torch.arange(len(cols)), torch.tensor(cols)] = 1
    return x


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("row_gs", [False, True])
def test_gemv_and_tile_decode_in_the_spec_order(row_gs, native, monkeypatch):
    from executorch.backends.cuda.triton.kernels import nvfp4_quantized_gemm as k

    if native and not k._has_native_fp4_conversion():
        pytest.skip("native FP4 decode needs SM120")
    if not native:
        monkeypatch.setattr(k, "_has_native_fp4_conversion", lambda: False)
    n, kk = 80, 256
    w = gs_weight(n, kk, row_gs, seed=1)
    expected = spec_decode(w).T  # [K, N]
    weight = (w.qdata, w.scale, w.per_tensor_scale)
    for split in (1, 2):
        for start in range(0, kk, 4):
            x = one_hot_rows(kk, list(range(start, start + 4)))
            y = k.nvfp4_bf16_decode(
                x, *weight, split_k=split, global_scale=w.global_scale
            )
            assert same_values(y, expected[start : start + 4]), (split, start)
        eye = torch.eye(kk, device="cuda", dtype=torch.bfloat16)
        y = k.nvfp4_bf16_gemm(eye, *weight, split_k=split, global_scale=w.global_scale)
        assert same_values(y, expected), split


@pytest.mark.parametrize("bucket", [2, 4, 8, 16, 64])
@pytest.mark.parametrize("row_gs", [False, True])
def test_small_m_decode_in_the_spec_order(row_gs, bucket, monkeypatch):
    from executorch.backends.cuda.triton.kernels import nvfp4_small_m_gemm as small_m

    n, kk = 80, 256
    w = gs_weight(n, kk, row_gs, seed=2)
    expected = spec_decode(w).T
    launches = [small_m.launch_w4a16]
    if bucket <= small_m._ROWS_MAX_BUCKET:
        monkeypatch.setattr(small_m, "_has_native_fp4_conversion", lambda: False)
        launches.append(small_m.launch_rows)
    # One launch reads `bucket` columns back, so the narrow buckets cost one
    # launch per column pair; by default they read the first four scale blocks
    # (two with the order-sensitive scale byte), all of K under
    # EXECUTORCH_CUDA_EXHAUSTIVE_TESTS=1.
    span = kk if EXHAUSTIVE or bucket >= 8 else 64
    for launch in launches:
        for split in (1, 2):
            for start in range(0, span, bucket):
                x = one_hot_rows(kk, list(range(start, start + bucket)))
                y = launch(
                    bucket,
                    x,
                    w.qdata,
                    w.scale,
                    w.per_tensor_scale,
                    False,
                    split,
                    None,
                    w.global_scale,
                )
                assert same_values(y, expected[start : start + bucket]), (
                    launch.__name__,
                    split,
                    start,
                )


@pytest.mark.parametrize(
    "m,impl", [(1, "auto"), (4, "auto"), (8, "auto"), (128, "kernel"), (256, "dequant")]
)
@pytest.mark.parametrize("act", ["bf16"])
def test_linear_routes_decode_in_the_spec_order(act, m, impl, monkeypatch):
    """F.linear on the subclass: one-hot activations read the decoded weights
    back on the decode, small-M, tile and dequant routes."""
    monkeypatch.setenv("ET_CUDA_NVFP4_PREFILL_IMPL", impl)
    kk = 256
    w = gs_weight(64, kk, seed=3).with_act_dtype(act)
    expected = spec_decode(w).T
    for start in range(0, kk, m) if m < kk else [0]:
        cols = [(start + i) % kk for i in range(m)]
        y = F.linear(one_hot_rows(kk, cols), w)
        assert same_values(y, expected[cols]), (start, m)


def test_cpu_fallback_decodes_in_the_spec_order():
    w = gs_weight(48, 128, seed=4, device="cpu")
    y = F.linear(torch.eye(128, dtype=torch.bfloat16), w)
    assert same_values(y, spec_decode(w).T)


def test_nvfp4_activation_routes_pass_the_global_scale(monkeypatch):
    """Without native FP4 the NVFP4-activation GEMM and decode QDQ routes run
    the W4A16 tile / GEMV on dequantized activations: they must decode the
    weights with the global scale."""
    from executorch.backends.cuda.triton.kernels import nvfp4_quantized_gemm as k

    monkeypatch.setattr(k, "_has_native_fp4_conversion", lambda: False)
    seen = []
    for name in ("_launch_w4a16", "_launch_gemv"):
        real = getattr(k, name)
        monkeypatch.setattr(
            k,
            name,
            lambda *a, _real=real, **kw: seen.append(kw.get("global_scale"))
            or _real(*a, **kw),
        )
    w = gs_weight(64, 256, seed=5)
    x = torch.randn(32, 256, device="cuda", dtype=torch.bfloat16)
    weight = (w.qdata, w.scale, w.per_tensor_scale)
    k.nvfp4_nvfp4_gemm(x, *weight, global_scale=w.global_scale)
    # Misaligned storage forces the QDQ GEMV instead of dp4a.
    q = torch.empty(64 * 128 + 1, dtype=torch.uint8, device="cuda")[1:].view(64, 128)
    q.copy_(w.qdata)
    k.nvfp4_nvfp4_decode(
        x[:2], q, w.scale, w.per_tensor_scale, global_scale=w.global_scale
    )
    assert len(seen) == 2 and all(s is w.global_scale for s in seen)


# ----------------------------------------------------------------------------
# SiLU-gating: one rounding on every route.


def gated_weight(n, k, act="nvfp4", static=None, seed=6):
    g = torch.Generator().manual_seed(seed)
    q = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=g)
    s = torch.randint(0x28, 0x40, (n, k // 16), dtype=torch.uint8, generator=g)
    act_scale = None if static is None else torch.tensor([[static]])
    return CudaNVFP4Tensor(
        q.cuda(),
        s.cuda(),
        torch.tensor([0.37], device="cuda"),
        orig_dtype=torch.bfloat16,
        act_dtype=act,
        act_per_tensor_scale=None if act_scale is None else act_scale.cuda(),
    )


ROUTES = [
    # (M, ET_CUDA_NVFP4_PREFILL_IMPL, ET_CUDA_NVFP4_SMALL_M)
    (1, "auto", "1"),
    (3, "auto", "0"),
    (8, "auto", "1"),
    (40, "auto", "1"),
    (100, "kernel", "1"),
    (256, "dequant", "1"),
]


@pytest.mark.parametrize("m,impl,small", ROUTES)
@pytest.mark.parametrize(
    "act,static", [("nvfp4", None), ("nvfp4", 0.004), ("bf16", None)]
)
def test_gated_routes_round_once(act, static, m, impl, small, monkeypatch):
    from executorch.backends.cuda.quantize_op_dispatch import nvfp4_dispatch as d

    monkeypatch.setenv("ET_CUDA_NVFP4_PREFILL_IMPL", impl)
    monkeypatch.setenv("ET_CUDA_NVFP4_SMALL_M", small)
    n, k = 192, 512
    w = gated_weight(n, k, act, static)
    torch.manual_seed(m)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 3
    policy = d.nvfp4_policy()
    out = torch.ops.triton.nvfp4_gated_linear(x, w, *policy)
    if d._fused_gate_up(x, w, None):
        pytest.skip("the native fused gate/up GEMM: see the fused test")
    projected = d._nvfp4_linear(x, w, policy, fp32_output=True)
    assert projected.dtype == torch.float32
    gate, up = projected[:, : n // 2], projected[:, n // 2 :]
    expected = (F.silu(gate) * up).to(torch.bfloat16)
    assert torch.equal(bits(out), bits(expected))
    # Rounding gate and up to BF16 first (the old epilogue) differs.
    twice = (F.silu(gate.bfloat16()) * up.bfloat16()).to(torch.bfloat16)
    assert not torch.equal(bits(twice), bits(expected))


@pytest.mark.parametrize("m", [1, 4, 16, 100])
@pytest.mark.parametrize("static", [None, 0.004])
def test_fused_gate_up_rounds_once(m, static):
    from executorch.backends.cuda.triton.kernels.nvfp4_gated_gemm import (
        nvfp4_nvfp4_gate_up,
    )
    from executorch.backends.cuda.triton.kernels.nvfp4_quantized_gemm import (
        _has_native_fp4_conversion,
        nvfp4_nvfp4_gemm,
    )

    if not _has_native_fp4_conversion():
        pytest.skip("the fused gate/up GEMM needs native FP4")
    n, k = 192, 512
    w = gated_weight(n, k, static=static)
    torch.manual_seed(m)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 3
    weight = (w.qdata, w.scale, w.per_tensor_scale, w.act_per_tensor_scale)
    out = nvfp4_nvfp4_gate_up(x, *weight, split_k=1)
    projected = nvfp4_nvfp4_gemm(x, *weight, split_k=1, output_dtype=torch.float32)
    gate, up = projected[:, : n // 2], projected[:, n // 2 :]
    expected = (F.silu(gate) * up).to(torch.bfloat16)
    # Same K16 products and global scales; the two GEMMs may sum the K tiles
    # in a different order, so allow rare one-ulp differences.
    diff = (bits(out).int() - bits(expected).int()).abs()
    assert int((diff > 1).sum()) == 0 and int((diff == 1).sum()) <= out.numel() // 1000
    for split in (2, 4):
        split_out = nvfp4_nvfp4_gate_up(x, *weight, split_k=split)
        ref = nvfp4_nvfp4_gemm(x, *weight, split_k=split, output_dtype=torch.float32)
        expected = (F.silu(ref[:, : n // 2]) * ref[:, n // 2 :]).to(torch.bfloat16)
        diff = (bits(split_out).int() - bits(expected).int()).abs()
        assert int((diff > 1).sum()) == 0


def test_silu_mul_op_matches_torch():
    from executorch.backends.cuda.triton.kernels.nvfp4_gated_gemm import nvfp4_silu_mul

    torch.manual_seed(0)
    p = torch.randn(37, 512, device="cuda") * 8
    p[0, :4] = torch.tensor([float("inf"), -float("inf"), -100.0, 100.0])
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        out = nvfp4_silu_mul(p, dtype)
        expected = (F.silu(p[:, :256]) * p[:, 256:]).to(dtype)
        assert torch.equal(out, expected) or torch.allclose(
            out, expected, equal_nan=True, rtol=0, atol=0
        )
