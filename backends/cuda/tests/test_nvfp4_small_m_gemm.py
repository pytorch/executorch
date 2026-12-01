# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""NVFP4 linears for small M (2..64): rows / W4A4 / W4A16 per bucket."""

from unittest import mock

import pytest
import torch
import torch.nn.functional as F
import triton
from executorch.backends.cuda.autotune.launch_params import InvalidLaunchParam
from executorch.backends.cuda.nvfp4_tensor import CudaNVFP4Tensor
from executorch.backends.cuda.quantize_op_dispatch._gemm_family_dispatch import (
    select_bucket,
)
from executorch.backends.cuda.tests.nvfp4_test_utils import sweep
from executorch.backends.cuda.triton.kernels import nvfp4_small_m_gemm as small_m

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
E2M1 = E2M1 + [-v for v in E2M1]


@pytest.fixture(autouse=True)
def default_policy(monkeypatch):
    for name in (
        "ET_CUDA_NVFP4_ACT",
        "ET_CUDA_NVFP4_PREFILL_OUTPUT",
        "ET_CUDA_NVFP4_PREFILL_IMPL",
        "ET_CUDA_NVFP4_SMALL_M",
    ):
        monkeypatch.delenv(name, raising=False)


def native_fp4():
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 12


def weight(n, k, seed=0, scales=(0, 0x7F)):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randint(
        0, 256, (n, k // 2), device="cuda", dtype=torch.uint8, generator=g
    )
    s = torch.randint(
        *scales, (n, k // 16), device="cuda", dtype=torch.uint8, generator=g
    )
    return q, s


def reference(x, q, s, pts):
    codes = torch.stack((q & 15, q >> 4), -1).reshape(q.shape[0], -1).long()
    lut = torch.tensor(E2M1, device="cuda")
    scale = s.view(torch.float8_e4m3fn).float().repeat_interleave(16, 1)
    w = (lut[codes] * scale * pts.reshape(-1, 1)).to(x.dtype).float()
    return x.float() @ w.T


def relative_error(actual, expected):
    return float((actual.float() - expected).abs().max() / expected.abs().max())


def make_pts(kind, n):
    return {
        "unit": torch.ones(1, device="cuda"),
        "scalar": torch.tensor([0.37], device="cuda"),
        "row": torch.rand(n, device="cuda") + 0.5,
    }[kind]


@pytest.mark.parametrize(
    "m,pts_kind,dtype",
    sweep(
        [
            (m, p, d)
            for m in (2, 3, 4, 5, 8, 13, 16, 33, 64)
            for p in ("unit", "scalar", "row")
            for d in (torch.bfloat16, torch.float16)
        ],
        # Every global-scale kind and both dtypes on buckets 2, 4, 8 and 64
        # (test_bucket_op_matches_reference covers bucket 16).
        [
            (2, "unit", torch.bfloat16),
            (3, "row", torch.float16),
            (5, "row", torch.bfloat16),
            (8, "scalar", torch.float16),
            (64, "scalar", torch.bfloat16),
        ],
    ),
)
def test_rows_and_w4a16_match_reference(m, pts_kind, dtype):
    # K = 1040 is not a multiple of any BK: the tail masks run.
    n, k = 200, 1040
    torch.manual_seed(m)
    q, s = weight(n, k)
    pts = make_pts(pts_kind, n)
    unit = pts_kind == "unit"
    bucket = next(b for b in small_m.SMALL_M_BUCKETS if m <= b)
    # Full-range scales reach ~3e4 per output at unit x; scaled so FP16
    # outputs stay far from 65504 for any seed.
    x = (torch.randn(m, k, device="cuda") * 0.0625).to(dtype)
    expected = reference(x, q, s, pts)
    for split in sweep((1, 2, 8), (1, 8)):
        results = [("w4a16", small_m.launch_w4a16(x, q, s, pts, unit, split))]
        if bucket <= small_m._ROWS_MAX_BUCKET and not native_fp4():
            results.append(
                ("rows", small_m.launch_rows(bucket, x, q, s, pts, unit, split))
            )
        for name, y in results:
            assert y.shape == (m, n) and y.dtype == x.dtype
            assert relative_error(y, expected) < 1e-2, (name, split)


@pytest.mark.parametrize("hip", [None, "6.2"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_w4a16_decode_is_exact(dtype, hip):
    """Every code byte against every finite scale byte: the byte-permute
    decode (and ROCm's FP32 decode, run here on NVIDIA) yields E2M1 * E4M3
    exactly in the activation dtype. An identity input checks exactness; a
    random one checks the scaled path, where only FP32 accumulation order and
    output rounding separate it from FP64."""
    k = 4096
    q = torch.arange(256, device="cuda", dtype=torch.uint8).repeat(k // 512, 1)
    q = q.reshape(1, k // 2).repeat(126, 1)
    s = torch.arange(1, 127, device="cuda", dtype=torch.uint8)[:, None]
    s = s.repeat(1, k // 16)
    pts = torch.rand(126, device="cuda") + 0.5
    x = (torch.randn(16, k, device="cuda") * 0.01).to(dtype)
    codes = torch.stack((q & 15, q >> 4), -1).reshape(126, -1).long()
    w = torch.tensor(E2M1, device="cuda", dtype=torch.float64)[codes]
    w = w * s.view(torch.float8_e4m3fn).double().repeat_interleave(16, 1)
    expected = (x.double() @ w.T) * pts.double()
    # Columns 0..511 hold every code byte under every scale row.
    eye = torch.eye(512, k, device="cuda", dtype=dtype)
    cfg = small_m._w4a16_permute.configs[0]
    y = torch.empty((1, 512, 126), device="cuda")
    grid = (triton.cdiv(512, cfg.kwargs["BM"]) * triton.cdiv(126, cfg.kwargs["BN"]), 1)
    small_m._w4a16_permute.fn[grid](
        eye,
        q,
        s,
        torch.ones(1, device="cuda"),
        y,
        512,
        126,
        k,
        1,
        **cfg.kwargs,
        PERMUTE=hip is None,
        UNIT_SCALE=True,
        num_warps=cfg.num_warps,
        num_stages=cfg.num_stages,
    )
    assert torch.equal(y[0], w[:, :512].T.float())
    for split in (1, 4):
        with mock.patch.object(torch.version, "hip", hip):
            y = small_m.launch_w4a16(x, q, s, pts, False, split)
        error = (y.double() - expected).abs() / expected.abs().amax(1, keepdim=True)
        assert float(error.max()) < 4e-3, split


@pytest.mark.parametrize(
    "config",
    sweep(
        [c for c in small_m._w4a16_permute.configs if c.kwargs["BM"] > 16],
        [
            next(c for c in small_m._w4a16_permute.configs if c.kwargs["BM"] == bm)
            for bm in (32, 64)
        ],
    ),
    ids=str,
)
@pytest.mark.parametrize("permute", [True, False])
def test_w4a16_large_tiles_match_reference(config, permute):
    """Buckets 32 and 64 may pick any tile, in either decode (ROCm takes the
    FP32 one); autotuning checks only the pick."""
    n, k, m = 200, 1040, 33
    q, s = weight(n, k, seed=2)
    pts = make_pts("row", n)
    x = (torch.randn(m, k, device="cuda") * 0.0625).to(torch.bfloat16)
    expected = reference(x, q, s, pts)
    for split in (1, 2):
        y = torch.empty((split, m, n), device="cuda")
        meta = config.kwargs
        grid = (triton.cdiv(m, meta["BM"]) * triton.cdiv(n, meta["BN"]), split)
        small_m._w4a16_permute.fn[grid](
            x,
            q,
            s,
            pts,
            y,
            m,
            n,
            k,
            split,
            **meta,
            PERMUTE=permute,
            ROW_PTS=True,
            num_warps=config.num_warps,
            num_stages=config.num_stages,
        )
        assert relative_error(y.sum(0), expected) < 1e-2, split


def test_rows_limited_to_small_buckets():
    q, s = weight(64, 256)
    x = torch.randn(8, 256, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(InvalidLaunchParam):
        small_m.launch_rows(8, x, q, s, torch.ones(1, device="cuda"), False, 1)


def test_rows_serves_only_gpus_without_native_fp4():
    n, k, m = 128, 512, 4
    q, s = weight(n, k, seed=1)
    pts = torch.tensor([0.37], device="cuda")
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    with mock.patch.object(small_m, "_has_native_fp4_conversion", return_value=True):
        with pytest.raises(InvalidLaunchParam):
            small_m.launch_rows(4, x, q, s, pts, False, 1)
    with mock.patch.object(small_m, "_has_native_fp4_conversion", return_value=False):
        y = small_m.launch_rows(4, x, q, s, pts, False, 1)
    assert relative_error(y, reference(x, q, s, pts)) < 1e-2


@pytest.mark.skipif(not native_fp4(), reason="SM120 required")
@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize("pts_kind", ["scalar", "row"])
@pytest.mark.parametrize("m", [2, 8, 16])
def test_w4a4_matches_reference(m, pts_kind, static):
    # Row scales take the ROW_PTS paths of the kernel and the reduction; a
    # static activation scale replaces the per-row one.
    n, k = 200, 1024
    q, s = weight(n, k, scales=(0x30, 0x40))
    pts = make_pts(pts_kind, n)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    act = x.float().abs().amax().reshape(1, 1) / (6 * 448) if static else None
    expected = reference(x, q, s, pts)
    for split in (1, 2):
        y = small_m.launch_w4a4(x, q, s, pts, act, split)
        # NVFP4 activations: quantization error dominates.
        assert relative_error(y, expected) < 0.2


@pytest.mark.skipif(native_fp4(), reason="needs a GPU without native FP4")
def test_w4a4_rejected_without_native_fp4():
    q, s = weight(64, 256)
    x = torch.randn(2, 256, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(InvalidLaunchParam):
        small_m.launch_w4a4(x, q, s, torch.ones(1, device="cuda"), None, 1)


def test_rows_rejects_illegal_split():
    q, s = weight(64, 256)
    x = torch.randn(2, 256, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(InvalidLaunchParam):
        small_m.launch_rows(2, x, q, s, torch.ones(1, device="cuda"), False, 4)


@pytest.mark.parametrize("m", [2, 7, 16])
def test_bucket_op_matches_reference(m):
    n, k = 160, 2048
    q, s = weight(n, k, seed=2, scales=(0x30, 0x40))
    pts = torch.tensor([0.37], device="cuda")
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    bucket = bucket_of(x, q, s, pts)
    assert bucket == next(b for b in small_m.SMALL_M_BUCKETS if m <= b)
    # Outside autotuning the op runs its first candidate: w4a16, split 1.
    y = small_m.NVFP4_SMALL_M_GEMM.op(bucket)(x, q, s, pts, None, False, False)
    assert relative_error(y, reference(x, q, s, pts)) < 1e-2


def bucket_of(x, q, s, pts):
    return select_bucket(small_m.NVFP4_SMALL_M_GEMM, x, q, s, pts, None, False, False)


def test_bucket_selection():
    q, s = weight(64, 256)
    pts = torch.ones(1, device="cuda")
    x = lambda m, k=256, dtype=torch.bfloat16: torch.empty(  # noqa: E731
        m, k, device="cuda", dtype=dtype
    )
    assert [bucket_of(x(m), q, s, pts) for m in (2, 3, 4, 5, 8, 9, 16, 17, 33, 64)] == [
        2,
        4,
        4,
        8,
        8,
        16,
        16,
        32,
        64,
        64,
    ]
    assert bucket_of(x(65), q, s, pts) is None
    assert bucket_of(x(4, dtype=torch.float32), q, s, pts) is None
    assert bucket_of(x(4, k=128), q, s, pts) is None


@pytest.mark.parametrize("weight_only", [False, True])
def test_bucket_op_autotunes_mode_and_split(weight_only):
    from executorch.backends.cuda.autotune.launch_params import (
        autotune_launch_params,
        clear_launch_param_cache,
    )

    n, k = 160, 2048
    q, s = weight(n, k, seed=4, scales=(0x30, 0x40))
    pts = torch.tensor([0.37], device="cuda")
    x = torch.randn(8, k, device="cuda", dtype=torch.bfloat16)
    clear_launch_param_cache()
    with autotune_launch_params() as stats:
        y = small_m.NVFP4_SMALL_M_GEMM.op(8)(x, q, s, pts, None, False, weight_only)
    (pick,) = [p for p in stats.picks if p.param == "mode_split"]
    modes = {c // small_m._MODE_STRIDE for c in pick.times_us}
    fp4 = native_fp4() and not weight_only
    ids = small_m._MODE_IDS
    # rows serves buckets 2 and 4 only.
    expected = {ids["w4a16"]} | ({ids["w4a4"]} if fp4 else set())
    assert modes == expected
    tolerance = 0.2 if pick.choice // small_m._MODE_STRIDE == ids["w4a4"] else 1e-2
    assert relative_error(y, reference(x, q, s, pts)) < tolerance


@pytest.mark.parametrize("m", sweep([1, 2, 8, 16, 17, 64, 65], [1, 8, 17, 65]))
def test_linear_dispatch_routes_small_m(m, monkeypatch):
    from executorch.backends.cuda.quantize_op_dispatch import nvfp4_dispatch

    n, k = 96, 512
    q, s = weight(n, k, seed=3, scales=(0x30, 0x40))
    w = CudaNVFP4Tensor(q, s, torch.tensor(0.5, device="cuda"))
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    calls = []
    real_op = small_m.NVFP4_SMALL_M_GEMM.op

    def op(bucket):
        calls.append(bucket)
        return real_op(bucket)

    with mock.patch.object(small_m.NVFP4_SMALL_M_GEMM, "op", op):
        y = F.linear(x, w)
    # With native FP4, M above 16 keeps the prefill kernels.
    native = nvfp4_dispatch._has_native_fp4()
    bucketed = 1 < m <= 64 and not (native and m > 16)
    expected = [bucket_of(x, q, s, w.per_tensor_scale)] if bucketed else []
    assert calls == expected
    # Eager runs each op's first candidate, which keeps BF16 activations.
    assert relative_error(y, reference(x, q, s, w.per_tensor_scale)) < 3e-2
