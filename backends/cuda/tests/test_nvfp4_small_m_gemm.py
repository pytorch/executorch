# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""NVFP4 linears for small M (2..64): per-activation-dtype bucket families."""

import functools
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
from executorch.backends.cuda.tests.nvfp4_test_utils import (
    folded_activations,
    overflow_case,
    single_product_case,
    sweep,
)
from executorch.backends.cuda.triton.kernels import nvfp4_small_m_gemm as small_m
from executorch.backends.cuda.triton.kernels.nvfp4_quantized_gemm import (
    _w4a4_sm100_small,
    nvfp4_act_qdq,
    nvfp4_quantize_activation,
)
from executorch.backends.cuda.triton.kernels.nvfp4_tuning import is_sm100

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
E2M1 = E2M1 + [-v for v in E2M1]


@pytest.fixture(autouse=True)
def default_policy(monkeypatch):
    for name in (
        "ET_CUDA_NVFP4_PREFILL_OUTPUT",
        "ET_CUDA_NVFP4_PREFILL_IMPL",
        "ET_CUDA_NVFP4_SMALL_M",
    ):
        monkeypatch.delenv(name, raising=False)


def native_fp4():
    return (
        torch.cuda.is_available()
        and torch.version.hip is None
        and (
            torch.cuda.get_device_capability() in ((10, 0), (10, 3))
            or torch.cuda.get_device_capability()[0] >= 12
        )
    )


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
    w = (lut[codes] * (scale * pts.reshape(-1, 1))).to(x.dtype).float()
    return x.float() @ w.T


def one_hot(w, m):
    """``m`` one-hot rows and the expected output: column j of row i is
    ``w[j, col_i]`` exactly (one nonzero product per output)."""
    k = w.shape[1]
    cols = torch.randperm(k, generator=torch.Generator().manual_seed(m))[:m].cuda()
    x = torch.zeros(m, k, device="cuda", dtype=w.dtype)
    x[torch.arange(m), cols] = 1
    return x, w[:, cols].T


def nvfp4_reference(x, q, s, pts, act_scale=None):
    """The quantizer's NVFP4 activations times the exact weights, in FP64."""
    y, g = nvfp4_act_qdq(x, act_scale)
    w = CudaNVFP4Tensor(q, s, pts).dequantize(torch.float64)
    return (y.double() @ w.T) * g.double()[:, None]


def emulated_reference(x, q, s, pts, act_scale=None):
    """A fake-quantized reference, as the emulated NVFP4 buckets compute: the
    folded BF16 activations times ``dequantize()``'s BF16 weights, in FP64."""
    w = CudaNVFP4Tensor(q, s, pts).dequantize(torch.bfloat16).double()
    return folded_activations(x, act_scale).double() @ w.T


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
        results = [("w4a16", small_m.launch_w4a16(bucket, x, q, s, pts, unit, split))]
        if bucket <= small_m._ROWS_MAX_BUCKET and not native_fp4():
            results.append(
                ("rows", small_m.launch_rows(bucket, x, q, s, pts, unit, split))
            )
        for name, y in results:
            assert y.shape == (m, n) and y.dtype == x.dtype
            assert relative_error(y, expected) < 1e-2, (name, split)
        # The launchers' optional row scale on quantize-dequantized
        # activations, applied once in the FP32 epilogue or reducer (the
        # NVFP4 bucket ops fold it into the activations instead).
        a, g = nvfp4_act_qdq(x)
        nvfp4 = nvfp4_reference(x, q, s, pts)
        results = [
            ("w4a16", small_m.launch_w4a16(bucket, a, q, s, pts, unit, split, g))
        ]
        if bucket <= small_m._ROWS_MAX_BUCKET and not native_fp4():
            rows = small_m.launch_rows(bucket, a, q, s, pts, unit, split, g)
            results.append(("rows", rows))
        for name, y in results:
            assert relative_error(y, nvfp4) < 1e-2, (name, split)


def every_code_and_scale(k=4096):
    """Each of 126 rows holds every code byte under one finite scale byte."""
    q = torch.arange(256, device="cuda", dtype=torch.uint8).repeat(k // 512, 1)
    q = q.reshape(1, k // 2).repeat(126, 1)
    s = torch.arange(1, 127, device="cuda", dtype=torch.uint8)[:, None]
    return q, s.repeat(1, k // 16)


@pytest.mark.parametrize("arch", [100, 103, 120])
def test_w4a16_launch_ttir(arch):
    """Trace the actual packed and standard launcher signatures offline."""
    from torch._higher_order_ops import triton_kernel_wrap
    from triton.backends.compiler import GPUTarget

    class Driver:
        def get_current_target(self):
            return GPUTarget("cuda", arch, 32)

    x = torch.empty(16, 1024, dtype=torch.bfloat16)
    q = torch.empty(512, 512, dtype=torch.uint8)
    s = torch.empty(512, 64, dtype=torch.uint8)
    with (
        mock.patch.object(small_m, "is_sm100", return_value=arch in (100, 103)),
        mock.patch.object(small_m, "launch_nvfp4_kernel") as launch,
    ):
        small_m.launch_w4a16(16, x, q, s, torch.ones(1), False, 1)
    kernel, _, args, _ = launch.call_args.args
    kwargs = dict(zip(kernel.fn.arg_names, args), **launch.call_args.kwargs)
    assert kwargs["PACKED"] == (arch in (100, 103))
    with mock.patch.object(triton.runtime.driver, "_active", Driver()):
        triton_kernel_wrap.generate_ttir(kernel, kwargs, {})
        access = triton_kernel_wrap.identify_accessed_tensors(kernel, kwargs, {})
        assert {item.name for item in access.read_writes.writes} == {"Y"}


@pytest.mark.skipif(not is_sm100(), reason="SM100 or SM103 required")
@pytest.mark.parametrize("m,bm,bk", [(16, 16, 256), (15, 32, 128)])
@pytest.mark.parametrize("divide", [False, True])
def test_w4a16_packed_pairs(m, bm, bk, divide):
    """Match both LM head layouts bitwise before the split-K reduction."""
    q, s = every_code_and_scale()
    n, k = q.shape[0], q.shape[1] * 2
    pts = torch.linspace(0.01, 1.2, n, device="cuda")
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(2, m, n, device="cuda")
    for packed in (False, True):
        small_m._w4a16_permute.fn[(triton.cdiv(n, 64), 2)](
            x,
            q,
            s,
            pts,
            pts,
            out,
            m,
            n,
            k,
            2,
            bm,
            64,
            bk,
            PERMUTE=True,
            ROW_PTS=True,
            DIV_PTS=divide,
            PACKED=packed,
            num_warps=4,
            num_stages=3,
        )
        if not packed:
            reference = out.clone()
            out.fill_(float("nan"))
    assert torch.equal(out.view(torch.int32), reference.view(torch.int32))


@pytest.mark.parametrize("hip", [None, "6.2"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_w4a16_decode_is_exact(dtype, hip):
    """Every code byte against every finite scale byte: at unit global scale
    the byte-permute decode (and ROCm's FP32 decode, run here on NVIDIA)
    yields E2M1 * E4M3 exactly in the activation dtype. An identity input
    checks exactness; a random one checks the scaled path against FP64
    products with dequantize()'s weights (E2M1 x (block scale x global scale)
    rounded once to the activation dtype), where only FP32 accumulation and
    output rounding separate them: both are bounded relative to the row's
    largest |x| @ |w|, which, unlike the result, cannot cancel."""
    k = 4096
    q, s = every_code_and_scale(k)
    generator = torch.Generator(device="cuda").manual_seed(0)
    pts = torch.rand(126, device="cuda", generator=generator) + 0.5
    x = (torch.randn(16, k, device="cuda", generator=generator) * 0.01).to(dtype)
    codes = torch.stack((q & 15, q >> 4), -1).reshape(126, -1).long()
    w = torch.tensor(E2M1, device="cuda", dtype=torch.float64)[codes]
    w = w * s.view(torch.float8_e4m3fn).double().repeat_interleave(16, 1)
    reference = CudaNVFP4Tensor(q, s, pts).dequantize(dtype).double()
    expected = x.double() @ reference.T
    magnitude = (x.double().abs() @ reference.abs().T).amax(1, keepdim=True)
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
            y = small_m.launch_w4a16(16, x, q, s, pts, False, split)
        error = (y.double() - expected).abs() / magnitude
        bound = torch.finfo(dtype).eps / 2 + k * torch.finfo(torch.float32).eps / 2
        assert float(error.max()) < bound, split


@pytest.mark.parametrize("permute", [True, False])
@pytest.mark.parametrize("pts", [0.37, 0.0014139811974018812, "row"])
def test_w4a16_scaled_decode_matches_dequantize(pts, permute):
    """With a global scale, every code byte under every finite scale byte
    decodes to dequantize()'s BF16 weight, E2M1 x (block scale x global
    scale) rounded once, in the byte-permute decode and in the FP32 one."""
    k = 4096
    q, s = every_code_and_scale(k)
    row = pts == "row"
    pts = make_pts("row", 126) if row else torch.tensor([pts], device="cuda")
    w = CudaNVFP4Tensor(q, s, pts).dequantize(torch.bfloat16)
    eye = torch.eye(512, k, device="cuda", dtype=torch.bfloat16)
    cfg = small_m._w4a16_permute.configs[0]
    y = torch.empty((1, 512, 126), device="cuda")
    grid = (triton.cdiv(512, cfg.kwargs["BM"]) * triton.cdiv(126, cfg.kwargs["BN"]), 1)
    small_m._w4a16_permute.fn[grid](
        eye,
        q,
        s,
        pts,
        pts,
        y,
        512,
        126,
        k,
        1,
        **cfg.kwargs,
        PERMUTE=permute,
        ROW_PTS=row,
        num_warps=cfg.num_warps,
        num_stages=cfg.num_stages,
    )
    assert torch.equal(y[0], w[:, :512].T.float())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("pts_kind", ["unit", "scalar", "row"])
def test_one_hot_decodes_like_dequantize(pts_kind, dtype):
    """Each kernel's weight is dequantize()'s, value x (block scale x global
    scale) rounded once, bit for bit, at every bucket and split."""
    n, k = 200, 1040
    q, s = weight(n, k, seed=2)
    pts = make_pts(pts_kind, n)
    unit = pts_kind == "unit"
    w = CudaNVFP4Tensor(q, s, pts).dequantize(dtype)
    for m in small_m.SMALL_M_BUCKETS:
        x, expected = one_hot(w, m)
        for split in (1, 2):
            w4a16 = small_m.launch_w4a16(m, x, q, s, pts, unit, split)
            assert torch.equal(w4a16, expected), ("w4a16", m, split)
            if m <= small_m._ROWS_MAX_BUCKET and not native_fp4():
                rows = small_m.launch_rows(m, x, q, s, pts, unit, split)
                assert torch.equal(rows, expected), ("rows", m, split)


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


@pytest.mark.skipif(not native_fp4(), reason="native FP4 required")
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
        y = small_m.launch_w4a4(m, x, q, s, pts, act, split)
        # NVFP4 activations: quantization error dominates.
        assert relative_error(y, expected) < 0.2
        assert relative_error(y, nvfp4_reference(x, q, s, pts, act)) < 1e-2


@pytest.mark.skipif(not is_sm100(), reason="SM100 or SM103 required")
@pytest.mark.parametrize("m", [1, 7, 16])
@pytest.mark.parametrize("split", [1, 4])
@pytest.mark.parametrize("pts_kind", ["scalar", "row"])
def test_sm100_w4a4_weight_major(m, split, pts_kind):
    """Every partial against FP64 and, bit for bit, the 128-row tile, with an
    incomplete last tile of N and of K. Split 4 ends each K512 tile early."""
    n, k = 200, 1168
    q, s = weight(n, k, scales=(0x30, 0x40))
    pts = make_pts(pts_kind, n)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    a, sa, g = nvfp4_quantize_activation(x)
    act, w = (
        CudaNVFP4Tensor(*t, torch.ones(1, device="cuda")).dequantize(torch.float64)
        for t in ((a, sa), (q, s))
    )
    step = triton.cdiv(k, 128 * split) * 128
    expected = torch.stack(
        [
            act[:, i * step : (i + 1) * step] @ w[:, i * step : (i + 1) * step].T
            for i in range(split)
        ]
    )
    if split == 1:
        expected = expected[0] * (g[:, None] * pts).double()

    def run(config):
        out = torch.full(expected.shape, torch.nan, device="cuda")
        _w4a4_sm100_small.fn[(triton.cdiv(n, config.kwargs["BN"]), split)](
            *(a, sa, g, q, s, pts, out, m, n, k, split),
            ROW_PTS=pts_kind == "row",
            **config.all_kwargs(),
        )
        return out

    baseline, candidate = (
        run(next(c for c in _w4a4_sm100_small.configs if c.kwargs == tile))
        for tile in (
            {"BM": 128, "BN": 128, "BK": 128, "GROUP_M": 1, "WEIGHT_MAJOR": False},
            {"BM": 16, "BN": 128, "BK": 512, "GROUP_M": 1, "WEIGHT_MAJOR": True},
        )
    )
    assert relative_error(candidate, expected) < 1e-6
    assert torch.equal(candidate.view(torch.int32), baseline.view(torch.int32))


@pytest.mark.skipif(native_fp4(), reason="needs a GPU without native FP4")
def test_w4a4_rejected_without_native_fp4():
    q, s = weight(64, 256)
    x = torch.randn(2, 256, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(InvalidLaunchParam):
        small_m.launch_w4a4(2, x, q, s, torch.ones(1, device="cuda"), None, 1)


def test_rows_rejects_illegal_split():
    q, s = weight(64, 256)
    x = torch.randn(2, 256, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(InvalidLaunchParam):
        small_m.launch_rows(2, x, q, s, torch.ones(1, device="cuda"), False, 4)


FAMILIES = {"bf16": small_m.NVFP4_BF16_SMALL_M, "nvfp4": small_m.NVFP4_NVFP4_SMALL_M}


def op_args(act, x, q, s, pts, act_scale=None):
    # The trailing (global_scale, output_dtype) None: per_tensor_scale decode,
    # output in x's dtype.
    decode = (False, None, None)
    return (
        (x, q, s, pts, act_scale, *decode)
        if act == "nvfp4"
        else (x, q, s, pts, *decode)
    )


@pytest.mark.parametrize("emulated", [False, True])
@pytest.mark.parametrize("act", ["bf16", "nvfp4"])
@pytest.mark.parametrize("m", [2, 7, 16])
def test_bucket_op_matches_reference(m, act, emulated, monkeypatch):
    if emulated:
        monkeypatch.setattr(small_m, "_has_native_fp4_conversion", lambda: False)
    elif act == "nvfp4" and not native_fp4():
        pytest.skip("native FP4 required")
    n, k = 160, 2048
    q, s = weight(n, k, seed=2, scales=(0x30, 0x40))
    pts = torch.tensor([0.37], device="cuda")
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    bucket = bucket_of(x, q, s, pts, act)
    assert bucket == next(b for b in small_m.SMALL_M_BUCKETS if m <= b)
    # Outside autotuning the op runs its first candidate without split-K.
    y = FAMILIES[act].op(bucket)(*op_args(act, x, q, s, pts))
    if act == "bf16":
        expected = reference(x, q, s, pts)
    elif emulated:
        expected = emulated_reference(x, q, s, pts)
    else:
        expected = nvfp4_reference(x, q, s, pts)
    assert relative_error(y, expected) < 1e-2


def bucket_of(x, q, s, pts, act="bf16"):
    return select_bucket(FAMILIES[act], *op_args(act, x, q, s, pts))


def test_bucket_selection():
    q, s = weight(64, 256)
    pts = torch.ones(1, device="cuda")
    x = lambda m, k=256, dtype=torch.bfloat16: torch.empty(  # noqa: E731
        m, k, device="cuda", dtype=dtype
    )
    for act in FAMILIES:
        assert [
            bucket_of(x(m), q, s, pts, act) for m in (2, 3, 4, 5, 8, 9, 16, 17, 64)
        ] == [2, 4, 4, 8, 8, 16, 16, 32, 64]
        assert bucket_of(x(65), q, s, pts, act) is None
        assert bucket_of(x(4, dtype=torch.float32), q, s, pts, act) is None
        assert bucket_of(x(4, k=128), q, s, pts, act) is None


@pytest.mark.parametrize("emulated", [False, True])
@pytest.mark.parametrize("act", ["bf16", "nvfp4"])
def test_bucket_op_autotunes_same_precision_candidates(act, emulated, monkeypatch):
    from executorch.backends.cuda.autotune.launch_params import (
        autotune_launch_params,
        clear_launch_param_cache,
    )

    if emulated:
        monkeypatch.setattr(small_m, "_has_native_fp4_conversion", lambda: False)
    n, k = 160, 2048
    q, s = weight(n, k, seed=4, scales=(0x30, 0x40))
    pts = torch.tensor([0.37], device="cuda")
    x = torch.randn(8, k, device="cuda", dtype=torch.bfloat16)
    clear_launch_param_cache()
    with autotune_launch_params() as stats:
        y = FAMILIES[act].op(8)(*op_args(act, x, q, s, pts))
    native = act == "nvfp4" and native_fp4() and not emulated
    if native:
        (pick,) = [p for p in stats.picks if p.param == "split"]
        assert set(pick.times_us) <= set(small_m.SMALL_M_SPLITS)
    else:
        # rows serves buckets 2 and 4 without native FP4 only.
        (pick,) = [p for p in stats.picks if p.param == "mode_split"]
        modes = {c // small_m._MODE_STRIDE for c in pick.times_us}
        assert modes == {small_m._MODE_IDS["w4a16"]}
    if act == "bf16":
        expected = reference(x, q, s, pts)
    elif native:
        expected = nvfp4_reference(x, q, s, pts)
    else:
        expected = emulated_reference(x, q, s, pts)
    assert relative_error(y, expected) < 1e-2


@pytest.mark.parametrize("case", [single_product_case, overflow_case])
@pytest.mark.parametrize("split", [1, 2])
@pytest.mark.parametrize("candidate,m", [("w4a16", 3), ("rows", 3), ("w4a16", 16)])
def test_emulated_bucket_folds_the_row_scale_into_the_activations(
    candidate, m, split, case, monkeypatch
):
    # Bit for bit F.linear on independently materialized BF16 operands (the
    # folded reference activations, dequantize()'s BF16 weights) on each
    # candidate: a single nonzero product (0.16015625, not 0.1611328125) and
    # finite operands whose deferred row scale would overflow FP32 (2**120).
    monkeypatch.setattr(small_m, "_has_native_fp4_conversion", lambda: False)
    mode_split = small_m._MODE_IDS[candidate] * small_m._MODE_STRIDE + split
    launch = functools.partial(small_m._launch_impl, mode_split=mode_split)
    monkeypatch.setattr(small_m, "_launch", launch)
    w, x, value = case(m)
    bucket = next(b for b in small_m.SMALL_M_BUCKETS if m <= b)
    args = op_args("nvfp4", x, w.qdata, w.scale, w.per_tensor_scale)
    args = (*args[:-2], w.global_scale, None)
    y = FAMILIES["nvfp4"].op(bucket)(*args)
    expected = F.linear(folded_activations(x), w.dequantize(torch.bfloat16))
    assert torch.equal(y, expected)
    assert (y[:, 0] == value).all()


@pytest.mark.parametrize("act", ["bf16", "nvfp4"])
@pytest.mark.parametrize("m", sweep([1, 2, 8, 16, 17, 64, 65], [1, 8, 17, 65]))
def test_linear_dispatch_routes_small_m(m, act, monkeypatch):
    from executorch.backends.cuda.quantize_op_dispatch import nvfp4_dispatch

    n, k = 96, 512
    q, s = weight(n, k, seed=3, scales=(0x30, 0x40))
    w = CudaNVFP4Tensor(q, s, torch.tensor(0.5, device="cuda"), act_dtype=act)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    calls = []
    real_op = FAMILIES[act].op

    def op(bucket):
        calls.append(bucket)
        return real_op(bucket)

    with mock.patch.object(FAMILIES[act], "op", op):
        y = F.linear(x, w)
    # With native FP4, NVFP4 activations above 16 rows keep the native GEMM.
    native_gemm = act == "nvfp4" and m > 16 and nvfp4_dispatch._has_native_fp4()
    off = m == 1 or m > 64 or native_gemm
    expected = [] if off else [bucket_of(x, q, s, w.per_tensor_scale)]
    assert calls == expected
    pts = w.per_tensor_scale
    reference_fn = nvfp4_reference if act == "nvfp4" else reference
    assert relative_error(y, reference_fn(x, q, s, pts)) < 1e-2
