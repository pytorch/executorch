# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""NVFP4 linears for small M (2..16): per-activation-dtype bucket families."""

import functools
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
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
from executorch.backends.cuda.triton.kernels.nvfp4_quantized_gemm import nvfp4_act_qdq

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
            for m in (2, 3, 4, 5, 8, 13, 16)
            for p in ("unit", "scalar", "row")
            for d in (torch.bfloat16, torch.float16)
        ],
        # Every global-scale kind and both dtypes on buckets 2, 4 and 8
        # (test_bucket_op_matches_reference covers bucket 16).
        [
            (2, "unit", torch.bfloat16),
            (3, "row", torch.float16),
            (5, "row", torch.bfloat16),
            (8, "scalar", torch.float16),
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
        rows = small_m.launch_rows(bucket, x, q, s, pts, unit, split)
        w4a16 = small_m.launch_w4a16(bucket, x, q, s, pts, split)
        for name, y in (("rows", rows), ("w4a16", w4a16)):
            assert y.shape == (m, n) and y.dtype == x.dtype
            assert relative_error(y, expected) < 1e-2, (name, split)
        # The launchers' optional row scale on quantize-dequantized
        # activations, applied once in the FP32 epilogue or reducer (the
        # NVFP4 bucket ops fold it into the activations instead).
        a, g = nvfp4_act_qdq(x)
        nvfp4 = nvfp4_reference(x, q, s, pts)
        rows = small_m.launch_rows(bucket, a, q, s, pts, unit, split, g)
        w4a16 = small_m.launch_w4a16(bucket, a, q, s, pts, split, g)
        for name, y in (("rows", rows), ("w4a16", w4a16)):
            assert relative_error(y, nvfp4) < 1e-2, (name, split)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("pts_kind", ["unit", "scalar", "row"])
def test_one_hot_decodes_like_dequantize(pts_kind, dtype):
    """Each kernel's weight is dequantize()'s, value x (block scale x global
    scale) rounded once, bit for bit."""
    n, k = 200, 1040
    q, s = weight(n, k, seed=2)
    pts = make_pts(pts_kind, n)
    w = CudaNVFP4Tensor(q, s, pts).dequantize(dtype)
    for m in small_m.SMALL_M_BUCKETS:
        x, expected = one_hot(w, m)
        for split in (1, 2):
            rows = small_m.launch_rows(m, x, q, s, pts, pts_kind == "unit", split)
            assert torch.equal(rows, expected), ("rows", m, split)
            w4a16 = small_m.launch_w4a16(m, x, q, s, pts, split)
            assert torch.equal(w4a16, expected), ("w4a16", m, split)


def test_rows_without_native_fp4_matches_native_decode():
    """The software E2M1 decode feeds the rows kernel the same weights."""
    n, k, m = 128, 512, 8
    q, s = weight(n, k, seed=1)
    pts = torch.tensor([0.37], device="cuda")
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    with mock.patch.object(small_m, "_has_native_fp4_conversion", return_value=False):
        y = small_m.launch_rows(8, x, q, s, pts, False, 1)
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
        y = small_m.launch_w4a4(m, x, q, s, pts, act, split)
        # NVFP4 activations: quantization error dominates.
        assert relative_error(y, expected) < 0.2
        nvfp4 = nvfp4_reference(x, q, s, pts, act)
        assert relative_error(y, nvfp4) < 1e-2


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
        assert [bucket_of(x(m), q, s, pts, act) for m in (2, 3, 4, 5, 8, 9, 16)] == [
            2,
            4,
            4,
            8,
            8,
            16,
            16,
        ]
        assert bucket_of(x(17), q, s, pts, act) is None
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
        (pick,) = [p for p in stats.picks if p.param == "mode_split"]
        modes = {c // small_m._MODE_STRIDE for c in pick.times_us}
        assert modes == set(small_m._MODE_IDS.values())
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
@pytest.mark.parametrize("m", sweep([1, 2, 8, 16, 17], [1, 8, 17]))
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
    # With native FP4, decode-size M keeps the decode ops.
    decode = m == 1 or (m <= 4 and nvfp4_dispatch._has_native_fp4())
    expected = [] if decode or m == 17 else [bucket_of(x, q, s, w.per_tensor_scale)]
    assert calls == expected
    pts = w.per_tensor_scale
    reference_fn = nvfp4_reference if act == "nvfp4" else reference
    assert relative_error(y, reference_fn(x, q, s, pts)) < 1e-2
