# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Numeric guards for every NVFP4 linear route and activation dtype, with
native FP4 and emulated: the weights decode exactly like ``dequantize()``,
split-K cannot change the output, and a linear consumes exactly the
activations its quantizer produces. Defaults are a few shapes;
EXECUTORCH_CUDA_EXHAUSTIVE_TESTS=1 sweeps scales, dtypes, rows and splits."""

import functools

import pytest
import torch
import torch.nn.functional as F
import triton
from executorch.backends.cuda.nvfp4_tensor import CudaNVFP4Tensor
from executorch.backends.cuda.quantize_op_dispatch import nvfp4_dispatch
from executorch.backends.cuda.quantize_op_dispatch.nvfp4_dispatch import (
    nvfp4_gated_linear,
    nvfp4_policy,
)
from executorch.backends.cuda.tests.nvfp4_test_utils import shards, sweep
from executorch.backends.cuda.triton.kernels import (
    nvfp4_gated_gemm,
    nvfp4_quantized_gemm as kernels,
    nvfp4_small_m_gemm,
)
from torch.utils._python_dispatch import TorchDispatchMode

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)

ACTS = ("nvfp4", "bf16")
PTS_KINDS = ("scalar", "row", "unit")
# Rows and environment that take each route.
ROUTES = {
    "decode": (3, {"ET_CUDA_NVFP4_SMALL_M": "0"}),
    "bucket": (8, {}),
    "tile": (
        37,
        {"ET_CUDA_NVFP4_SMALL_M": "0", "ET_CUDA_NVFP4_PREFILL_IMPL": "kernel"},
    ),
    "dequant": (
        37,
        {"ET_CUDA_NVFP4_SMALL_M": "0", "ET_CUDA_NVFP4_PREFILL_IMPL": "dequant"},
    ),
}


@pytest.fixture(autouse=True)
def default_policy(monkeypatch):
    for name in (
        "ET_CUDA_NVFP4_PREFILL_OUTPUT",
        "ET_CUDA_NVFP4_PREFILL_IMPL",
        "ET_CUDA_NVFP4_SMALL_M",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(params=["native", "emulated"])
def native(request, monkeypatch):
    if request.param == "native":
        if not kernels._has_native_fp4_conversion():
            pytest.skip("native FP4 required")
        return True
    monkeypatch.setattr(nvfp4_dispatch, "_has_native_fp4", lambda: False)
    for module in (kernels, nvfp4_small_m_gemm, nvfp4_gated_gemm):
        monkeypatch.setattr(module, "_has_native_fp4_conversion", lambda: False)
    return False


class TritonOps(TorchDispatchMode):
    """Names of the top-level ``triton::`` ops a call runs."""

    def __init__(self):
        super().__init__()
        self.names = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func.namespace == "triton":
            self.names.add(func.name())
        return func(*args, **(kwargs or {}))


def route_ops(route, act, rows):
    if route == "dequant":
        qdq = {"triton::nvfp4_act_qdq"} if act == "nvfp4" else set()
        return {"triton::nvfp4_dequant", *qdq}
    if route == "bucket":
        bucket = min(b for b in nvfp4_small_m_gemm.SMALL_M_BUCKETS if b >= rows)
        return {f"triton::nvfp4_{act}_small_m_m{bucket}"}
    return {f"triton::nvfp4_{act}_{'decode' if route == 'decode' else 'gemm'}"}


def linear(route, x, w, monkeypatch):
    """``F.linear(x, w)`` through ``route``, which it checks it took."""
    for name, value in ROUTES[route][1].items():
        monkeypatch.setenv(name, value)
    with TritonOps() as ops:
        out = F.linear(x, w)
    assert ops.names == route_ops(route, w.act_dtype, x.shape[0])
    return out


def nvfp4_weight(k, pts, act, static=None):
    w = CudaNVFP4Tensor.fuse_along_output(shards(k, device="cuda"))
    per_tensor = {
        "row": w.per_tensor_scale,
        "scalar": torch.tensor([0.37], device="cuda"),
        "unit": torch.ones(1, device="cuda"),
    }[pts]
    return CudaNVFP4Tensor(
        w.qdata,
        w.scale,
        per_tensor,
        unit_scale=pts == "unit",
        act_dtype=act,
        act_per_tensor_scale=static,
    )


ORDER_SCALE = 0.0014139811974018812


def order_sensitive_weight(pts, act, static=None):
    """Weights every value of which decodes differently as value x (block
    scale x global scale), ``dequantize()``'s order, and as (value x block
    scale) x global scale: E2M1 +-1.5, 3 and 6 with the E4M3 block scales for
    which the two orders round apart at ``ORDER_SCALE`` (the global scale of a
    real checkpoint's lm_head) and its power-of-two multiples."""
    gen = torch.Generator().manual_seed(0)
    n, k = 97, 256
    blocks = torch.arange(1, 127, dtype=torch.uint8)
    s, g = blocks.view(torch.float8_e4m3fn).float(), torch.tensor(ORDER_SCALE)
    sensitive = blocks[(1.5 * (s * g)).bfloat16() != (1.5 * s * g).bfloat16()]
    codes = torch.tensor([3, 5, 7, 11, 13, 15], dtype=torch.uint8)
    codes = codes[torch.randint(0, 6, (n, k), generator=gen)]
    scale = sensitive[torch.randint(0, len(sensitive), (n, k // 16), generator=gen)]
    per_tensor = torch.tensor([ORDER_SCALE])
    if pts == "row":
        per_tensor = per_tensor * torch.tensor([1.0, 32.0, 256.0]).repeat(33)[:n]
    return CudaNVFP4Tensor(
        (codes[:, ::2] | codes[:, 1::2] << 4).cuda(),
        scale.cuda(),
        per_tensor.cuda(),
        act_dtype=act,
        act_per_tensor_scale=static,
    )


def exact_weight(w):
    """The exact NVFP4 weight values in FP64."""
    one = torch.ones(1, device=w.device)
    codes = CudaNVFP4Tensor(w.qdata, w.scale, one, orig_dtype=torch.float32)
    return codes.dequantize().double() * w.per_tensor_scale.double().reshape(-1, 1)


def exact_weights(route, act, native):
    """Whether the route multiplies NVFP4 activation codes with the exact
    weights (native NVFP4 MMA or the dp4a GEMV) rather than with
    ``dequantize()``'s 16-bit weights."""
    return act == "nvfp4" and route != "dequant" and (native or route == "decode")


def folds(route, act, native):
    """Whether the route consumes a fake-quantized reference's activations,
    the row global scale folded in before the dot (``nvfp4_act_qdq(...,
    fold_global_scale=True)``), instead of scaling the FP32 result: the
    dequant route and the emulated tile and buckets (the dp4a GEMV keeps the
    codes)."""
    return act == "nvfp4" and (
        route == "dequant" or (route in ("tile", "bucket") and not native)
    )


def consumed(x, w):
    """The activations a linear of ``w`` consumes, without their FP32 row
    scale, and that scale."""
    if w.act_dtype == "nvfp4":
        y, g = kernels.nvfp4_act_qdq(x, w.act_per_tensor_scale)
        return y.double(), g.double()[:, None]
    return x.double(), 1.0


def ulp(t, dtype):
    mantissa = {torch.bfloat16: 7, torch.float16: 10}[dtype]
    tiny = torch.finfo(dtype).tiny
    return torch.exp2(torch.floor(torch.log2(t.abs().clamp(min=tiny))) - mantissa)


def within(out, ref, err, ulps):
    """``|out - ref| <= ulps * ulp(out) + err`` elementwise."""
    scale = torch.maximum(out.double().abs(), ref.abs())
    return (out.double() - ref).abs() <= ulps * ulp(scale, out.dtype) + err


ONE_HOT = [("nvfp4", None), ("nvfp4", 2.0**-12), ("bf16", None)]


@pytest.mark.parametrize("pts", sweep(PTS_KINDS, ("scalar", "row")))
@pytest.mark.parametrize("act,static", ONE_HOT)
@pytest.mark.parametrize("route", ROUTES)
def test_one_hot_weights_decode_like_dequantize(
    route, act, static, pts, native, monkeypatch
):
    # 0.65625 = 2688 * 2**-12 quantizes to E2M1 6 x block scale 448 x global
    # scale 2**-12 (dynamic, or the static scale), so the output is
    # 0.65625 x one weight, rounded once.
    rows = ROUTES[route][0]
    value = 0.65625 if act == "nvfp4" else 1.0
    if pts == "unit":
        w = nvfp4_weight(256, pts, act, static)
    else:
        w = order_sensitive_weight(pts, act, static)
        one = torch.ones(1, device="cuda")
        codes = CudaNVFP4Tensor(w.qdata, w.scale, one).dequantize(torch.float32)
        other_order = codes * w.per_tensor_scale.reshape(-1, 1)
        assert (other_order.bfloat16() != w.dequantize(torch.bfloat16)).all()
    cols = torch.randperm(256, generator=torch.Generator().manual_seed(rows))[:rows]
    cols = cols.cuda()
    x = torch.zeros(rows, 256, device="cuda", dtype=torch.bfloat16)
    x[torch.arange(rows), cols] = value
    out = linear(route, x, w, monkeypatch)
    if exact_weights(route, act, native):
        expected = (exact_weight(w)[:, cols].T * value).float()
    else:
        expected = w.dequantize(torch.bfloat16)[:, cols].T.float() * value
    assert torch.equal(out, expected.to(torch.bfloat16))


def exact_case(act, rows, k, pts, static=1.125):
    """Non-negative inputs whose products and partial sums are exact in FP32
    (power-of-two weight global scales, block scales 1 and 1.125, sums below
    2**24 quanta), so every split-K order sums to the same FP32 value. NVFP4
    activations lie on the grid of the static scale (1.125), and the sums
    carry enough bits that multiplying a partial sum by 1.125 rounds: an FP32
    output pins scaling once, after the reduction. Routes that fold the scale
    into the activations take ``static`` 1, or their sums would carry its
    bits. Returns ``(x, w, expected)`` with ``expected`` in FP32."""
    gen = torch.Generator("cuda").manual_seed(rows)

    def pick(values, shape):
        values = torch.tensor(values, device="cuda")
        index = torch.randint(0, len(values), shape, device="cuda", generator=gen)
        return values[index]

    n = 97
    q = pick([lo | hi << 4 for lo in range(8) for hi in range(8)], (n, k // 2))
    q = q.to(torch.uint8)
    s = pick([0x38, 0x39], (n, k // 16)).to(torch.uint8)
    per_tensor = (
        pick([0.25, 0.125, 0.0625], (n,)) if pts == "row" else pick([0.125], (1,))
    )
    static = static if act == "nvfp4" else None
    w = CudaNVFP4Tensor(q, s, per_tensor, act_dtype=act, act_per_tensor_scale=static)
    if act == "nvfp4":
        codes = pick([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0], (rows, k)).view(rows, -1, 16)
        codes[:, :, 0] = 6.0
        block = pick([1.0, 1.125], (rows, k // 16, 1))
        y = (codes * block).reshape(rows, k)
        x = (y * static).to(torch.bfloat16)
    else:
        y = pick(list(range(9)), (rows, k)).float()
        x = y.to(torch.bfloat16)
    if act == "nvfp4":
        assert torch.equal(consumed(x, w)[0], y.double())
    exact = y.double() @ exact_weight(w).T
    assert torch.equal(exact.float().double(), exact)
    return x, w, exact.float() * (static if act == "nvfp4" else 1.0)


OPS = {
    "decode": {
        "nvfp4": kernels.nvfp4_nvfp4_decode,
        "bf16": kernels.nvfp4_bf16_decode,
    },
    "tile": {
        "nvfp4": kernels.nvfp4_nvfp4_gemm,
        "bf16": kernels.nvfp4_bf16_gemm,
    },
}


def split_candidates(route, act, native, k):
    """Every split ``route``'s kernel accepts at K: the GEMV any, the dp4a
    GEMV up to K / 256, the tiles up to K / 128."""
    if route == "bucket":
        return nvfp4_small_m_gemm.SMALL_M_SPLITS
    if route == "decode" and not (act == "nvfp4" and native):
        limit = triton.cdiv(k, 256) if act == "nvfp4" else k
    else:
        limit = triton.cdiv(k, 128)
    return tuple(s for s in kernels.SPLIT_K_CANDIDATES if s <= limit)


def run_split(route, x, w, split, monkeypatch):
    if route == "bucket":
        small_m = nvfp4_small_m_gemm
        monkeypatch.setattr(
            small_m,
            "_launch",
            functools.partial(small_m._launch_impl, mode_split=split),
        )
        monkeypatch.setattr(
            small_m,
            "_launch_native",
            functools.partial(small_m._launch_native_impl, split=split),
        )
        return linear("bucket", x, w, monkeypatch)
    kwargs = {"split_k": split}
    if w.act_dtype == "nvfp4":
        kwargs["static_scale"] = w.act_per_tensor_scale
    # FP32 outputs: FP32 activations at decode, output_dtype for the tile.
    if route == "decode":
        x = x.float()
        kwargs["unit_scale"] = w.unit_scale
    else:
        kwargs["output_dtype"] = torch.float32
    return OPS[route][w.act_dtype](x, w.qdata, w.scale, w.per_tensor_scale, **kwargs)


def bucket_candidates(act, native, rows):
    """Every small-M candidate legal here: native NVFP4 splits, or the
    ``mode_split`` values of the BF16-activation kernels."""
    small_m = nvfp4_small_m_gemm
    if act == "nvfp4" and native:
        return small_m.SMALL_M_SPLITS
    rows_legal = not native and rows <= small_m._ROWS_MAX_BUCKET
    return tuple(
        mode * small_m._MODE_STRIDE + split
        for name, mode in small_m._MODE_IDS.items()
        if name == "w4a16" or rows_legal
        for split in small_m.SMALL_M_SPLITS
    )


@pytest.mark.parametrize("pts", ["scalar", "row"])
@pytest.mark.parametrize("act", ACTS)
@pytest.mark.parametrize(
    "route,rows",
    [("decode", 3), ("tile", 37)]
    + [("bucket", rows) for rows in sweep([2, 3, 8, 16, 64], [3, 8])],
)
def test_split_k_cannot_change_the_output(route, rows, act, pts, native, monkeypatch):
    if route == "bucket" and act == "nvfp4" and native and rows > 16:
        pytest.skip("native FP4 runs NVFP4 activations above 16 rows on the GEMM")
    k = 4096
    static = 1.0 if folds(route, act, native) else 1.125
    x, w, expected = exact_case(act, rows, k, pts, static)
    if route == "bucket":
        candidates = bucket_candidates(act, native, rows)
    else:
        candidates = split_candidates(route, act, native, k)
    if route == "bucket":
        # The bucket ops take 16-bit activations and keep their dtype.
        expected = expected.to(torch.bfloat16)
    for candidate in sweep(candidates, (*candidates[:2], candidates[-1])):
        out = run_split(route, x, w, candidate, monkeypatch)
        assert torch.equal(out, expected), candidate


FORMATS = sweep(
    [
        (dtype, static, pts)
        for dtype in (torch.bfloat16, torch.float16)
        for static in (None, 0.004)
        for pts in PTS_KINDS
    ],
    [(torch.bfloat16, None, "row"), (torch.bfloat16, 0.004, "scalar")],
)


def outlier_activations(rows, k, dtype):
    torch.manual_seed(rows)
    x = torch.randn(rows, k, device="cuda", dtype=dtype)
    x[:, 7::61] *= 20
    x[0, :32] = 0
    return x


@pytest.mark.parametrize("dtype,static,pts", FORMATS)
@pytest.mark.parametrize("act", ACTS)
@pytest.mark.parametrize("route", ROUTES)
def test_linears_consume_exactly_the_quantized_activations(
    route, act, dtype, static, pts, native, monkeypatch, request
):
    # The output is the exact product of the quantizer's activations and the
    # route's weights, up to FP32 accumulation and one output rounding (the
    # dequant route and the emulated tile consume the reference's
    # dequantized NVFP4 activations, global scale folded in); unquantized
    # activations miss the bound.
    # Some builds refuse to set these flags in some states, so they are
    # restored best effort rather than through monkeypatch's strict undo.
    matmul = torch.backends.cuda.matmul
    for flag in (
        "allow_bf16_reduced_precision_reduction",
        "allow_fp16_reduced_precision_reduction",
    ):
        try:
            old = getattr(matmul, flag)
            setattr(matmul, flag, False)
        except AttributeError:
            continue

        def restore(flag=flag, old=old):
            try:
                setattr(matmul, flag, old)
            except AttributeError:
                pass

        request.addfinalizer(restore)
    rows, k = ROUTES[route][0], 512
    x = outlier_activations(rows, k, dtype)
    w = nvfp4_weight(k, pts, act, static)
    out = linear(route, x, w, monkeypatch)
    y, g = consumed(x, w)
    if folds(route, act, native):
        y, g = kernels.nvfp4_act_qdq(x, w.act_per_tensor_scale, True)[0].double(), 1.0
    weight = (
        exact_weight(w)
        if exact_weights(route, act, native)
        else w.dequantize(dtype).double()
    )
    ref = (y @ weight.T) * g
    err = (k + 2) * 2.0**-24 * (y.abs() @ weight.abs().T) * g
    ulps = 0.5
    assert out.dtype == dtype
    assert within(out, ref, err, ulps).all()
    if act != "bf16":
        raw = (x.double() @ weight.T).to(dtype)
        assert not within(raw, ref, err, ulps).all()


@pytest.mark.parametrize("rows", sweep([1, 3, 8, 37, 64], [3, 37]))
@pytest.mark.parametrize("act", ACTS)
def test_gated_linear_consumes_exactly_the_quantized_activations(
    rows, act, native, monkeypatch
):
    # Every route but the fused native NVFP4 gate/up is the linear route's
    # FP32 output, SiLU-gated in FP32 and rounded once. The fused kernel does
    # the same from exact products of the quantizer's activations: within
    # the first-order bound of the FP32 accumulation and the one rounding,
    # which unquantized activations miss.
    monkeypatch.setenv("ET_CUDA_NVFP4_PREFILL_IMPL", "kernel")
    k = 512
    w = CudaNVFP4Tensor.fuse_along_output(shards(k, device="cuda")[:2])
    w = w.with_act_dtype(act)
    x = outlier_activations(rows, k, torch.bfloat16)
    out = nvfp4_gated_linear(x, w, *nvfp4_policy())
    half = w.shape[0] // 2
    if not (native and act == "nvfp4"):
        from executorch.backends.cuda.quantize_op_dispatch.nvfp4_dispatch import (
            _nvfp4_linear,
        )

        projected = _nvfp4_linear(x, w, nvfp4_policy(), fp32_output=True)
        expected = F.silu(projected[:, :half]) * projected[:, half:]
        assert torch.equal(out, expected.to(out.dtype))
        return
    y, g = consumed(x, w)
    weight = exact_weight(w)
    lin = (y @ weight.T) * g
    err = (k + 2) * 2.0**-24 * (y.abs() @ weight.abs().T) * g
    gate, up = lin[:, :half], lin[:, half:]
    silu = F.silu(gate)
    sigmoid = torch.sigmoid(gate)
    slope = (sigmoid * (1 + gate * (1 - sigmoid))).abs()
    ref = silu * up
    bound = (
        up.abs() * slope * err[:, :half]
        + silu.abs() * err[:, half:]
        + 2.0**-20 * ref.abs()
    )
    assert within(out, ref, bound, 0.5).all()
    raw = (x.double() @ weight.T).to(torch.bfloat16)
    unquantized = F.silu(raw[:, :half]) * raw[:, half:]
    assert not within(unquantized, ref, bound, 0.5).all()
