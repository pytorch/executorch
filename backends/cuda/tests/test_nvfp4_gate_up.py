# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Fused NVFP4 gate/up: the gated-linear op, its epilogue, and serialized
programs for every split and row scales."""

import io
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import triton

from executorch.backends.cuda.autotune.launch_params import (
    autotune_launch_params,
    clear_launch_param_cache,
)
from executorch.backends.cuda.cuda_backend import CudaBackend
from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
from executorch.backends.cuda.nvfp4_tensor import CudaNVFP4Tensor
from executorch.backends.cuda.quantize_op_dispatch import nvfp4_dispatch
from executorch.backends.cuda.quantize_op_dispatch.nvfp4_dispatch import (
    _has_native_fp4,
    nvfp4_gated_linear,
    nvfp4_policy,
)
from executorch.backends.cuda.tests.nvfp4_test_utils import (
    folded_activations,
    shards,
    split_k_scale_accumulator,
    split_k_scale_case,
)
from executorch.backends.cuda.triton.kernels import (
    nvfp4_gated_gemm,
    nvfp4_quantized_gemm,
)
from executorch.backends.cuda.triton.kernels.nvfp4_gated_gemm import nvfp4_nvfp4_gate_up
from executorch.backends.cuda.triton.kernels.nvfp4_quantized_gemm import (
    nvfp4_nvfp4_gemm,
    nvfp4_quantize_activation,
    SPLIT_K_CANDIDATES,
)
from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower
from torch._subclasses.fake_tensor import FakeTensorMode

CUDA = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)
NATIVE_FP4 = pytest.mark.skipif(not _has_native_fp4(), reason="native FP4 required")


@pytest.fixture(autouse=True)
def default_policy(monkeypatch):
    for name in (
        "ET_CUDA_NVFP4_PREFILL_OUTPUT",
        "ET_CUDA_NVFP4_PREFILL_IMPL",
        "ET_CUDA_NVFP4_SMALL_M",
    ):
        monkeypatch.delenv(name, raising=False)


def gated(x, weight):
    """The gated op with the environment's policy, as model code calls it."""
    return nvfp4_gated_linear(x, weight, *nvfp4_policy())


def gated_reference(x, weight):
    projected = x.float() @ weight.dequantize(torch.float32).T
    gate, up = projected.chunk(2, dim=-1)
    return (F.silu(gate) * up).to(x.dtype)


def w4a4_gated_reference(x, weight):
    """NVFP4-activation numerics: activations quantized like the kernel, FP32
    output."""
    flat = x.reshape(-1, x.shape[-1])
    q, s, g = nvfp4_quantize_activation(flat, weight.act_per_tensor_scale)
    one = torch.ones(1, device=x.device)
    a = CudaNVFP4Tensor(q, s, one, orig_dtype=torch.float32).dequantize()
    gate, up = ((a * g[:, None]) @ weight.dequantize(torch.float32).T).chunk(2, -1)
    return (F.silu(gate) * up).reshape(*x.shape[:-1], -1)


def emulated_gated_reference(x, weight):
    """The emulated NVFP4-activation routes' numerics: a fake-quantized
    reference's BF16 activations (row scale folded in) times
    ``dequantize()``'s BF16 weights, FP32 output."""
    flat = x.reshape(-1, x.shape[-1])
    a = folded_activations(flat, weight.act_per_tensor_scale).float()
    gate, up = (a @ weight.dequantize(torch.bfloat16).float().T).chunk(2, -1)
    return (F.silu(gate) * up).reshape(*x.shape[:-1], -1)


def gate_up_weight(device, act_scale=None):
    # Distinct random block scales and per-row global scales.
    w = CudaNVFP4Tensor.fuse_along_output(shards(192, device=device)[:2])
    return CudaNVFP4Tensor(
        w.qdata, w.scale, w.per_tensor_scale, act_per_tensor_scale=act_scale
    )


def recorder(name, calls, original=None):
    """Records calls as ``name``; calls ``original``, or returns an empty
    result of the right shape when there is none."""

    def op(x, qdata, *args, output_dtype=None, **kwargs):
        calls.append((name, output_dtype))
        if original is not None:
            return original(x, qdata, *args, output_dtype=output_dtype, **kwargs)
        n = qdata.shape[0] // 2 if "gate_up" in name else qdata.shape[0]
        return x.new_empty((x.shape[0], n), dtype=output_dtype or x.dtype)

    return op


@pytest.mark.parametrize(
    "act,dtype,rows,fp32,native,expected",
    [
        ("nvfp4", torch.bfloat16, 37, False, True, ("nvfp4_nvfp4_gate_up", None)),
        # Without native FP4 the linear route emulates NVFP4 activations. The
        # linear routes return FP32 for the single-rounding SiLU-gating.
        (
            "nvfp4",
            torch.bfloat16,
            37,
            False,
            False,
            ("nvfp4_nvfp4_gemm", torch.float32),
        ),
        ("bf16", torch.bfloat16, 37, False, True, ("nvfp4_bf16_gemm", torch.float32)),
        ("nvfp4", torch.float16, 37, False, True, ("nvfp4_nvfp4_gemm", torch.float32)),
        (
            "nvfp4",
            torch.float32,
            37,
            True,
            True,
            ("nvfp4_nvfp4_gate_up", torch.float32),
        ),
        # FP32 outside the FP32 policy and decode-size M take the linear route,
        # which quantizes them.
        ("nvfp4", torch.float32, 37, False, True, ("nvfp4_nvfp4_gemm", torch.float32)),
        ("nvfp4", torch.float32, 2, True, True, ("nvfp4_nvfp4_decode", torch.float32)),
        (
            "nvfp4",
            torch.bfloat16,
            1,
            False,
            True,
            ("nvfp4_nvfp4_decode", torch.float32),
        ),
        (
            "nvfp4",
            torch.bfloat16,
            4,
            False,
            True,
            ("nvfp4_nvfp4_decode", torch.float32),
        ),
        ("nvfp4", torch.bfloat16, 5, False, True, ("nvfp4_nvfp4_gate_up", None)),
        ("bf16", torch.bfloat16, 1, False, True, ("nvfp4_bf16_decode", torch.float32)),
    ],
)
def test_gated_linear_routing(act, dtype, rows, fp32, native, expected, monkeypatch):
    # Export traces with fake tensors; record which path the op takes.
    calls = []
    for module, names in (
        (nvfp4_gated_gemm, ("nvfp4_nvfp4_gate_up",)),
        (
            nvfp4_quantized_gemm,
            (
                "nvfp4_bf16_decode",
                "nvfp4_bf16_gemm",
                "nvfp4_nvfp4_decode",
                "nvfp4_nvfp4_gemm",
            ),
        ),
    ):
        for name in names:
            monkeypatch.setattr(module, name, recorder(name, calls))
    monkeypatch.setattr(nvfp4_dispatch, "_has_native_fp4", lambda: native)
    monkeypatch.setenv("ET_CUDA_NVFP4_PREFILL_OUTPUT", "fp32" if fp32 else "input")
    # The linear route's small-M buckets are tested with the linear dispatch.
    monkeypatch.setenv("ET_CUDA_NVFP4_SMALL_M", "0")
    fake = FakeTensorMode()
    x = fake.from_tensor(torch.randn(rows, 192, dtype=dtype))
    weight = fake.from_tensor(gate_up_weight("cpu").with_act_dtype(act))
    with fake:
        out = gated(x, weight)
    assert calls == [expected]
    assert out.shape == (rows, weight.shape[0] // 2)


def test_gated_linear_policy_is_an_op_argument(monkeypatch):
    # The environment is read by the caller; the op follows its argument.
    calls = []
    monkeypatch.setattr(
        nvfp4_gated_gemm,
        "nvfp4_nvfp4_gate_up",
        recorder("nvfp4_nvfp4_gate_up", calls),
    )
    monkeypatch.setattr(nvfp4_dispatch, "_has_native_fp4", lambda: True)
    monkeypatch.setenv("ET_CUDA_NVFP4_PREFILL_OUTPUT", "input")
    fake = FakeTensorMode()
    x = fake.from_tensor(torch.randn(37, 192, dtype=torch.bfloat16))
    weight = fake.from_tensor(gate_up_weight("cpu"))
    with fake:
        nvfp4_gated_linear(x, weight, True, "auto", True)
    assert calls == [("nvfp4_nvfp4_gate_up", torch.float32)]


@pytest.mark.parametrize(
    "rows,native,expected",
    [
        (37, True, ["nvfp4_nvfp4_gate_up"]),
        (8, True, ["nvfp4_nvfp4_gate_up"]),
        (1, True, ["nvfp4_nvfp4_decode"]),
        (37, False, ["nvfp4_nvfp4_gemm"]),
        (8, False, ["nvfp4_nvfp4_gemm"]),
    ],
)
def test_gated_linear_dequant_prefill(rows, native, expected, monkeypatch):
    """An explicit dequant prefill never dequantizes a gated projection: it
    needs FP32 projections, which the dequant route does not return. With
    native FP4 the fused gate/up kernel serves it as under ``auto``; without,
    the linear route's FP32-output kernels do, so SiLU-gating still rounds
    once."""
    from executorch.backends.cuda.triton.kernels import nvfp4_dequant

    calls = []

    def dequant(qdata, scale, per_tensor_scale, output_dtype, global_scale=None):
        calls.append(("nvfp4_dequant", None))
        shape = (qdata.shape[0], qdata.shape[1] * 2)
        return qdata.new_empty(shape, dtype=output_dtype)

    def act_qdq(x, static_scale=None, fold_global_scale=False):
        calls.append(("nvfp4_act_qdq", None))
        return x.new_empty(x.shape), x.new_empty(x.shape[:1], dtype=torch.float32)

    monkeypatch.setattr(nvfp4_dequant, "nvfp4_dequant", dequant)
    monkeypatch.setattr(nvfp4_quantized_gemm, "nvfp4_act_qdq", act_qdq)
    for module, name in (
        (nvfp4_gated_gemm, "nvfp4_nvfp4_gate_up"),
        (nvfp4_quantized_gemm, "nvfp4_nvfp4_decode"),
        (nvfp4_quantized_gemm, "nvfp4_nvfp4_gemm"),
    ):
        monkeypatch.setattr(module, name, recorder(name, calls))
    monkeypatch.setattr(nvfp4_dispatch, "_has_native_fp4", lambda: native)
    monkeypatch.setenv("ET_CUDA_NVFP4_PREFILL_IMPL", "dequant")
    fake = FakeTensorMode()
    x = fake.from_tensor(torch.randn(rows, 192, dtype=torch.bfloat16))
    weight = fake.from_tensor(gate_up_weight("cpu"))
    with fake:
        gated(x, weight)
    assert [name for name, _ in calls] == expected


@pytest.mark.parametrize("native", [True, False])
def test_calibrated_activation_scale_reaches_gated_ops(native, monkeypatch):
    seen = []

    def fake_op(x, qdata, scale, per_tensor_scale, act_scale, output_dtype=None, **_):
        seen.append(act_scale)
        n = qdata.shape[0] // (2 if native else 1)
        return x.new_empty((x.shape[0], n), dtype=output_dtype or x.dtype)

    module, op = (
        (nvfp4_gated_gemm, "nvfp4_nvfp4_gate_up")
        if native
        else (nvfp4_quantized_gemm, "nvfp4_nvfp4_gemm")
    )
    monkeypatch.setattr(module, op, fake_op)
    monkeypatch.setattr(nvfp4_dispatch, "_has_native_fp4", lambda: native)
    monkeypatch.setenv("ET_CUDA_NVFP4_SMALL_M", "0")
    fake = FakeTensorMode()
    x = fake.from_tensor(torch.randn(37, 192, dtype=torch.bfloat16))
    weight = fake.from_tensor(gate_up_weight("cpu", act_scale=0.002))
    with fake:
        gated(x, weight)
    assert len(seen) == 1 and seen[0] is weight.act_per_tensor_scale


@pytest.mark.parametrize("value", [0.0, -1.0, float("inf"), float("nan")])
def test_nvfp4_gate_up_rejects_invalid_static_scale(value):
    w = gate_up_weight("cpu")
    x = torch.empty(3, 192, dtype=torch.bfloat16)
    static = torch.full((1, 1), value)
    with pytest.raises(ValueError, match="static activation scale"):
        nvfp4_nvfp4_gate_up(x, w.qdata, w.scale, w.per_tensor_scale, static)


def test_plain_weights_are_rejected():
    x = torch.empty(3, 5, 64, dtype=torch.bfloat16)
    weight = torch.empty(14, 64, dtype=torch.bfloat16)
    with pytest.raises(TypeError, match="CudaNVFP4Tensor"):
        gated(x, weight)
    with FakeTensorMode() as fake, pytest.raises(TypeError, match="CudaNVFP4Tensor"):
        gated(fake.from_tensor(x), fake.from_tensor(weight))


def test_gated_linear_rejects_odd_n_and_k_mismatch():
    odd = shards(192)[0]
    x = torch.randn(2, 192, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="even N and matching K"):
        gated(x, odd)
    fused = CudaNVFP4Tensor.fuse_along_output(shards(192)[:2])
    with pytest.raises(ValueError, match="even N and matching K"):
        gated(x[:, :64], fused)


def test_gated_linear_cpu_fallback():
    weight = gate_up_weight("cpu")
    x = torch.randn(2, 5, 192, dtype=torch.bfloat16)
    bf16 = weight.with_act_dtype("bf16")
    torch.testing.assert_close(
        gated(x, bf16), gated_reference(x, bf16), rtol=0.02, atol=0.02
    )
    # NVFP4 weights quantize the activations like the linear CPU fallback;
    # SiLU-gating runs in FP32 on its FP32 result and rounds once.
    flat = x.reshape(-1, 192)
    gate, up = nvfp4_dispatch._reference_linear(flat, weight, torch.float32).chunk(
        2, -1
    )
    expected = (gate / (1 + torch.exp(-gate)) * up).to(x.dtype).reshape(2, 5, -1)
    assert torch.equal(gated(x, weight), expected)


@CUDA
@pytest.mark.parametrize("m", [1, 37])
def test_gated_linear_weight_only(m):
    weight = gate_up_weight("cuda").with_act_dtype("bf16")
    x = torch.randn(m, 192, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(
        gated(x, weight), gated_reference(x, weight), rtol=0.02, atol=0.02
    )


@CUDA
@pytest.mark.parametrize("m", [1, 37])
def test_gated_linear_emulated_nvfp4_activations(m, monkeypatch):
    monkeypatch.setattr(nvfp4_dispatch, "_has_native_fp4", lambda: False)
    monkeypatch.setattr(
        nvfp4_quantized_gemm, "_has_native_fp4_conversion", lambda: False
    )
    weight = gate_up_weight("cuda", act_scale=0.002)
    x = torch.randn(m, 192, device="cuda", dtype=torch.bfloat16)
    expected = emulated_gated_reference(x, weight)
    torch.testing.assert_close(gated(x, weight).float(), expected, rtol=0.03, atol=0.04)


@CUDA
@NATIVE_FP4
@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("k", [256, 4096])
def test_nvfp4_gate_up_split_k_scale_order(k, wide):
    # The unsplit epilogue and the split-K reducer must scale alike, or the
    # split count autotuning picks changes the output (with the scales in
    # different orders, split 1 gave 3.1232834e-5 and split 2 3.0517578e-5
    # here). SiLU-gating runs in FP32 and rounds once.
    x, w, static = split_k_scale_case(k, wide)
    acc, g, pts = split_k_scale_accumulator(x, w, static)
    gate, up = (acc * (g * pts)).chunk(2, -1)
    expected = (gate / (1 + torch.exp(-gate)) * up).to(torch.bfloat16)
    assert torch.isfinite(expected).all()
    for split in SPLIT_K_CANDIDATES:
        if split <= triton.cdiv(k, 128):
            actual = nvfp4_nvfp4_gate_up(
                x, w.qdata, w.scale, w.per_tensor_scale, static, split_k=split
            )
            assert torch.equal(actual, expected), split


@CUDA
@NATIVE_FP4
@pytest.mark.parametrize("fp32", [False, True])
@pytest.mark.parametrize("shape", [(37, 192), (2, 9, 192)])
def test_gated_linear_fused_nvfp4(shape, fp32, monkeypatch):
    monkeypatch.setenv("ET_CUDA_NVFP4_PREFILL_OUTPUT", "fp32" if fp32 else "input")
    weight = gate_up_weight("cuda", act_scale=0.002)
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    calls = []
    monkeypatch.setattr(
        nvfp4_gated_gemm,
        "nvfp4_nvfp4_gate_up",
        recorder("nvfp4_nvfp4_gate_up", calls, nvfp4_nvfp4_gate_up),
    )
    actual = gated(x, weight)
    assert [name for name, _ in calls] == ["nvfp4_nvfp4_gate_up"]
    assert actual.dtype == (torch.float32 if fp32 else torch.bfloat16)
    expected = w4a4_gated_reference(x, weight)
    torch.testing.assert_close(actual.float(), expected, rtol=0.03, atol=0.04)


@CUDA
@NATIVE_FP4
@pytest.mark.parametrize("act_scale", [None, 0.002])
def test_fused_gate_up_autotunes_split_k(act_scale):
    weight = gate_up_weight("cuda", act_scale)
    x = torch.randn(37, 192, device="cuda", dtype=torch.bfloat16)
    args = (
        x,
        weight.qdata,
        weight.scale,
        weight.per_tensor_scale,
        weight.act_per_tensor_scale,
    )
    clear_launch_param_cache()
    with autotune_launch_params() as stats:
        tuned = nvfp4_nvfp4_gate_up(*args)
    (pick,) = [p for p in stats.picks if p.param == "split_k"]
    assert len(pick.times_us) > 1
    torch.testing.assert_close(
        tuned.float(), w4a4_gated_reference(x, weight), rtol=0.03, atol=0.04
    )


def global_scale_gate_up(device, per_row):
    """[gate; up] with ``global_scale`` gs and ``per_tensor_scale`` 1 / gs, as
    a PTQ checkpoint packs them: one gs for both, or one each (per row)."""
    scales = (4.0, 2.7 if per_row else 4.0)
    parts = [
        CudaNVFP4Tensor(
            w.qdata, w.scale, torch.tensor([1 / gs], device=device), global_scale=gs
        )
        for w, gs in zip(shards(192, device=device), scales)
    ]
    return CudaNVFP4Tensor.fuse_along_output(parts)


@pytest.mark.parametrize("per_row", [False, True])
def test_global_scale_keeps_the_fused_route(per_row, monkeypatch):
    # Native FP4 scales the exact e2m1 * e4m3 accumulator by per_tensor_scale
    # on every NVFP4-activation route, so global_scale does not change it.
    seen = []

    def fused(x, qdata, scale, per_tensor_scale, *args, output_dtype=None, **_):
        seen.append(per_tensor_scale)
        return x.new_empty((x.shape[0], qdata.shape[0] // 2))

    monkeypatch.setattr(nvfp4_gated_gemm, "nvfp4_nvfp4_gate_up", fused)
    monkeypatch.setattr(nvfp4_dispatch, "_has_native_fp4", lambda: True)
    fake = FakeTensorMode()
    x = fake.from_tensor(torch.randn(37, 192, dtype=torch.bfloat16))
    weight = fake.from_tensor(global_scale_gate_up("cpu", per_row))
    with fake:
        gated(x, weight)
    assert len(seen) == 1 and seen[0] is weight.per_tensor_scale


@CUDA
@NATIVE_FP4
@pytest.mark.parametrize("per_row", [False, True])
def test_fused_gate_up_with_global_scale(per_row, monkeypatch):
    weight = global_scale_gate_up("cuda", per_row)
    x = torch.randn(37, 192, device="cuda", dtype=torch.bfloat16)
    calls = []
    monkeypatch.setattr(
        nvfp4_gated_gemm,
        "nvfp4_nvfp4_gate_up",
        recorder("nvfp4_nvfp4_gate_up", calls, nvfp4_nvfp4_gate_up),
    )
    actual = gated(x, weight)
    assert [name for name, _ in calls] == ["nvfp4_nvfp4_gate_up"]
    args = (x, weight.qdata, weight.scale, weight.per_tensor_scale)
    projected = nvfp4_nvfp4_gemm(
        *args, output_dtype=torch.float32, global_scale=weight.global_scale
    )
    assert torch.equal(projected, nvfp4_nvfp4_gemm(*args, output_dtype=torch.float32))
    gate, up = projected.chunk(2, dim=1)
    expected = (F.silu(gate) * up).to(actual.dtype)
    diff = (ordered_bits(actual) - ordered_bits(expected)).abs()
    assert int((diff > 1).sum()) == 0
    assert int((diff == 1).sum()) <= max(1, actual.numel() // 1000)
    torch.testing.assert_close(
        actual.float(), w4a4_gated_reference(x, weight), rtol=0.03, atol=0.04
    )


class GatedLinear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(gate_up_weight("cpu"), requires_grad=False)

    def forward(self, x):
        return nvfp4_gated_linear(x, self.weight, *nvfp4_policy())


def test_gated_linear_export_traces_the_fused_op(monkeypatch):
    # CPU: export as on a native-FP4 GPU.
    calls = []
    monkeypatch.setattr(
        nvfp4_gated_gemm,
        "nvfp4_nvfp4_gate_up",
        recorder("nvfp4_nvfp4_gate_up", calls),
    )
    monkeypatch.setattr(nvfp4_dispatch, "_has_native_fp4", lambda: True)
    exported = torch.export.export(
        GatedLinear().eval(),
        (torch.randn(17, 192, dtype=torch.bfloat16),),
        dynamic_shapes=({0: torch.export.Dim("tokens", min=1, max=64)},),
        strict=True,
    )
    # The NVFP4 weight stays a named parameter, not anonymous constants that
    # other methods could not share.
    assert not exported.graph_signature.lifted_tensor_constants
    assert any("weight" in name for name in exported.graph_signature.parameters)
    exported.run_decompositions()
    assert calls and set(calls) == {("nvfp4_nvfp4_gate_up", None)}


@pytest.mark.parametrize(
    "variable,traced,loaded,native,expected",
    [
        (
            "ET_CUDA_NVFP4_PREFILL_OUTPUT",
            "fp32",
            "input",
            True,
            ("nvfp4_nvfp4_gate_up", torch.float32),
        ),
        (
            "ET_CUDA_NVFP4_PREFILL_IMPL",
            "kernel",
            "dequant",
            True,
            ("nvfp4_nvfp4_gate_up", None),
        ),
        (
            "ET_CUDA_NVFP4_SMALL_M",
            "0",
            "1",
            False,
            ("nvfp4_nvfp4_gemm", torch.float32),
        ),
    ],
)
def test_saved_gated_program_keeps_its_traced_policy(
    variable, traced, loaded, native, expected, monkeypatch
):
    # The policy is an op argument, so a saved program decomposes the same
    # under any environment.
    calls = []
    for module, name in (
        (nvfp4_gated_gemm, "nvfp4_nvfp4_gate_up"),
        (nvfp4_quantized_gemm, "nvfp4_nvfp4_gemm"),
    ):
        monkeypatch.setattr(module, name, recorder(name, calls))
    monkeypatch.setattr(nvfp4_dispatch, "_has_native_fp4", lambda: native)
    monkeypatch.setenv(variable, traced)
    exported = torch.export.export(
        GatedLinear().eval(), (torch.randn(8, 192, dtype=torch.bfloat16),)
    )
    buffer = io.BytesIO()
    torch.export.save(exported, buffer)
    buffer.seek(0)
    monkeypatch.setenv(variable, loaded)
    torch.export.load(buffer).run_decompositions()
    assert calls and set(calls) == {expected}


@CUDA
def test_gated_linear_parameter_pte(monkeypatch):
    calls = []
    monkeypatch.setattr(
        nvfp4_gated_gemm,
        "nvfp4_nvfp4_gate_up",
        recorder("nvfp4_nvfp4_gate_up", calls, nvfp4_nvfp4_gate_up),
    )
    clear_launch_param_cache()
    module = GatedLinear().eval()
    x = torch.randn(17, 192, dtype=torch.bfloat16)
    exported = torch.export.export(
        module,
        (x,),
        dynamic_shapes=({0: torch.export.Dim("tokens", min=1, max=64)},),
        strict=True,
    )
    lowered = to_edge_transform_and_lower(
        exported,
        partitioner=[
            CudaPartitioner([CudaBackend.generate_method_name_compile_spec("forward")])
        ],
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    ).to_executorch()
    # With native FP4, export traces the fused op; elsewhere the linear route.
    assert bool(calls) == _has_native_fp4()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "gated_linear.pte"
        with path.open("wb") as output:
            lowered.write_to_file(output)
        lowered.write_tensor_data_to_file(folder)
        data = next(Path(folder).glob("*.ptd"))
        from executorch.export.utils import is_fbcode

        if is_fbcode():
            # The in-process runtime in fbcode has no CUDA backend.
            return
        from executorch.runtime import Runtime

        method = (
            Runtime.get()
            .load_program(str(path), data_path=str(data))
            .load_method("forward")
        )
        w = module.weight
        weight = CudaNVFP4Tensor(
            w.qdata.cuda(), w.scale.cuda(), w.per_tensor_scale.cuda()
        )
        for rows in (1, 5, 17, 64):
            value = torch.randn(rows, 192, dtype=x.dtype)
            reference = (
                w4a4_gated_reference
                if nvfp4_quantized_gemm._has_native_fp4_conversion()
                else emulated_gated_reference
            )
            expected = reference(value.cuda(), weight).to(x.dtype)
            actual = method.execute([value])[0].cpu()
            torch.testing.assert_close(actual, expected.cpu(), rtol=0.03, atol=0.04)


@CUDA
def test_gated_linear_dequant_prefill_pte(monkeypatch):
    """Without native FP4 (the dispatch's view, so any GPU runs it), auto gated
    prefill of a fused weight with per-row global scales asks the linear for
    FP32 projections, which dequant + matmul does not serve (AOTI's
    Triton-only GEMM backend cannot lower an FP32-output matmul): every M up to
    the bound (256) takes the NVFP4-activation GEMM's FP32 output and is
    SiLU-gated once; the lowered program matches the reference."""
    monkeypatch.setattr(nvfp4_dispatch, "_has_native_fp4", lambda: False)
    routes = []
    dequant_linear = nvfp4_dispatch._dequant_linear

    def spy(flat, w, *args):
        routes.append(tuple(w.shape))
        return dequant_linear(flat, w, *args)

    monkeypatch.setattr(nvfp4_dispatch, "_dequant_linear", spy)
    module = GatedLinear().eval()
    x = torch.randn(100, 192, dtype=torch.bfloat16)
    exported = torch.export.export(
        module,
        (x,),
        dynamic_shapes=({0: torch.export.Dim("tokens", min=5, max=256)},),
        strict=True,
    )
    lowered = to_edge_transform_and_lower(
        exported,
        partitioner=[
            CudaPartitioner([CudaBackend.generate_method_name_compile_spec("forward")])
        ],
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    ).to_executorch()
    assert routes == []
    from executorch.export.utils import is_fbcode

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "gated_dequant.pte"
        with path.open("wb") as output:
            lowered.write_to_file(output)
        lowered.write_tensor_data_to_file(folder)
        data = next(Path(folder).glob("*.ptd"))
        if is_fbcode():
            # The in-process runtime in fbcode has no CUDA backend.
            return
        from executorch.runtime import Runtime

        method = (
            Runtime.get()
            .load_program(str(path), data_path=str(data))
            .load_method("forward")
        )
        w = module.weight
        weight = CudaNVFP4Tensor(
            w.qdata.cuda(), w.scale.cuda(), w.per_tensor_scale.cuda()
        )
        assert weight.per_tensor_scale.numel() > 1
        for rows in (5, 64, 65, 256):
            value = torch.randn(rows, 192, dtype=x.dtype)
            reference = (
                w4a4_gated_reference
                if nvfp4_quantized_gemm._has_native_fp4_conversion()
                else emulated_gated_reference
            )
            expected = reference(value.cuda(), weight).to(x.dtype)
            actual = method.execute([value])[0].cpu()
            torch.testing.assert_close(actual, expected.cpu(), rtol=0.03, atol=0.04)


class GateUp(torch.nn.Module):
    def __init__(self, rows, split):
        super().__init__()
        torch.manual_seed(42)
        self.split = split
        self.register_buffer("q", torch.randint(0, 256, (70, 2112), dtype=torch.uint8))
        # Random block scales catch a gate/up row remap error.
        self.register_buffer(
            "s",
            (0.03 + torch.rand(70, 264) * 0.12)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8),
        )
        self.register_buffer(
            "pts", torch.linspace(0.1, 0.3, 70) if rows else torch.tensor([0.25])
        )

    def forward(self, x):
        return nvfp4_nvfp4_gate_up(x, self.q, self.s, self.pts, split_k=self.split)


@CUDA
@NATIVE_FP4
@pytest.mark.parametrize("row_scales", [False, True])
@pytest.mark.parametrize("split", [1, 2, 4, 8, 16, 32])
def test_gate_up_split_k_pte(row_scales, split):
    module = GateUp(row_scales, split).eval()
    x = torch.randn(17, 4224, dtype=torch.bfloat16)
    exported = torch.export.export(
        module,
        (x,),
        dynamic_shapes=({0: torch.export.Dim("tokens", min=1, max=64)},),
        strict=True,
    )
    lowered = to_edge_transform_and_lower(
        exported,
        partitioner=[
            CudaPartitioner([CudaBackend.generate_method_name_compile_spec("forward")])
        ],
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    ).to_executorch()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "gated.pte"
        with path.open("wb") as output:
            lowered.write_to_file(output)
        lowered.write_tensor_data_to_file(folder)
        data = next(Path(folder).glob("*.ptd"))
        from executorch.export.utils import is_fbcode

        if is_fbcode():
            # The in-process runtime in fbcode has no CUDA backend.
            return
        from executorch.runtime import Runtime

        method = (
            Runtime.get()
            .load_program(str(path), data_path=str(data))
            .load_method("forward")
        )
        for rows in (1, 5, 17, 37, 64):
            value = torch.randn(rows, 4224, dtype=x.dtype)
            projected = nvfp4_nvfp4_gemm(
                value.cuda(),
                module.q.cuda(),
                module.s.cuda(),
                module.pts.cuda(),
                split_k=split,
                output_dtype=torch.float32,
            )
            gate, up = projected.chunk(2, dim=1)
            actual = method.execute([value])[0].cpu()
            expected = (F.silu(gate) * up).to(actual.dtype).cpu()
            # The fused op SiLU-gates its FP32 projections and rounds once, as
            # the expected value does. Both GEMMs sum the same K16 products with
            # the same scales at this split, but tune their tiles independently,
            # so their FP32 sums may be added in a different order: allow rare
            # one-ulp differences and nothing larger.
            diff = (ordered_bits(actual) - ordered_bits(expected)).abs()
            assert int((diff > 1).sum()) == 0
            assert int((diff == 1).sum()) <= max(1, actual.numel() // 1000)


def ordered_bits(t):
    """BF16 values as integers in value order, so differences count ulps."""
    b = t.view(torch.int16).int()
    return torch.where(b < 0, -(b & 0x7FFF), b)


def unit_gate_up(device, act):
    """A gate/up weight whose gate and up projections of an input with 1 at
    columns 0 and 16 are both exactly 1 + 2**-8 in FP32: E2M1 1.0 under block
    scale 1 at column 0 and under block scale 2**-8 (E4M3 0x02) at column 16
    (NVFP4 activations quantize those inputs exactly)."""
    n, k = 32, 192
    q = torch.zeros(n, k // 2, dtype=torch.uint8)
    q[:, 0] = q[:, 8] = 0x02
    s = torch.full((n, k // 16), 0x38, dtype=torch.uint8)
    s[:, 1] = 0x02
    return CudaNVFP4Tensor(q, s, torch.ones(1), act_dtype=act).to(device)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
@pytest.mark.parametrize("act", ["nvfp4", "bf16"])
@pytest.mark.parametrize("m", [1, 5, 37])
def test_gated_linear_rounds_once(device, act, m):
    # silu(1 + 2**-8) * (1 + 2**-8) = 0.73755... rounds once to BF16
    # 0.73828125; rounding the projections to BF16 first (1.0) gives
    # silu(1) = 0.73046875.
    w = unit_gate_up(device, act)
    x = torch.zeros(m, 192, device=device, dtype=torch.bfloat16)
    x[:, 0] = x[:, 16] = 1
    out = gated(x, w)
    assert out.dtype == torch.bfloat16
    assert out.unique().tolist() == [0.73828125]
    one = torch.tensor(1 + 2**-8).bfloat16().float()
    assert (F.silu(one) * one).bfloat16().item() == 0.73046875


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
@pytest.mark.parametrize("act", ["nvfp4", "bf16"])
def test_gated_linear_differs_from_release_order(device, act):
    """The gated op rounds ``silu(gate) * up`` of FP32 projections once. A
    reference that rounds each projection to BF16 before FP32 gating (the
    release forward's order) differs in the last bit of many outputs: on real
    gate/up weight slices (K = 6656) with dynamic NVFP4 activations, 8,204 of
    23,328 outputs, 0.33% relative L2. Synthetic data of the same shape give
    about half the outputs and 0.3-0.4%, pooled over the three row counts
    (a single row varies more). This documents the difference; it is not an
    accuracy bound."""
    generator = torch.Generator(device=device).manual_seed(17)
    n, k = 96, 6656
    q = torch.randint(
        0, 256, (n, k // 2), dtype=torch.uint8, device=device, generator=generator
    )
    s = (
        (0.03 + torch.rand(n, k // 16, device=device, generator=generator) * 0.12)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    scale = torch.tensor([0.25], device=device)
    w = CudaNVFP4Tensor(q, s, scale, act_dtype=act)
    outs, releases = [], []
    for m in (1, 16, 64):
        x = torch.randn(m, k, device=device, generator=generator).bfloat16()
        out = gated(x, w).float()
        policy = nvfp4_policy()
        if device == "cpu":
            projected = nvfp4_dispatch._reference_linear(x, w, torch.float32)
        else:
            projected = nvfp4_dispatch._nvfp4_linear(x, w, policy, fp32_output=True)
        gate, up = projected.chunk(2, dim=-1)
        single = (F.silu(gate) * up).bfloat16().float()
        release = (F.silu(gate.bfloat16().float()) * up.bfloat16().float()).bfloat16()
        release = release.float()
        # The op is the single-rounding result (rare one-ulp differences where
        # the fused native kernel sums its K tiles in another order).
        assert float((out != single).float().mean()) <= 0.01
        outs.append(out.flatten())
        releases.append(release.flatten())
    out, release = torch.cat(outs), torch.cat(releases)
    share = float((out != release).float().mean())
    rel_l2 = float((out - release).norm() / release.norm())
    assert 0.2 < share < 0.7, share
    assert 1e-3 < rel_l2 < 1e-2, rel_l2
