# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""``act_dtype="mxfp8"``: MXFP8 activations x NVFP4 weights converted to
MXFP8 (``triton::nvfp4_mxfp8``) for every M, native on SM120, an exact
emulation of the same grid elsewhere."""

import io
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import executorch.backends.cuda.quantize_op_dispatch  # noqa: F401
import pytest
import torch
import torch.nn.functional as F
import triton
from executorch.backends.cuda.nvfp4_tensor import (
    ACT_DTYPES,
    CudaNVFP4Tensor,
    mxfp8_qdq_reference,
    nvfp4_quantize_activation_reference,
    nvfp4_to_mxfp8_weight_reference,
)
from executorch.backends.cuda.quantize_op_dispatch import nvfp4_dispatch
from executorch.backends.cuda.quantize_op_dispatch.nvfp4_dispatch import (
    nvfp4_gated_linear,
    nvfp4_policy,
)
from executorch.backends.cuda.tests.nvfp4_test_utils import (
    dynamic_rows,
    fake_gpu,
    ROCM_CAPABILITIES,
    shards,
)
from executorch.backends.cuda.triton.kernels import nvfp4_mxfp8 as MX
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

CUDA = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)
ROWS = [1, 2, 4, 16, 17, 64, 128, 512]


def native_mx():
    return (
        torch.cuda.is_available()
        and torch.version.hip is None
        and (
            torch.cuda.get_device_capability() in ((10, 0), (10, 3))
            or torch.cuda.get_device_capability()[0] >= 12
        )
    )


NATIVE = pytest.mark.skipif(not native_mx(), reason="native MXFP8 MMA required")


@pytest.fixture(autouse=True)
def default_policy(monkeypatch):
    for name in (
        "ET_CUDA_NVFP4_PREFILL_OUTPUT",
        "ET_CUDA_NVFP4_PREFILL_IMPL",
        "ET_CUDA_NVFP4_SMALL_M",
    ):
        monkeypatch.delenv(name, raising=False)


def quantized(n, k, device="cpu", seed=0, row_gs=False, outliers=True):
    """A gaussian weight quantized as the spec quantizer does (global scale
    ``2688 / amax`` per tensor or, with ``row_gs``, per row), carrying it as
    ``global_scale`` and ``1 / gs`` as ``per_tensor_scale``."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(n, k, generator=g) * 0.02
    if outliers:
        w[:, ::37] *= 20
    amax = w.abs().amax(1, keepdim=True) if row_gs else w.abs().amax().reshape(1, 1)
    gs = (torch.ones_like(amax) / amax) * 2688.0
    if row_gs:
        parts = [
            nvfp4_quantize_activation_reference(w[i : i + 1], 1 / gs[i])
            for i in range(n)
        ]
        q, s = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
    else:
        q, s, _ = nvfp4_quantize_activation_reference(w, 1 / gs)
    gs = gs.reshape(-1)
    return CudaNVFP4Tensor(
        q.to(device),
        s.to(device),
        (1 / gs).to(device),
        act_dtype="mxfp8",
        global_scale=gs.to(device),
    )


def stress(n, k, device="cpu", seed=0):
    """Every finite E4M3 scale byte (zero included) and every E2M1 code."""
    g = torch.Generator().manual_seed(seed)
    q = torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8)
    s = torch.randint(0, 256, (n, k // 16), generator=g, dtype=torch.uint8)
    s[(s & 0x7F) == 0x7F] -= 1
    s[:, ::7] = 0
    pts = torch.tensor([0.75])
    return CudaNVFP4Tensor(
        q.to(device), s.to(device), pts.to(device), act_dtype="mxfp8"
    )


def without_gs(w):
    return CudaNVFP4Tensor(w.qdata, w.scale, w.per_tensor_scale, act_dtype=w.act_dtype)


def with_gs(w, gs):
    return CudaNVFP4Tensor(
        w.qdata,
        w.scale,
        w.per_tensor_scale,
        act_dtype=w.act_dtype,
        global_scale=gs,
    )


def weights(device):
    """No global scale, a scalar one, per-row ones (as after fusing parts
    with different scales), and the stress bytes under a large and a small
    global scale."""
    w = quantized(96, 512, device)
    s = stress(64, 512, device)
    return {
        "pts": without_gs(w),
        "gs": w,
        "row_gs": quantized(96, 512, device, seed=1, row_gs=True),
        "stress": s,
        "stress_gs_large": with_gs(s, torch.tensor([[3.0e4]], device=device)),
        "stress_gs_small": with_gs(s, torch.tensor([[1.0 / 3.0]], device=device)),
    }


def grid_product(x, w):
    """FP64 product of the reference activations and weights on the grid."""
    a = mxfp8_qdq_reference(x).double()
    b = nvfp4_to_mxfp8_weight_reference(w.qdata, w.scale, w.global_scale).double()
    out = a @ b.T
    if w.global_scale is None:
        out = out * w.per_tensor_scale.double().reshape(1, -1)
    return out


def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


# CPU: attribute, serialization, references, dispatch on fake tensors.


def test_act_dtype_attribute_and_serialization():
    assert "mxfp8" in ACT_DTYPES
    w = quantized(64, 256)
    assert w.with_act_dtype("bf16").with_act_dtype("mxfp8").act_dtype == "mxfp8"
    assert w.to(torch.float16).act_dtype == "mxfp8"
    fused = CudaNVFP4Tensor.fuse_along_output([w, quantized(32, 256, seed=3)])
    assert fused.act_dtype == "mxfp8" and fused.global_scale.shape == (96,)
    buffer = io.BytesIO()
    torch.save({"w": w}, buffer)
    buffer.seek(0)
    loaded = torch.load(buffer, weights_only=True)["w"]
    assert loaded.act_dtype == "mxfp8"
    assert torch.equal(loaded.global_scale, w.global_scale)
    assert torch.equal(loaded.qdata, w.qdata)
    odd = shards(208)[0]
    with pytest.raises(ValueError, match="mxfp8 requires K % 32"):
        odd.with_act_dtype("mxfp8")


def test_rejects_fp16_activations_and_transposes():
    w = quantized(64, 256)
    with pytest.raises(TypeError, match="MXFP8"):
        F.linear(torch.randn(3, 256, dtype=torch.float16), w)
    with pytest.raises(RuntimeError, match="activation quantization"):
        torch.randn(3, 256, dtype=torch.bfloat16) @ w.t()
    gated = CudaNVFP4Tensor.fuse_along_output([w, quantized(64, 256, seed=1)])
    with pytest.raises(TypeError, match="MXFP8"):
        nvfp4_gated_linear(
            torch.randn(3, 256, dtype=torch.float16), gated, *nvfp4_policy()
        )


def _ceil_log2_f64(r):
    return -126 if r == 0 else max(-126, min(127, math.ceil(math.log2(r))))


@pytest.mark.parametrize("name", ["pts", "gs", "row_gs", "stress", "stress_gs_large"])
def test_weight_reference_matches_its_definition(name):
    """The host reference against a per-group FP64 restatement of the rule:
    block factors c, exponent ceil(log2(6 max|c| / 448)), source values
    ``dequantize()``'s weights (with ``global_scale``) or e2m1 * s16, then
    E4M3 RNE satfinite of value * 2**-e."""
    w = weights("cpu")[name]
    ref = nvfp4_to_mxfp8_weight_reference(w.qdata, w.scale, w.global_scale)
    n, k = w.shape
    s = w.scale.view(torch.float8_e4m3fn).float()
    if w.global_scale is None:
        c = s.double()
        unit = CudaNVFP4Tensor(w.qdata, w.scale, torch.ones(1))
        values = unit.dequantize(torch.float64)
    else:
        c = (s / w.global_scale.reshape(-1, 1).expand_as(s)).double()
        values = w.dequantize(torch.bfloat16).double()
    cmax = c.abs().reshape(n, k // 32, 2).amax(2)
    e = torch.tensor(
        [[_ceil_log2_f64(6 * v / 448) for v in row] for row in cmax.tolist()],
        dtype=torch.float64,
    )
    scaled = values.reshape(n, k // 32, 32) * torch.exp2(-e)[..., None]
    expected = scaled.clamp(-448, 448).to(torch.float8_e4m3fn).double()
    expected = (expected * torch.exp2(e)[..., None]).reshape(n, k)
    assert torch.equal(ref.double(), expected)


def test_weight_conversion_moves_at_most_half_an_ulp():
    w = quantized(128, 1024)
    ref = nvfp4_to_mxfp8_weight_reference(w.qdata, w.scale, w.global_scale)
    exact = w.dequantize(torch.float32)
    nz = exact != 0
    err = ((ref - exact).abs() / exact.abs().clamp_min(1e-30))[nz]
    assert 0 < err.max().item() <= 1 / 16 + 1e-6
    assert bool((ref[~nz] == 0).all())


@pytest.mark.parametrize("gated", [False, True])
def test_cpu_fallback_emulates_the_grid(gated):
    w = quantized(64, 256)
    x = torch.randn(5, 256, dtype=torch.bfloat16)
    if not gated:
        out = F.linear(x, w)
        assert out.dtype == torch.bfloat16
        assert rel(out, grid_product(x, w)) < 4e-3
        assert rel(F.linear(x.float(), w), grid_product(x.float(), w)) < 1e-6
        return
    up = quantized(64, 256, seed=1)
    fused = CudaNVFP4Tensor.fuse_along_output([w, up])
    out = nvfp4_gated_linear(x, fused, *nvfp4_policy())
    projected = nvfp4_dispatch._reference_linear(x, fused, torch.float32)
    expected = F.silu(projected[:, :64]) * projected[:, 64:]
    torch.testing.assert_close(out, expected.bfloat16(), rtol=8e-3, atol=1e-6)


def record(monkeypatch, calls):
    def run(x, qdata, scale, pts, gs=None, output_dtype=None):
        calls.append(("nvfp4_mxfp8", gs is not None, output_dtype))
        return x.new_empty((x.shape[0], qdata.shape[0]), dtype=output_dtype)

    monkeypatch.setattr(MX, "nvfp4_mxfp8", run)


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("rows", ROWS)
def test_every_m_takes_the_native_op(rows, native, monkeypatch):
    calls = []
    record(monkeypatch, calls)
    monkeypatch.setattr(nvfp4_dispatch, "_has_native_fp4", lambda: native)
    fake = FakeTensorMode()
    with fake:
        for dtype in (torch.bfloat16, torch.float32):
            x = fake.from_tensor(torch.randn(rows, 256, dtype=dtype))
            out = F.linear(x, fake.from_tensor(quantized(64, 256)))
            assert out.dtype == dtype and out.shape == (rows, 64)
    assert calls == [
        ("nvfp4_mxfp8", True, torch.bfloat16),
        ("nvfp4_mxfp8", True, torch.float32),
    ]


def test_every_policy_takes_the_native_op(monkeypatch):
    calls = []
    record(monkeypatch, calls)
    fake = FakeTensorMode()
    w = fake.from_tensor(quantized(64, 256))
    for env in (
        {"ET_CUDA_NVFP4_PREFILL_IMPL": "dequant"},
        {"ET_CUDA_NVFP4_PREFILL_IMPL": "kernel"},
        {"ET_CUDA_NVFP4_SMALL_M": "0"},
        {"ET_CUDA_NVFP4_PREFILL_OUTPUT": "fp32"},
    ):
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        with fake:
            for rows in (1, 8, 300):
                x = torch.randn(rows, 256, dtype=torch.bfloat16)
                F.linear(fake.from_tensor(x), w)
        for name in env:
            monkeypatch.delenv(name)
    assert {name for name, *_ in calls} == {"nvfp4_mxfp8"} and len(calls) == 12
    fp32 = [dtype for *_, dtype in calls[9:]]
    assert fp32 == [torch.bfloat16, torch.float32, torch.float32]


@pytest.mark.parametrize("rows", [1, 17, 300])
def test_gated_projection_rounds_once(rows, monkeypatch):
    calls = []
    record(monkeypatch, calls)
    fused = CudaNVFP4Tensor.fuse_along_output(
        [quantized(64, 256), quantized(64, 256, seed=1)]
    )
    fake = FakeTensorMode()
    with fake:
        x = fake.from_tensor(torch.randn(rows, 256, dtype=torch.bfloat16))
        out = nvfp4_gated_linear(x, fake.from_tensor(fused), *nvfp4_policy())
    assert calls == [("nvfp4_mxfp8", True, torch.float32)]
    assert out.shape == (rows, 64) and out.dtype == torch.bfloat16


def test_small_m_configs_by_rows():
    named = {"K": 6656, "SPLIT_K": 1}
    configs = MX._mxfp8_gemm.configs
    small = MX._prune_native(configs, {**named, "M": 64})
    large = MX._prune_native(configs, {**named, "M": 65})
    assert small and all(c.kwargs["BM"] <= 64 for c in small)
    assert all(c in MX._NATIVE_SMALL_M_CONFIGS for c in small)
    assert large and all(c in MX._NATIVE_CONFIGS for c in large)


def compile_offline(fn, arch, signature, constants, **options):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.runtime.jit import JITFunction

    while not isinstance(fn, JITFunction):
        fn = fn.fn
    names = fn.arg_names
    source = ASTSource(
        fn=fn,
        signature={
            name: "constexpr" if name in constants else signature[name]
            for name in names
            if name in constants or name in signature
        },
        constexprs={(names.index(k),): v for k, v in constants.items()},
    )
    return triton.compile(source, target=GPUTarget("cuda", arch, 32), options=options)


@pytest.mark.skipif(torch.version.hip is not None, reason="CUDA Triton required")
@pytest.mark.parametrize("arch", [100, 103])
def test_sm100_block_scaled_mma(arch):
    from executorch.backends.cuda.triton.kernels.nvfp4_gated_gemm import (
        _gate_up_sm100,
        _gate_up_sm100_small,
    )
    from executorch.backends.cuda.triton.kernels.nvfp4_quantized_gemm import (
        _w4a4_sm100,
        _w4a4_sm100_small,
    )

    mxfp8 = (MX._mxfp8_gemm_sm100, MX._mxfp8_gemm_sm100_short)
    fp4 = (_w4a4_sm100, _w4a4_sm100_small, _gate_up_sm100, _gate_up_sm100_small)
    for kernel in (*fp4, *mxfp8):
        mx = kernel in mxfp8
        signature = {
            **dict.fromkeys(("A", "AS", "B", "BS"), "*u8"),
            "PTS": "*fp32",
            "C": "*bf16",
            "M": "i32",
        }
        signature["GSP" if mx else "AG"] = "*fp32"
        for config in kernel.configs:
            constants = dict(N=512, K=1024, SPLIT_K=1, ROW_PTS=True, **config.kwargs)
            if mx:
                constants.update(GS=True, ROW_GS=True)
            compiled = compile_offline(
                kernel,
                arch,
                signature,
                constants,
                num_warps=config.num_warps,
                num_stages=config.num_stages,
            )
            kind = (
                "mxf8f6f4.block_scale.block32" if mx else "mxf4nvf4.block_scale.block16"
            )
            assert "tcgen05.mma.cta_group::1.kind::" + kind in compiled.asm["ptx"]


@pytest.mark.parametrize("split_k", [1, 4])
@pytest.mark.parametrize(
    "capability,hip,sm100",
    [
        ((9, 0), None, False),
        ((10, 0), None, True),
        ((10, 3), None, True),
        ((12, 0), None, False),
        *((capability, "6.2", False) for capability in ROCM_CAPABILITIES),
    ],
)
def test_dynamic_rows_launch_one_tile(capability, hip, sm100, split_k, monkeypatch):
    """A dynamic M launches two tiles on SM100 and SM103, of which one has an
    empty grid at any M, and one everywhere else."""
    launches = []

    class Kernel:
        def __init__(self, kernel):
            self.kernel = kernel

        def __getitem__(self, grid):
            return lambda *args, **flags: launches.append((self.kernel, grid))

    monkeypatch.setattr(MX, "_check_split", lambda *args, **kwargs: None)
    monkeypatch.setattr(MX, "wrap_triton", Kernel)
    monkeypatch.setattr(
        MX,
        "launch_nvfp4_kernel",
        lambda kernel, grid, *args, **flags: launches.append((kernel, grid)),
    )
    mode = FakeTensorMode(shape_env=ShapeEnv())
    x = dynamic_rows(mode, torch.empty((4096, 4096), dtype=torch.bfloat16), 4096)
    weight = [
        mode.from_tensor(tensor, static_shapes=True)
        for tensor in (
            torch.empty((6656, 2048), dtype=torch.uint8),
            torch.empty((6656, 256), dtype=torch.uint8),
            torch.ones(1),
            torch.ones(1),
        )
    ]
    with fake_gpu(capability, hip), mode:
        MX._launch_native_impl(
            x, *weight, 4096, split_k=split_k, output_dtype=torch.bfloat16
        )
    short, tuned = MX._mxfp8_gemm_sm100_short, MX._mxfp8_gemm_sm100
    expected = [short, tuned] if sm100 else [MX._mxfp8_gemm]
    launches = [
        (kernel, grid)
        for kernel, grid in launches
        if kernel in (short, tuned, MX._mxfp8_gemm)
    ]
    assert [kernel for kernel, _ in launches] == expected
    symbol = x.shape[0].node.expr
    for rows in (1, 128, 129, 256, 257, 834, 4096):
        programs = []
        for kernel, grid in launches:
            columns = 64 if kernel is short else 128
            count, splits = grid({"BM": 128, "BN": columns})
            assert splits == split_k
            programs.append(int(count.node.expr.subs(symbol, rows)))
        blocks = triton.cdiv(rows, 128)
        if not sm100:
            assert programs == [blocks * 52]
        elif rows <= 256:
            assert programs == [blocks * 104, 0]
        else:
            assert programs == [0, blocks * 52]


@pytest.mark.skipif(torch.version.hip is not None, reason="CUDA Triton required")
@pytest.mark.parametrize("gs", [False, True])
def test_every_config_compiles_for_sm120(gs):
    """CI has no SM120 GPU: build the native GEMM for sm_120 offline."""
    signature = {
        "A": "*u8",
        "AS": "*u8",
        "B": "*u8",
        "BS": "*u8",
        "PTS": "*fp32",
        "GSP": "*fp32",
        "C": "*bf16",
        "M": "i32",
    }
    for config in MX._mxfp8_gemm.configs:
        constants = {"N": 512, "K": 1024, "SPLIT_K": 1, "ROW_PTS": True}
        constants.update(GS=gs, ROW_GS=gs, **config.kwargs)
        compile_offline(
            MX._mxfp8_gemm,
            120,
            signature,
            constants,
            num_warps=config.num_warps,
            num_stages=config.num_stages,
        )


@pytest.mark.skipif(torch.version.hip is not None, reason="CUDA Triton required")
@pytest.mark.parametrize("gs", [False, True])
def test_emulation_kernels_compile_for_sm80(gs):
    """Below SM89 Triton has no E4M3 type: the emulation's kernels must build
    for sm_80 with the software E4M3 decode (export analyzes them there)."""
    for x in ("*bf16", "*fp32"):
        compile_offline(
            MX._mxfp8_qdq_kernel,
            80,
            {"X": x, "Y": "*fp32"},
            {"K": 512, "BK": 512, "NATIVE_E4M3": False},
            num_warps=8,
        )
    compile_offline(
        MX._dequant_mxfp8_kernel,
        80,
        {
            "Q": "*u8",
            "S": "*u8",
            "GSP": "*fp32" if gs else "*u8",
            "Y": "*fp32",
            "N": "i32",
        },
        {"K": 512, "BN": 32, "BK": 128, "NATIVE_E4M3": False, "GS": gs, "ROW_GS": gs},
        num_warps=4,
    )


# CUDA (emulation without native MX, native on SM120).


def code_reference(x):
    """E4M3 codes and UE8M0 bytes of the MXFP8 activation quantizer (NaN
    elements excluded: their code is 0x7F with either sign)."""
    m, k = x.shape
    blocks = x.float().reshape(m, k // 32, 32)
    amax = torch.where(blocks.isnan(), 0.0, blocks.abs()).amax(2)
    bits = (amax / torch.full_like(amax, 448.0)).view(torch.int32)
    ex = (bits >> 23) & 255
    e = ex - 127 + ((bits & 0x7FFFFF) != 0).int()
    e = torch.where(ex == 0, -126, e).clamp(-126, 127)
    p = ((1 - e + 127) << 23).to(torch.int32).view(torch.float32)[..., None]
    q = (blocks * p * 0.5).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    return q.reshape(m, k), (e + 127).to(torch.uint8)


def edge_activations(dtype, device="cuda"):
    torch.manual_seed(0)
    x = torch.randn(8, 3072, device=device) * torch.logspace(-6, 3, 3072, device=device)
    x[0, :32] = 0
    x[1, 5] = float("nan")
    x[2, 40] = float("inf")
    x[3, :32] *= 1e-30
    x[4, 64:96] = 448 * 2.0 ** torch.arange(32, device=device) / 2**20
    x[5, 96] = float("inf")
    x[5, 97] = 2.0**120
    b = torch.tensor([448.0 * 2.0**j for j in range(-20, 10)], device=device)
    bits = b.to(torch.bfloat16).view(torch.int16)
    edge = torch.stack([bits, bits + 1, bits - 1], 1).reshape(-1).view(torch.bfloat16)
    x[6, : edge.numel() * 32 : 32] = edge.float()
    return x.to(dtype)


@CUDA
@pytest.mark.parametrize("software", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_activation_codes_match_the_qdq_values(dtype, software, monkeypatch):
    """Codes and scales from the shared quantizer: equal to the torch
    reference, and decoding them gives the emulation's quantize-dequantized
    FP32 operand (and ``mxfp8_qdq_reference``) bit for bit."""
    if software:
        monkeypatch.setattr(MX, "_has_native_e4m3", lambda: False)
    x = edge_activations(dtype)
    q, s = MX.mxfp8_quantize_activation(x)
    rq, rs = code_reference(x)
    nan = x.isnan()
    assert torch.equal(s, rs.cuda())
    assert torch.equal(q[~nan], rq.cuda()[~nan])
    assert bool(((q[nan] & 0x7F) == 0x7F).all())
    decoded = (
        q.view(torch.float8_e4m3fn).float().reshape(8, 96, 32)
        * torch.exp2(s.float() - 127)[..., None]
    )
    qdq = torch.empty(x.shape, device=x.device, dtype=torch.float32)
    MX._mxfp8_qdq_kernel[(x.shape[0],)](
        x,
        qdq,
        x.shape[1],
        1 << (x.shape[1] - 1).bit_length(),
        MX._has_native_e4m3(),
        num_warps=8,
    )
    assert torch.equal(qdq.nan_to_num(0.0), mxfp8_qdq_reference(x).nan_to_num(0.0))
    finite = ~nan & qdq.isfinite()
    assert torch.equal(decoded.reshape(8, 3072)[finite], qdq[finite])
    assert torch.equal(qdq.isnan(), nan)


@CUDA
@pytest.mark.parametrize("software", [False, True])
@pytest.mark.parametrize("name", list(weights("cpu")))
def test_emulation_weight_grid_matches_reference(name, software, monkeypatch):
    if software:
        monkeypatch.setattr(MX, "_has_native_e4m3", lambda: False)
    w = weights("cuda")[name]
    grid = MX.nvfp4_dequant_mxfp8(w.qdata, w.scale, w.global_scale).float()
    ref = nvfp4_to_mxfp8_weight_reference(w.qdata, w.scale, w.global_scale)
    assert torch.equal(grid, ref)
    cpu = weights("cpu")[name]
    host = nvfp4_to_mxfp8_weight_reference(cpu.qdata, cpu.scale, cpu.global_scale)
    assert torch.equal(ref.cpu(), host)


@CUDA
@pytest.mark.parametrize("rows", [1, 4, 16, 64, 512])
@pytest.mark.parametrize("name", ["pts", "gs", "row_gs", "stress_gs_small"])
def test_op_matches_the_grid_product(name, rows):
    w = weights("cuda")[name]
    torch.manual_seed(rows)
    x = torch.randn(rows, w.shape[1], device="cuda")
    x[:, ::29] *= 30
    ref = grid_product(x, w)
    for dtype in (torch.bfloat16, torch.float32):
        out = MX.nvfp4_mxfp8(
            x.to(dtype),
            w.qdata,
            w.scale,
            w.per_tensor_scale,
            w.global_scale,
            output_dtype=torch.float32,
        )
        assert rel(out, grid_product(x.to(dtype), w)) < 1e-5, dtype
    out = F.linear(x.bfloat16(), w)
    assert out.dtype == torch.bfloat16
    assert rel(out, grid_product(x.bfloat16(), w)) < 4e-3
    assert rel(F.linear(x, w), ref) < 1e-5


class _Linear(torch.nn.Module):
    def __init__(self, w, gated=False):
        super().__init__()
        self.gated = gated
        self.register_buffer("weight", w)

    def forward(self, x):
        if self.gated:
            return nvfp4_gated_linear(x, self.weight, *nvfp4_policy())
        return F.linear(x, self.weight)


def exported_triton_ops(module, x, dynamic):
    shapes = ({0: torch.export.Dim("m", min=1, max=4096)},) if dynamic else None
    ep = torch.export.export(module, (x,), dynamic_shapes=shapes, strict=True)
    ep = ep.run_decompositions({})
    return ep, {
        str(node.target).split(".")[1]
        for node in ep.graph.nodes
        if node.op == "call_function" and str(node.target).startswith("triton.")
    }


@CUDA
@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("rows", ROWS + ["dynamic"])
def test_export_traces_only_the_native_op(rows, gated):
    w = quantized(128, 256, "cuda")
    if gated:
        w = CudaNVFP4Tensor.fuse_along_output([w, quantized(128, 256, "cuda", seed=1)])
    dynamic = rows == "dynamic"
    x = torch.randn(64 if dynamic else rows, 256, device="cuda", dtype=torch.bfloat16)
    _, ops = exported_triton_ops(_Linear(w, gated), x, dynamic)
    expected = {"nvfp4_mxfp8"} | ({"nvfp4_silu_mul"} if gated else set())
    assert ops == expected, ops


def assert_matches_eager(actual, eager):
    assert actual.dtype == eager.dtype and actual.shape == eager.shape
    assert rel(actual, eager) < 4e-3
    ulp = torch.finfo(torch.bfloat16).eps * eager.float().abs().max()
    assert (actual.float() - eager.float()).abs().max() <= 2 * ulp


def _executorch_cuda_backend_loaded():
    if not os.path.exists("/proc/self/maps"):
        return False
    with open("/proc/self/maps") as maps:
        return "aoti_cuda_shims" in maps.read()


@CUDA
@pytest.mark.parametrize("gated", [False, True])
def test_aoti_runs_and_matches_eager(gated):
    """AOTI with the CUDA backend's GEMM setting (Triton templates only). In a
    process that has already loaded ExecuTorch's CUDA backend (a .pte test ran
    first), calling a torch AOTI package crashes, so the test then reruns
    itself in a fresh interpreter."""
    if _executorch_cuda_backend_loaded():
        test = f"{__file__}::test_aoti_runs_and_matches_eager[{gated}]"
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", test],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-2000:]
        return
    w = quantized(96, 256, "cuda", row_gs=True)
    if gated:
        w = CudaNVFP4Tensor.fuse_along_output([w, quantized(96, 256, "cuda", seed=1)])
    module = _Linear(w, gated).eval()
    x = torch.randn(48, 256, device="cuda", dtype=torch.bfloat16)
    ep = torch.export.export(
        module,
        (x,),
        dynamic_shapes=({0: torch.export.Dim("m", min=1, max=512)},),
        strict=True,
    )
    from executorch.backends.cuda.cuda_backend import (
        _allow_triton_templates_on_small_gpus,
    )

    with tempfile.TemporaryDirectory() as tmp:
        with _allow_triton_templates_on_small_gpus():
            path = torch._inductor.aoti_compile_and_package(
                ep,
                package_path=str(Path(tmp) / "mxfp8.pt2"),
                inductor_configs={
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                },
            )
        from executorch.export.utils import is_fbcode

        if is_fbcode():
            # Running the program is skipped in fbcode.
            return
        compiled = torch._inductor.aoti_load_package(path)
        for rows in (1, 5, 48, 200, 256, 257, 400):
            value = torch.randn(rows, 256, device="cuda", dtype=torch.bfloat16)
            assert_matches_eager(compiled(value), module(value))


@CUDA
@pytest.mark.parametrize("gated", [False, True])
def test_pte_runs_and_matches_eager(gated):
    from executorch.backends.cuda.cuda_backend import CudaBackend
    from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
    from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower
    from executorch.export.utils import is_fbcode

    w = quantized(96, 256, "cuda")
    if gated:
        w = CudaNVFP4Tensor.fuse_along_output([w, quantized(96, 256, "cuda", seed=1)])
    module = _Linear(w, gated).eval()
    x = torch.randn(48, 256, device="cuda", dtype=torch.bfloat16)
    lowered = to_edge_transform_and_lower(
        torch.export.export(
            module,
            (x,),
            dynamic_shapes=({0: torch.export.Dim("m", min=1, max=512)},),
            strict=True,
        ),
        partitioner=[
            CudaPartitioner([CudaBackend.generate_method_name_compile_spec("forward")])
        ],
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    ).to_executorch()
    if is_fbcode():
        # The in-process runtime in fbcode has no CUDA backend.
        return
    from executorch.runtime import Runtime

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "mxfp8.pte"
        with path.open("wb") as f:
            lowered.write_to_file(f)
        lowered.write_tensor_data_to_file(tmp)
        data = next(Path(tmp).glob("*.ptd"))
        method = (
            Runtime.get()
            .load_program(str(path), data_path=str(data))
            .load_method("forward")
        )
        for rows in (1, 5, 48, 200, 256, 257, 400):
            value = torch.randn(rows, 256, dtype=torch.bfloat16)
            actual = method.execute([value])[0].cpu()
            assert_matches_eager(actual, module(value.cuda()).cpu())


# SM120: the native kernel against the emulation's grid.


@NATIVE
@pytest.mark.parametrize("name", list(weights("cpu")))
def test_native_grid_readout(name):
    """One-hot activation rows (exact 2**8 MXFP8 elements): the FP32 output is
    the converted weight, bit for bit the emulation's grid, for M = K and
    small-M slices, unsplit and split."""
    w = weights("cuda")[name]
    k = w.shape[1]
    one = torch.ones(1, 1, device="cuda")
    grid = MX.nvfp4_dequant_mxfp8(w.qdata, w.scale, w.global_scale).float()
    eye = torch.eye(k, device="cuda", dtype=torch.bfloat16)
    for rows in (k, 64, 16, 4, 1):
        for split_k in (1, 4):
            out = torch.cat(
                [
                    MX.nvfp4_mxfp8(
                        eye[i : i + rows].contiguous(),
                        w.qdata,
                        w.scale,
                        one if w.global_scale is None else w.per_tensor_scale,
                        w.global_scale,
                        output_dtype=torch.float32,
                        split_k=split_k,
                    )
                    for i in range(0, k, rows)
                ]
            )
            assert torch.equal(out.t(), grid), (rows, split_k)


@NATIVE
@pytest.mark.parametrize("rows", [1, 4, 16, 64, 512])
@pytest.mark.parametrize("name", ["pts", "gs", "row_gs", "stress_gs_small"])
def test_native_matches_emulation(name, rows):
    w = weights("cuda")[name]
    torch.manual_seed(rows)
    x = torch.randn(rows, w.shape[1], device="cuda")
    x[:, ::29] *= 30
    args = (w.qdata, w.scale, w.per_tensor_scale, w.global_scale)
    for dtype in (torch.bfloat16, torch.float32):
        native = MX.nvfp4_mxfp8(x.to(dtype), *args, output_dtype=torch.float32)
        emulated = MX._emulated_native(x.to(dtype), *args, torch.float32)
        assert rel(native, emulated) < 1e-5, dtype
        for split_k in (2, 4):
            split = MX.nvfp4_mxfp8(
                x.to(dtype), *args, output_dtype=torch.float32, split_k=split_k
            )
            assert rel(split, emulated) < 1e-5, (dtype, split_k)
