# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Static NVFP4 activation scales (``act_per_tensor_scale``) reach the
activation quantizer on every route: each output equals the product of the
torch reference quantizer's activations with the static scale and the exact
weights (up to FP32 accumulation and the route's output roundings), and
misses the dynamic-scale reference on inputs that saturate the static block
scales. The serialized-program test lowers a gated MLP through AOTI and
checks its outputs against eager with the static scales, dynamic scales and
perturbed static scales."""

import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from executorch.backends.cuda.nvfp4_tensor import (
    CudaNVFP4Tensor,
    nvfp4_folded_activation_reference,
    nvfp4_quantize_activation_reference,
)
from executorch.backends.cuda.quantize_op_dispatch import nvfp4_dispatch
from executorch.backends.cuda.quantize_op_dispatch.nvfp4_dispatch import (
    nvfp4_gated_linear,
    nvfp4_policy,
)
from executorch.backends.cuda.tests.test_nvfp4_act_numerics import (
    folds,
    route_ops,
    ROUTES,
    TritonOps,
    within,
)
from executorch.backends.cuda.triton.kernels import (
    nvfp4_dp4a_gemv,
    nvfp4_gated_gemm,
    nvfp4_quantized_gemm as kernels,
    nvfp4_small_m_gemm,
)
from executorch.extension.llm.export.nvfp4 import ExportableNVFP4Tensor

CUDA = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)
K = 512
# gs = 1024: blocks whose amax exceeds 6 * 448 / 1024 = 2.625 saturate, so
# the outlier columns below quantize far from their dynamic-scale values.
STATIC = 2.0**-10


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


def weight(n, k, act=None, device="cuda", seed=0, unaligned=False):
    """NVFP4 weights whose values are exact in BF16 (E4M3 block scales in
    [0.5, 1) and a power-of-two global scale), so every route's weights equal
    ``dequantize()``'s."""
    gen = torch.Generator().manual_seed(seed)
    q = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=gen)
    s = torch.randint(0x30, 0x38, (n, k // 16), dtype=torch.uint8, generator=gen)
    q = q.to(device)
    if unaligned:
        storage = torch.empty(q.numel() + 1, dtype=torch.uint8, device=device)
        storage[1:] = q.reshape(-1)
        q = storage[1:].view(n, k // 2)
    return CudaNVFP4Tensor(
        q,
        s.to(device),
        torch.tensor([2.0**-6], device=device),
        act_per_tensor_scale=act,
    )


def activations(rows, k=K, device="cuda", dtype=torch.bfloat16):
    gen = torch.Generator().manual_seed(rows)
    x = torch.randn(rows, k, generator=gen)
    x[:, 5::37] *= 16
    return x.to(device, dtype)


def nvfp4_values(x, static):
    """FP64 values of ``x``'s NVFP4 activations from the torch reference
    quantizer (``static``: the static scale, None: dynamic)."""
    scale = None if static is None else torch.tensor([[static]], device=x.device)
    q, s, g = nvfp4_quantize_activation_reference(x, scale)
    one = torch.ones(1, device=x.device)
    codes = CudaNVFP4Tensor(q, s, one, orig_dtype=torch.float32).dequantize()
    return codes.double() * g.double()[:, None]


def reference(x, w, static, ulps=0.5, folded=False):
    """``(ref, err, ulps)`` for ``within``: the exact product of the reference
    activations and the weights, and the FP32 accumulation bound. ``folded``:
    the activations the folding routes consume, ``e2m1 * fl(bs / gs)``
    rounded to BF16 (``nvfp4_folded_activation_reference``, equal to the
    kernels' in ``test_nvfp4_act_spec.py``)."""
    if folded:
        scale = None if static is None else torch.tensor([[static]], device=x.device)
        a = nvfp4_folded_activation_reference(x, scale).double()
    else:
        a = nvfp4_values(x, static)
    wd = w.dequantize(torch.float32).double()
    ref = a @ wd.T
    return ref, (x.shape[1] + 2) * 2.0**-24 * (a.abs() @ wd.abs().T), ulps


def quantizer_spy(monkeypatch):
    """Records the static scale every NVFP4 activation quantization gets
    (launch timing passes stand-in values)."""
    seen = []
    original = kernels._launch_activation

    def spy(x, static_scale, q, s, *args):
        seen.append(None if static_scale is None else float(static_scale))
        return original(x, static_scale, q, s, *args)

    monkeypatch.setattr(kernels, "_launch_activation", spy)
    return seen


def route_linear(route, x, w, monkeypatch):
    for name, value in ROUTES[route][1].items():
        monkeypatch.setenv(name, value)
    with TritonOps() as ops:
        out = F.linear(x, w)
    assert ops.names == route_ops(route, "nvfp4", x.shape[0])
    return out


@CUDA
def test_kernel_quantizer_matches_the_reference_with_a_static_scale():
    x = activations(37)
    scale = torch.tensor([[STATIC]], device="cuda")
    q, s, g = kernels.nvfp4_quantize_activation(x, scale)
    rq, rs, rg = nvfp4_quantize_activation_reference(x, scale)
    assert torch.equal(q, rq) and torch.equal(s, rs) and torch.equal(g, rg)
    assert (s == 0x7E).any(), "the static block scales must saturate"
    dq, ds, _ = nvfp4_quantize_activation_reference(x)
    assert not torch.equal(q, dq) or not torch.equal(s, ds)


@CUDA
@pytest.mark.parametrize("route", [*ROUTES, "decode_unaligned"])
def test_linear_routes_use_the_static_scale(route, native, monkeypatch, request):
    unaligned = route == "decode_unaligned"
    if unaligned and native:
        pytest.skip("native FP4 decodes on the NVFP4 GEMM")
    route = "decode" if unaligned else route
    # Some builds refuse to set this flag in some states: restore best effort.
    matmul, flag = torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"
    try:
        old = getattr(matmul, flag)
        setattr(matmul, flag, False)
    except AttributeError:
        old = None
    if old is not None:

        def restore():
            try:
                setattr(matmul, flag, old)
            except AttributeError:
                pass

        request.addfinalizer(restore)
    dp4a = []
    launch_dp4a = nvfp4_dp4a_gemv.launch_dp4a

    def dp4a_spy(x, qdata, scale, pts, act_scale, *args, **kwargs):
        dp4a.append(act_scale is not None)
        return launch_dp4a(x, qdata, scale, pts, act_scale, *args, **kwargs)

    monkeypatch.setattr(nvfp4_dp4a_gemv, "launch_dp4a", dp4a_spy)
    seen = quantizer_spy(monkeypatch)
    x = activations(ROUTES[route][0])
    w = weight(96, K, STATIC, unaligned=unaligned)
    out = route_linear(route, x, w, monkeypatch)
    assert STATIC in seen and None not in seen
    if route == "decode" and not native:
        # The dp4a GEMV on aligned weights, the dequantizing GEMV otherwise.
        assert dp4a == ([] if unaligned else [True])
    # The dequant route, the emulated tile and buckets and the dequantizing
    # GEMV fold the row global scale into the activations.
    fold = unaligned or folds(route, "nvfp4", native)
    assert within(out, *reference(x, w, STATIC, folded=fold)).all()
    dynamic = route_linear(route, x, weight(96, K, unaligned=unaligned), monkeypatch)
    assert within(dynamic, *reference(x, w, None, folded=fold)).all()
    assert not within(dynamic, *reference(x, w, STATIC, folded=fold)).all()
    assert not within(out, *reference(x, w, None, folded=fold)).all()


def relative_error(out, ref):
    return float((out.double() - ref).norm() / ref.norm())


def gated_reference(x, w, static, folded=False):
    """The gated projection of the reference activations (``folded``: as in
    ``reference``) and the weights, in FP64."""
    if folded:
        scale = None if static is None else torch.tensor([[static]], device=x.device)
        a = nvfp4_folded_activation_reference(x, scale).double()
    else:
        a = nvfp4_values(x, static)
    projected = a @ w.dequantize(torch.float32).double().T
    gate, up = projected.chunk(2, dim=-1)
    return F.silu(gate) * up


@CUDA
@pytest.mark.parametrize("route", [*ROUTES, "fused"])
def test_gated_routes_use_the_static_scale(route, native, monkeypatch):
    if route == "fused":
        if not native:
            pytest.skip("the fused NVFP4 gate/up kernels need native FP4")
        rows, env = 37, {"ET_CUDA_NVFP4_PREFILL_IMPL": "kernel"}
    else:
        rows, env = ROUTES[route]
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    seen = quantizer_spy(monkeypatch)
    x = activations(rows)
    w = CudaNVFP4Tensor.fuse_along_output(
        [weight(48, K, STATIC, seed=1), weight(48, K, STATIC, seed=2)]
    )
    assert w.act_per_tensor_scale.tolist() == [[STATIC]]
    out = nvfp4_gated_linear(x, w, *nvfp4_policy())
    assert STATIC in seen and None not in seen
    dynamic_w = CudaNVFP4Tensor(w.qdata, w.scale, w.per_tensor_scale)
    dynamic = nvfp4_gated_linear(x, dynamic_w, *nvfp4_policy())
    fold = folds(route, "nvfp4", native)
    static_ref = gated_reference(x, w, STATIC, fold)
    dynamic_ref = gated_reference(x, w, None, fold)
    # The routes round the projections and the gating to BF16 (about 0.3%
    # here); the static scale saturates the outlier columns, which puts the
    # static and dynamic results several times their norm apart.
    assert relative_error(out, static_ref) < 2**-7
    assert relative_error(dynamic, dynamic_ref) < 2**-7
    assert relative_error(dynamic, static_ref) > 0.1
    assert relative_error(out, dynamic_ref) > 0.1


def test_cpu_fallback_uses_the_static_scale():
    x = activations(5, device="cpu")
    w = weight(96, K, STATIC, device="cpu")
    out = F.linear(x, w)
    # The CPU fallback consumes the folded reference activations.
    assert within(out, *reference(x, w, STATIC, folded=True)).all()
    assert not within(out, *reference(x, w, None, folded=True)).all()
    gated = CudaNVFP4Tensor.fuse_along_output(
        [weight(48, K, STATIC, "cpu", 1), weight(48, K, STATIC, "cpu", 2)]
    )
    out = nvfp4_gated_linear(x, gated, *nvfp4_policy())
    assert relative_error(out, gated_reference(x, gated, STATIC, True)) < 2**-7
    assert relative_error(out, gated_reference(x, gated, None, True)) > 0.1


def exportable(w, act=None, global_scale=None):
    return ExportableNVFP4Tensor(
        w.qdata.view(torch.uint32),
        w.scale,
        w.per_tensor_scale.reshape(()),
        16,
        torch.bfloat16,
        act,
        global_scale,
    )


def test_packing_and_fusion_keep_the_static_scale():
    gate = CudaNVFP4Tensor.from_exportable(
        exportable(weight(48, K, device="cpu", seed=1), STATIC, 64.0)
    )
    up = CudaNVFP4Tensor.from_exportable(
        exportable(weight(48, K, device="cpu", seed=2), STATIC, 64.0)
    )
    assert gate.act_per_tensor_scale.tolist() == [[STATIC]]
    fused = CudaNVFP4Tensor.fuse_along_output([gate, up])
    assert fused.act_per_tensor_scale.tolist() == [[STATIC]]
    assert fused.global_scale.tolist() == [[64.0]]
    assert fused.with_act_dtype("nvfp4").act_per_tensor_scale.tolist() == [[STATIC]]
    other = CudaNVFP4Tensor.from_exportable(
        exportable(weight(48, K, device="cpu", seed=2), 2 * STATIC, 64.0)
    )
    dynamic = CudaNVFP4Tensor.from_exportable(
        exportable(weight(48, K, device="cpu", seed=2), None, 64.0)
    )
    for mismatched in (other, dynamic):
        with pytest.raises(ValueError, match="activation scale"):
            CudaNVFP4Tensor.fuse_along_output([gate, mismatched])


class StaticMLP(torch.nn.Module):
    """A gated MLP of NVFP4 weights: fused gate/up with the fc1 static scale,
    down with the fc2 static scale (None: dynamic scales)."""

    def __init__(self, fc1, fc2, device="cpu", dim=K, hidden=256):
        super().__init__()
        gate_up = CudaNVFP4Tensor.fuse_along_output(
            [
                weight(hidden, dim, fc1, device, seed=1),
                weight(hidden, dim, fc1, device, seed=2),
            ]
        )
        down = weight(dim, hidden, fc2, device, seed=3)
        self.gate_up = torch.nn.Parameter(gate_up, requires_grad=False)
        self.down = torch.nn.Parameter(down, requires_grad=False)

    def forward(self, x):
        return F.linear(nvfp4_gated_linear(x, self.gate_up, *nvfp4_policy()), self.down)


# fc1 saturates the outlier columns of the input, fc2 = 2**-11 the SwiGLU
# blocks whose amax exceeds 6 * 448 / 2048 = 1.3125 (most block amaxes here
# are about 0.8).
FC1, FC2 = STATIC, 2.0**-11


def lower_static_mlp(rows, folder):
    """Lowers ``StaticMLP(FC1, FC2)`` at a static M through the CUDA backend;
    returns the triton ops of the decomposed graph and the program and data
    paths."""
    from executorch.backends.cuda.cuda_backend import CudaBackend
    from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
    from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower

    module = StaticMLP(FC1, FC2).eval()
    x = activations(rows, device="cpu")
    exported = torch.export.export(module, (x,), strict=True)
    ops = {
        str(node.target)
        for node in exported.run_decompositions().graph.nodes
        if str(node.target).startswith("triton.")
    }
    lowered = to_edge_transform_and_lower(
        exported,
        partitioner=[
            CudaPartitioner([CudaBackend.generate_method_name_compile_spec("forward")])
        ],
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    ).to_executorch()
    path = Path(folder) / f"static_mlp_{rows}.pte"
    with path.open("wb") as f:
        lowered.write_to_file(f)
    lowered.write_tensor_data_to_file(folder)
    return ops, path, next(Path(folder).glob("*.ptd"))


def static_mlp_errors(x, actual):
    """Relative errors of the program's output against eager (same weights)
    with the static scales, dynamic scales and fc1 or fc2 scales x 1.3 (a
    power-of-two factor would only move the codes where blocks saturate)."""
    x = x.cuda()
    return {
        name: relative_error(actual, StaticMLP(*scales, "cuda")(x).double().cpu())
        for name, scales in (
            ("static", (FC1, FC2)),
            ("dynamic", (None, None)),
            ("fc1_x1.3", (1.3 * FC1, FC2)),
            ("fc2_x1.3", (FC1, 1.3 * FC2)),
        )
    }


def check_static_mlp_output(x, actual):
    errors = static_mlp_errors(x, actual)
    # Tiles and split-K are picked independently in eager and at AOTI
    # compile, so the FP32 accumulation order can differ.
    assert errors.pop("static") < 2**-8, errors
    assert min(errors.values()) > 0.05, errors


# Without native FP4: decode (the dp4a GEMV), small-M buckets, the prefill
# tile and dequant + matmul (the default above 128 rows), with the NVFP4 ops
# each traces.
PTE_CASES = [
    (1, {}, {"triton.nvfp4_nvfp4_decode.default"}),
    (8, {}, {"triton.nvfp4_nvfp4_small_m_m8.default"}),
    (37, {}, {"triton.nvfp4_nvfp4_small_m_m64.default"}),
    (
        37,
        {"ET_CUDA_NVFP4_SMALL_M": "0", "ET_CUDA_NVFP4_PREFILL_IMPL": "kernel"},
        {"triton.nvfp4_nvfp4_gemm.default"},
    ),
    (200, {}, {"triton.nvfp4_act_qdq.default", "triton.nvfp4_dequant.default"}),
]


@CUDA
@pytest.mark.parametrize("rows,env,expected_ops", PTE_CASES)
def test_static_mlp_pte(rows, env, expected_ops, monkeypatch):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with tempfile.TemporaryDirectory() as folder:
        ops, path, data = lower_static_mlp(rows, folder)
        if not kernels._has_native_fp4_conversion():
            assert expected_ops <= ops, ops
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
        x = activations(rows, device="cpu")
        check_static_mlp_output(x, method.execute([x])[0].cpu())
