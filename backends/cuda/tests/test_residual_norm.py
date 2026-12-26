# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""The fused residual norms: their kernels, the NVFP4 MLP that follows, and
the pass that forms both."""

import copy
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

import pytest
import torch
import triton
from executorch.backends.cuda.cuda_backend import CudaBackend
from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
from executorch.backends.cuda.nvfp4_tensor import CudaNVFP4Tensor
from executorch.backends.cuda.passes import fuse_residual_norm
from executorch.backends.cuda.quantize_op_dispatch import nvfp4_dispatch
from executorch.backends.cuda.triton.kernels import (
    nvfp4_gated_gemm,
    nvfp4_quantized_gemm,
    nvfp4_small_m_gemm,
    residual_norm,
)
from executorch.backends.cuda.triton.kernels.nvfp4_tuning import is_sm100
from executorch.exir import EdgeCompileConfig, to_edge, to_edge_transform_and_lower
from torch.nn import functional as F

CUDA = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)
NATIVE_FP4 = pytest.mark.skipif(
    not nvfp4_dispatch._has_native_fp4(), reason="native FP4 required"
)
EPS = (1e-8, 1e-5)
NORM, MLP = "triton.residual_rms_norm.default", "triton.nvfp4_residual_mlp.default"


def bits(t):
    return t.view({1: torch.uint8, 2: torch.int16, 4: torch.int32}[t.itemsize])


def nvfp4_weight(n, k, static=0.002, device="cpu", row_scales=False):
    generator = torch.Generator(device).manual_seed(n)
    s = 0.03 + 0.12 * torch.rand(n, k // 16, device=device, generator=generator)
    q = torch.randint(0, 256, (n, k // 2), device=device, generator=generator)
    pts = torch.linspace(0.1, 0.3, n) if row_scales else torch.tensor([0.25])
    return CudaNVFP4Tensor(
        q.to(torch.uint8),
        s.to(torch.float8_e4m3fn).view(torch.uint8),
        pts.to(device),
        act_dtype="nvfp4",
        act_per_tensor_scale=(
            None if static is None else torch.tensor([static], device=device)
        ),
    )


def operands(*weights):
    return [
        t
        for w in weights
        for t in (w.qdata, w.scale, w.per_tensor_scale, w.act_per_tensor_scale)
    ]


def streams(m, k, scale=1.0, device="cuda"):
    generator = torch.Generator(device).manual_seed(m * k)
    update, residual = (
        torch.randn(1, m, k, device=device, generator=generator) for _ in range(2)
    )
    gains = 0.5 + torch.rand(2, k, device=device, generator=generator)
    return (scale * update).bfloat16(), residual.bfloat16(), *gains


class Layer(torch.nn.Module):
    """``h += norm(update); h += norm(mlp(norm(h)))``. ``reads`` names an
    intermediate value the module also returns."""

    def __init__(self, k=192, static=0.002, dtype=torch.bfloat16, reads=None):
        super().__init__()
        self.gains = torch.nn.Parameter(0.5 + torch.rand(3, k))
        self.gate_up = torch.nn.Parameter(nvfp4_weight(128, k, static), False)
        self.down = torch.nn.Parameter(nvfp4_weight(k, 64, static), False)
        self.dtype = dtype
        self.reads = reads

    def norm(self, x, i, eps):
        gain = self.gains[i].reshape(-1)
        return F.rms_norm(x.float(), gain.shape, gain, eps).to(self.dtype)

    def forward(self, h, update):
        post = self.norm(update, 0, EPS[0])
        y = h + post
        x = self.norm(y, 1, EPS[1])
        gated = torch.ops.triton.nvfp4_gated_linear.default(
            x, self.gate_up, *nvfp4_dispatch.nvfp4_policy()
        )
        down = F.linear(gated, self.down)
        out = y + self.norm(down, 2, EPS[0])
        return out if self.reads is None else (out, locals()[self.reads])


@pytest.fixture
def native_sm100(monkeypatch):
    monkeypatch.setattr(nvfp4_dispatch, "_has_native_fp4", lambda: True)
    for module in (nvfp4_gated_gemm, nvfp4_quantized_gemm, nvfp4_small_m_gemm):
        monkeypatch.setattr(module, "_has_native_fp4_conversion", lambda: True)
    monkeypatch.setattr(fuse_residual_norm, "is_sm100", lambda: True)


def fuse(module, m=16, bound=None):
    """The program's operators after the pass, and its graph."""
    x = torch.randn(1, m, 192, dtype=torch.bfloat16)
    tokens = None if bound is None else {1: torch.export.Dim("m", min=5, max=bound)}
    program = to_edge(
        torch.export.export(
            module.eval(),
            (x.to(module.dtype), x + 1),
            dynamic_shapes=None if bound is None else (tokens, tokens),
            strict=True,
        ).run_decompositions({}),
        compile_config=EdgeCompileConfig(
            _check_ir_validity=False, preserve_ops=[torch.ops.aten.rms_norm.default]
        ),
    ).exported_program()
    graph = fuse_residual_norm.FuseResidualNormPass()(program.graph_module)
    graph.graph_module.graph.lint()
    names = [str(n.target) for n in graph.graph_module.graph.nodes]
    fused = [name for name in names if name in (NORM, MLP)]
    assert graph.modified == bool(fused)
    return fused, graph.graph_module.graph


@pytest.mark.parametrize("m,bound", [(16, None), (5, None), (9, 16)])
def test_pass_fuses_the_static_mlp(m, bound, native_sm100):
    fused, graph = fuse(Layer(), m, bound)
    assert fused == [MLP]
    (node,) = [n for n in graph.nodes if str(n.target) == MLP]
    assert node.args[4:6] == EPS
    assert not any("small_m" in str(n.target) for n in graph.nodes)


@pytest.mark.parametrize(
    "options,m,expected",
    [
        # Decode sizes take other projections; so do dynamic activation scales.
        ({}, 4, [NORM]),
        ({}, 1, [NORM]),
        ({"static": None}, 16, [NORM]),
        # The MLP's inputs must exist for their other readers.
        ({"reads": "x"}, 16, [NORM]),
        ({"reads": "gated"}, 16, [NORM]),
        # The new residual and the MLP output leave the fused kernels.
        ({"reads": "y"}, 16, [MLP]),
        ({"reads": "down"}, 16, [MLP]),
        # The normed update does not.
        ({"reads": "post"}, 16, []),
        ({}, 17, []),
        ({"dtype": torch.float32}, 16, []),
    ],
)
def test_pass_keeps_values_other_nodes_read(options, m, expected, native_sm100):
    assert fuse(Layer(**options), m)[0] == expected


@pytest.mark.parametrize(
    "capability,hip,expected",
    [
        ((9, 0), None, []),
        ((10, 0), None, [MLP]),
        ((10, 3), None, [MLP]),
        ((12, 0), None, []),
        # ROCm reports gfx10 GPUs as 10.x.
        ((10, 0), "6.2", []),
        ((10, 3), "6.2", []),
    ],
)
def test_pass_is_for_nvidia_sm100_and_sm103(
    capability, hip, expected, native_sm100, monkeypatch
):
    def on_gpu():
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(
                torch.cuda, "get_device_capability", return_value=capability
            ),
            mock.patch.object(torch.version, "hip", hip),
        ):
            return is_sm100()

    monkeypatch.setattr(fuse_residual_norm, "is_sm100", on_gpu)
    assert fuse(Layer(), 16)[0] == expected


def test_pass_needs_a_row_bound_and_sm100(native_sm100, monkeypatch):
    assert fuse(Layer(), 9, 64)[0] == []
    monkeypatch.setattr(fuse_residual_norm, "is_sm100", lambda: False)
    assert fuse(Layer(), 16)[0] == []


def test_backend_imports_without_the_cuda_extras_of_triton():
    """The backend imports the pass on ROCm too, where Triton may lack them."""
    script = """
import sys, torch, triton.language.extra
torch.version.hip = "6.2"
sys.modules["triton.language.extra.cuda"] = None
import executorch.backends.cuda.cuda_backend
"""
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.parametrize("arch", [100, 103, 120])
def test_launch_ttir(arch, monkeypatch):
    """PyTorch's mutation analysis finds exactly the outputs of each launch."""
    from torch._higher_order_ops import triton_kernel_wrap
    from triton.backends.compiler import GPUTarget

    class Driver:
        def get_current_target(self):
            return GPUTarget("cuda", arch, 32)

    launches = {}

    def record(kernel):
        def launch(*args, num_warps=None, enable_fp_fusion=None, **kwargs):
            names = dict(zip(kernel.arg_names, args))
            launches[kernel.fn.__name__] = kernel, {**names, **kwargs}

        wrapped = mock.MagicMock()
        wrapped.__getitem__.return_value = launch
        return wrapped

    for module in (residual_norm, nvfp4_gated_gemm):
        monkeypatch.setattr(module, "wrap_triton", record)
        monkeypatch.setattr(module, "_has_native_e4m3", lambda: True)
    monkeypatch.setattr(residual_norm, "_has_native_fp4_conversion", lambda: True)
    monkeypatch.setattr(nvfp4_gated_gemm, "_launch_gate_up", mock.Mock())
    monkeypatch.setattr(nvfp4_gated_gemm, "_check_split", mock.Mock())
    monkeypatch.setattr(
        residual_norm,
        "launch_gate_up_nvfp4",
        lambda *args: nvfp4_gated_gemm._launch_gate_up_nvfp4_impl(*args, split_k=2),
    )
    monkeypatch.setattr(residual_norm, "launch_w4a4_codes", mock.Mock())
    x, gain = torch.empty(4, 1088, dtype=torch.bfloat16), torch.empty(1088)
    weights = operands(nvfp4_weight(512, 1088), nvfp4_weight(1088, 256))
    residual_norm.residual_rms_norm._init_fn(x, x, gain, gain, *EPS)
    residual_norm.nvfp4_residual_mlp._init_fn(x, x, gain, gain, *EPS, *weights)
    written = {}
    with mock.patch.object(triton.runtime.driver, "_active", Driver()):
        for name, (kernel, kwargs) in launches.items():
            access = triton_kernel_wrap.identify_accessed_tensors(kernel, kwargs, {})
            written[name] = {item.name for item in access.read_writes.writes}
    assert written == {
        "_residual_norm": {"Y", "X"},
        "_residual_norm_nvfp4": {"Y", "Q", "S", "G"},
        "_reduce_gate_up_nvfp4": {"Q", "S", "QG"},
    }


@pytest.mark.parametrize(
    "change",
    [
        {"residual": torch.empty(2, 64, dtype=torch.bfloat16)},
        {"residual": torch.empty(4, 64)},
        {"gain": torch.empty(32)},
        {"gain": torch.empty(64, dtype=torch.bfloat16)},
        {"update": torch.empty(64, 4, dtype=torch.bfloat16).T},
    ],
)
def test_rejects_malformed_operands(change):
    stream = torch.empty(4, 64, dtype=torch.bfloat16)
    operands = {
        "update": stream,
        "residual": stream,
        "update_gain": torch.empty(64),
        "gain": torch.empty(64),
        **change,
    }
    with pytest.raises(ValueError, match="residual norm"):
        residual_norm.residual_rms_norm(**operands, update_eps=EPS[0], eps=EPS[1])


def norm_reference(x, gain, eps, dtype):
    x = x.to(dtype)
    mean = (x * x).sum(-1, keepdim=True) / x.shape[-1]
    return (x * (mean + eps).rsqrt() * gain.to(dtype)).bfloat16()


def ulps(a, b):
    def ordered(t):
        t = bits(t).to(torch.int32)
        return torch.where(t < 0, -32768 - t, t)

    return (ordered(a) - ordered(b)).abs()


@CUDA
@pytest.mark.parametrize("k", [16, 1024, 1040, 6656])
@pytest.mark.parametrize("m", [1, 7, 16])
def test_residual_rms_norm(m, k):
    """Against FP64 for ordinary streams, whose sums round, and bit for bit
    for small integers, whose sums of squares are exact in any order."""
    update, residual, update_gain, gain = streams(m, k)
    y, x = residual_norm.residual_rms_norm(update, residual, update_gain, gain, *EPS)
    post = norm_reference(update, update_gain, EPS[0], torch.float64)
    # One rounding step of the update, magnified where the sum cancels.
    step = 2 * torch.finfo(torch.bfloat16).eps * post.abs() + 0.02 * y.abs()
    assert ((y.float() - (residual + post).float()).abs() <= step).all()
    assert ulps(x, norm_reference(y, gain, EPS[1], torch.float64)).max() <= 1

    if k in (16, 1024):
        update = torch.randint(-8, 9, update.shape, device="cuda").bfloat16()
        y, _ = residual_norm.residual_rms_norm(
            update, residual, update_gain, gain, *EPS
        )
        post = norm_reference(update, update_gain, EPS[0], torch.float32)
        assert torch.equal(bits(y), bits(residual + post))


@CUDA
def test_residual_rms_norm_propagates_nan_within_its_row():
    update, residual, update_gain, gain = streams(3, 1040)
    clean = residual_norm.residual_rms_norm(update, residual, update_gain, gain, *EPS)
    update[0, 1, 1039] = torch.nan
    update[0, 2] = 0
    y, x = residual_norm.residual_rms_norm(update, residual, update_gain, gain, *EPS)
    assert y[0, 1].isnan().all() and x[0, 1].isnan().all()
    assert torch.equal(bits(y[0, 0]), bits(clean[0][0, 0]))
    assert torch.equal(bits(x[0, 0]), bits(clean[1][0, 0]))
    assert torch.equal(bits(y[0, 2]), bits(residual[0, 2]))


@CUDA
@NATIVE_FP4
@pytest.mark.parametrize("static", [1e-4, 0.002, 64.0])
@pytest.mark.parametrize("k", [16, 1040, 6656])
def test_norm_quantizes_like_the_activation_kernel(k, static):
    update, residual, update_gain, gain = streams(5, k, scale=100)
    update[0, 2, 3] = torch.nan
    residual[0, 3, 5] = torch.inf
    weights = [nvfp4_weight(32, k, static, "cuda"), nvfp4_weight(k, 16, device="cuda")]
    launched = {}

    def capture(*args):
        launched["activation"] = args[:3]
        return nvfp4_gated_gemm._launch_gate_up_nvfp4_impl(*args, split_k=1)

    with mock.patch.object(residual_norm, "launch_gate_up_nvfp4", capture):
        fused_y, _ = residual_norm.nvfp4_residual_mlp(
            update, residual, update_gain, gain, *EPS, *operands(*weights)
        )
    y, x = residual_norm.residual_rms_norm(update, residual, update_gain, gain, *EPS)
    assert torch.equal(bits(fused_y), bits(y))
    expected = nvfp4_quantized_gemm.nvfp4_quantize_activation(
        x.reshape(-1, k), torch.tensor([static], device="cuda")
    )
    for actual, value in zip(launched["activation"], expected):
        assert torch.equal(bits(actual), bits(value))


@CUDA
@NATIVE_FP4
@pytest.mark.parametrize("row_scales", [False, True])
@pytest.mark.parametrize("split", [1, 2, 4, 8])
@pytest.mark.parametrize("m", [1, 7, 16])
def test_gate_up_quantizes_like_the_activation_kernel(m, split, row_scales):
    """N / 2 = 208 puts row boundaries inside the reducer's 256-value blocks."""
    k = 1024
    weight = nvfp4_weight(416, k, device="cuda", row_scales=row_scales)
    x = streams(m, k)[0].reshape(m, k)
    static = torch.tensor([0.002], device="cuda")
    q, s, pts, act = operands(weight)
    projected = nvfp4_gated_gemm._launch_w4a4_gate_up_impl(
        x, q, s, pts, act, 16, split_k=split
    )
    expected = nvfp4_quantized_gemm.nvfp4_quantize_activation(projected, static)
    actual = nvfp4_gated_gemm._launch_gate_up_nvfp4_impl(
        *nvfp4_quantized_gemm.nvfp4_quantize_activation(x, act),
        q,
        s,
        pts,
        static,
        16,
        split_k=split,
    )
    for a, b in zip(actual, expected):
        assert torch.equal(bits(a), bits(b))


@CUDA
@NATIVE_FP4
@pytest.mark.parametrize("m", [1, 5, 16])
def test_residual_mlp_matches_the_separate_kernels(m):
    k, inner = 1040, 1024
    update, residual, update_gain, gain = streams(m, k)
    gate_up = operands(nvfp4_weight(2 * inner, k, device="cuda", row_scales=True))
    down = operands(nvfp4_weight(k, inner, device="cuda"))
    y, out = residual_norm.nvfp4_residual_mlp(
        update, residual, update_gain, gain, *EPS, *gate_up, *down
    )
    expected_y, x = residual_norm.residual_rms_norm(
        update, residual, update_gain, gain, *EPS
    )
    gated = nvfp4_gated_gemm.nvfp4_nvfp4_gate_up(x.reshape(m, k), *gate_up)
    expected = nvfp4_small_m_gemm.launch_w4a4(16, gated, *down, 1)
    assert torch.equal(bits(y), bits(expected_y))
    assert torch.equal(bits(out), bits(expected))


@pytest.mark.skipif(not is_sm100(), reason="SM100 or SM103 required")
@pytest.mark.parametrize("static", [0.002, None])
@pytest.mark.parametrize("bound", [None, 16, 64])
def test_layer_pte(static, bound):
    """A serialized layer equals its eager kernels, fused or not."""
    layer = Layer(static=static).eval()
    eager = copy.deepcopy(layer).cuda()
    x = torch.randn(1, 16, 192, dtype=torch.bfloat16)
    tokens = None if bound is None else {1: torch.export.Dim("m", min=5, max=bound)}
    passes = []
    original = fuse_residual_norm.FuseResidualNormPass.call

    def call(self, graph_module):
        result = original(self, graph_module)
        names = [str(n.target) for n in result.graph_module.graph.nodes]
        passes.extend(name for name in names if name in (NORM, MLP))
        return result

    with mock.patch.object(fuse_residual_norm.FuseResidualNormPass, "call", call):
        program = to_edge_transform_and_lower(
            torch.export.export(
                layer,
                (x, x + 1),
                dynamic_shapes=None if bound is None else (tokens, tokens),
                strict=True,
            ),
            partitioner=[
                CudaPartitioner(
                    [CudaBackend.generate_method_name_compile_spec("forward")]
                )
            ],
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        ).to_executorch()
    fused = [] if bound == 64 else [NORM if static is None else MLP]
    assert passes == fused
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "layer.pte"
        with path.open("wb") as output:
            program.write_to_file(output)
        program.write_tensor_data_to_file(folder)
        from executorch.runtime import Runtime

        method = (
            Runtime.get()
            .load_program(str(path), data_path=str(next(Path(folder).glob("*.ptd"))))
            .load_method("forward")
        )
        for m in (16,) if bound is None else (5, 9, 16):
            update, residual = (t.cpu() for t in streams(m, 192)[:2])
            actual = method.execute([residual, update])[0].cpu()
            expected = eager(residual.cuda(), update.cuda()).cpu()
            torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
