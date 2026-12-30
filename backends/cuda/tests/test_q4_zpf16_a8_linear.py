# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""q4_zpf16_a8 linears over packed weight buffers: routing and results."""

import pytest
import torch
import torch.nn.functional as F
from executorch.backends.cuda.q4_zpf16_a8_linear import (
    q4_zpf16_a8_gated_linear,
    q4_zpf16_a8_linear,
    Q4_ZPF16_A8_ROUTING_ROWS,
)
from executorch.backends.cuda.tests.q4_zpf16_test_utils import (
    int8_act_quant,
    q4_zpf16_a8_exact,
    random_q4_zpf16_weight,
)
from executorch.backends.cuda.triton.kernels.q4_zpf16_a8_quantized_gemm import (
    pack_q4_zpf16_linear,
    Q4_ZPF16_GROUP_SIZES,
)
from executorch.backends.cuda.triton.kernels.q4_zpf16_a8_small_m_gemm import (
    Q4_ZPF16_A8_GEMM,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)

K = 768


def weights(n, seed=0, group_size=256):
    """(canonical, packed) buffers of one random q4_zpf16 weight [n, K]."""
    qdata, scale, offset = random_q4_zpf16_weight(
        n, K, seed=seed, group_size=group_size
    )
    return (qdata, scale, offset), (pack_q4_zpf16_linear(qdata), scale, offset)


def activations(*shape, seed=0):
    generator = torch.Generator("cuda").manual_seed(seed)
    x = torch.randn(*shape, device="cuda", generator=generator)
    return x.bfloat16()


def exact(x, canonical):
    """The exact integer W4A8 result in FP32 and the bound of the kernels'
    FP32 residual: 2^-21 of a_scale * sum_g |scale * (offset + 8) * asum|."""
    qdata, scale, offset = canonical
    codes, a_scale = int8_act_quant(x.reshape(-1, K))
    expected = q4_zpf16_a8_exact(codes, a_scale, qdata, scale, offset)
    group_sum = codes.view(codes.shape[0], scale.shape[1], -1).sum(-1).double()
    centered = (scale.double() * (offset.double() + 8)).abs()
    residual = (group_sum.abs() @ centered.T) * a_scale.double()[:, None]
    return expected, residual.float() * 2**-21


def check_linear(y, x, canonical):
    """BF16 output rounding, the residual, and FP32 accumulation slack at each
    output column's scale."""
    expected, residual = exact(x, canonical)
    assert y.dtype == torch.bfloat16
    assert y.shape == (*x.shape[:-1], canonical[0].shape[0])
    error = (y.reshape(expected.shape).float() - expected).abs()
    bound = expected.abs() * 2**-8 + residual
    bound = bound + expected.abs().amax(0, keepdim=True) * 2**-16
    assert bool((error <= bound).all()), float((error - bound).max())


def check_gated(y, x, canonical, swiglu_fp32=False):
    """Gate and up rounded to BF16 like a linear's output, then the gating:
    a gate or up value one BF16 ulp off moves the result by a few ulps."""
    expected, residual = exact(x, canonical)
    rounded = expected.bfloat16()
    half = rounded.shape[1] // 2
    gate, up = rounded[:, :half], rounded[:, half:]
    if swiglu_fp32:
        g = gate.float()
        silu = g * torch.sigmoid(g)
        gated = (silu * up.float()).bfloat16().float()
    else:
        gated = F.silu(gate.float()) * up.float()
    assert y.dtype == torch.bfloat16 and y.shape == (*x.shape[:-1], half)
    error = (y.reshape(gated.shape).float() - gated).abs()
    bound = gated.abs() * 2**-6 + gated.abs().amax() * 2**-12 + residual.amax()
    assert bool((error <= bound).all()), float((error - bound).max())


def swiglu_flag(node):
    """The ``swiglu_fp32`` argument of an exported gate/up op node."""
    names = [argument.name for argument in node.target._schema.arguments]
    index = names.index("swiglu_fp32")
    if "swiglu_fp32" in node.kwargs:
        return node.kwargs["swiglu_fp32"]
    return node.args[index] if index < len(node.args) else False


@pytest.mark.parametrize("group_size", Q4_ZPF16_GROUP_SIZES)
@pytest.mark.parametrize(
    "shape", [(1, K), (2, K), (3, K), (5, K), (2, 9, K), (64, K), (65, K), (300, K)]
)
def test_linear_matches_exact_w4a8(shape, group_size):
    canonical, packed = weights(200, group_size=group_size)
    x = activations(*shape)
    check_linear(q4_zpf16_a8_linear(x, *packed), x, canonical)


@pytest.mark.parametrize("group_size", Q4_ZPF16_GROUP_SIZES)
@pytest.mark.parametrize("m", [1, 4, 9, 17, 33, 300])
def test_gated_linear_matches_exact_w4a8(m, group_size):
    canonical, packed = weights(384, seed=1, group_size=group_size)
    x = activations(m, K)
    check_gated(q4_zpf16_a8_gated_linear(x, *packed), x, canonical)


@pytest.mark.parametrize("group_size", [256, 32])
@pytest.mark.parametrize("m", [1, 4, 9, 17, 33, 300])
def test_gated_linear_fp32_swiglu(m, group_size):
    """Every route takes the flag: the output is within ``check_gated``'s
    bound of the exact math with the single-rounding SwiGLU (the gate/up
    tests check it bitwise), and the exported gate/up op carries it."""
    canonical, packed = weights(384, seed=1, group_size=group_size)
    x = activations(m, K)
    y = q4_zpf16_a8_gated_linear(x, *packed, swiglu_fp32=True)
    check_gated(y, x, canonical, swiglu_fp32=True)

    class Gated(torch.nn.Module):
        def forward(self, x):
            return q4_zpf16_a8_gated_linear(x, *packed, swiglu_fp32=True)

    flags = [
        swiglu_flag(node)
        for node in torch.export.export(Gated(), (x,)).graph.nodes
        if "gate_up" in str(node.target)
    ]
    assert flags == [True]


class Linears(torch.nn.Module):
    def __init__(self, packed, gated):
        super().__init__()
        for name, t in zip(("qdata", "scale", "offset"), packed):
            self.register_buffer(name, t)
        self.linear = q4_zpf16_a8_gated_linear if gated else q4_zpf16_a8_linear

    def forward(self, x):
        return self.linear(x, self.qdata, self.scale, self.offset)


def traced_kernels(module, x, dynamic=None):
    """The ``triton`` ops ``module`` exports to, with their counts."""
    ep = torch.export.export(
        module, (x,), dynamic_shapes=None if dynamic is None else ({0: dynamic},)
    )
    targets = {}
    for node in ep.graph.nodes:
        if str(node.target).startswith("triton."):
            name = str(node.target).split(".")[1]
            targets[name] = targets.get(name, 0) + 1
    return targets


@pytest.mark.parametrize("group_size", Q4_ZPF16_GROUP_SIZES)
def test_routing_follows_the_m_bound(group_size):
    def bucket(rows):
        return min(b for b in Q4_ZPF16_A8_GEMM.buckets if b >= rows)

    gemv_rows, small_m_rows, gate_up_rows = Q4_ZPF16_A8_ROUTING_ROWS[group_size]
    dim = torch.export.Dim
    _, packed = weights(256, group_size=group_size)
    for gated, prefix, cases in (
        (
            False,
            "q4_zpf16_a8",
            (
                (1, None, "gemv"),
                (gemv_rows, None, "gemv"),
                (2, dim("m", min=1, max=gemv_rows), "gemv"),
                (gemv_rows + 1, None, f"gemm_m{bucket(gemv_rows + 1)}"),
                (small_m_rows, None, f"gemm_m{small_m_rows}"),
                (small_m_rows + 1, None, "gemm_prefill"),
                (300, None, "gemm_prefill"),
                (17, dim("m", min=2, max=small_m_rows), f"gemm_m{small_m_rows}"),
                (17, dim("m", min=2, max=small_m_rows + 1), "gemm_prefill"),
                (17, dim("m", min=5, max=4096), "gemm_prefill"),
            ),
        ),
        (
            True,
            "q4_zpf16_a8_gate_up",
            (
                (gemv_rows, None, "gemv"),
                (2, dim("m", min=1, max=gemv_rows), "gemv"),
                (gemv_rows + 1, None, f"m{bucket(gemv_rows + 1)}"),
                (gate_up_rows, None, f"m{gate_up_rows}"),
                (gate_up_rows + 1, None, "prefill"),
                (9, dim("m", min=2, max=gate_up_rows), f"m{gate_up_rows}"),
                (9, dim("m", min=5, max=4096), "prefill"),
            ),
        ),
    ):
        module = Linears(packed, gated)
        for m, dynamic, kernel in cases:
            assert traced_kernels(module, activations(m, K), dynamic) == {
                "int8_act_quant": 1,
                f"{prefix}_{kernel}": 1,
            }, (gated, m, dynamic)


@pytest.mark.parametrize("bound", [64, 512])
def test_aoti_with_dynamic_m(tmp_path, bound):
    """A linear and a gated linear in one AOTInductor package under a dynamic
    M: the small-M buckets up to 64 rows, the prefill GEMMs beyond."""
    canonical, packed = weights(256, seed=2)
    gate_up, gate_up_packed = weights(384, seed=3)

    class Both(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = Linears(packed, gated=False)
            self.gated = Linears(gate_up_packed, gated=True)

        def forward(self, x):
            return self.linear(x), self.gated(x)

    x = activations(bound, K, seed=4)
    rows = torch.export.Dim("rows", min=2, max=bound)
    ep = torch.export.export(Both(), (x[:32],), dynamic_shapes=({0: rows},))
    kernels = {
        str(node.target).split(".")[1]
        for node in ep.graph.nodes
        if str(node.target).startswith("triton.")
    }
    assert kernels == (
        {"int8_act_quant", "q4_zpf16_a8_gemm_m64", "q4_zpf16_a8_gate_up_prefill"}
        if bound <= 64
        else {
            "int8_act_quant",
            "q4_zpf16_a8_gemm_prefill",
            "q4_zpf16_a8_gate_up_prefill",
        }
    )
    path = torch._inductor.aoti_compile_and_package(
        ep, package_path=str(tmp_path / "q4_zpf16_a8_linears.pt2")
    )
    from executorch.export.utils import is_fbcode

    if is_fbcode():
        # Running the program is skipped in fbcode.
        return
    compiled = torch._inductor.aoti_load_package(path)
    for m in (2, 37, bound):
        y, gated = compiled(x[:m])
        check_linear(y, x[:m], canonical)
        check_gated(gated, x[:m], gate_up)


def test_torch_compile_with_dynamic_m():
    canonical, packed = weights(256, seed=5)
    module = Linears(packed, gated=False)
    compiled = torch.compile(module, dynamic=True)
    for m in (1, 7, 100):
        x = activations(m, K, seed=m)
        check_linear(compiled(x), x, canonical)


def test_strict_export_with_cpu_inputs():
    """Model exports trace CPU example inputs and buffers with Dynamo; the
    CUDA backend compiles the program afterwards."""
    _, packed = weights(256)
    module = Linears([t.cpu() for t in packed], gated=False)
    x = activations(9, K).cpu()
    rows = torch.export.Dim("m", min=2, max=64)
    ep = torch.export.export(module, (x,), dynamic_shapes=({0: rows},), strict=True)
    targets = {str(n.target) for n in ep.graph.nodes if n.op == "call_function"}
    assert {
        "triton.int8_act_quant.default",
        "triton.q4_zpf16_a8_gemm_m64.default",
    } <= targets


def test_rejects_unsupported_inputs():
    _, (qdata, scale, offset) = weights(256)
    x = activations(4, K)
    with pytest.raises(ValueError, match="BF16"):
        q4_zpf16_a8_linear(x.half(), qdata, scale, offset)
    with pytest.raises(ValueError, match="NVIDIA CUDA"):
        q4_zpf16_a8_linear(x.cpu(), qdata.cpu(), scale.cpu(), offset.cpu())
    with pytest.raises(ValueError, match="K = 512"):
        q4_zpf16_a8_linear(x[:, :512], qdata, scale, offset)
    # Groups of 768 and 16 columns are not q4_zpf16 group sizes.
    for groups in (1, 48):
        bad = torch.ones(256, groups, dtype=torch.float16, device="cuda")
        with pytest.raises(ValueError, match="group size of 32, 64, 128, 256"):
            q4_zpf16_a8_linear(x, qdata, bad, bad)
    # K = 320 is not a multiple of the kernels' 256-column block.
    short = random_q4_zpf16_weight(256, 320, group_size=32)
    with pytest.raises(ValueError, match="multiple of 256"):
        q4_zpf16_a8_linear(activations(4, 320), *short)
    with pytest.raises(ValueError, match="even number"):
        q4_zpf16_a8_gated_linear(x, qdata[:255], scale[:255], offset[:255])
