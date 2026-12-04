# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""q4_zpf16_a8 prefill GEMM against the exact math."""

import re
from unittest import mock

import pytest
import torch
import triton
from executorch.backends.cuda.tests.q4_zpf16_test_utils import (
    int8_act_quant,
    q4_zpf16_a8_exact,
    q4_zpf16_a8_fake_quant_linear,
    q4_zpf16_codes,
    random_q4_zpf16_weight,
    shifted_activations,
)
from executorch.backends.cuda.triton.kernels import q4_zpf16_a8_prefill_gemm as prefill
from executorch.backends.cuda.triton.kernels.int8_act_quant import (
    int8_act_quant as int8_act_quant_op,
)
from executorch.backends.cuda.triton.kernels.q4_zpf16_a8_gemv import q4_zpf16_a8_gemv
from executorch.backends.cuda.triton.kernels.q4_zpf16_a8_quantized_gemm import (
    pack_q4_zpf16_linear,
    Q4_ZPF16_GROUP_SIZES,
)
from executorch.backends.cuda.triton.kernels.q4_zpf16_a8_small_m_gemm import (
    Q4_ZPF16_A8_GEMM,
)
from executorch.export.utils import is_fbcode
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from triton.compiler import compiler as triton_compiler
from triton.runtime.errors import OutOfResources

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)

op = torch.ops.triton.q4_zpf16_a8_gemm_prefill


def activation(x, group_size=256):
    codes, scale = int8_act_quant(x)
    group_sum = codes.view(codes.shape[0], -1, group_size).sum(-1, dtype=torch.int32)
    return codes, scale, group_sum


def operands(m, n, k, seed=0, group_size=256):
    qdata, scale, offset = random_q4_zpf16_weight(
        n, k, seed=seed, group_size=group_size
    )
    generator = torch.Generator("cuda").manual_seed(seed + 1)
    x = torch.randn(m, k, device="cuda", generator=generator)
    return activation(x, group_size), (qdata, scale, offset)


def check_exact(y, triple, weight, column_slack=True):
    """BF16 output rounding plus the kernel's FP32 error: every element within
    2^-8 of its exact value's magnitude (at most one BF16 ulp), plus 2^-21 of
    the magnitudes the kernel's two FP32 sums accumulate,
    a_scale * (sum_g |scale * (offset + 8) * asum| + sum_g |scale * dot_g(q - 8, a)|),
    which cancel when the activation's mean is large next to its spread, plus
    (with ``column_slack``) FP32 accumulation slack at its column's scale."""
    codes, a_scale, group_sum = triple
    qdata, scale, offset = weight
    expected = q4_zpf16_a8_exact(codes, a_scale, *weight)
    assert y.dtype == torch.bfloat16 and y.shape == expected.shape
    error = (y.float() - expected).abs()
    m, n, groups = codes.shape[0], qdata.shape[0], scale.shape[1]
    centered = (scale.double() * (offset.double() + 8)).abs()
    dots = torch.einsum(
        "mgk,ngk->mng",
        codes.double().view(m, groups, -1),
        q4_zpf16_codes(qdata).double().view(n, groups, -1) - 8,
    )
    sums = group_sum.double().abs() @ centered.T
    sums += (dots * scale.double()[None]).abs().sum(-1)
    bound = expected.abs() * 2**-8 + (sums * a_scale.double()[:, None]).float() * 2**-21
    if column_slack:
        bound = bound + expected.abs().amax(0, keepdim=True) * 2**-16
    assert bool((error <= bound).all()), float((error - bound).max())
    if expected.norm() > 0:
        assert float(error.norm() / expected.norm()) < 3e-3


def run(triple, weight):
    qdata, scale, offset = weight
    return op(*triple, pack_q4_zpf16_linear(qdata), scale, offset)


@pytest.mark.parametrize("group_size", Q4_ZPF16_GROUP_SIZES)
@pytest.mark.parametrize("config", prefill.q4_zpf16_a8_prefill_configs(), ids=str)
def test_every_config_matches_exact(config, group_size):
    """M = 600 and N = 200 leave row and column tails for every tile and a
    partial band of eight row blocks; K = 4864 (19 to 152 groups) leaves a
    partial chunk of 16 group sums at every group size. A BLOCK_K above the
    group size runs at the group size. Every tile gives the first tile's
    bits, so the autotune pick cannot change the result. A tile that exceeds
    the device's shared memory is skipped, as the autotuner skips it."""

    def pinned(config):
        return triton.autotune(configs=[config], key=["M", "N", "K", "GROUP_SIZE"])(
            prefill._q4_zpf16_a8_gemm_prefill_kernel
        )

    first = prefill.q4_zpf16_a8_prefill_configs()[0]
    for m, n, k in ((600, 200, 4864), (64, 128, 512), (1, 72, 256)):
        triple, weight = operands(m, n, k, seed=m + k, group_size=group_size)
        with mock.patch.object(prefill, "_q4_zpf16_a8_gemm_prefill", pinned(first)):
            reference = run(triple, weight)
        try:
            with mock.patch.object(
                prefill, "_q4_zpf16_a8_gemm_prefill", pinned(config)
            ):
                y = run(triple, weight)
        except OutOfResources:
            pytest.skip("exceeds this device's shared memory")
        check_exact(y, triple, weight)
        assert torch.equal(y, reference)


def test_tiles_beyond_the_shared_memory_are_skipped():
    """On a device with 99 KB of shared memory per block (emulated by capping
    the limit Triton checks each launch against), the 8-warp tiles exceed it
    at group size 32: their launches raise OutOfResources, which the
    autotuner times as failed, and it picks among the other tiles. Its picks
    are cleared first, so the timings are this call's whatever ran before."""
    max_shared_mem = triton_compiler.max_shared_mem
    triple, weight = operands(300, 328, 4096, seed=7, group_size=32)
    prefill._q4_zpf16_a8_gemm_prefill.cache.clear()
    with mock.patch.object(
        triton_compiler,
        "max_shared_mem",
        lambda device: min(max_shared_mem(device), 101376),
    ):
        y = run(triple, weight)
    failed = {
        (c.kwargs["BLOCK_M"], c.kwargs["BLOCK_N"], c.num_warps, c.num_stages)
        for c, timing in prefill._q4_zpf16_a8_gemm_prefill.configs_timings.items()
        if timing[0] == float("inf")
    }
    assert failed == {(64, 256, 8, 3), (64, 128, 8, 4)}
    check_exact(y, triple, weight)


@pytest.mark.parametrize(
    "m, k, group_size",
    [(256, 6656, 256), (517, 6656, 256), (300, 256, 256), (300, 512, 256)]
    + [(517, 6656, gs) for gs in Q4_ZPF16_GROUP_SIZES[:-1]],
)
def test_op_matches_exact(m, k, group_size):
    """Autotuned (at one and two K blocks every pipelined config, or all but
    the two-stage ones, are pruned); the integer kernel is closer to the exact
    math than the fake-quant reference (BF16 weights and activations)."""
    n = 384
    qdata, scale, offset = random_q4_zpf16_weight(n, k, seed=m, group_size=group_size)
    x = torch.randn(
        m, k, device="cuda", generator=torch.Generator("cuda").manual_seed(m)
    )
    triple = activation(x, group_size)
    weight = (qdata, scale, offset)
    y = run(triple, weight)
    check_exact(y, triple, weight)
    expected = q4_zpf16_a8_exact(*triple[:2], *weight)
    fake = q4_zpf16_a8_fake_quant_linear(x, *weight).float()
    assert (y.float() - expected).norm() <= (fake - expected).norm()


@pytest.mark.parametrize("group_size", Q4_ZPF16_GROUP_SIZES)
def test_edge_values(group_size):
    """Extreme codes (|dot| = group_size * 15 * 127 per group), constant
    groups, large offsets, all-zero rows and constant activations."""
    m, n, k = 96, 160, 1024
    qdata, scale, offset = random_q4_zpf16_weight(n, k, seed=5, group_size=group_size)
    qdata[:8] = 0xFF
    qdata[8:16] = 0x00
    scale[16:24] = 2**-14
    offset[16:24] = torch.tensor([-2000.0, 1500.0], device="cuda").repeat(4)[:, None]
    offset[24:32] = 0
    scale[32:40] = 60000.0
    offset[32:40] = -65504.0
    x = torch.randn(
        m, k, device="cuda", generator=torch.Generator("cuda").manual_seed(5)
    )
    x[0] = 0
    x[1] = 3.0
    x[2] = -3.0
    x[3, ::2] = 5.0
    x[3, 1::2] = -5.0
    triple = activation(x, group_size)
    assert triple[0][1].abs().min() == 127 and triple[0][0].abs().max() == 0
    weight = (qdata, scale, offset)
    y = run(triple, weight)
    check_exact(y, triple, weight)
    assert torch.equal(y[0], torch.zeros_like(y[0]))


@pytest.mark.parametrize(
    "k, group_size",
    [(6656, gs) for gs in Q4_ZPF16_GROUP_SIZES] + [(19968, 256), (19968, 64)],
)
@pytest.mark.parametrize("name", ["mean_1", "abs", "rms_norm"])
def test_shifted_activations(name, k, group_size):
    """Activations with a large mean next to their spread make every group's
    offset term large and cancel against its code dot; the error stays within
    the FP32 term of the bound alone, at K up to fc2's."""
    m, n = 256, 512
    weight = random_q4_zpf16_weight(n, k, seed=11, group_size=group_size)
    triple = activation(shifted_activations(m, k, seed=12)[name], group_size)
    check_exact(run(triple, weight), triple, weight, column_slack=False)


def test_overflowed_offsets_match_exact():
    """Offsets that overflowed FP16 give the exact math's +-inf and NaN."""
    qdata, scale, offset = random_q4_zpf16_weight(64, 512, seed=6)
    offset[:4, 0] = float("inf")
    offset[4:8, 1] = float("-inf")
    x = torch.randn(
        32, 512, device="cuda", generator=torch.Generator("cuda").manual_seed(6)
    )
    x[0] = 0
    triple = activation(x)
    weight = (qdata, scale, offset)
    y = run(triple, weight).float()
    expected = q4_zpf16_a8_exact(*triple[:2], *weight)
    assert torch.equal(y[:, :8].isnan(), expected[:, :8].isnan())
    finite = ~expected[:, :8].isnan()
    assert torch.equal(y[:, :8][finite], expected[:, :8][finite])
    assert bool(expected[:, :8].isinf().any())
    check_exact(y[:, 8:].bfloat16(), triple, (qdata[8:], scale[8:], offset[8:]))


@pytest.mark.parametrize("group_size", [256, 64])
def test_dynamic_m(group_size):
    torch._dynamo.reset()
    n, k = 200, 1536
    qdata, scale, offset = random_q4_zpf16_weight(n, k, seed=3, group_size=group_size)
    packed = pack_q4_zpf16_linear(qdata)
    generator = torch.Generator("cuda").manual_seed(3)

    def linear(x):
        triple = int8_act_quant_op(x, group_size)
        return op(*triple, packed, scale, offset), triple

    compiled = torch.compile(linear, fullgraph=True)
    with torch._dynamo.config.patch(error_on_recompile=True):
        for m in (300, 129, 1000):
            x = torch.randn(m, k, device="cuda", generator=generator).bfloat16()
            torch._dynamo.mark_dynamic(x, 0)
            y, triple = compiled(x)
            check_exact(y, triple, (qdata, scale, offset))


def test_empty_rows():
    qdata, scale, offset = random_q4_zpf16_weight(64, 512)
    codes = torch.empty((0, 512), device="cuda", dtype=torch.int8)
    a_scale = torch.empty((0,), device="cuda", dtype=torch.float16)
    group_sum = torch.empty((0, 2), device="cuda", dtype=torch.int32)
    y = op(codes, a_scale, group_sum, pack_q4_zpf16_linear(qdata), scale, offset)
    assert y.shape == (0, 64)


def test_unsupported_inputs():
    triple, weight = operands(4, 64, 512)
    qdata, scale, offset = weight
    packed = pack_q4_zpf16_linear(qdata)
    codes, a_scale, group_sum = triple
    args = (codes, a_scale, group_sum, packed, scale, offset)
    bad = {
        "codes must be torch.int8": (codes.to(torch.int32), *args[1:]),
        "codes must be 2-D": (codes[None], *args[1:]),
        "codes must be torch.int8 [4, 512]": (
            codes[:, :256].contiguous(),
            *args[1:],
        ),
        "a_scale must be torch.float16 [4]": (codes, a_scale.float(), *args[2:]),
        "a_scale must be torch.float16 [4], got torch.float16 [2]": (
            codes,
            a_scale[:2],
            *args[2:],
        ),
        "group_sum must be torch.int32 [4, 2]": (
            codes,
            a_scale,
            group_sum[:, :1].contiguous(),
            *args[3:],
        ),
        "q4_zpf16 qdata must be uint8": (
            *args[:3],
            packed.view(torch.int8),
            scale,
            offset,
        ),
        "must be (N, K/group_size)": (*args[:4], scale[:, :1].contiguous(), offset),
        "group size of 32, 64, 128, 256": (
            *args[:4],
            scale.repeat_interleave(16, 1),
            offset.repeat_interleave(16, 1),
        ),
        "group_sum must be torch.int32 [4, 8]": (
            *args[:4],
            scale.repeat_interleave(4, 1),
            offset.repeat_interleave(4, 1),
        ),
        "weight tensors must be contiguous": (
            *args[:3],
            packed.t().contiguous().t(),
            scale,
            offset,
        ),
        "group_sum must be contiguous": (
            codes,
            a_scale,
            group_sum.t().contiguous().t(),
            *args[3:],
        ),
        "N >= 1": (*args[:3], packed[:0], scale[:0], offset[:0]),
        "on one device": (codes.cpu(), *args[1:]),
    }
    for reason, bad_args in bad.items():
        with pytest.raises(ValueError, match=re.escape(reason)):
            op(*bad_args)


def test_fake_and_export():
    triple, weight = operands(256, 64, 512)
    qdata, scale, offset = weight
    packed = pack_q4_zpf16_linear(qdata)
    with FakeTensorMode(shape_env=ShapeEnv()) as mode:
        fake = [mode.from_tensor(t) for t in (*triple, packed, scale, offset)]
        y = op(*fake)
    assert y.shape == (256, 64) and y.dtype == torch.bfloat16

    class Linear(torch.nn.Module):
        def forward(self, codes, a_scale, group_sum):
            return op(codes, a_scale, group_sum, packed, scale, offset)

    rows = torch.export.Dim("rows", min=2, max=4096)
    exported = torch.export.export(
        Linear(),
        triple,
        dynamic_shapes=({0: rows}, {0: rows}, {0: rows}),
        strict=True,
    )
    targets = [node.target for node in exported.graph.nodes]
    assert torch.ops.triton.q4_zpf16_a8_gemm_prefill.default in targets
    for m in (256, 300):
        x = torch.randn(
            m, 512, device="cuda", generator=torch.Generator("cuda").manual_seed(m)
        )
        triple = activation(x)
        check_exact(exported.module()(*triple), triple, weight)


@pytest.mark.parametrize("group_size", [256, 64])
def test_aoti_with_bounded_dynamic_m(tmp_path, group_size):
    """One AOTInductor package with the activation quant, the decode GEMV
    and the small-M bucket (both split along K into a workspace) and the
    prefill GEMM, under a dynamic M up to 64."""
    n, k = 256, 2048
    qdata, scale, offset = random_q4_zpf16_weight(n, k, seed=13, group_size=group_size)
    weight = (qdata, scale, offset)

    class Linears(torch.nn.Module):
        def __init__(self):
            super().__init__()
            for name, t in zip(("qdata", "scale", "offset"), weight):
                self.register_buffer(name, t)
            self.qdata = pack_q4_zpf16_linear(qdata)

        def forward(self, x):
            triple = int8_act_quant_op(x, group_size)
            args = (*triple, self.qdata, self.scale, self.offset)
            return (
                q4_zpf16_a8_gemv(*args, 4),
                Q4_ZPF16_A8_GEMM.op(64)(*args),
                op(*args),
            )

    x = torch.randn(64, k, device="cuda", dtype=torch.bfloat16)
    rows = torch.export.Dim("rows", min=2, max=64)
    ep = torch.export.export(Linears(), (x[:32],), dynamic_shapes=({0: rows},))
    path = torch._inductor.aoti_compile_and_package(
        ep, package_path=str(tmp_path / "q4_zpf16_a8_linears.pt2")
    )
    if is_fbcode():
        # Running the program is skipped in fbcode.
        return
    compiled = torch._inductor.aoti_load_package(path)
    for m in (2, 37, 64):
        triple = int8_act_quant_op(x[:m], group_size)
        for y in compiled(x[:m]):
            check_exact(y, triple, weight)
