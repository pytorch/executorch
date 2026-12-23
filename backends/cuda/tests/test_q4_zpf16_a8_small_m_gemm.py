# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""q4_zpf16_a8 small-M bucket ops against the exact math."""

import re
from unittest import mock

import pytest
import torch
import triton
from executorch.backends.cuda.autotune.launch_params import (
    autotune_launch_params,
    clear_launch_param_cache,
    InvalidLaunchParam,
)
from executorch.backends.cuda.quantize_op_dispatch._gemm_family_dispatch import (
    select_bucket,
)
from executorch.backends.cuda.tests.q4_zpf16_test_utils import (
    int8_act_quant,
    q4_zpf16_a8_exact,
    q4_zpf16_a8_fake_quant_linear,
    random_q4_zpf16_weight,
    shifted_activations,
    SWEPT_GROUP_SIZES,
)
from executorch.backends.cuda.triton.kernels import (
    q4_zpf16_a8_small_m_gemm as small_m,
    quantized_gemm_family as family,
)
from executorch.backends.cuda.triton.kernels.q4_zpf16_a8_quantized_gemm import (
    pack_q4_zpf16_linear,
    Q4_ZPF16_GROUP_SIZES,
)
from executorch.backends.cuda.triton.kernels.quantized_gemm_utils import (
    SPLIT_K_CANDIDATES,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)

GEMM = small_m.Q4_ZPF16_A8_GEMM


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


def check_exact(y, triple, weight):
    """BF16 output rounding only: every element within 2^-8 relative of the
    exact value (plus FP32 accumulation slack)."""
    expected = q4_zpf16_a8_exact(*triple[:2], *weight)
    assert y.dtype == torch.bfloat16 and y.shape == expected.shape
    error = (y.float() - expected).abs()
    bound = expected.abs() * 2**-8 + expected.abs().amax() * 2**-16
    assert bool((error <= bound).all()), float((error - bound).max())
    if expected.norm() > 0:
        assert float(error.norm() / expected.norm()) < 3e-3


def run(bucket, triple, weight, **launch_params):
    qdata, scale, offset = weight
    packed = pack_q4_zpf16_linear(qdata)
    return small_m._launch(bucket, *triple, packed, scale, offset, **launch_params)


def single_config(config):
    return triton.autotune(
        configs=[config], key=["M", "N", "K", "SPLIT_K", "GROUP_SIZE"]
    )(small_m._q4_zpf16_a8_kernel)


@pytest.mark.parametrize(
    "bucket, group_size",
    [(bucket, 256) for bucket in small_m.SMALL_M_BUCKETS]
    + [(bucket, gs) for bucket in (16, 32, 64) for gs in SWEPT_GROUP_SIZES[:-1]],
)
def test_every_config_matches_exact(bucket, group_size):
    """Every autotune candidate of the bucket, at M = bucket and a smaller M
    (masked rows), with and without split-K; N = 200 leaves a column tail for
    every BLOCK_N."""
    n, k = 200, 1024
    for m in sorted({bucket, bucket // 2 + 1}):
        triple, weight = operands(m, n, k, seed=bucket + m, group_size=group_size)
        for config in small_m.q4_zpf16_a8_autotune_configs(bucket):
            with mock.patch.dict(
                small_m._BUCKET_KERNELS, {bucket: single_config(config)}
            ):
                for split in (1, 2, 4):
                    check_exact(
                        run(bucket, triple, weight, split_k=split), triple, weight
                    )


@pytest.mark.parametrize("group_size", [256, 32])
@pytest.mark.parametrize("bucket", [4, 16, 64])
@pytest.mark.parametrize("k", [1280, 1536])
def test_every_split_candidate(bucket, k, group_size):
    """At 5 and 6 K blocks, split 4 leaves its last split past the blocks or
    right at their end (it writes zeros); 8 and 16 are rejected. Each split
    is deterministic."""
    blocks = k // 256
    triple, weight = operands(bucket, 136, k, seed=7, group_size=group_size)
    for split in SPLIT_K_CANDIDATES:
        if split > blocks:
            with pytest.raises(InvalidLaunchParam):
                run(bucket, triple, weight, split_k=split)
            continue
        y = run(bucket, triple, weight, split_k=split)
        check_exact(y, triple, weight)
        assert torch.equal(y, run(bucket, triple, weight, split_k=split))


def test_split_k_at_large_k():
    triple, weight = operands(32, 96, 19968, seed=3)
    for split in SPLIT_K_CANDIDATES:
        check_exact(run(32, triple, weight, split_k=split), triple, weight)


@pytest.mark.parametrize(
    "m, group_size",
    [(m, 256) for m in (1, 3, 16, 33, 64)]
    + [(33, gs) for gs in Q4_ZPF16_GROUP_SIZES[:-1]],
)
def test_bucket_op_matches_exact(m, group_size):
    triple, weight = operands(m, 160, 2048, seed=m, group_size=group_size)
    qdata, scale, offset = weight
    packed = pack_q4_zpf16_linear(qdata)
    bucket = select_bucket(GEMM, *triple, packed, scale, offset)
    assert bucket == next(b for b in small_m.SMALL_M_BUCKETS if m <= b)
    y = GEMM.op(bucket)(*triple, packed, scale, offset)
    check_exact(y, triple, weight)
    # The integer kernel is closer to the exact math than the fake-quant
    # reference (BF16 weights and activations).
    x = torch.randn(
        m, 2048, device="cuda", generator=torch.Generator("cuda").manual_seed(m)
    )
    triple = activation(x, group_size)
    y = GEMM.op(bucket)(*triple, packed, scale, offset)
    expected = q4_zpf16_a8_exact(*triple[:2], *weight)
    fake = q4_zpf16_a8_fake_quant_linear(x, *weight).float()
    assert (y.float() - expected).norm() <= (fake - expected).norm()


def test_bucket_op_autotunes_split():
    triple, weight = operands(8, 512, 4096, seed=4)
    qdata, scale, offset = weight
    packed = pack_q4_zpf16_linear(qdata)
    clear_launch_param_cache()
    with autotune_launch_params() as stats:
        y = GEMM.op(8)(*triple, packed, scale, offset)
    (pick,) = [p for p in stats.picks if p.param == "split_k"]
    assert set(pick.times_us) == set(SPLIT_K_CANDIDATES)
    check_exact(y, triple, weight)


@pytest.mark.parametrize("group_size", SWEPT_GROUP_SIZES)
def test_edge_values(group_size):
    """Extreme codes (|dot| = group_size * 15 * 127 per group), constant
    groups, large offsets, all-zero rows and a constant activation."""
    n, k, m = 64, 1024, 16
    qdata, scale, offset = random_q4_zpf16_weight(n, k, seed=5, group_size=group_size)
    qdata[:8] = 0xFF
    qdata[8:16] = 0x00
    scale[16:24] = 2**-14
    offset[16:24] = torch.tensor([-2000.0, 1500.0], device="cuda").repeat(4)[:, None]
    offset[24:32] = 0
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
    for split in (1, 4):
        y = run(16, triple, weight, split_k=split)
        check_exact(y, triple, weight)
        assert torch.equal(y[0], torch.zeros_like(y[0]))


@pytest.mark.parametrize("group_size", SWEPT_GROUP_SIZES)
@pytest.mark.parametrize("name", ["mean_1", "abs", "rms_norm"])
def test_shifted_activations(name, group_size):
    """Each group's (dot + offset * asum) * scale is one FP32 FMA chain, so
    large cancelling offset terms stay within the BF16 output rounding."""
    weight = random_q4_zpf16_weight(512, 6656, seed=11, group_size=group_size)
    x = shifted_activations(64, 6656, seed=12)[name]
    for bucket in (16, 64):
        triple = activation(x[:bucket], group_size)
        for split in (1, 4):
            check_exact(run(bucket, triple, weight, split_k=split), triple, weight)


def test_dynamic_tiles_cover_every_bucket():
    rows = [t[0] for t in small_m._DYNAMIC_M_TILES]
    assert rows == sorted(rows) and rows[-1] == max(small_m.SMALL_M_BUCKETS)
    for rows, block_m, *_ in small_m._DYNAMIC_M_TILES:
        assert block_m <= max(16, rows)


@pytest.mark.parametrize(
    "bucket, group_size",
    [(b, 256) for b in small_m.SMALL_M_BUCKETS] + [(32, 64)],
)
def test_dynamic_m_runs_fixed_tiles(bucket, group_size):
    torch._dynamo.reset()
    n, k = 200, 1536
    weight = random_q4_zpf16_weight(n, k, seed=bucket, group_size=group_size)
    qdata, scale, offset = weight
    packed = pack_q4_zpf16_linear(qdata)
    op = GEMM.op(bucket)

    def linear(x):
        triple = activation(x, group_size)
        return op(*triple, packed, scale, offset), triple

    # Inductor's quantization of x may round differently from eager's, so the
    # output is checked against the triple the graph computed.
    compiled = torch.compile(linear, fullgraph=True)
    launched = []

    def recording(launch):
        def record(bucket, codes, *args, **kwargs):
            launched.append(isinstance(codes.shape[0], int))
            return launch(bucket, codes, *args, **kwargs)

        return record

    # Without the compile caches, so the graph is traced through the launch.
    with mock.patch.object(
        small_m, "_launch_dynamic", recording(small_m._launch_dynamic)
    ), mock.patch.object(
        small_m, "_launch_static", recording(small_m._launch_static)
    ), torch._inductor.config.patch(
        fx_graph_cache=False
    ), torch._functorch.config.patch(
        enable_autograd_cache=False
    ):
        for m in sorted({bucket, bucket // 2 + 1, bucket // 2, 2}, reverse=True):
            x = torch.randn(m, k, device="cuda")
            torch._dynamo.mark_dynamic(x, 0, min=2, max=bucket)
            check_exact(*compiled(x), weight)
    # Traced once with a symbolic M, which takes the fixed tiles.
    assert launched and not any(launched)


def test_dynamic_m_skips_ranges_below_its_lower_bound():
    """M proven above 16 rows launches only the 32- and 64-row tiles."""
    torch._dynamo.reset()
    n, k = 200, 1536
    weight = random_q4_zpf16_weight(n, k, seed=17)
    qdata, scale, offset = weight
    packed = pack_q4_zpf16_linear(qdata)
    op = GEMM.op(64)

    def linear(x):
        triple = activation(x)
        return op(*triple, packed, scale, offset), triple

    compiled = torch.compile(linear, fullgraph=True)
    launched = []
    real = family.wrap_triton

    class Recording:
        def __init__(self, kernel):
            self.kernel = real(kernel)

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launched.append(kwargs["MAX_M"])
                return self.kernel[grid](*args, **kwargs)

            return launch

    with mock.patch.object(
        family, "wrap_triton", Recording
    ), torch._inductor.config.patch(
        fx_graph_cache=False
    ), torch._functorch.config.patch(
        enable_autograd_cache=False
    ):
        for m in (64, 33, 17):
            x = torch.randn(m, k, device="cuda")
            torch._dynamo.mark_dynamic(x, 0, min=17, max=64)
            check_exact(*compiled(x), weight)
    assert set(launched) == {32, 64}


def test_a_dynamic_tile_only_works_inside_its_row_range():
    n, k = 72, 512
    qdata, scale, offset = random_q4_zpf16_weight(n, k, seed=9)
    packed = pack_q4_zpf16_linear(qdata)
    bounds = zip(
        (0, *(t[0] for t in small_m._DYNAMIC_M_TILES)), small_m._DYNAMIC_M_TILES
    )
    for min_m, (rows, block_m, block_n, warps, stages) in bounds:
        for m in (min_m, min_m + 1, rows, rows + 1):
            if not 1 <= m <= max(small_m.SMALL_M_BUCKETS):
                continue
            triple = activation(torch.randn(m, k, device="cuda"))
            out = torch.full((m, n), 7.0, dtype=torch.bfloat16, device="cuda")
            small_m._q4_zpf16_a8_kernel[
                (triton.cdiv(n, block_n), triton.cdiv(rows, block_m), 1)
            ](
                *triple,
                packed,
                scale,
                offset,
                out,
                m,
                n,
                k,
                0,
                n,
                1,
                MIN_M=min_m,
                MAX_M=rows,
                GROUP_SIZE=256,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                SPLIT_K=1,
                PIPELINE_STAGES=stages,
                num_warps=warps,
                num_stages=stages,
            )
            if min_m < m <= rows:
                check_exact(out, triple, (qdata, scale, offset))
            else:
                assert bool((out == 7.0).all())


def test_unsupported_inputs():
    triple, weight = operands(8, 64, 512)
    qdata, scale, offset = weight
    packed = pack_q4_zpf16_linear(qdata)
    codes, a_scale, group_sum = triple
    args = (codes, a_scale, group_sum, packed, scale, offset)
    assert GEMM.supports(8, *args) and GEMM.supports(16, *args)
    assert not GEMM.supports(4, *args) and not GEMM.supports(2, *args)
    bad = {
        "codes must be int8": (codes.to(torch.int32), *args[1:]),
        "a_scale must be float16": (codes, a_scale.float(), *args[2:]),
        "group_sum must be int32": (codes, a_scale, group_sum.long(), *args[3:]),
        "qdata must be uint8": (*args[:3], packed.view(torch.int8), scale, offset),
        "scale must be float16": (*args[:4], scale.float(), offset),
        "offset must be float16": (*args[:5], offset.float()),
        "group_sum [M,": (codes, a_scale, group_sum[:, :1].contiguous(), *args[3:]),
        "K must be a multiple of 256": (codes[:, :384], a_scale, group_sum, *args[3:]),
        "qdata must be": (*args[:3], packed[:, :128].contiguous(), scale, offset),
        "scale and offset": (*args[:4], scale[:, :1].contiguous(), offset),
        "group size of 32, 64, 128, 256": (
            *args[:4],
            scale.repeat_interleave(16, 1),
            offset.repeat_interleave(16, 1),
        ),
        "group_sum [M, 8]": (
            *args[:4],
            scale.repeat_interleave(4, 1),
            offset.repeat_interleave(4, 1),
        ),
        "a_scale must be [M]": (codes, a_scale[:2], *args[2:]),
        "contiguous": (*args[:3], packed.t().contiguous().t(), scale, offset),
        "1-D activation scale": (codes, a_scale[:, None], *args[2:]),
        "K must be positive": tuple(
            t if t is a_scale else t[:, :0].contiguous() for t in args
        ),
    }
    for reason, bad_args in bad.items():
        with pytest.raises(RuntimeError, match=re.escape(reason)):
            GEMM.validate(8, *bad_args)
    with pytest.raises(RuntimeError, match="static M"):
        GEMM.op(4)(*args)
    with pytest.raises(RuntimeError, match="unsupported q4_zpf16_a8_gemm bucket 2"):
        GEMM.op(2)
    with mock.patch.object(torch.version, "hip", "6.2"):
        assert not GEMM.supports(8, *args)
        with pytest.raises(RuntimeError, match="NVIDIA GPU"):
            GEMM.validate(8, *args)


def test_fake_and_export():
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    triple, weight = operands(16, 64, 512)
    qdata, scale, offset = weight
    packed = pack_q4_zpf16_linear(qdata)
    with FakeTensorMode(shape_env=ShapeEnv()) as mode:
        fake = [mode.from_tensor(t) for t in (*triple, packed, scale, offset)]
        y = GEMM.op(16)(*fake)
    assert y.shape == (16, 64) and y.dtype == torch.bfloat16

    class Linear(torch.nn.Module):
        def forward(self, codes, a_scale, group_sum):
            return GEMM.op(16)(codes, a_scale, group_sum, packed, scale, offset)

    exported = torch.export.export(Linear(), triple, strict=True)
    targets = [node.target for node in exported.graph.nodes]
    assert torch.ops.triton.q4_zpf16_a8_gemm_m16.default in targets
    check_exact(exported.module()(*triple), triple, weight)
