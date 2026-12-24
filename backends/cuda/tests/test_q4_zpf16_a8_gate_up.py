# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""q4_zpf16_a8 gate/up linears with the SiLU/mul epilogue: each variant against
its unfused linear followed by ``F.silu(gate) * up``, or with ``swiglu_fp32``
by ``silu_mul_fp32``: ``gate * sigmoid(gate) * up`` in FP32, rounded once to
BF16."""

import re
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from executorch.backends.cuda.autotune.launch_params import InvalidLaunchParam
from executorch.backends.cuda.quantize_op_dispatch._gemm_family_dispatch import (
    select_bucket,
)
from executorch.backends.cuda.tests.q4_zpf16_test_utils import (
    int8_act_quant,
    q4_zpf16_a8_exact,
    random_q4_zpf16_weight,
    shifted_activations,
    SWEPT_GROUP_SIZES,
)
from executorch.backends.cuda.triton.kernels import (
    q4_zpf16_a8_gated_gemm as gated,
    q4_zpf16_a8_gemv as gemv,
    q4_zpf16_a8_prefill_gemm as prefill,
    q4_zpf16_a8_small_m_gemm as small_m,
    quantized_gemm_family as family,
)
from executorch.backends.cuda.triton.kernels.q4_zpf16_a8_gated_gemm import _silu_mul
from executorch.backends.cuda.triton.kernels.q4_zpf16_a8_quantized_gemm import (
    pack_q4_zpf16_linear,
    Q4_ZPF16_GROUP_SIZES,
)
from executorch.backends.cuda.triton.kernels.quantized_gemm_utils import (
    SPLIT_K_CANDIDATES,
)
from triton.runtime.errors import OutOfResources

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)

GATE_UP = gated.Q4_ZPF16_A8_GATE_UP


def silu_mul(y):
    gate, up = y.chunk(2, dim=-1)
    return F.silu(gate) * up


def swiglu_fp32(gate, up):
    gate = gate.float()
    return (gate * torch.sigmoid(gate) * up.float()).bfloat16()


def silu_mul_fp32(y):
    return swiglu_fp32(*y.chunk(2, dim=-1))


def epilogue(swiglu_fp32):
    return silu_mul_fp32 if swiglu_fp32 else silu_mul


def swiglu_flag(node):
    """The ``swiglu_fp32`` argument of an exported gate/up op node."""
    names = [argument.name for argument in node.target._schema.arguments]
    index = names.index("swiglu_fp32")
    if "swiglu_fp32" in node.kwargs:
        return node.kwargs["swiglu_fp32"]
    return node.args[index] if index < len(node.args) else False


def activation(x, group_size=256):
    codes, scale = int8_act_quant(x)
    group_sum = codes.view(x.shape[0], -1, group_size).sum(-1, dtype=torch.int32)
    return codes, scale, group_sum


def operands(m, n, k, seed=0, group_size=256):
    """An activation triple, the canonical weight and its linear layout."""
    q, s, o = random_q4_zpf16_weight(n, k, seed=seed, group_size=group_size)
    g = torch.Generator("cuda").manual_seed(seed + 1)
    x = torch.randn(m, k, device="cuda", generator=g)
    return activation(x, group_size), (q, s, o), (pack_q4_zpf16_linear(q), s, o)


def check_close_to_exact(y, triple, weight, swiglu_fp32=False):
    """Against the exact integer math with gate and up rounded to BF16: only
    the kernel's FP32 accumulation order (a BF16 ulp of gate or up at most)
    and the output rounding differ."""
    exact = q4_zpf16_a8_exact(*triple[:2], *weight).bfloat16()
    expected = epilogue(swiglu_fp32)(exact).float()
    assert y.dtype == torch.bfloat16 and y.shape == expected.shape
    error = (y.float() - expected).abs()
    bound = expected.abs() * 2**-6 + expected.abs().amax() * 2**-12
    assert bool((error <= bound).all()), float((error - bound).max())
    assert float(error.norm() / expected.norm()) < 3e-3


def pinned(kernel, config, key):
    return triton.autotune(configs=[config], key=key)(kernel.fn)


@pytest.mark.parametrize(
    "m, group_size",
    [(m, 256) for m in (1, 2, 3, 4, 6)] + [(3, gs) for gs in SWEPT_GROUP_SIZES[:-1]],
)
def test_gemv_matches_unfused_for_every_split(m, group_size):
    # 11 blocks of 256 along K and 150 output columns: tails everywhere.
    triple, weight, linear = operands(m, 300, 2816, seed=m, group_size=group_size)
    for split in SPLIT_K_CANDIDATES:
        args = (*triple, *linear, m)
        if split > 11:
            with pytest.raises(InvalidLaunchParam):
                gated.launch_q4_zpf16_a8_gate_up_gemv(*args, split_k=split)
            continue
        y = gated.launch_q4_zpf16_a8_gate_up_gemv(*args, split_k=split)
        check_close_to_exact(y, triple, weight)
        # Both kernels autotune the same key over the same configs.
        unfused = gemv.launch_q4_zpf16_a8_gemv(*args, split_k=split)
        assert torch.equal(y, silu_mul(unfused))


@pytest.mark.parametrize(
    "split, group_size", [(1, 256), (4, 256), (4, 32), (1, 64), (4, 128)]
)
def test_gemv_every_config_matches_unfused(split, group_size):
    """Every config at groups of 256, every fourth at the other sizes."""
    m = 3
    triple, weight, linear = operands(m, 200, 2816, seed=3, group_size=group_size)
    key = ["M", "N", "K", "SPLIT", "ROWS", "GROUP_SIZE"]
    configs = gemv.GEMV_CONFIGS if group_size == 256 else gemv.GEMV_CONFIGS[::4]
    for config in configs:
        with mock.patch.object(
            gated,
            "_q4_zpf16_a8_gate_up_gemv",
            pinned(gated._q4_zpf16_a8_gate_up_gemv, config, key),
        ), mock.patch.object(
            gemv, "_q4_zpf16_a8_gemv", pinned(gemv._q4_zpf16_a8_gemv, config, key)
        ):
            args = (*triple, *linear, m)
            y = gated.launch_q4_zpf16_a8_gate_up_gemv(*args, split_k=split)
            unfused = gemv.launch_q4_zpf16_a8_gemv(*args, split_k=split)
        assert torch.equal(y, silu_mul(unfused)), config


def test_gemv_op_full_fc1_width_and_validation():
    triple, weight, linear = operands(2, 39936, 512, seed=4)
    y = gated.q4_zpf16_a8_gate_up_gemv(*triple, *linear)
    assert y.shape == (2, 19968)
    check_close_to_exact(y, triple, weight)
    q, s, o = linear
    with pytest.raises(ValueError, match="even number"):
        gated.q4_zpf16_a8_gate_up_gemv(*triple, q[:-1], s[:-1], o[:-1])
    with pytest.raises(ValueError, match="qdata"):
        gated.q4_zpf16_a8_gate_up_gemv(*triple, q[:, :-1], s, o)
    empty = gated.q4_zpf16_a8_gate_up_gemv(*(t[:0] for t in triple), *linear)
    assert empty.shape == (0, 19968)


@pytest.mark.parametrize(
    "bucket, group_size",
    [(bucket, 256) for bucket in gated.GATE_UP_BUCKETS]
    + [(bucket, gs) for bucket in (16, 32) for gs in SWEPT_GROUP_SIZES[:-1]],
)
def test_small_m_every_config_matches_unfused(bucket, group_size):
    """Every tile of the bucket (its dot is exact and its FP32 epilogue runs
    per element in group order, so any tile matches the unfused kernel at the
    same split), at M = bucket and a masked smaller M, with and without
    split-K; 100 output columns leave a tail for every tile width."""
    n, k = 200, 1536
    key = ["M", "N", "K", "SPLIT_K", "GROUP_SIZE"]
    for m in sorted({bucket, bucket // 2 + 1}):
        triple, weight, linear = operands(
            m, n, k, seed=bucket + m, group_size=group_size
        )
        for config in gated._BUCKET_KERNELS[bucket].configs:
            kernel = pinned(gated._BUCKET_KERNELS[bucket], config, key)
            with mock.patch.dict(gated._BUCKET_KERNELS, {bucket: kernel}):
                for split in (1, 2, 4):
                    y = gated._launch(bucket, *triple, *linear, split_k=split)
                    unfused = small_m._launch(bucket, *triple, *linear, split_k=split)
                    assert torch.equal(y, silu_mul(unfused)), (config, split)
        check_close_to_exact(y, triple, weight)


@pytest.mark.parametrize("group_size", [256, 32])
def test_small_m_split_candidates_at_fc2_like_k(group_size):
    triple, weight, linear = operands(32, 96, 19968, seed=5, group_size=group_size)
    for split in SPLIT_K_CANDIDATES:
        y = gated._launch(32, *triple, *linear, split_k=split)
        assert torch.equal(
            y, silu_mul(small_m._launch(32, *triple, *linear, split_k=split))
        )
    check_close_to_exact(y, triple, weight)


@pytest.mark.parametrize(
    "m, group_size",
    [(m, 256) for m in (1, 3, 16, 17, 32)]
    + [(17, gs) for gs in Q4_ZPF16_GROUP_SIZES[:-1]],
)
def test_bucket_op_matches_exact(m, group_size):
    triple, weight, linear = operands(m, 160, 2048, seed=m, group_size=group_size)
    bucket = select_bucket(GATE_UP, *triple, *linear)
    assert bucket == next(b for b in gated.GATE_UP_BUCKETS if m <= b)
    check_close_to_exact(GATE_UP.op(bucket)(*triple, *linear), triple, weight)


@pytest.mark.parametrize(
    "bucket, group_size",
    [(b, 256) for b in gated.GATE_UP_BUCKETS] + [(32, 64)],
)
def test_dynamic_m_matches_unfused(bucket, group_size):
    torch._dynamo.reset()
    n, k = 200, 1536
    _, weight, linear = operands(1, n, k, seed=bucket, group_size=group_size)
    fused_op, unfused_op = GATE_UP.op(bucket), small_m.Q4_ZPF16_A8_GEMM.op(bucket)

    def both(x):
        triple = activation(x, group_size)
        return fused_op(*triple, *linear), unfused_op(*triple, *linear), triple

    compiled = torch.compile(both, fullgraph=True)
    launched = []

    def record(bucket, codes, *args, **kwargs):
        launched.append(isinstance(codes.shape[0], int))
        return original(bucket, codes, *args, **kwargs)

    original = gated._launch_dynamic
    with mock.patch.object(
        gated, "_launch_dynamic", record
    ), torch._inductor.config.patch(
        fx_graph_cache=False
    ), torch._functorch.config.patch(
        enable_autograd_cache=False
    ):
        for m in sorted({bucket, bucket // 2 + 1, 2}, reverse=True):
            x = torch.randn(m, k, device="cuda")
            torch._dynamo.mark_dynamic(x, 0, min=2, max=bucket)
            y, unfused, triple = compiled(x)
            # Both take the split from the SM count, the same here.
            assert torch.equal(y, silu_mul(unfused))
            check_close_to_exact(y, triple, weight)
    assert launched and not any(launched)


def test_dynamic_m_skips_ranges_below_its_lower_bound():
    """M proven above 16 rows launches only the 32-row tile."""
    torch._dynamo.reset()
    n, k = 200, 1536
    _, weight, linear = operands(1, n, k, seed=19)
    fused_op, unfused_op = GATE_UP.op(32), small_m.Q4_ZPF16_A8_GEMM.op(32)

    def both(x):
        triple = activation(x)
        return fused_op(*triple, *linear), unfused_op(*triple, *linear), triple

    compiled = torch.compile(both, fullgraph=True)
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
        for m in (32, 17):
            x = torch.randn(m, k, device="cuda")
            torch._dynamo.mark_dynamic(x, 0, min=17, max=32)
            y, unfused, triple = compiled(x)
            assert torch.equal(y, silu_mul(unfused))
            check_close_to_exact(y, triple, weight)
    assert set(launched) == {32}


@triton.jit
def _silu_mul_kernel(
    G, U, Y, N: tl.constexpr, SWIGLU_FP32: tl.constexpr, BLOCK: tl.constexpr
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(G + i, i < N, 0).to(tl.float32)
    u = tl.load(U + i, i < N, 0).to(tl.float32)
    tl.store(Y + i, _silu_mul(g, u, Y.dtype.element_ty, SWIGLU_FP32), i < N)


def finite_bf16_values():
    bits = torch.arange(-(2**15), 2**15, device="cuda", dtype=torch.int32)
    values = bits.to(torch.int16).view(torch.bfloat16)
    return values[values.isfinite()].contiguous()


def test_epilogue_matches_eager_for_every_bf16_gate():
    """The epilogue's SiLU (an approximate exp and division in FP32, rounded
    to BF16) and product equal eager ``F.silu(gate) * up`` for every finite
    BF16 gate."""
    gate = finite_bf16_values()
    generator = torch.Generator("cuda").manual_seed(0)
    for _ in range(3):
        up = torch.randn(gate.shape, device="cuda", generator=generator).bfloat16()
        y = torch.empty_like(gate)
        _silu_mul_kernel[(triton.cdiv(gate.numel(), 1024),)](
            gate, up, y, gate.numel(), False, 1024
        )
        assert torch.equal(y, F.silu(gate) * up)


def test_fp32_epilogue_matches_eager_sigmoid_for_every_bf16_gate():
    """The FP32 epilogue's SiLU is eager ``gate * torch.sigmoid(gate)`` in FP32
    bit for bit for every finite BF16 gate (up = 1, FP32 output), and every
    finite BF16 gate times each of a set of BF16 ups rounds once to that
    formula's product. Compared as integers, so signed zeros count."""
    gate = finite_bf16_values()
    silu = torch.empty(gate.shape, device="cuda", dtype=torch.float32)
    _silu_mul_kernel[(triton.cdiv(gate.numel(), 1024),)](
        gate, torch.ones_like(gate), silu, gate.numel(), True, 1024
    )
    g = gate.float()
    expected = g * torch.sigmoid(g)
    assert torch.equal(silu.view(torch.int32), expected.view(torch.int32))
    generator = torch.Generator("cuda").manual_seed(0)
    ups = torch.cat(
        [
            torch.tensor([1.0, -1.0, 0.5, 3.0, -7.25, 2**-10, 300.0], device="cuda"),
            2 * torch.randn(57, device="cuda", generator=generator),
        ]
    ).bfloat16()
    gates = gate[:, None].expand(-1, ups.numel()).contiguous()
    up = ups[None, :].expand_as(gates).contiguous()
    y = torch.empty_like(gates)
    _silu_mul_kernel[(triton.cdiv(gates.numel(), 1024),)](
        gates, up, y, gates.numel(), True, 1024
    )
    assert torch.equal(y.view(torch.int16), swiglu_fp32(gates, up).view(torch.int16))


def test_dynamic_tiles_cover_every_bucket():
    rows = [t[0] for t in gated._DYNAMIC_M_TILES]
    assert rows == sorted(rows) and rows[-1] == max(gated.GATE_UP_BUCKETS)
    assert set(gated._TILE_SPACE) == set(gated.GATE_UP_BUCKETS)
    assert set(gated.GATE_UP_BUCKETS) <= set(small_m.SMALL_M_BUCKETS)


def test_unsupported_inputs():
    triple, _, (q, s, o) = operands(4, 64, 512)
    assert GATE_UP.supports(4, *triple, q, s, o)
    odd = (q[:63].contiguous(), s[:63].contiguous(), o[:63].contiguous())
    with pytest.raises(RuntimeError, match="even number"):
        GATE_UP.validate(4, *triple, *odd)
    with pytest.raises(RuntimeError, match=re.escape("qdata must be uint8")):
        GATE_UP.validate(4, *triple, q.view(torch.int8), s, o)


@pytest.mark.parametrize("group_size", SWEPT_GROUP_SIZES)
def test_prefill_every_config_matches_unfused(group_size):
    """Every tile (the integer dots are exact, the rank-K/group_size offset
    product and the FP32 epilogue per element do not depend on the tile)
    against the unfused prefill GEMM at one tile; K = 4864 (19 to 152 groups)
    leaves a partial 16-group chunk at every group size, and M = 70 and 100
    output columns leave row and column tails. A tile that exceeds the
    device's shared memory is skipped, as the autotuner skips it."""
    m, n, k = 70, 200, 4864
    triple, weight, linear = operands(m, n, k, seed=8, group_size=group_size)
    key = ["M", "N", "K", "GROUP_SIZE"]
    first = prefill.q4_zpf16_a8_prefill_configs()[0]
    with mock.patch.object(
        prefill,
        "_q4_zpf16_a8_gemm_prefill",
        pinned(prefill._q4_zpf16_a8_gemm_prefill, first, key),
    ):
        unfused = silu_mul(prefill.q4_zpf16_a8_gemm_prefill(*triple, *linear))
    for config in prefill.q4_zpf16_a8_prefill_configs():
        try:
            with mock.patch.object(
                gated,
                "_q4_zpf16_a8_gate_up_prefill",
                pinned(gated._q4_zpf16_a8_gate_up_prefill, config, key),
            ):
                y = gated.q4_zpf16_a8_gate_up_prefill(*triple, *linear)
        except OutOfResources:
            continue
        assert torch.equal(y, unfused), config
    check_close_to_exact(y, triple, weight)


@pytest.mark.parametrize(
    "m, group_size", [(1, 256), (256, 256), (1000, 256), (256, 32)]
)
def test_prefill_op_matches_unfused(m, group_size):
    triple, weight, linear = operands(m, 39936, 512, seed=m, group_size=group_size)
    y = gated.q4_zpf16_a8_gate_up_prefill(*triple, *linear)
    assert y.shape == (m, 19968)
    assert torch.equal(y, silu_mul(prefill.q4_zpf16_a8_gemm_prefill(*triple, *linear)))
    check_close_to_exact(y, triple, weight)
    q, s, o = linear
    with pytest.raises(ValueError, match="even number"):
        gated.q4_zpf16_a8_gate_up_prefill(*triple, q[:-1], s[:-1], o[:-1])


@pytest.mark.parametrize("group_size", SWEPT_GROUP_SIZES)
@pytest.mark.parametrize("name", ["mean_1", "abs", "rms_norm"])
def test_shifted_activations(name, group_size):
    """Activations with a large mean next to their spread through the prefill
    and small-M variants, each against its unfused linear (whose bound
    against the exact math its own tests check) and the exact math."""
    q, s, o = random_q4_zpf16_weight(512, 6656, seed=11, group_size=group_size)
    linear = (pack_q4_zpf16_linear(q), s, o)
    x = shifted_activations(256, 6656, seed=12)[name]
    triple = activation(x, group_size)
    y = gated.q4_zpf16_a8_gate_up_prefill(*triple, *linear)
    assert torch.equal(y, silu_mul(prefill.q4_zpf16_a8_gemm_prefill(*triple, *linear)))
    check_close_to_exact(y, triple, (q, s, o))
    triple = activation(x[:16], group_size)
    for split in (1, 4):
        y = gated._launch(16, *triple, *linear, split_k=split)
        unfused = small_m._launch(16, *triple, *linear, split_k=split)
        assert torch.equal(y, silu_mul(unfused))
    check_close_to_exact(y, triple, (q, s, o))


def test_prefill_dynamic_m():
    _, weight, linear = operands(1, 200, 1536, seed=9)

    def both(x):
        triple = activation(x)
        return (
            gated.q4_zpf16_a8_gate_up_prefill(*triple, *linear),
            prefill.q4_zpf16_a8_gemm_prefill(*triple, *linear),
            triple,
        )

    compiled = torch.compile(both, fullgraph=True, dynamic=True)
    for m in (300, 129, 2):
        y, unfused, triple = compiled(torch.randn(m, 1536, device="cuda"))
        assert torch.equal(y, silu_mul(unfused))
        check_close_to_exact(y, triple, weight)


def test_fake_export_and_compile():
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    triple, weight, linear = operands(16, 64, 512)
    for mode, op in (
        (FakeTensorMode(shape_env=ShapeEnv()), GATE_UP.op(16)),
        (FakeTensorMode(), torch.ops.triton.q4_zpf16_a8_gate_up_gemv),
        (FakeTensorMode(), torch.ops.triton.q4_zpf16_a8_gate_up_prefill),
    ):
        with mode:
            y = op(*(mode.from_tensor(t) for t in (*triple, *linear)))
        assert y.shape == (16, 32) and y.dtype == torch.bfloat16

    class GateUp(torch.nn.Module):
        def forward(self, codes, a_scale, group_sum):
            args = (codes, a_scale, group_sum, *linear)
            return (
                GATE_UP.op(16)(*args),
                gated.q4_zpf16_a8_gate_up_gemv(*args),
                gated.q4_zpf16_a8_gate_up_prefill(*args),
            )

    rows = torch.export.Dim("rows", min=1, max=16)
    exported = torch.export.export(
        GateUp(), triple, dynamic_shapes=({0: rows}, {0: rows}, {0: rows})
    )
    targets = {node.target for node in exported.graph.nodes}
    assert torch.ops.triton.q4_zpf16_a8_gate_up_m16.default in targets
    assert torch.ops.triton.q4_zpf16_a8_gate_up_gemv.default in targets
    assert torch.ops.triton.q4_zpf16_a8_gate_up_prefill.default in targets
    eager = GateUp()(*triple)
    for y, expected in zip(exported.module()(*triple), eager):
        check_close_to_exact(y, triple, weight)
        assert torch.equal(y, expected)
    for y, expected in zip(torch.compile(GateUp(), fullgraph=True)(*triple), eager):
        assert torch.equal(y, expected)


@pytest.mark.parametrize("swiglu_fp32", [False, True])
@pytest.mark.parametrize(
    "m, group_size", [(m, 256) for m in (1, 2, 3, 4)] + [(m, 32) for m in (1, 4)]
)
def test_gemv_epilogue_modes_match_unfused(m, group_size, swiglu_fp32):
    """Each epilogue against the unfused GEMV's BF16 gate and up at the same
    config (every fourth) and split, with and without split-K."""
    triple, weight, linear = operands(m, 300, 2816, seed=20 + m, group_size=group_size)
    key = ["M", "N", "K", "SPLIT", "ROWS", "GROUP_SIZE"]
    args = (*triple, *linear, m)
    for config in gemv.GEMV_CONFIGS[::4]:
        with mock.patch.object(
            gated,
            "_q4_zpf16_a8_gate_up_gemv",
            pinned(gated._q4_zpf16_a8_gate_up_gemv, config, key + ["SWIGLU_FP32"]),
        ), mock.patch.object(
            gemv, "_q4_zpf16_a8_gemv", pinned(gemv._q4_zpf16_a8_gemv, config, key)
        ):
            for split in (1, 4):
                y = gated.launch_q4_zpf16_a8_gate_up_gemv(
                    *args, swiglu_fp32, split_k=split
                )
                unfused = gemv.launch_q4_zpf16_a8_gemv(*args, split_k=split)
                assert torch.equal(y, epilogue(swiglu_fp32)(unfused)), (config, split)
                other = epilogue(not swiglu_fp32)(unfused)
                assert not torch.equal(y, other), (config, split)
    check_close_to_exact(y, triple, weight, swiglu_fp32)
    op = gated.q4_zpf16_a8_gate_up_gemv(*triple, *linear, swiglu_fp32=swiglu_fp32)
    check_close_to_exact(op, triple, weight, swiglu_fp32)


@pytest.mark.parametrize(
    "bucket, group_size",
    [(bucket, 256) for bucket in gated.GATE_UP_BUCKETS] + [(16, 32), (32, 64)],
)
def test_small_m_fp32_epilogue_matches_unfused(bucket, group_size):
    """``test_small_m_every_config_matches_unfused`` with the FP32 epilogue."""
    n, k = 200, 1536
    key = ["M", "N", "K", "SPLIT_K", "GROUP_SIZE", "SWIGLU_FP32"]
    for m in sorted({bucket, bucket // 2 + 1}):
        triple, weight, linear = operands(
            m, n, k, seed=30 + bucket + m, group_size=group_size
        )
        for config in gated._BUCKET_KERNELS[bucket].configs:
            kernel = pinned(gated._BUCKET_KERNELS[bucket], config, key)
            with mock.patch.dict(gated._BUCKET_KERNELS, {bucket: kernel}):
                for split in (1, 2, 4):
                    y = gated._launch(bucket, *triple, *linear, True, split_k=split)
                    unfused = small_m._launch(bucket, *triple, *linear, split_k=split)
                    assert torch.equal(y, silu_mul_fp32(unfused)), (config, split)
                    assert not torch.equal(y, silu_mul(unfused)), (config, split)
        check_close_to_exact(y, triple, weight, swiglu_fp32=True)
        op = GATE_UP.op(bucket)(*triple, *linear, swiglu_fp32=True)
        check_close_to_exact(op, triple, weight, swiglu_fp32=True)


@pytest.mark.parametrize("swiglu_fp32", [False, True])
@pytest.mark.parametrize("bucket", [16, 32])
def test_dynamic_m_epilogue_modes_match_unfused(bucket, swiglu_fp32):
    torch._dynamo.reset()
    n, k = 200, 1536
    _, weight, linear = operands(1, n, k, seed=40 + bucket)
    fused_op, unfused_op = GATE_UP.op(bucket), small_m.Q4_ZPF16_A8_GEMM.op(bucket)

    def both(x):
        triple = activation(x)
        return (
            fused_op(*triple, *linear, swiglu_fp32=swiglu_fp32),
            unfused_op(*triple, *linear),
            triple,
        )

    compiled = torch.compile(both, fullgraph=True)
    with torch._inductor.config.patch(
        fx_graph_cache=False
    ), torch._functorch.config.patch(enable_autograd_cache=False):
        for m in sorted({bucket, bucket // 2 + 1, 2}, reverse=True):
            x = torch.randn(m, k, device="cuda")
            torch._dynamo.mark_dynamic(x, 0, min=2, max=bucket)
            y, unfused, triple = compiled(x)
            assert torch.equal(y, epilogue(swiglu_fp32)(unfused))
            assert not torch.equal(y, epilogue(not swiglu_fp32)(unfused))
            check_close_to_exact(y, triple, weight, swiglu_fp32)


@pytest.mark.parametrize("group_size", SWEPT_GROUP_SIZES)
def test_prefill_fp32_epilogue_matches_unfused(group_size):
    """``test_prefill_every_config_matches_unfused`` with the FP32 epilogue,
    and the op at larger M."""
    m, n, k = 70, 200, 4864
    triple, weight, linear = operands(m, n, k, seed=50, group_size=group_size)
    key = ["M", "N", "K", "GROUP_SIZE"]
    first = prefill.q4_zpf16_a8_prefill_configs()[0]
    with mock.patch.object(
        prefill,
        "_q4_zpf16_a8_gemm_prefill",
        pinned(prefill._q4_zpf16_a8_gemm_prefill, first, key),
    ):
        unfused = silu_mul_fp32(prefill.q4_zpf16_a8_gemm_prefill(*triple, *linear))
    for config in prefill.q4_zpf16_a8_prefill_configs():
        try:
            with mock.patch.object(
                gated,
                "_q4_zpf16_a8_gate_up_prefill",
                pinned(
                    gated._q4_zpf16_a8_gate_up_prefill, config, key + ["SWIGLU_FP32"]
                ),
            ):
                y = gated.q4_zpf16_a8_gate_up_prefill(
                    *triple, *linear, swiglu_fp32=True
                )
        except OutOfResources:
            continue
        assert torch.equal(y, unfused), config
    check_close_to_exact(y, triple, weight, swiglu_fp32=True)
    for m in (256, 1000):
        triple, weight, linear = operands(m, 4096, 512, seed=m, group_size=group_size)
        y = gated.q4_zpf16_a8_gate_up_prefill(*triple, *linear, swiglu_fp32=True)
        unfused = prefill.q4_zpf16_a8_gemm_prefill(*triple, *linear)
        assert torch.equal(y, silu_mul_fp32(unfused))
        check_close_to_exact(y, triple, weight, swiglu_fp32=True)


def test_epilogue_modes_tune_separately():
    """The mode is part of every autotune key, so neither mode reuses the
    other's pick or single-config kernel."""
    for kernel in (
        gated._q4_zpf16_a8_gate_up_gemv,
        gated._q4_zpf16_a8_gate_up_prefill,
        *gated._BUCKET_KERNELS.values(),
    ):
        assert "SWIGLU_FP32" in kernel.keys


def test_fp32_epilogue_export():
    """The flag is an argument of every exported gate/up op, and the exported
    program reproduces eager."""
    triple, weight, linear = operands(16, 64, 512, seed=60)

    class GateUp(torch.nn.Module):
        def forward(self, codes, a_scale, group_sum):
            args = (codes, a_scale, group_sum, *linear)
            return (
                GATE_UP.op(16)(*args, swiglu_fp32=True),
                gated.q4_zpf16_a8_gate_up_gemv(*args, swiglu_fp32=True),
                gated.q4_zpf16_a8_gate_up_prefill(*args, swiglu_fp32=True),
            )

    rows = torch.export.Dim("rows", min=1, max=16)
    exported = torch.export.export(
        GateUp(), triple, dynamic_shapes=({0: rows}, {0: rows}, {0: rows})
    )
    flags = [
        swiglu_flag(node)
        for node in exported.graph.nodes
        if "gate_up" in str(node.target)
    ]
    assert flags == [True] * 3
    eager = GateUp()(*triple)
    for y, expected in zip(exported.module()(*triple), eager):
        check_close_to_exact(y, triple, weight, swiglu_fp32=True)
        assert torch.equal(y, expected)
