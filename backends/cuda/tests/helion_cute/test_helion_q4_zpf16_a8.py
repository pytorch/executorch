# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Helion CuTe q4_zpf16_a8 prefill kernels against ``triton::q4_zpf16_a8_gemm_prefill``
and ``triton::q4_zpf16_a8_gate_up_prefill`` (within a BF16 rounding) and the exact
math."""

import pytest
import torch
from executorch.backends.cuda.tests.q4_zpf16_test_utils import (
    int8_act_quant,
    random_q4_zpf16_weight,
    shifted_activations,
)
from executorch.backends.cuda.tests.test_q4_zpf16_a8_gate_up import (
    check_close_to_exact,
)
from executorch.backends.cuda.tests.test_q4_zpf16_a8_prefill_gemm import check_exact
from executorch.backends.cuda.triton.kernels import (
    q4_zpf16_a8_gated_gemm as gated,
    q4_zpf16_a8_prefill_gemm as prefill,
)
from executorch.backends.cuda.triton.kernels.q4_zpf16_a8_quantized_gemm import (
    pack_q4_zpf16_linear,
    Q4_ZPF16_GROUP_SIZES,
)

pytest.importorskip("helion")

from executorch.backends.cuda.helion.kernels import q4_zpf16_a8  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability() != (12, 0),
    reason="needs an SM120 GPU, where the CuTe kernels' configs were tuned and tested",
)

# (N, K) of the decoder's q4_zpf16_a8 linears at dim 6656 with 32 query heads, 2 KV
# heads of 128 and an FFN width of 19968: the fused qkv + output gate, o_proj
# and down_proj; the fused gate/up projection is (2 * 19968, 6656).
LINEAR_SHAPES = ((8704, 6656), (6656, 4096), (6656, 19968))
GATE_UP_SHAPE = (39936, 6656)
# (M, N, K) with row and column tails for the tiles, a partial chunk of 16
# group sums (K = 4864 is 19 to 152 groups) and a single 256-element block.
ODD_SHAPES = ((600, 200, 4864), (1, 72, 256), (65, 136, 512), (300, 264, 1280))
# Exact checks of the large shapes run on these rows and column chunks.
_CHECK_ROWS = 48
_CHECK_COLUMNS = 1024


def _activation(x, group_size):
    codes, scale = int8_act_quant(x)
    group_sum = codes.view(x.shape[0], -1, group_size).sum(-1, dtype=torch.int32)
    return codes, scale, group_sum


def _operands(m, n, k, group_size, seed=0, x=None):
    weight = random_q4_zpf16_weight(n, k, seed=seed, group_size=group_size)
    if x is None:
        g = torch.Generator("cuda").manual_seed(seed + 1)
        x = torch.randn(m, k, device="cuda", generator=g)
    qdata, scale, offset = weight
    return (
        _activation(x, group_size),
        weight,
        (pack_q4_zpf16_linear(qdata), scale, offset),
    )


def _rows(triple, rows):
    return tuple(t[rows] for t in triple)


def _check_linear(y, triple, weight):
    m, n = y.shape
    rows = torch.arange(min(m, _CHECK_ROWS), device=y.device)
    if m > _CHECK_ROWS:
        rows = torch.linspace(0, m - 1, _CHECK_ROWS, device=y.device).long()
    for c in range(0, n, _CHECK_COLUMNS):
        cols = slice(c, c + _CHECK_COLUMNS)
        check_exact(
            y[rows][:, cols],
            _rows(triple, rows),
            tuple(w[cols] for w in weight),
        )


def _check_gate_up(y, triple, weight):
    m, f = y.shape
    rows = torch.arange(min(m, _CHECK_ROWS), device=y.device)
    if m > _CHECK_ROWS:
        rows = torch.linspace(0, m - 1, _CHECK_ROWS, device=y.device).long()
    for c in range(0, f, _CHECK_COLUMNS):
        cols = slice(c, min(c + _CHECK_COLUMNS, f))
        up = slice(f + c, f + min(c + _CHECK_COLUMNS, f))
        sub = tuple(torch.cat((w[cols], w[up])) for w in weight)
        check_close_to_exact(y[rows][:, cols], _rows(triple, rows), sub)


def _check_near(y, reference, rel=2**-7):
    """Within ``rel`` (plus 2**-12 of the largest output) of the Triton op: BF16
    roundings, not its bits."""
    d = (y.float() - reference.float()).abs()
    bound = reference.float().abs() * rel + reference.float().abs().max() * 2**-12
    assert bool((d <= bound).all()), float(d.max())


def _linear(m, n, k, group_size, seed=0, x=None):
    triple, weight, linear = _operands(m, n, k, group_size, seed, x)
    args = (*triple, *linear)
    y = q4_zpf16_a8.make_kernel(False, args)(*args)
    _check_near(y, prefill.q4_zpf16_a8_gemm_prefill(*args))
    _check_linear(y, triple, weight)


def _gate_up(m, n, k, group_size, seed=0, x=None):
    triple, weight, linear = _operands(m, n, k, group_size, seed, x)
    args = (*triple, *linear)
    y = q4_zpf16_a8.make_kernel(True, args)(*args)
    # The epilogue rounds gate, up and silu(gate) to BF16 before its product: a
    # one-ulp flip of a rounded input near a tie (the kernels sum in different
    # orders) can move the BF16 output by two ulps.
    _check_near(y, gated.q4_zpf16_a8_gate_up_prefill(*args), rel=2**-6)
    _check_gate_up(y, triple, weight)


@pytest.mark.parametrize("shape", ODD_SHAPES, ids=str)
@pytest.mark.parametrize("group_size", Q4_ZPF16_GROUP_SIZES)
def test_odd_shapes(group_size, shape):
    m, n, k = shape
    _linear(m, n, k, group_size, seed=m + k)
    _gate_up(m, n, k, group_size, seed=m + k)


@pytest.mark.parametrize("group_size", (32, 256))
def test_model_shapes(group_size):
    for shape in LINEAR_SHAPES:
        _linear(64, *shape, group_size)
    _gate_up(64, *GATE_UP_SHAPE, group_size)


def test_model_shapes_at_4096_rows():
    _linear(4096, *LINEAR_SHAPES[0], 256)
    _gate_up(4096, *GATE_UP_SHAPE, 256)


@pytest.mark.parametrize("name", ("mean_1", "abs", "rms_norm"))
@pytest.mark.parametrize("group_size", (32, 256))
def test_shifted_activations(name, group_size):
    """Activations with a large mean next to their spread, whose offset term
    cancels against the code dots."""
    x = shifted_activations(200, 4864)[name]
    _linear(200, 264, 4864, group_size, x=x)
    _gate_up(200, 264, 4864, group_size, x=x)


# Every tuned table, and the default ranges at a shape no table names:
# (gated, N or F, K).
_TABLE_KEYS = (*q4_zpf16_a8.M_RANGE_CONFIGS, (False, 264, 1280), (True, 264, 1280))


@pytest.mark.parametrize("key", _TABLE_KEYS, ids=str)
def test_dynamic_m_kernels(key):
    """Each M range's config of the dynamic-M kernel ``make_dynamic_kernel``
    builds for the weight (a one-config kernel per distinct config from its own
    settings, as the export compiles one launch per config), at both ends of
    the range, against the Triton op and the exact math."""
    gate_up, n, k = key
    kernel, ranges = q4_zpf16_a8.make_dynamic_kernel(gate_up, n, k, 256)
    assert ranges[0][0] == q4_zpf16_a8.DYNAMIC_MIN_M and ranges[-1][1] is None
    rows = 2 * n if gate_up else n
    weight = random_q4_zpf16_weight(rows, k, seed=n + k, group_size=256)
    linear = (pack_q4_zpf16_linear(weight[0]), weight[1], weight[2])
    singles = {}
    for config, (first, last) in zip(kernel.configs, ranges, strict=True):
        if repr(config) not in singles:
            singles[repr(config)] = type(kernel)(
                kernel.fn, configs=[config], settings=kernel.settings
            )
        single = singles[repr(config)]
        for m in sorted({first, last if last is not None else first + 67}):
            g = torch.Generator("cuda").manual_seed(m)
            triple = _activation(torch.randn(m, k, device="cuda", generator=g), 256)
            args = (*triple, *linear)
            y = single(*args)
            if gate_up:
                _check_near(y, gated.q4_zpf16_a8_gate_up_prefill(*args), rel=2**-6)
                _check_gate_up(y, triple, weight)
            else:
                _check_near(y, prefill.q4_zpf16_a8_gemm_prefill(*args))
                _check_linear(y, triple, weight)
