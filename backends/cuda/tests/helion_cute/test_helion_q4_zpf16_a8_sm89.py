# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The SM89 (RTX 4090) q4_zpf16_a8 kernels: the flat-K kernels give the bits of
the kernels they restructure, and each SM89 range's config, up to the weight's
``SM89_MAX_M``, against the Triton ops and the exact math."""

import pytest
import torch
from executorch.backends.cuda.tests.q4_zpf16_test_utils import random_q4_zpf16_weight
from executorch.backends.cuda.triton.kernels import (
    q4_zpf16_a8_gated_gemm as gated,
    q4_zpf16_a8_prefill_gemm as prefill,
)
from executorch.backends.cuda.triton.kernels.q4_zpf16_a8_quantized_gemm import (
    pack_q4_zpf16_linear,
)

pytest.importorskip("helion")

import helion  # noqa: E402
from executorch.backends.cuda.helion.kernels import q4_zpf16_a8  # noqa: E402
from executorch.backends.cuda.tests.helion_cute.test_helion_q4_zpf16_a8 import (  # noqa: E402
    _activation,
    _check_gate_up,
    _check_linear,
    _check_near,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability() != (8, 9),
    reason="needs an SM89 GPU, where the SM89 configs were tuned and tested",
)

_KEYS = tuple(q4_zpf16_a8.M_RANGE_CONFIGS_SM89)


def _weight(key):
    gate_up, n, k = key
    weight = random_q4_zpf16_weight(
        2 * n if gate_up else n, k, seed=n + k, group_size=256
    )
    return weight, (pack_q4_zpf16_linear(weight[0]), weight[1], weight[2])


def _kernel(fn, config):
    return helion.kernel(
        fn,
        config=helion.Config(**config),
        backend="cute",
        static_shapes=True,
        dot_precision="tf32x3",
        ignore_warnings=[helion.exc.FastMathUnused],
    )


def _sizes(key):
    """The M of each SM89 range's ends, up to the weight's SM89_MAX_M."""
    max_m = q4_zpf16_a8.SM89_MAX_M[key]
    first = q4_zpf16_a8.DYNAMIC_MIN_M
    for last, config in q4_zpf16_a8.M_RANGE_CONFIGS_SM89[key]:
        end = max_m if last is None else min(last, max_m)
        yield config, sorted({first, end})
        if last is None or last >= max_m:
            break
        first = last + 1


@pytest.mark.parametrize("key", _KEYS, ids=str)
def test_flat_k_kernels_give_the_bits(key):
    gate_up, n, k = key
    _weight_value, linear = _weight(key)
    flat, original = (
        (
            q4_zpf16_a8._q4_zpf16_a8_gate_up_prefill_flat_k,
            q4_zpf16_a8._q4_zpf16_a8_gate_up_prefill,
        )
        if gate_up
        else (q4_zpf16_a8._q4_zpf16_a8_prefill_flat_k, q4_zpf16_a8._q4_zpf16_a8_prefill)
    )
    for config, sizes in _sizes(key):
        for m in sizes:
            g = torch.Generator("cuda").manual_seed(m)
            args = (
                *_activation(torch.randn(m, k, device="cuda", generator=g), 256),
                *linear,
            )
            assert torch.equal(
                _kernel(flat, config)(*args), _kernel(original, config)(*args)
            ), (config, m)


@pytest.mark.parametrize("key", _KEYS, ids=str)
def test_dynamic_m_kernels(key):
    gate_up, n, k = key
    kernel, ranges = q4_zpf16_a8.make_dynamic_kernel(
        gate_up, n, k, 256, arch=q4_zpf16_a8.SM89
    )
    assert ranges[0][0] == q4_zpf16_a8.DYNAMIC_MIN_M and ranges[-1][1] is None
    weight, linear = _weight(key)
    max_m = q4_zpf16_a8.SM89_MAX_M[key]
    for config, (first, last) in zip(kernel.configs, ranges, strict=True):
        single = type(kernel)(kernel.fn, configs=[config], settings=kernel.settings)
        end = max_m if last is None else min(last, max_m)
        for m in sorted({first, end}):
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
