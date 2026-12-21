# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""q4_zpf16_a8 linears over packed weight buffers.

The weight is ``qdata`` uint8 [N, K/2] in the ``pack_q4_zpf16_linear`` layout and
fp16 ``scale`` and ``offset`` [N, K/group_size]. BF16 activations are
quantized per token with ``triton::int8_act_quant`` at the weight's group
size; the integer W4A8 kernel (GEMV, small-M bucket or prefill GEMM) is picked
at trace time from the bound of M, the flattened rows, by ``Q4_ZPF16_A8_ROUTING_ROWS``.
"""

import torch
from executorch.backends.cuda.triton.kernels.int8_act_quant import int8_act_quant
from executorch.backends.cuda.triton.kernels.q4_zpf16_a8_gated_gemm import (
    Q4_ZPF16_A8_GATE_UP,
    q4_zpf16_a8_gate_up_gemv,
    q4_zpf16_a8_gate_up_prefill,
)
from executorch.backends.cuda.triton.kernels.q4_zpf16_a8_gemv import q4_zpf16_a8_gemv
from executorch.backends.cuda.triton.kernels.q4_zpf16_a8_prefill_gemm import (
    q4_zpf16_a8_gemm_prefill,
)
from executorch.backends.cuda.triton.kernels.q4_zpf16_a8_quantized_gemm import (
    q4_zpf16_group_size,
    Q4_ZPF16_GROUP_SIZES,
    Q4_ZPF16_K_BLOCK,
)
from executorch.backends.cuda.triton.kernels.q4_zpf16_a8_small_m_gemm import (
    Q4_ZPF16_A8_GEMM,
)
from torch._subclasses.fake_tensor import is_fake
from torch.fx.experimental.symbolic_shapes import statically_known_true

# Group size -> the largest M bound of (the GEMV, the small-M buckets, the
# gate/up small-M buckets).
Q4_ZPF16_A8_ROUTING_ROWS = {
    32: (4, 32, 16),
    64: (2, 64, 16),
    128: (2, 64, 16),
    256: (2, 64, 32),
}

_LINEAR = (q4_zpf16_a8_gemv, Q4_ZPF16_A8_GEMM, q4_zpf16_a8_gemm_prefill)
_GATE_UP = (
    q4_zpf16_a8_gate_up_gemv,
    Q4_ZPF16_A8_GATE_UP,
    q4_zpf16_a8_gate_up_prefill,
)


def _group_size(x, qdata, scale):
    if x.dtype != torch.bfloat16:
        raise ValueError(f"q4_zpf16_a8 linear takes BF16 activations, got {x.dtype}")
    # Export traces on any device; the CUDA backend compiles the program.
    tracing = torch.compiler.is_compiling() or is_fake(x)
    if (x.device.type != "cuda" and not tracing) or torch.version.hip is not None:
        raise ValueError("q4_zpf16_a8 linear runs on NVIDIA CUDA devices only")
    k = qdata.shape[1] * 2
    if x.shape[-1] != k:
        raise ValueError(
            f"q4_zpf16_a8 linear activations have K = {x.shape[-1]}, the weight K = {k}"
        )
    group_size = q4_zpf16_group_size(k, scale.shape[1]) if scale.dim() == 2 else None
    if group_size is None:
        raise ValueError(
            f"q4_zpf16_a8 linear needs K a multiple of {Q4_ZPF16_K_BLOCK} and a group "
            f"size of {', '.join(map(str, Q4_ZPF16_GROUP_SIZES))}; got K = {k} "
            f"with scale {tuple(scale.shape)}"
        )
    return group_size


def _routed(flat, qdata, scale, offset, group_size, kernels, gated, **options):
    gemv, family, prefill = kernels
    args = (*int8_act_quant(flat, group_size), qdata, scale, offset)
    gemv_rows, small_m_rows, gate_up_rows = Q4_ZPF16_A8_ROUTING_ROWS[group_size]
    m = flat.shape[0]
    if statically_known_true(m <= gemv_rows):
        return gemv(*args, **options)
    if statically_known_true(m <= (gate_up_rows if gated else small_m_rows)):
        bucket = next(b for b in family.buckets if statically_known_true(m <= b))
        return family.op(bucket)(*args, **options)
    return prefill(*args, **options)


def q4_zpf16_a8_linear(
    x: torch.Tensor, qdata: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor
) -> torch.Tensor:
    """BF16 ``x`` [..., K] times the packed q4_zpf16 weight [N, K] -> BF16 [..., N]."""
    group_size = _group_size(x, qdata, scale)
    flat = x.reshape(-1, x.shape[-1])
    out = _routed(flat, qdata, scale, offset, group_size, _LINEAR, gated=False)
    return out.reshape(*x.shape[:-1], qdata.shape[0])


def q4_zpf16_a8_gated_linear(
    x: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
    swiglu_fp32: bool = False,
) -> torch.Tensor:
    """``silu(x @ gate.T) * (x @ up.T)`` for a packed q4_zpf16 weight whose rows
    are ``[gate; up]`` -> BF16 [..., N / 2]. Gate and up are rounded to BF16;
    by default ``silu(gate)`` is too, before the FP32 product (eager
    ``F.silu(gate) * up``), and with ``swiglu_fp32`` SiLU,
    ``gate * sigmoid(gate)``, and the product stay FP32 and round once at the
    output."""
    group_size = _group_size(x, qdata, scale)
    if qdata.shape[0] % 2:
        raise ValueError("q4_zpf16_a8 gated linear needs an even number of weight rows")
    flat = x.reshape(-1, x.shape[-1])
    out = _routed(
        flat,
        qdata,
        scale,
        offset,
        group_size,
        _GATE_UP,
        gated=True,
        swiglu_fp32=swiglu_fp32,
    )
    return out.reshape(*x.shape[:-1], qdata.shape[0] // 2)
