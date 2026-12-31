# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
import contextlib
import os
from unittest import mock

import torch
import torch.nn.functional as F
from executorch.backends.cuda.nvfp4_tensor import (
    CudaNVFP4Tensor,
    nvfp4_quantize_activation_reference,
)
from executorch.extension.llm.export.nvfp4 import ExportableNVFP4Tensor

EXHAUSTIVE = os.environ.get("EXECUTORCH_CUDA_EXHAUSTIVE_TESTS") == "1"


# The quick lists run unless EXECUTORCH_CUDA_EXHAUSTIVE_TESTS=1 is set (some
# Buck targets set it) for the full sweeps.
def sweep(full, quick):
    return full if EXHAUSTIVE else quick


def shards(k, device="cpu", dtype=torch.bfloat16):
    generator = torch.Generator(device).manual_seed(2026)
    result = []
    for n, global_scale in zip((31, 19, 47), (0.25, 0.37, 0.083)):
        q = torch.randint(
            0, 256, (n, k // 2), dtype=torch.uint8, device=device, generator=generator
        )
        s = (
            (0.03 + torch.rand(n, k // 16, device=device, generator=generator) * 0.12)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
        pts = torch.tensor([global_scale], device=device)
        result.append(CudaNVFP4Tensor(q, s, pts, orig_dtype=dtype))
    return result


def static_scale(value, device="cuda"):
    """A static activation scale as the kernels take it (None: dynamic)."""
    return None if value is None else torch.tensor([[value]], device=device)


def split_k_scale_case(k, wide=False, n=16):
    """Inputs on which the FP32 orders of the W4A4 global scales differ: one
    activation 1.6875 with static scale 1.125 against E2M1 1 x block scale 1
    and global scale bits 0x3B984BDB (the raw accumulator is exactly 1.5, and
    ``(acc * g) * pts`` and ``acc * (g * pts)`` round to different BF16), or,
    with ``wide``, ``acc * g`` overflows FP32 while ``g * pts`` is 1. Returns
    ``(x, weight, static_scale)``."""
    x = torch.zeros(1, k, device="cuda", dtype=torch.bfloat16)
    q = torch.zeros(n, k // 2, device="cuda", dtype=torch.uint8)
    s = torch.full((n, k // 16), 0x38, device="cuda", dtype=torch.uint8)
    if wide:
        g, pts = 2.0**100, 2.0**-100
        x.fill_(2688 * g)
        q.fill_(0x77)
        s.fill_(0x7E)
    else:
        g = 1.125
        pts = torch.tensor(0x3B984BDB, dtype=torch.int32).view(torch.float32).item()
        x[0, 0] = 1.6875
        q[:, 0] = 0x02
    w = CudaNVFP4Tensor(q, s, torch.tensor([pts], device="cuda"))
    return x, w, static_scale(g)


def split_k_scale_accumulator(x, w, static):
    """The exact FP32 W4A4 accumulator of ``split_k_scale_case`` (global scales
    excluded) and the dequantization scales ``(g, pts)``."""
    from executorch.backends.cuda.triton.kernels.nvfp4_quantized_gemm import (
        nvfp4_quantize_activation,
    )

    q, s, g = nvfp4_quantize_activation(x, static)
    one = torch.ones(1, device="cuda")
    a = CudaNVFP4Tensor(q, s, one, orig_dtype=torch.float32).dequantize()
    b = CudaNVFP4Tensor(w.qdata, w.scale, one, orig_dtype=torch.float32)
    return a @ b.dequantize().T, g[:, None], w.per_tensor_scale.reshape(1, -1)


def portable_weight(pts=1.0, scale_byte=40):
    return ExportableNVFP4Tensor(
        torch.zeros((70, 24), dtype=torch.uint32),
        torch.full((70, 12), scale_byte, dtype=torch.uint8),
        torch.tensor(pts),
        16,
        torch.bfloat16,
    )


def weight(n, k):
    generator = torch.Generator("cuda").manual_seed(42)
    q = torch.randint(
        0, 256, (n, k // 2), device="cuda", dtype=torch.uint8, generator=generator
    )
    s = (
        (0.05 + torch.rand(n, k // 16, device="cuda", generator=generator) * 0.1)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    return CudaNVFP4Tensor(q, s, torch.tensor(0.25, device="cuda"))


def dynamic_rows(mode, tensor, upper):
    """``tensor`` as a fake tensor whose dim 0 is dynamic, bounded by ``upper``
    (None: unbounded)."""
    from torch.fx.experimental.symbolic_shapes import (
        DimDynamic,
        StatelessSymbolicContext,
        StrictMinMaxConstraint,
    )
    from torch.utils._sympy.value_ranges import ValueRanges

    constraint = (
        None
        if upper is None
        else StrictMinMaxConstraint(vr=ValueRanges(1, upper), warn_only=False)
    )
    context = StatelessSymbolicContext(
        dynamic_sizes=[DimDynamic.DYNAMIC] + [DimDynamic.STATIC] * (tensor.ndim - 1),
        constraint_sizes=[constraint] + [None] * (tensor.ndim - 1),
    )
    return mode.from_tensor(tensor, symbolic_context=context)


def folded_activations(x, static=None):
    """A fake-quantized reference's BF16 activations, ``e2m1 * fl(block scale
    / gs)`` rounded once, from the torch reference quantizer's codes and block
    scales."""
    q, s, _ = nvfp4_quantize_activation_reference(x, static)
    if static is None:
        amax = x.float().abs().amax(1, keepdim=True).clamp(1e-12)
        gs = (torch.ones_like(amax) / amax) * 2688.0
    else:
        gs = torch.ones_like(x[:, :1], dtype=torch.float32) / static.reshape(1, 1)
    one = torch.ones(1, device=x.device)
    unit = torch.full_like(s, 0x38)
    e2m1 = CudaNVFP4Tensor(q, unit, one, orig_dtype=torch.float32).dequantize()
    block = s.view(torch.float8_e4m3fn).float().repeat_interleave(16, 1)
    return (e2m1 * (block / gs)).to(torch.bfloat16)


def single_product_case(rows, device="cuda"):
    """One nonzero product: activation 0.03125 in a K16 block of maximum 0.625
    and a row of maximum 1 (dynamic gs 2688, block scale 288, E2M1 0.5),
    against weight 3. The fake-quantized activation is BF16(0.5 * fl(288 /
    2688)) = 0.053466796875 and the product rounds to BF16 0.16015625;
    scaling 0.5 * 288 * 3 by the row's 1 / 2688 after the dot gives
    0.1611328125 instead."""
    x = torch.zeros(rows, 256, device=device, dtype=torch.bfloat16)
    x[:, 0], x[:, 16], x[:, 17] = 1.0, 0.625, 0.03125
    q = torch.zeros(4, 128, device=device, dtype=torch.uint8)
    q[0, 8] = 0x50  # E2M1 3 at column 17
    s = torch.full((4, 16), 0x38, device=device, dtype=torch.uint8)
    return CudaNVFP4Tensor(q, s, torch.ones(1, device=device)), x, 0.16015625


def overflow_case(rows, device="cuda"):
    """All-ones activations (dynamic gs 2688, block scale 448, E2M1 6: the
    fake-quantized value is 1) against weights decoding to 2**112 (E2M1 6,
    block scale 448, global scale 2688 * 2**-112): the dot is 256 * 2**112 =
    2**120. Accumulating the unscaled activations (2688) first would reach
    2688 * 2**120, past FP32's range."""
    x = torch.ones(rows, 256, device=device, dtype=torch.bfloat16)
    q = torch.full((4, 128), 0x77, device=device, dtype=torch.uint8)
    s = torch.full((4, 16), 0x7E, device=device, dtype=torch.uint8)
    gs = torch.tensor([2688 * 2.0**-112], device=device)
    w = CudaNVFP4Tensor(q, s, torch.ones_like(gs) / gs, global_scale=gs)
    return w, x, 2.0**120


class PackedLinear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(42)
        q = torch.randint(0, 256, (96, 96), dtype=torch.uint8)
        s = torch.full((96, 12), 0.0625).to(torch.float8_e4m3fn).view(torch.uint8)
        self.register_buffer("weight", CudaNVFP4Tensor(q, s, torch.tensor(0.25)))
        self.register_buffer("bias", torch.randn(96, dtype=torch.bfloat16))

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


def nvfp4_activation_oracle(x, w, static=None, decode=False):
    """``x @ w.T`` in FP64, before the output rounding, as an NVFP4-activation
    op computes it on this GPU. With native FP4, and on the dp4a decode GEMV,
    the quantizer's E2M1 x E4M3 activations times the row global scale; every
    other emulated route (tile, small-M buckets, dequant + matmul, the
    dequantizing GEMV) consumes a fake-quantized reference's BF16 activations,
    the row global scale folded in, times ``dequantize()``'s BF16 weights.
    ``decode``: the linear runs ``nvfp4_nvfp4_decode`` (on 4-byte aligned
    weights)."""
    import importlib.util

    from executorch.backends.cuda.nvfp4_tensor import (
        nvfp4_folded_activation_reference,
        nvfp4_quantize_activation_reference,
    )
    from executorch.backends.cuda.triton.kernels.nvfp4_quantized_gemm import (
        _has_native_fp4_conversion,
    )

    dp4a = (
        decode
        and torch.version.hip is None
        and importlib.util.find_spec(
            "executorch.backends.cuda.triton.kernels.nvfp4_dp4a_gemv"
        )
        is not None
    )
    if _has_native_fp4_conversion() or dp4a:
        q, s, g = nvfp4_quantize_activation_reference(x, static)
        one = torch.ones(1, dtype=torch.float32, device=x.device)
        codes = CudaNVFP4Tensor(q, s, one, orig_dtype=torch.float64).dequantize()
        return (codes * g.double().reshape(-1, 1)) @ w.dequantize(torch.float64).T
    a = nvfp4_folded_activation_reference(x, static).double()
    return a @ w.dequantize(torch.bfloat16).double().T


# ROCm reports the gfx architecture as the compute capability: 10.x for gfx10,
# 12.x for gfx12.
ROCM_CAPABILITIES = [(10, 0), (10, 3), (12, 0)]


@contextlib.contextmanager
def fake_gpu(capability, hip=None):
    """A GPU of ``capability``, on a ROCm build when ``hip`` names its version."""
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "get_device_capability", return_value=capability),
        mock.patch.object(torch.version, "hip", hip),
    ):
        yield
