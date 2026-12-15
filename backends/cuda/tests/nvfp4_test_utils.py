# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
import os

import torch
import torch.nn.functional as F
from executorch.backends.cuda.nvfp4_tensor import CudaNVFP4Tensor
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
