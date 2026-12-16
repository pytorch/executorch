# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""NVFP4 linear/embedding dispatch captured at eager and torch.export time.

Every linear computes with its weight's ``act_dtype`` exactly
(``CudaNVFP4Tensor``): ``nvfp4`` quantizes the activations to NVFP4,
``bf16`` keeps them in the model's 16-bit dtype. The op is chosen per linear
at trace time from M's static value or upper bound, never by timing one
activation dtype against another; split-K and tile configurations stay tuned
at AOTI compile time, and each op picks native or emulated kernels by GPU
capability (see the kernels' docstrings):

* decode (M statically <= 4): ``triton::nvfp4_nvfp4_decode`` /
  ``triton::nvfp4_bf16_decode``;
* prefill: ``triton::nvfp4_nvfp4_gemm`` / ``triton::nvfp4_bf16_gemm``.

NVFP4 ops always receive the weight's static activation scale. On CUDA, FP32
activations are quantized onto the NVFP4 grid (``nvfp4``) or rounded to BF16
(``bf16``), so ``nvfp4`` weights never run unquantized activations; real CPU
tensors take a dense fallback that applies the torch reference quantizer
first for ``nvfp4``.

The environment fixes the rest of the policy when the model is traced
(``nvfp4_policy``):

* ``ET_CUDA_NVFP4_PREFILL_OUTPUT``: ``input`` (default) keeps the activation
  dtype; ``fp32`` returns FP32 from prefill linears (M not statically <= 4).
"""

from typing import NamedTuple

import torch
import torch.nn.functional as F

from executorch.backends.cuda.nvfp4_tensor import (
    CudaNVFP4Tensor,
    nvfp4_folded_activation_reference,
)
from executorch.backends.cuda.quantize_op_dispatch._gemm_family_dispatch import (
    can_launch_triton,
    chunked_dequant_linear,
)
from executorch.backends.cuda.triton.kernels.nvfp4_output import (
    NVFP4_DECODE_MAX_ROWS,
    nvfp4_prefill_fp32_enabled,
    nvfp4_prefill_output_dtype,
)
from torch.fx.experimental.symbolic_shapes import statically_known_true


class NVFP4Policy(NamedTuple):
    """The environment's NVFP4 policy, resolved once per traced linear."""

    fp32_prefill_output: bool


def nvfp4_policy():
    return NVFP4Policy(nvfp4_prefill_fp32_enabled())


def _weight_rows(w, rows):
    """Rows ``rows`` (a slice or index tensor) of ``w`` as a CudaNVFP4Tensor."""
    pts, gs = w.per_tensor_scale, w.global_scale
    return CudaNVFP4Tensor(
        w.qdata[rows],
        w.scale[rows],
        pts if pts.numel() == 1 else pts[rows],
        orig_dtype=w.orig_dtype,
        global_scale=gs if gs is None or gs.numel() == 1 else gs[rows],
    )


def _reference_linear(flat, w, dtype):
    """Dense fallback for real CPU tensors with the CUDA routes' operands:
    NVFP4 activations as a fake-quantized reference computes them, the row
    global scale folded in before the 16-bit rounding
    (``nvfp4_folded_activation_reference``), or for ``bf16`` the 16-bit
    activations (FP32 rounded to BF16), times ``dequantize()``'s weights in
    that 16-bit dtype, accumulated in FP32 and rounded once."""
    act16 = torch.bfloat16 if flat.dtype == torch.float32 else flat.dtype
    if w.act_dtype == "bf16":
        act = flat.to(act16).float()
    elif w.act_dtype == "nvfp4":
        act = nvfp4_folded_activation_reference(flat, w.act_per_tensor_scale)
        act = act.float()
    out = chunked_dequant_linear(
        act,
        w.shape[0],
        lambda i, j: F.linear(
            act, _weight_rows(w, slice(i, j)).dequantize(act16).float()
        ),
    )
    return out.to(dtype)


def _nvfp4_linear(flat, w, policy):
    """``flat @ w.T`` with ``w``'s activation dtype on CUDA or fake tensors."""
    from executorch.backends.cuda.triton.kernels.nvfp4_quantized_gemm import (
        nvfp4_bf16_decode,
        nvfp4_bf16_gemm,
        nvfp4_nvfp4_decode,
        nvfp4_nvfp4_gemm,
    )

    nvfp4 = w.act_dtype == "nvfp4"
    weight = (w.qdata, w.scale, w.per_tensor_scale)
    gs = w.global_scale
    output_dtype = nvfp4_prefill_output_dtype(flat, policy.fp32_prefill_output)
    act = flat if nvfp4 or flat.dtype != torch.float32 else flat.to(torch.bfloat16)
    if act is not flat and output_dtype is None:
        # The result dtype follows the FP32 input, not the BF16 operands: the
        # kernels store FP32, since widening a BF16 store cannot restore it.
        output_dtype = torch.float32
    if statically_known_true(flat.shape[0] <= NVFP4_DECODE_MAX_ROWS):
        decode = {
            "unit_scale": w.unit_scale,
            "global_scale": gs,
            "output_dtype": output_dtype,
        }
        if nvfp4:
            out = nvfp4_nvfp4_decode(act, *weight, w.act_per_tensor_scale, **decode)
        else:
            out = nvfp4_bf16_decode(act, *weight, **decode)
    elif nvfp4:
        out = nvfp4_nvfp4_gemm(
            act,
            *weight,
            w.act_per_tensor_scale,
            output_dtype=output_dtype,
            global_scale=gs,
        )
    else:
        out = nvfp4_bf16_gemm(act, *weight, output_dtype=output_dtype, global_scale=gs)
    return out.to(output_dtype or flat.dtype)


@CudaNVFP4Tensor.implements([torch.ops.aten.linear.default])
@CudaNVFP4Tensor.implements_torch_function([F.linear])
def _linear(func, types, args, kwargs):
    x, w = args[:2]
    bias = args[2] if len(args) > 2 else kwargs.get("bias")
    policy = nvfp4_policy()
    if x.shape[-1] != w.shape[-1]:
        raise RuntimeError("NVFP4 linear input and weight K dimensions must match")
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError(
            f"NVFP4 linear activations must be BF16, FP16 or FP32, got {x.dtype}"
        )
    flat = x.reshape(-1, x.shape[-1]).contiguous()
    if can_launch_triton(flat):
        out = _nvfp4_linear(flat, w, policy)
    else:
        dtype = nvfp4_prefill_output_dtype(flat, policy.fp32_prefill_output)
        out = _reference_linear(flat, w, dtype or x.dtype)
    out = out.reshape(*x.shape[:-1], w.shape[0])
    return out if bias is None else out + bias


@CudaNVFP4Tensor.implements([torch.ops.aten.embedding.default])
@CudaNVFP4Tensor.implements_torch_function([F.embedding])
def _embedding(func, types, args, kwargs):
    if func is F.embedding:
        indices, w = args[:2]
        # F.embedding passes everything after weight by keyword.
        if kwargs.get("max_norm") is not None:
            raise ValueError("NVFP4 embedding does not support in-place max_norm")
    else:
        w, indices = args[:2]
    if not can_launch_triton(indices):
        flat = indices.reshape(-1)
        if flat.numel() and bool(((flat < 0) | (flat >= w.shape[0])).any()):
            raise IndexError(
                f"NVFP4 embedding index out of range for {w.shape[0]} rows"
            )
        return _weight_rows(w, flat).dequantize().reshape(*indices.shape, w.shape[1])
    from executorch.backends.cuda.triton.kernels.nvfp4_quantized_gemm import (
        nvfp4_embedding,
    )

    return nvfp4_embedding(
        indices.contiguous(),
        w.qdata,
        w.scale,
        w.per_tensor_scale,
        w.orig_dtype,
        w.global_scale,
    )


@CudaNVFP4Tensor.implements(
    [torch.ops.aten.detach.default, torch.ops.aten.alias.default]
)
def _identity(func, types, args, kwargs):
    return args[0]


@CudaNVFP4Tensor.implements([torch.ops.aten.t.default])
def _transpose(func, types, args, kwargs):
    # A dense transpose would let ``x @ w.t()`` skip the activation dtype.
    w = args[0]
    if w.act_dtype != "bf16":
        raise RuntimeError(
            f"NVFP4 weights with act_dtype={w.act_dtype!r} run through F.linear; "
            "transposing them would drop the activation quantization"
        )
    return w.dequantize().t()


@CudaNVFP4Tensor.implements([torch.ops.aten._to_copy.default])
def _copy(func, types, args, kwargs):
    return args[0].to(**kwargs)
