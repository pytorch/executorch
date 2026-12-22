#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
NVFP4 export-compatible quantization.

Upstream NVFP4Tensor's dequantize() uses raw Python ops that don't survive
run_decompositions. This module registers a torch.library custom op
(torchao::dequantize_nvfp4) so the dequant node persists through export,
similar to how dequantize_affine works for int4.

Usage:
    from executorch.extension.export_util.nvfp4 import ExportableNVFP4Config
    from torchao.quantization import quantize_

    quantize_(model, ExportableNVFP4Config())
"""

import types
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor
from torchao.core.config import AOBaseConfig
from torchao.prototype.mx_formats.kernels import f4_unpacked_to_f32, unpack_uint4
from torchao.prototype.mx_formats.nvfp4_tensor import (
    nvfp4_quantize,
    per_tensor_amax_to_scale,
)
from torchao.quantization.quant_api import _quantization_type
from torchao.quantization.transform_module import register_quantize_module_handler
from torchao.utils import TorchAOBaseTensor

aten = torch.ops.aten


@torch.library.custom_op("torchao::dequantize_nvfp4", mutates_args=())
def nvfp4_dequantize(
    qdata: Tensor,
    scale: Tensor,
    per_tensor_scale: Tensor,
    block_size: int,
    output_dtype: torch.dtype = torch.float32,
    global_scale: float | None = None,
) -> Tensor:
    """Dequantize NVFP4 packed data: ``e2m1 * (e4m3_scale * per_tensor_scale)``,
    or with ``global_scale`` (the quantizer's ``gs``) ``e2m1 * (e4m3_scale /
    global_scale)``, both scale factors combined in FP32 first (the division
    IEEE), then rounded once to ``output_dtype``."""
    data_unpacked = unpack_uint4(qdata.view(torch.uint8).contiguous())
    data_f32 = f4_unpacked_to_f32(data_unpacked)

    M = data_f32.shape[0]
    K = data_f32.shape[1]

    data_f32 = data_f32.view(M, K // block_size, block_size)
    scale_fp8 = scale.view(torch.float8_e4m3fn)
    scale_f32 = scale_fp8.to(torch.float32).view(M, K // block_size, 1)
    if global_scale is None:
        scale_f32 = per_tensor_scale * scale_f32
    else:
        # A tensor divisor: CUDA divides by a scalar as a multiply by its
        # rounded reciprocal, which is not the IEEE division the spec uses.
        scale_f32 = scale_f32 / torch.full_like(scale_f32, global_scale)
    result = (data_f32 * scale_f32).view(M, K)
    return result.to(output_dtype)


@nvfp4_dequantize.register_fake
def _(
    qdata,
    scale,
    per_tensor_scale,
    block_size,
    output_dtype=torch.float32,
    global_scale=None,
):
    M = qdata.shape[0]
    K = qdata.shape[1] * 8  # 8 FP4 values per uint32
    return torch.empty(M, K, dtype=output_dtype, device=qdata.device)


class ExportableNVFP4Tensor(TorchAOBaseTensor):
    """NVFP4 tensor subclass that dequantizes via a registered custom op.

    ``act_per_tensor_scale`` is an optional static activation global scale, a
    Python float (ModelOpt ``input_scale``, i.e. ``amax / (6 * 448)``);
    None means activations are scaled dynamically per row. ``dequantize`` and
    ``linear`` ignore it and ``torchao::dequantize_nvfp4`` has no argument for
    it, so it never reaches an exported graph: backends that quantize
    activations to NVFP4 read it from the tensor when they pack the weight. It
    is an optional attribute, so tensors serialized before it existed still
    load, with None.

    ``global_scale`` is the quantizer's optional weight global scale ``gs``
    (a Python float holding an exact FP32 value; ``per_tensor_scale`` is its
    decode multiplier ``1 / gs``). With it, decoding computes each block's
    FP32 factor as ``e4m3_scale / gs`` (IEEE division), the order a
    fake-quantized checkpoint's BF16 weights were produced in, so they decode
    back bit-exactly; ``e4m3_scale * per_tensor_scale`` can differ by one
    BF16 ulp. Also an optional attribute (None: the multiplier order).
    """

    tensor_data_names = ["qdata", "scale", "per_tensor_scale"]
    tensor_attribute_names = ["block_size", "orig_dtype"]
    optional_tensor_attribute_names = ["act_per_tensor_scale", "global_scale"]
    act_per_tensor_scale = None
    global_scale = None

    @classmethod
    def __tensor_unflatten__(cls, tensor_data, attributes, outer_size, outer_stride):
        attributes = {"act_per_tensor_scale": None, "global_scale": None, **attributes}
        return super().__tensor_unflatten__(
            tensor_data, attributes, outer_size, outer_stride
        )

    def __new__(
        cls,
        qdata,
        scale,
        per_tensor_scale,
        block_size,
        orig_dtype,
        act_per_tensor_scale=None,
        global_scale=None,
    ):
        K = qdata.shape[-1] * 8  # 8 FP4 values per uint32
        shape = (qdata.shape[0], K)
        self = torch.Tensor._make_wrapper_subclass(
            cls, shape, dtype=orig_dtype, device=qdata.device, requires_grad=False
        )
        self.qdata = qdata
        self.scale = scale
        self.per_tensor_scale = per_tensor_scale
        self.block_size = block_size
        self.orig_dtype = orig_dtype
        if act_per_tensor_scale is not None:
            act = torch.as_tensor(act_per_tensor_scale, dtype=torch.float32)
            if act.numel() != 1:
                raise ValueError("NVFP4 act_per_tensor_scale must be a scalar")
            act_per_tensor_scale = float(act)
        self.act_per_tensor_scale = act_per_tensor_scale
        if global_scale is not None:
            gs = torch.as_tensor(global_scale, dtype=torch.float32)
            # The CUDA kernels' e4m3 / gs decode is exact in this range.
            if gs.numel() != 1 or not 2.0**-104 <= float(gs) <= 2.0**125:
                raise ValueError(
                    "NVFP4 global_scale must be a scalar in [2**-104, 2**125]"
                )
            global_scale = float(gs)
        self.global_scale = global_scale
        return self

    def dequantize(self, output_dtype=None):
        dtype = output_dtype or self.orig_dtype
        return torch.ops.torchao.dequantize_nvfp4(
            self.qdata,
            self.scale,
            self.per_tensor_scale,
            self.block_size,
            output_dtype=dtype,
            global_scale=self.global_scale,
        )

    def to(self, *args, **kwargs) -> "ExportableNVFP4Tensor":
        """Move device and/or set the output dtype *without* dequantizing.

        Mirrors ``ExportableInt4Tensor.to``: the packed ``qdata`` (uint32) and
        ``scale`` (uint8 E4M3 block scales) only move across devices -- neither
        is a floating scale, so casting to the activation dtype must not touch
        their bit patterns. ``per_tensor_scale`` (a float32 scalar) follows the
        device only, and ``orig_dtype`` (the dequantized output dtype) follows
        ``dtype``. Use :meth:`dequantize` to materialize a dense tensor.
        """
        kwargs = self._get_to_kwargs(*args, **kwargs)
        device = kwargs.pop("device")
        dtype = kwargs.pop("dtype")
        assert dtype.is_floating_point, f"expected a floating dtype; got {dtype}"
        return ExportableNVFP4Tensor(
            self.qdata.to(device),
            self.scale.to(device),
            self.per_tensor_scale.to(device),
            self.block_size,
            dtype,
            self.act_per_tensor_scale,
            self.global_scale,
        )

    __torch_function__ = torch._C._disabled_torch_function_impl


implements = ExportableNVFP4Tensor.implements


@implements([aten.linear.default])
def _(func, types, args, kwargs):
    input_tensor = args[0]
    weight_tensor = args[1]
    bias = args[2] if len(args) > 2 else None
    weight_dequant = weight_tensor.dequantize()
    return torch.nn.functional.linear(input_tensor, weight_dequant, bias)


@implements([aten.embedding.default])
def _(func, types, args, kwargs):
    weight_tensor = args[0]
    indices = args[1]
    weight_dequant = weight_tensor.dequantize()
    return torch.nn.functional.embedding(indices, weight_dequant)


@implements([aten.t.default])
def _(func, types, args, kwargs):
    return args[0].dequantize().t()


@implements([aten.detach.default])
def _(func, types, args, kwargs):
    return args[0]


@implements([aten._to_copy.default])
def _(func, types, args, kwargs):
    dtype = kwargs.get("dtype", args[0].orig_dtype)
    return args[0].dequantize(output_dtype=dtype)


@dataclass
class ExportableNVFP4Config(AOBaseConfig):
    """NVFP4 weight-only quantization config for torch.export."""

    use_per_tensor_scale: bool = True


def _linear_extra_repr(self):
    return (
        f"in_features={self.weight.shape[1]}, "
        f"out_features={self.weight.shape[0]}, "
        f"weight={_quantization_type(self.weight)}"
    )


@register_quantize_module_handler(ExportableNVFP4Config)
def _exportable_nvfp4_transform(module: nn.Module, config: ExportableNVFP4Config):
    weight = module.weight

    if weight.shape[-2] % 16 != 0 or weight.shape[-1] % 16 != 0:
        raise RuntimeError(
            f"NVFP4 requires weight dims divisible by 16, got {weight.shape}"
        )

    per_tensor_scale = None
    if config.use_per_tensor_scale:
        tensor_amax = torch.max(torch.abs(weight))
        # A zero global scale (all-zero weight) would turn every block scale
        # into 0/0 = NaN; a unit one packs the weight as exact zeros.
        per_tensor_scale = torch.where(
            tensor_amax > 0,
            per_tensor_amax_to_scale(tensor_amax),
            torch.ones_like(tensor_amax),
        )

    scales_fp8, qdata_packed = nvfp4_quantize(
        weight, block_size=16, per_tensor_scale=per_tensor_scale
    )

    qdata_u32 = qdata_packed.view(torch.uint32)
    scales_u8 = scales_fp8.view(torch.uint8)

    pts = torch.as_tensor(
        1.0 if per_tensor_scale is None else per_tensor_scale,
        dtype=torch.float32,
        device=weight.device,
    )
    quantized_weight = ExportableNVFP4Tensor(
        qdata_u32,
        scales_u8,
        pts,
        block_size=16,
        orig_dtype=weight.dtype,
    )
    module.weight = nn.Parameter(quantized_weight, requires_grad=False)
    if isinstance(module, nn.Linear):
        module.extra_repr = types.MethodType(_linear_extra_repr, module)
    return module
