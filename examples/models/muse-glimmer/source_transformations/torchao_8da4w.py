# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Export transform for the packed TorchAO 8da4w decoder.

Express activation quantization with PyTorch ops and keep weight codes packed
behind torchao::dequantize_int4_tensor. A backend can lower dequantize + linear
or embedding to its own kernels, or supply a packed linear operator that takes
BF16 activations, unsigned codes, FP16 scales, and fractional FP16 offsets. An
operator with integer kernels can take the activations before quantization and
quantize them itself with quantize_per_token_int8.

The default linear uses FP32 reconstructed weights and rounds the result to
BF16. The eager checkpoint rounds each weight to BF16 before the dot product.
An overflowing FP16 activation scale raises in eager and produces NaNs in the
exported linear.
"""

import torch
from executorch.examples.models.muse_glimmer.model.torchao_8da4w_reference import (
    Int4WeightInt8ActTensor,
    quantize_per_token_int8,
)
from executorch.extension.llm.export.int4 import dequantize_int4_tensor
from torch import nn


class _PackedWeight(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.register_buffer("codes", weight.codes.detach())
        self.group_size = weight.group_size
        # dequantize_int4_tensor expects [K/group_size, N] and (q - zero_point).
        self.register_buffer("scale", weight.scale.t().float().contiguous())
        self.register_buffer("zero_point", -weight.offset.t().float().contiguous())

    def dequantize(self, dtype):
        return dequantize_int4_tensor(
            self.codes, self.scale, self.zero_point, self.group_size, dtype
        )


def _quantize_activation(x):
    codes, scale = quantize_per_token_int8(x)
    return (codes * scale).bfloat16()


class _Linear(_PackedWeight):
    def forward(self, x):
        return nn.functional.linear(
            _quantize_activation(x).float(), self.dequantize(torch.float32)
        ).bfloat16()


class _PackedLinear(nn.Module):
    def __init__(self, weight, packed_linear, quantize_activations):
        super().__init__()
        self.register_buffer("codes", weight.codes.detach())
        self.register_buffer("scale", weight.scale.detach())
        self.register_buffer("offset", weight.offset.detach())
        self.packed_linear = packed_linear
        self.quantize_activations = quantize_activations

    def forward(self, x):
        if self.quantize_activations:
            x = _quantize_activation(x)
        return self.packed_linear(x, self.codes, self.scale, self.offset)


class _Norm(nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.register_buffer("weight", norm.weight.detach())
        self.eps = norm.eps

    def forward(self, x):
        # Accumulate and apply the gain in FP32, then round to the input dtype.
        return torch.nn.functional.rms_norm(
            x.float(), (self.weight.shape[0],), self.weight.float(), self.eps
        ).to(x.dtype)


class _Embedding(_PackedWeight):
    def forward(self, ids):
        return nn.functional.embedding(ids, self.dequantize(torch.float32)).bfloat16()


def replace_8da4w_weights(
    model: nn.Module, *, packed_linear=None, quantize_activations: bool = True
) -> None:
    """Replace decoder weights for export, preserving FP32 RMSNorm gains.

    An optional packed_linear(xq, codes, scale, offset) receives BF16 [..., K]
    activations after per-token A8 quantization and dequantization. With
    quantize_activations=False it receives the unquantized activations instead
    and must quantize them with quantize_per_token_int8. The uint8
    codes have shape [N, K/2], with the even weight in the low nibble. The FP16
    scale and offset both have shape [N, K/group_size]. Reconstruct each weight
    as (q + offset) * scale. The eager reference rounds that weight to BF16
    before the dot. The operator returns a BF16 tensor of shape [..., N].
    """
    from executorch.examples.models.muse_glimmer.model.model import RMSNorm

    if packed_linear is None and not quantize_activations:
        raise ValueError("quantize_activations=False requires packed_linear")

    for name, child in list(model.named_modules()):
        if isinstance(child, (nn.Linear, nn.Embedding)):
            if not isinstance(child.weight, Int4WeightInt8ActTensor):
                raise ValueError(
                    f"Expected an 8da4w tensor-subclass weight for {name}.weight"
                )
            if isinstance(child, nn.Linear) and child.bias is not None:
                raise ValueError(f"Expected a bias-free decoder projection for {name}")
            if isinstance(child, nn.Embedding):
                replacement = _Embedding(child.weight)
            elif packed_linear is None:
                replacement = _Linear(child.weight)
            else:
                replacement = _PackedLinear(
                    child.weight, packed_linear, quantize_activations
                )
            model.set_submodule(name, replacement)
        elif isinstance(child, RMSNorm):
            model.set_submodule(name, _Norm(child))
    model.requires_grad_(False)
