# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Export transform for the packed TorchAO 8da4w decoder.

Express activation quantization with PyTorch ops and keep weight codes packed
behind torchao::dequantize_int4_tensor. A backend can lower dequantize + linear
or embedding to its own kernels, or supply a packed linear operator that takes
BF16 activations, unsigned codes, FP16 scales, and fractional FP16 offsets.

The default linear uses FP32 reconstructed weights and rounds the result to
BF16. The eager checkpoint rounds each weight to BF16 before the dot product.
An overflowing FP16 activation scale raises in eager and produces NaNs in the
exported linear.
"""

import torch
from executorch.extension.llm.export.int4 import dequantize_int4_tensor
from torch import nn


class _PackedWeight(nn.Module):
    def __init__(self, weight, *, checkpoint_layout=False):
        super().__init__()
        self.register_buffer("codes", weight.codes.detach())
        self.group_size = weight.group_size
        if checkpoint_layout:
            self.register_buffer("scale", weight.scale.detach())
            self.register_buffer("offset", weight.offset.detach())
            return
        # dequantize_int4_tensor expects [K/group_size, N] and (q - zero_point).
        self.register_buffer("scale", weight.scale.t().float().contiguous())
        self.register_buffer("zero_point", -weight.offset.t().float().contiguous())

    def dequantize(self, dtype):
        return dequantize_int4_tensor(
            self.codes, self.scale, self.zero_point, self.group_size, dtype
        )


class _Linear(_PackedWeight):
    def __init__(self, weight, packed_linear=None):
        super().__init__(weight, checkpoint_layout=packed_linear is not None)
        self.packed_linear = packed_linear

    def forward(self, x):
        # Reproduce the checkpoint's symmetric per-token A8 quantize/dequantize.
        xf = x.bfloat16().float()
        scale = (xf.abs().amax(-1, keepdim=True) / 127).clamp_min(2**-24).half().float()
        xq = ((xf / scale).round().clamp(-127, 127) * scale).bfloat16()
        if self.packed_linear is not None:
            return self.packed_linear(xq, self.codes, self.scale, self.offset)
        return nn.functional.linear(
            xq.float(), self.dequantize(torch.float32)
        ).bfloat16()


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
        # Gather packed rows and round the dequantized FP32 values before draft attention.
        return nn.functional.embedding(ids, self.dequantize(torch.float32)).bfloat16()


def replace_8da4w_weights(model: nn.Module, *, packed_linear=None) -> None:
    """Replace eager tensor subclasses with export modules that retain the packed weight codes."""
    from executorch.examples.models.muse_glimmer._quantize_ptq import (
        Int4WeightInt8ActTensor,
    )
    from executorch.examples.models.muse_glimmer.model.model import RMSNorm

    for name, child in list(model.named_modules()):
        if isinstance(child, (nn.Linear, nn.Embedding)):
            if not isinstance(child.weight, Int4WeightInt8ActTensor):
                raise ValueError(
                    f"Expected an 8da4w tensor-subclass weight for {name}.weight"
                )
            if isinstance(child, nn.Linear) and child.bias is not None:
                raise ValueError(f"Expected a bias-free decoder projection for {name}")
            replacement = (
                _Linear(child.weight, packed_linear)
                if isinstance(child, nn.Linear)
                else _Embedding(child.weight)
            )
            model.set_submodule(name, replacement)
        elif isinstance(child, RMSNorm):
            model.set_submodule(name, _Norm(child))
    model.requires_grad_(False)
