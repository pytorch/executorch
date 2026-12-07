# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Eager TorchAO 8da4w linear and embedding reference for the BF16 decoder."""

import torch
from torchao.prototype.mx_formats.kernels import unpack_uint4
from torchao.utils import TorchAOBaseTensor


class Int4WeightInt8ActTensor(TorchAOBaseTensor):
    """BF16 inference weight with even-low packed nibbles and per-group FP16 metadata.

    Linear takes BF16 or FP32 input, rounds it to BF16 before per-token INT8
    quantization, and returns BF16. Embedding only reconstructs the selected rows.
    """

    tensor_data_names = ["codes", "scale", "offset"]
    tensor_attribute_names = ["group_size"]

    def __new__(cls, codes, scale, offset, group_size):
        if codes.ndim != 2 or codes.dtype != torch.uint8:
            raise ValueError("codes must be a uint8 matrix")
        n, packed_k = codes.shape
        k = 2 * packed_k
        if (
            type(group_size) is not int
            or group_size <= 0
            or not n
            or not k
            or k % group_size
        ):
            raise ValueError("group_size must divide the positive unpacked row width")
        for t in (scale, offset):
            if (
                t.shape != (n, k // group_size)
                or t.dtype != torch.float16
                or t.device != codes.device
            ):
                raise ValueError(
                    "scale and offset must be FP16 [N, K/group_size] on the codes device"
                )
        return torch.Tensor._make_wrapper_subclass(
            cls, (n, k), dtype=torch.bfloat16, device=codes.device, requires_grad=False
        )

    def __init__(self, codes, scale, offset, group_size):
        super().__init__()
        self.codes, self.scale, self.offset = codes, scale, offset
        self.group_size = group_size

    def _rows(self, rows):
        q = unpack_uint4(self.codes[rows].contiguous()).unflatten(
            -1, (self.scale.shape[1], self.group_size)
        )
        return (
            (
                (q.float() + self.offset[rows].float().unsqueeze(-1))
                * self.scale[rows].float().unsqueeze(-1)
            )
            .flatten(-2)
            .bfloat16()
        )


@Int4WeightInt8ActTensor.implements(torch.ops.aten._to_copy.default)
def _packed_to_copy(func, types, args, kwargs):
    w = args[0]
    opts = dict(kwargs)
    if opts.pop("dtype", w.dtype) != torch.bfloat16:
        raise ValueError(
            "packed weights support only BF16 compute; FP16 metadata is never cast"
        )
    return w._apply_fn_to_data(lambda t: func(t, **opts))


def quantize_per_token_int8(x):
    """Quantize x rounded to BF16 to symmetric per-token INT8 along the last dim.

    Returns integer-valued FP32 codes in [-127, 127] and the FP16-rounded scale
    as FP32 [..., 1]; codes.to(torch.int8) and scale.half() are exact. The scale
    multiplies the row amax by FP32(1/127), as PyTorch's CUDA division by a
    constant does, so CPU and CUDA agree. Codes use true division by the scale
    and round half to even.
    """
    x = x.bfloat16().float()
    scale = (x.abs().amax(-1, keepdim=True) * (1 / 127)).clamp_min(2**-24)
    scale = scale.half().float()
    return (x / scale).round().clamp(-127, 127), scale


def _packed_linear(input, weight, bias=None):
    if input.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("packed linear expects BF16 or FP32 input")
    codes, scale = quantize_per_token_int8(input)
    if not torch.isfinite(scale).all():
        raise ValueError("Per-token FP16 activation scale is not finite")
    x = (codes * scale).bfloat16()
    tiles = []
    for i in range(0, weight.shape[0], 128):
        rows = slice(i, i + 128)
        b = None if bias is None else bias[rows].bfloat16()
        tiles.append(torch.nn.functional.linear(x, weight._rows(rows), b))
    return torch.cat(tiles, dim=-1)


@Int4WeightInt8ActTensor.implements_torch_function(torch.nn.functional.linear)
@Int4WeightInt8ActTensor.implements(torch.ops.aten.linear.default)
def _packed_linear_dispatch(func, types, args, kwargs):
    return _packed_linear(*args, **kwargs)


@Int4WeightInt8ActTensor.implements(torch.ops.aten.embedding.default)
def _packed_embedding(func, types, args, kwargs):
    weight, indices = args[:2]
    if indices.dtype not in (torch.int32, torch.int64):
        raise RuntimeError("embedding indices must be int32 or int64")
    if indices.numel() == 0:
        return weight.codes.new_empty(
            (*indices.shape, weight.shape[1]), dtype=torch.bfloat16
        )
    # index_select rejects negative IDs, unlike advanced indexing.
    flat = indices.reshape(-1)
    selected = weight._apply_fn_to_data(lambda t: t.index_select(0, flat))
    return selected._rows(slice(None)).reshape(*indices.shape, weight.shape[1])
