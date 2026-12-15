# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Any

import torch
from torchao.quantization.granularity import PerBlock
from torchao.quantization.pt2e import (
    HistogramObserver,
    MinMaxObserver,
    PerChannelMinMaxObserver,
)
from torchao.quantization.pt2e._affine_quantization import AffineQuantizedMinMaxObserver
from torchao.quantization.pt2e.quantizer import QuantizationSpec
from torchao.quantization.quant_primitives import MappingType


def make_per_tensor_qspec(
    dtype: torch.dtype,
    quant_min: int,
    quant_max: int,
    *,
    histogram_observer: bool = False,
    symmetric: bool = False,
    is_dynamic: bool = False,
    eps: float | None = None,
) -> QuantizationSpec:
    """A per-tensor ``QuantizationSpec``: one scale and zero point per tensor.

    Args:
        histogram_observer: Observe with ``HistogramObserver`` rather than
            ``MinMaxObserver``.
        symmetric: ``per_tensor_symmetric`` (zero point 0) rather than
            ``per_tensor_affine``.
        eps: A floor on the scale, forwarded to the observer; None keeps the
            observer's default. A tensor with a small range can otherwise get a
            scale too small for an integer kernel to requantize with, so
            activation specs usually set one (e.g. ``2**-12``).
    """
    base_observer = HistogramObserver if histogram_observer else MinMaxObserver
    observer = base_observer.with_args(eps=eps) if eps is not None else base_observer
    return QuantizationSpec(
        dtype=dtype,
        quant_min=quant_min,
        quant_max=quant_max,
        qscheme=torch.per_tensor_symmetric if symmetric else torch.per_tensor_affine,
        is_dynamic=is_dynamic,
        observer_or_fake_quant_ctr=observer,
    )


class _GroupedPerChannelMinMaxObserver(PerChannelMinMaxObserver):
    """``PerChannelMinMaxObserver`` whose each group of ``channel_group_size``
    consecutive channels shares the qparams of their combined range."""

    def __init__(self, *args: Any, channel_group_size: int, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.channel_group_size = channel_group_size

    def calculate_qparams(self) -> tuple[torch.Tensor, torch.Tensor]:
        group = self.channel_group_size
        if self.min_val.numel() % group != 0:
            raise ValueError(
                f"{self.min_val.numel()} channels do not split into groups of {group}"
            )
        min_val = self.min_val.view(-1, group).amin(1).repeat_interleave(group)
        max_val = self.max_val.view(-1, group).amax(1).repeat_interleave(group)
        return self._calculate_qparams(min_val, max_val)


def make_per_channel_qspec(
    dtype: torch.dtype,
    quant_min: int,
    quant_max: int,
    *,
    ch_axis: int = 0,
    eps: float = 2**-12,
    symmetric: bool = False,
    is_dynamic: bool = False,
    channel_group_size: int = 1,
) -> QuantizationSpec:
    """A per-channel ``QuantizationSpec``: one scale and zero point per slice
    along ``ch_axis``, the output channels of a convolution or linear weight by
    default.

    Args:
        symmetric: ``per_channel_symmetric`` (zero points 0) rather than
            ``per_channel_affine``.
        channel_group_size: The number of consecutive channels that share one
            scale and zero point, from their combined range; they are still
            emitted per channel. For a backend that fuses an op merging groups
            of channels into one, such as a pixel shuffle after a convolution.
    """
    if channel_group_size < 1:
        raise ValueError(
            f"channel_group_size must be positive, not {channel_group_size}"
        )
    observer = (
        PerChannelMinMaxObserver.with_args(eps=eps)
        if channel_group_size == 1
        else _GroupedPerChannelMinMaxObserver.with_args(
            eps=eps, channel_group_size=channel_group_size
        )
    )
    return QuantizationSpec(
        dtype=dtype,
        quant_min=quant_min,
        quant_max=quant_max,
        qscheme=torch.per_channel_symmetric if symmetric else torch.per_channel_affine,
        ch_axis=ch_axis,
        is_dynamic=is_dynamic,
        observer_or_fake_quant_ctr=observer,
    )


def make_blockwise_qspec(
    dtype: torch.dtype,
    quant_min: int,
    quant_max: int,
    *,
    block_size: tuple[int, ...],
    symmetric: bool = True,
    eps: float = 2**-12,
) -> QuantizationSpec:
    """A blockwise ``QuantizationSpec``, which ``convert_pt2e`` turns into
    torchao ``quantize_affine`` / ``dequantize_affine`` with ``block_size``.

    ``block_size`` is right-aligned to the tensor's trailing dims (leading dims
    pad with 1), and each block dim must divide the tensor dim, so axis ``i``
    gets ``shape[i] // block_size[i]`` scales. ``(1, group_size)`` gives a 2-D
    weight one scale per ``group_size`` elements of each row; ``(2, 4)`` tiles
    it into 2x4 blocks.

    The spec has no ``qscheme`` or ``ch_axis``: ``AffineQuantizedMinMaxObserver``
    inserts the q/dq nodes itself, from its ``PerBlock`` granularity. ``dtype``
    is the integer container, e.g. int8 with ``quant_min``/``quant_max`` -8/7
    for 4-bit weights.
    """
    mapping_type = MappingType.SYMMETRIC if symmetric else MappingType.ASYMMETRIC
    return QuantizationSpec(
        dtype=dtype,
        quant_min=quant_min,
        quant_max=quant_max,
        qscheme=None,
        ch_axis=None,
        is_dynamic=False,
        observer_or_fake_quant_ctr=AffineQuantizedMinMaxObserver.with_args(
            mapping_type=mapping_type,
            target_dtype=dtype,
            granularity=PerBlock(block_size=tuple(block_size)),
            quant_min=quant_min,
            quant_max=quant_max,
            eps=eps,
        ),
    )
