# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Backend-neutral ``QuantizationConfig``s for a ``QuantizationScheme``.

Weights apply only to the ops that have them, and bias stays in float.
"""

import torch
from executorch.frontends.fused_quant.quantizer.qspecs import (
    make_per_channel_qspec,
    make_per_tensor_qspec,
)
from torchao.quantization.pt2e.quantizer import QuantizationConfig

_INT8_ACTIVATION = make_per_tensor_qspec(
    torch.int8, -128, 127, histogram_observer=True, eps=2**-12
)
_INT16_ACTIVATION = make_per_tensor_qspec(
    torch.int16, -32767, 32767, histogram_observer=True, symmetric=True, eps=2**-12
)
_INT8_WEIGHT = make_per_channel_qspec(torch.int8, -127, 127, symmetric=True)

A8W8: QuantizationConfig = QuantizationConfig(
    _INT8_ACTIVATION, _INT8_ACTIVATION, _INT8_WEIGHT, None
)
"""int8 per-tensor affine activations, int8 symmetric per-channel weights."""

A16W8: QuantizationConfig = QuantizationConfig(
    _INT16_ACTIVATION, _INT16_ACTIVATION, _INT8_WEIGHT, None
)
"""int16 per-tensor symmetric activations, int8 symmetric per-channel weights."""

FP: None = None
"""No quantization: the nodes stay in float."""
