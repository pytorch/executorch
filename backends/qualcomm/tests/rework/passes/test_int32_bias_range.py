# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A bias at the int32 bias bound keeps its sign: the bound is exact in float32."""

import pytest
import torch
from executorch.backends.qualcomm.export_utils import make_quantizer
from executorch.backends.qualcomm.quantizer.quantizer import QnnQuantizer, QuantDtype
from executorch.backends.qualcomm.serialization.qc_schema import QcomChipset
from torchao.quantization.pt2e.quantize_pt2e import (
    convert_pt2e,
    prepare_pt2e,
    prepare_qat_pt2e,
)

BIAS = 8250.0  # above eps * 2**31 for every config, so MinMax maps it to the bound

CASES = [
    (QuantDtype.use_8a8w, False, "layer_norm"),
    (QuantDtype.use_8a8w, True, "layer_norm"),
    (QuantDtype.use_8a4w, False, "layer_norm"),
    (QuantDtype.use_16a2w, False, "layer_norm"),
    (QuantDtype.use_16a2w, True, "layer_norm"),
    (QuantDtype.use_16a4w, False, "layer_norm"),
    (QuantDtype.use_16a4w, True, "layer_norm"),
    (QuantDtype.use_16a8w, False, "layer_norm"),
    (QuantDtype.use_16a8w, True, "layer_norm"),
    (QuantDtype.use_16a16w, False, "layer_norm"),
    # LayerNorm annotation does not support fp16a8w; a per-tensor Linear covers it.
    (QuantDtype.use_fp16a8w, False, "linear"),
    (QuantDtype.use_fp16a8w, True, "linear"),
]

_DEQUANTIZE = (
    torch.ops.quantized_decomposed.dequantize_per_tensor.default,
    torch.ops.quantized_decomposed.dequantize_per_channel.default,
)


def _convert(module, x, quantizer, is_qat=False):
    prepare = prepare_qat_pt2e if is_qat else prepare_pt2e
    prepared = prepare(torch.export.export(module, (x,)).module(), quantizer)
    prepared(x)
    with torch.no_grad():
        return convert_pt2e(prepared)


def _bias_bounds(gm):
    # int32 dequantize nodes with a negative quant_min are the biases; 16-bit
    # activations are stored as int32 too, but with quant_min 0.
    return {
        (n.args[-3], n.args[-2])
        for n in gm.graph.nodes
        if n.target in _DEQUANTIZE and n.args[-1] == torch.int32 and n.args[-3] < 0
    }


def _assert_exact_in_float32(bias_bounds):
    assert bias_bounds
    for bound in {b for pair in bias_bounds for b in pair}:
        assert int(torch.tensor(bound, dtype=torch.float32)) == bound, bound


def _weight_dq(gm):
    """Map each linear/conv node name to the target of its weight dequantize."""
    return {
        n.name: str(n.args[1].target)
        for n in gm.graph.nodes
        if n.op == "call_function"
        and n.target in (torch.ops.aten.linear.default, torch.ops.aten.conv2d.default)
    }


@pytest.mark.parametrize(
    "quant_dtype,is_qat,op",
    [
        pytest.param(
            *case, id=f"{case[0].name}-{'qat' if case[1] else 'ptq'}-{case[2]}"
        )
        for case in CASES
    ],
)
def test_bias_at_the_bound_keeps_its_sign(quant_dtype, is_qat, op):
    torch.manual_seed(0)
    module = torch.nn.LayerNorm(8) if op == "layer_norm" else torch.nn.Linear(8, 8)
    with torch.no_grad():
        module.bias.zero_()
        module.bias[2] = BIAS
    x = torch.randn(4, 8)
    quantizer = make_quantizer(quant_dtype=quant_dtype, is_qat=is_qat)
    gm = _convert(module, x, quantizer, is_qat)
    _assert_exact_in_float32(_bias_bounds(gm))
    # The flip itself needs an x86-64 host; arm64 saturates the cast.
    with torch.no_grad():
        out = gm(x)
    assert abs(float(out[:, 2].mean()) - BIAS) <= 100.0


@pytest.mark.parametrize("spec", ["per_channel", "per_block"])
def test_saturated_derived_bias_keeps_its_sign(spec):
    torch.manual_seed(0)
    if spec == "per_channel":
        module, x = torch.nn.Linear(16, 2), torch.randn(2, 16)
        quantizer = make_quantizer(
            quant_dtype=QuantDtype.use_16a8w, per_channel_linear=True
        )
    else:
        module, x = torch.nn.Conv2d(128, 2, 1), torch.randn(1, 128, 4, 4)
        quantizer = QnnQuantizer(soc_model=QcomChipset.SM8750)
        quantizer.set_default_quant_config(
            QuantDtype.use_16a4w_block, is_conv_per_channel=True
        )
        quantizer.set_block_size_map({"conv2d": (1, 64, 1, 1)})
    # Activation scale times weight scale is small, so these biases saturate.
    with torch.no_grad():
        module.weight *= 1e-3
        module.bias.copy_(torch.tensor([30.0, -30.0]))
    gm = _convert(module, x, quantizer)
    if spec == "per_block":
        assert "dequantize_affine" in _weight_dq(gm)["conv2d"]
    _assert_exact_in_float32(_bias_bounds(gm))
    with torch.no_grad():
        out = gm(x)
    assert float(out[:, 0].mean()) > 0.0
    assert float(out[:, 1].mean()) < 0.0
