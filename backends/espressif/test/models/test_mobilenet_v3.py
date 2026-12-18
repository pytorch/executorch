# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from executorch.backends.espressif.scratch import get_scratch_queries
from executorch.backends.espressif.test.models.utils import (
    check_model_coverage,
    TORCHAO_018,
)
from executorch.backends.espressif.test.tester import EspTester
from executorch.exir.dialects._ops import ops as exir_ops
from torchvision import models

_FQ = exir_ops.edge.fused_quant
_ESP = exir_ops.edge.esp_nn
_ATEN = exir_ops.edge.aten
_QD = exir_ops.edge.quantized_decomposed

ops_before_transforms = {
    _FQ.convolution.default: 52,
    _FQ.hardswish.default: 19,
    _FQ.relu.default: 14,
    _FQ.mean.dim: 10,
    _FQ.hardsigmoid.default: 9,
    _FQ.mul.default: 9,
    _FQ.add.default: 6,
    _FQ.linear.default: 2,
}

ops_after_transforms = {
    _ESP.quantized_conv2d_int8.default: 41,
    _ESP.quantized_depthwise_conv2d_int8.default: 11,
    _ESP.quantized_lut_int8.default: 28,
    _ESP.quantized_mean_int8.default: 10,
    _ESP.quantized_mul_broadcast_int8.default: 9,
    _ESP.quantized_add_int8.default: 6,
    _ESP.quantized_linear_int8.default: 2,
    _ATEN.permute_copy.default: 1,
    _ATEN.view_copy.default: 20,
    _QD.quantize_per_tensor.default: 1,
    _QD.dequantize_per_tensor.default: 1,
}


if TORCHAO_018:
    ops_after_transforms.update(
        {
            _ATEN._native_batch_norm_legit_no_training.default: 34,
            _ATEN.permute_copy.default: 78,
            _QD.quantize_per_tensor.default: 44,
            _QD.dequantize_per_tensor.default: 53,
            _ESP.quantized_lut_int8.default: 33,
            _ATEN.view_copy.default: 29,
            _ATEN.mul.Tensor: 9,
            _ESP.quantized_mul_broadcast_int8.default: 0,
        }
    )


@pytest.fixture
@torch.no_grad()
def tester():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = models.mobilenet_v3_small(weights=None).eval()
        inputs = (torch.randn(1, 3, 96, 96),)
        calibration = [(torch.randn_like(inputs[0]),) for _ in range(4)]
    tester = EspTester(model, inputs, calibration)
    assert (
        get_scratch_queries(tester.target, tester.kernel_mode) is not None
    ), "Build with EXECUTORCH_BUILD_ESP_NN_PYBINDS=ON"
    return tester


@torch.no_grad()
def test_dialect_mobilenet_v3_small(tester):
    tester.test_dialect(ops_before_transforms, ops_after_transforms)
    check_model_coverage(tester, "mobilenet_v3_small", ops_after_transforms)


@torch.no_grad()
def test_implementation_mobilenet_v3_small(tester, pytestconfig):
    tester.test_implementation(
        pytestconfig.rootpath,
        atol=1e-6,
        rtol=1e-5,
        num_inferences=2,
        partition_table="partitions_large_models.csv",
    )
