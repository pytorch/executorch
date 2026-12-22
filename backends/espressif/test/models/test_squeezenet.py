# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from executorch.backends.espressif.scratch import get_scratch_queries
from executorch.backends.espressif.test.models.utils import check_model_coverage
from executorch.backends.espressif.test.tester import EspTester
from executorch.exir.dialects._ops import ops as exir_ops
from torchvision import models

_FQ = exir_ops.edge.fused_quant
_ESP = exir_ops.edge.esp_nn
_ATEN = exir_ops.edge.aten
_QD = exir_ops.edge.quantized_decomposed

ops_before_transforms = {
    _FQ.convolution.default: 26,
    _FQ.relu.default: 26,
    _FQ.max_pool2d_with_indices.default: 3,
    _FQ.mean.dim: 1,
    _ATEN.cat.default: 8,
}

ops_after_transforms = {
    _ESP.quantized_conv2d_int8.default: 26,
    _ESP.quantized_max_pool2d_int8.default: 3,
    _ESP.quantized_mean_int8.default: 1,
    _ATEN.max_pool2d_with_indices.default: 0,
    _ATEN.cat.default: 8,
    _ATEN.permute_copy.default: 1,
    _ATEN.view_copy.default: 2,
    _QD.quantize_per_tensor.default: 1,
    _QD.dequantize_per_tensor.default: 1,
}


@pytest.fixture
@torch.no_grad()
def tester():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = models.squeezenet1_1(weights=None).eval()
        inputs = (torch.randn(1, 3, 96, 96),)
        calibration = [(torch.randn_like(inputs[0]),) for _ in range(4)]
    tester = EspTester(model, inputs, calibration)
    assert (
        get_scratch_queries(tester.target, tester.kernel_mode) is not None
    ), "Build with EXECUTORCH_BUILD_ESP_NN_PYBINDS=ON"
    return tester


@torch.no_grad()
def test_dialect_squeezenet1_1(tester):
    tester.test_dialect(ops_before_transforms, ops_after_transforms, qtol=1)
    check_model_coverage(tester, "squeezenet1_1", ops_after_transforms)


@torch.no_grad()
def test_implementation_squeezenet1_1(tester, pytestconfig):
    tester.test_implementation(
        pytestconfig.rootpath, atol=1e-6, rtol=1e-5, num_inferences=2
    )
