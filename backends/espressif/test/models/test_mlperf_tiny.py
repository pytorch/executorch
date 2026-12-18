# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
from dataclasses import dataclass

import pytest
import torch
from executorch.backends.espressif.scratch import get_scratch_queries
from executorch.backends.espressif.test.models.utils import (
    check_model_coverage,
    TORCHAO_018,
)
from executorch.backends.espressif.test.tester import EspTester
from executorch.examples.models.mlperf_tiny.deep_autoencoder import DeepAutoEncoderModel
from executorch.examples.models.mlperf_tiny.ds_cnn import DSCNNKWSModel
from executorch.examples.models.mlperf_tiny.mobilenet_v1_025 import MobileNetV1025Model
from executorch.examples.models.mlperf_tiny.resnet8 import ResNet8Model
from executorch.examples.models.model_base import EagerModelBase
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.dialects.edge._ops import EdgeOpOverload

_FQ = exir_ops.edge.fused_quant
_ESP = exir_ops.edge.esp_nn
_ATEN = exir_ops.edge.aten
_QD = exir_ops.edge.quantized_decomposed


@dataclass
class ModelCase:
    model_factory: type[EagerModelBase]
    ops_before_transforms: dict[EdgeOpOverload, int]
    ops_after_transforms: dict[EdgeOpOverload, int]
    qtol: int = 0
    atol: float = 1e-3


test_cases = {
    "deep_autoencoder": ModelCase(
        DeepAutoEncoderModel,
        {_FQ.linear.default: 10, _FQ.relu.default: 9},
        {
            _ESP.quantized_linear_int8.default: 10,
            _QD.quantize_per_tensor.default: 1,
            _QD.dequantize_per_tensor.default: 1,
        },
    ),
    "ds_cnn": ModelCase(
        DSCNNKWSModel,
        {
            _FQ.constant_pad_nd.default: 1,
            _FQ.convolution.default: 9,
            _FQ.relu.default: 9,
            _FQ.avg_pool2d.default: 1,
            _FQ.linear.default: 1,
            _FQ._softmax.default: 1,
        },
        {
            _ESP.quantized_conv2d_int8.default: 5,
            _ESP.quantized_depthwise_conv2d_int8.default: 4,
            _ESP.quantized_avg_pool2d_int8.default: 1,
            _ESP.quantized_linear_int8.default: 1,
            _ESP.quantized_softmax_int8.default: 1,
            _QD.quantize_per_tensor.default: 1,
            _QD.dequantize_per_tensor.default: 1,
            _ATEN.view_copy.default: 2,
        },
    ),
    "resnet8": ModelCase(
        ResNet8Model,
        {
            _FQ.constant_pad_nd.default: 2,
            _FQ.convolution.default: 9,
            _FQ.relu.default: 7,
            _FQ.add.default: 3,
            _FQ.linear.default: 1,
            _FQ.mean.dim: 1,
            _FQ._softmax.default: 1,
        },
        {
            _ESP.quantized_conv2d_int8.default: 9,
            _ESP.quantized_add_int8.default: 3,
            _ESP.quantized_linear_int8.default: 1,
            _ESP.quantized_mean_int8.default: 1,
            _ESP.quantized_softmax_int8.default: 1,
            _QD.quantize_per_tensor.default: 1,
            _QD.dequantize_per_tensor.default: 1,
            _ATEN.view_copy.default: 2,
            _ATEN.permute_copy.default: 4,
        },
    ),
    "mobilenet_v1_025": ModelCase(
        MobileNetV1025Model,
        {
            _FQ.constant_pad_nd.default: 5,
            _FQ.convolution.default: 27,
            _FQ.relu.default: 27,
            _FQ.linear.default: 1,
            _FQ.mean.dim: 1,
            _FQ._softmax.default: 1,
        },
        {
            _ESP.quantized_conv2d_int8.default: 14,
            _ESP.quantized_depthwise_conv2d_int8.default: 13,
            _ESP.quantized_linear_int8.default: 1,
            _ESP.quantized_mean_int8.default: 1,
            _ESP.quantized_softmax_int8.default: 1,
            _QD.quantize_per_tensor.default: 1,
            _QD.dequantize_per_tensor.default: 1,
            _ATEN.view_copy.default: 2,
            _ATEN.permute_copy.default: 1,
        },
    ),
}


if TORCHAO_018:
    test_cases["ds_cnn"].ops_after_transforms.update(
        {
            _ATEN._native_batch_norm_legit_no_training.default: 9,
            _ATEN.permute_copy.default: 18,
            _QD.quantize_per_tensor.default: 10,
            _QD.dequantize_per_tensor.default: 10,
            _ESP.quantized_lut_int8.default: 9,
        }
    )
    test_cases["resnet8"].ops_after_transforms.update(
        {
            _ATEN._native_batch_norm_legit_no_training.default: 7,
            _ATEN.permute_copy.default: 19,
            _QD.quantize_per_tensor.default: 8,
            _QD.dequantize_per_tensor.default: 8,
            _ESP.quantized_lut_int8.default: 4,
        }
    )
    test_cases["mobilenet_v1_025"].ops_after_transforms.update(
        {
            _ATEN._native_batch_norm_legit_no_training.default: 27,
            _ATEN.permute_copy.default: 55,
            _QD.quantize_per_tensor.default: 28,
            _QD.dequantize_per_tensor.default: 28,
            _ESP.quantized_lut_int8.default: 27,
        }
    )


@pytest.fixture(params=test_cases)
@torch.no_grad()
def model_case(request):
    name = request.param
    case = test_cases[name]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        wrapper = case.model_factory()
        model = wrapper.get_eager_model()
        inputs = wrapper.get_example_inputs()
        calibration = [wrapper.get_example_inputs() for _ in range(4)]
    tester = EspTester(model, inputs, calibration)
    assert (
        get_scratch_queries(tester.target, tester.kernel_mode) is not None
    ), "Build with EXECUTORCH_BUILD_ESP_NN_PYBINDS=ON"
    return name, case, tester


@torch.no_grad()
def test_dialect_mlperf_tiny(model_case):
    name, case, tester = model_case
    tester.test_dialect(
        case.ops_before_transforms,
        case.ops_after_transforms,
        qtol=case.qtol,
        atol=case.atol,
        rtol=torch.finfo(torch.float32).eps,
    )
    check_model_coverage(tester, name, case.ops_after_transforms)


@pytest.mark.skipif(
    not os.environ.get("ESPRESSIF_BUILD_DIR"),
    reason="Set ESPRESSIF_BUILD_DIR to the ESP32 build directory",
)
@pytest.mark.parametrize(
    "select_ops", [True, False], ids=["selected", "default_library"]
)
@torch.no_grad()
def test_implementation_mlperf_tiny(model_case, pytestconfig, select_ops):
    _, _, tester = model_case
    tester.test_implementation(
        pytestconfig.rootpath,
        atol=1e-6,
        rtol=1e-5,
        num_inferences=2,
        select_ops=select_ops,
    )
