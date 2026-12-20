# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import logging
import operator
import os
import tempfile
from collections import defaultdict
from functools import reduce
from typing import Tuple

import pytest

import torch

from executorch.backends.qualcomm._passes.qnn_pass_manager import (
    get_qnn_pass_manager_cls,
)
from executorch.backends.qualcomm.builders.node_visitor_manager import get_node_visitors
from executorch.backends.qualcomm.debugger.utils import DrawGraph as _DrawGraphTool
from executorch.backends.qualcomm.export_utils import (
    convert_pt2e,
    generate_htp_compiler_spec,
    generate_qnn_executorch_compiler_spec,
    make_quantizer,
    prepare_pt2e,
    prepare_qat_pt2e,
    QcomChipset,
    QuantDtype,
    to_edge_transform_and_lower_to_qnn,
)
from executorch.backends.qualcomm.partition.utils import (
    warn_if_dilated_conv_may_not_fit_vtcm,
)
from executorch.backends.qualcomm.serialization.qc_schema import (
    QnnExecuTorchBackendType,
)
from executorch.backends.qualcomm.tests.rework.conftest import (
    calibrate,
    check_exception,
    default_property,
    EXCEPTION_FROM_PREPROCESS,
)
from executorch.backends.qualcomm.tests.utils import validate_context_binary
from executorch.backends.qualcomm.utils.utils import (
    capture_program,
    dump_context_from_pte,
    rewrite_prepared_observer,
    skip_annotation,
)
from executorch.exir import to_edge
from executorch.exir.dialects._ops import ops as exir_ops
from torchao.quantization.pt2e.quantizer.quantizer import Q_ANNOTATION_KEY


# ---------------------------------------------------------------------------
# Shared model — multi-input / multi-output
# forward(x, y) -> (Tensor, Tensor)
#   x -> conv1 -> relu1 -> a ─┐
#                              add -> conv3 -> c   (outputs: c, a)
#   y -> conv2 -> relu2 -> b ─┘
# Provides: two inputs, two outputs, two conv2d ops (SeqMSE), one add (skip target)
# ---------------------------------------------------------------------------


class _UtilsModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(4, 4, kernel_size=3, padding=1, bias=True)
        self.conv2 = torch.nn.Conv2d(4, 4, kernel_size=3, padding=1, bias=True)
        self.conv3 = torch.nn.Conv2d(4, 4, kernel_size=1, bias=True)
        self.relu1 = torch.nn.ReLU()
        self.relu2 = torch.nn.ReLU()

    def forward(self, x, y):
        a = self.relu1(self.conv1(x))
        b = self.relu2(self.conv2(y))
        c = self.conv3(a + b)
        return c, a


class _CompositeDelegateModule(torch.nn.Module):
    def __init__(
        self,
        compiler_specs,
        to_edge_transform_and_lower_method,
        quantize_method=None,
    ) -> None:
        super().__init__()
        self.modules = [
            _UtilsModel(),
            _UtilsModel(),
        ]
        self.sample_inputs = [
            (torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8)),
            (torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8)),
        ]
        self.lowered_modules = []
        for module, sample_input in zip(self.modules, self.sample_inputs):
            if quantize_method:
                module = quantize_method(module, sample_input)
            edge_prog = to_edge_transform_and_lower_method(
                module, sample_input, compiler_specs
            )
            self.lowered_modules.append(
                edge_prog.exported_program().graph_module._modules.get(
                    "lowered_module_0"
                )
            )

    def forward(self, x1, y1, x2, y2):
        z11, z12 = self.lowered_modules[0](x1, y1)
        z21, z22 = self.lowered_modules[1](x2, y2)
        return z11 + z21, z12 + z22

    def get_random_input(self):
        return tuple(e for tup in self.sample_inputs for e in tup)

    def get_reference_module(self):
        class CompositeReferenceModule(torch.nn.Module):
            def __init__(self, modules):
                super().__init__()
                self.modules = modules

            def forward(self, x1, y1, x2, y2):
                z11, z12 = self.modules[0](x1, y1)
                z21, z22 = self.modules[1](x2, y2)
                return z11 + z21, z12 + z22

        return CompositeReferenceModule(self.modules)


# ---------------------------------------------------------------------------
# Test Bodies
# ---------------------------------------------------------------------------


class DumpContextFromPte:
    @staticmethod
    def test(quantizer, compile_spec):
        module = _UtilsModel()
        inputs = (torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8))

        with calibrate(module, [inputs], quantizer) as quantized:
            exec_prog = to_edge_transform_and_lower_to_qnn(
                quantized, inputs, compile_spec
            ).to_executorch()

        with tempfile.TemporaryDirectory() as tmp_dir:
            pte_path = f"{tmp_dir}/model.pte"
            with open(pte_path, "wb") as f:
                exec_prog.write_to_file(f)
            dump_context_from_pte(pte_path)
            binary_path = f"{tmp_dir}/forward_0.bin"
            assert os.path.isfile(binary_path)
            with open(binary_path, "rb") as f:
                validate_context_binary(f.read())


class DrawGraph:
    _golden = """digraph test {
        rankdir=TB
        "input_0_x@0" [label=<
                    <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                    <TR><TD BGCOLOR="lightgreen">name: input_0_x@0</TD></TR>
                    <TR><TD BGCOLOR="lightgreen">data_type: Qnn_DataType_t.QNN_DATATYPE_FLOAT_32</TD></TR>
                    <TR><TD BGCOLOR="lightgreen">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_APP_WRITE</TD></TR>
                    <TR><TD BGCOLOR="lightgreen">dims: [1, 4, 8, 8]</TD></TR>
                    <TR><TD BGCOLOR="lightgreen">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_UNDEFINED</TD></TR>
                </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
        "quantized_decomposed_quantize_per_tensor_default@0" [label=<
                    <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                    <TR><TD BGCOLOR="white">name: quantized_decomposed_quantize_per_tensor_default@0</TD></TR>
                    <TR><TD BGCOLOR="white">data_type: Qnn_DataType_t.QNN_DATATYPE_UFIXED_POINT_8</TD></TR>
                    <TR><TD BGCOLOR="white">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE</TD></TR>
                    <TR><TD BGCOLOR="white">dims: [1, 4, 8, 8]</TD></TR>
                    <TR><TD BGCOLOR="white">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_SCALE_OFFSET</TD></TR>
                </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
        "aten_permute_copy_default@0" [label=<
                    <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                    <TR><TD BGCOLOR="white">name: aten_permute_copy_default@0</TD></TR>
                    <TR><TD BGCOLOR="white">data_type: Qnn_DataType_t.QNN_DATATYPE_UFIXED_POINT_8</TD></TR>
                    <TR><TD BGCOLOR="white">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE</TD></TR>
                    <TR><TD BGCOLOR="white">dims: [1, 8, 8, 4]</TD></TR>
                    <TR><TD BGCOLOR="white">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_SCALE_OFFSET</TD></TR>
                </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
        "input_1_y@0" [label=<
                    <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                    <TR><TD BGCOLOR="lightgreen">name: input_1_y@0</TD></TR>
                    <TR><TD BGCOLOR="lightgreen">data_type: Qnn_DataType_t.QNN_DATATYPE_FLOAT_32</TD></TR>
                    <TR><TD BGCOLOR="lightgreen">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_APP_WRITE</TD></TR>
                    <TR><TD BGCOLOR="lightgreen">dims: [1, 4, 8, 8]</TD></TR>
                    <TR><TD BGCOLOR="lightgreen">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_UNDEFINED</TD></TR>
                </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
        "quantized_decomposed_quantize_per_tensor_default_1@0" [label=<
                    <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                    <TR><TD BGCOLOR="white">name: quantized_decomposed_quantize_per_tensor_default_1@0</TD></TR>
                    <TR><TD BGCOLOR="white">data_type: Qnn_DataType_t.QNN_DATATYPE_UFIXED_POINT_8</TD></TR>
                    <TR><TD BGCOLOR="white">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE</TD></TR>
                    <TR><TD BGCOLOR="white">dims: [1, 4, 8, 8]</TD></TR>
                    <TR><TD BGCOLOR="white">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_SCALE_OFFSET</TD></TR>
                </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
        "aten_permute_copy_default_1@0" [label=<
                    <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                    <TR><TD BGCOLOR="white">name: aten_permute_copy_default_1@0</TD></TR>
                    <TR><TD BGCOLOR="white">data_type: Qnn_DataType_t.QNN_DATATYPE_UFIXED_POINT_8</TD></TR>
                    <TR><TD BGCOLOR="white">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE</TD></TR>
                    <TR><TD BGCOLOR="white">dims: [1, 8, 8, 4]</TD></TR>
                    <TR><TD BGCOLOR="white">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_SCALE_OFFSET</TD></TR>
                </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
        "b__frozen_param0@0" [label=<
                    <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                    <TR><TD BGCOLOR="lightpink">name: b__frozen_param0@0</TD></TR>
                    <TR><TD BGCOLOR="lightpink">data_type: Qnn_DataType_t.QNN_DATATYPE_SFIXED_POINT_8</TD></TR>
                    <TR><TD BGCOLOR="lightpink">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_STATIC</TD></TR>
                    <TR><TD BGCOLOR="lightpink">dims: [3, 3, 4, 4]</TD></TR>
                    <TR><TD BGCOLOR="lightpink">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET</TD></TR>
                </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
        "b__frozen_param1@0" [label=<
                    <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                    <TR><TD BGCOLOR="lightpink">name: b__frozen_param1@0</TD></TR>
                    <TR><TD BGCOLOR="lightpink">data_type: Qnn_DataType_t.QNN_DATATYPE_SFIXED_POINT_32</TD></TR>
                    <TR><TD BGCOLOR="lightpink">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_STATIC</TD></TR>
                    <TR><TD BGCOLOR="lightpink">dims: [4]</TD></TR>
                    <TR><TD BGCOLOR="lightpink">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET</TD></TR>
                </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
        "aten_convolution_default@0" [label=<
                    <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                    <TR><TD BGCOLOR="white">name: aten_convolution_default@0</TD></TR>
                    <TR><TD BGCOLOR="white">data_type: Qnn_DataType_t.QNN_DATATYPE_UFIXED_POINT_8</TD></TR>
                    <TR><TD BGCOLOR="white">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE</TD></TR>
                    <TR><TD BGCOLOR="white">dims: [1, 8, 8, 4]</TD></TR>
                    <TR><TD BGCOLOR="white">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_SCALE_OFFSET</TD></TR>
                </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
        "aten_relu_default@0" [label=<
                    <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                    <TR><TD BGCOLOR="white">name: aten_relu_default@0</TD></TR>
                    <TR><TD BGCOLOR="white">data_type: Qnn_DataType_t.QNN_DATATYPE_UFIXED_POINT_8</TD></TR>
                    <TR><TD BGCOLOR="white">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE</TD></TR>
                    <TR><TD BGCOLOR="white">dims: [1, 8, 8, 4]</TD></TR>
                    <TR><TD BGCOLOR="white">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_SCALE_OFFSET</TD></TR>
                </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
        "aten_permute_copy_default_3@0" [label=<
                    <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                    <TR><TD BGCOLOR="white">name: aten_permute_copy_default_3@0</TD></TR>
                    <TR><TD BGCOLOR="white">data_type: Qnn_DataType_t.QNN_DATATYPE_UFIXED_POINT_8</TD></TR>
                    <TR><TD BGCOLOR="white">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE</TD></TR>
                    <TR><TD BGCOLOR="white">dims: [1, 4, 8, 8]</TD></TR>
                    <TR><TD BGCOLOR="white">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_SCALE_OFFSET</TD></TR>
                </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
        "output_quantized_decomposed_dequantize_per_tensor_default@0" [label=<
                    <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                    <TR><TD BGCOLOR="lightgreen">name: output_quantized_decomposed_dequantize_per_tensor_default@0</TD></TR>
                    <TR><TD BGCOLOR="lightgreen">data_type: Qnn_DataType_t.QNN_DATATYPE_FLOAT_32</TD></TR>
                    <TR><TD BGCOLOR="lightgreen">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_APP_READ</TD></TR>
                    <TR><TD BGCOLOR="lightgreen">dims: [1, 4, 8, 8]</TD></TR>
                    <TR><TD BGCOLOR="lightgreen">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_UNDEFINED</TD></TR>
                </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
        "b__frozen_param2@0" [label=<
                    <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                    <TR><TD BGCOLOR="lightpink">name: b__frozen_param2@0</TD></TR>
                    <TR><TD BGCOLOR="lightpink">data_type: Qnn_DataType_t.QNN_DATATYPE_SFIXED_POINT_8</TD></TR>
                    <TR><TD BGCOLOR="lightpink">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_STATIC</TD></TR>
                    <TR><TD BGCOLOR="lightpink">dims: [3, 3, 4, 4]</TD></TR>
                    <TR><TD BGCOLOR="lightpink">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET</TD></TR>
                </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
        "b__frozen_param3@0" [label=<
                    <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                    <TR><TD BGCOLOR="lightpink">name: b__frozen_param3@0</TD></TR>
                    <TR><TD BGCOLOR="lightpink">data_type: Qnn_DataType_t.QNN_DATATYPE_SFIXED_POINT_32</TD></TR>
                    <TR><TD BGCOLOR="lightpink">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_STATIC</TD></TR>
                    <TR><TD BGCOLOR="lightpink">dims: [4]</TD></TR>
                    <TR><TD BGCOLOR="lightpink">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET</TD></TR>
                </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
        "aten_convolution_default_1@0" [label=<
                    <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                    <TR><TD BGCOLOR="white">name: aten_convolution_default_1@0</TD></TR>
                    <TR><TD BGCOLOR="white">data_type: Qnn_DataType_t.QNN_DATATYPE_UFIXED_POINT_8</TD></TR>
                    <TR><TD BGCOLOR="white">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE</TD></TR>
                    <TR><TD BGCOLOR="white">dims: [1, 8, 8, 4]</TD></TR>
                    <TR><TD BGCOLOR="white">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_SCALE_OFFSET</TD></TR>
                </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
        "aten_relu_default_1@0" [label=<
                    <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                    <TR><TD BGCOLOR="white">name: aten_relu_default_1@0</TD></TR>
                    <TR><TD BGCOLOR="white">data_type: Qnn_DataType_t.QNN_DATATYPE_UFIXED_POINT_8</TD></TR>
                    <TR><TD BGCOLOR="white">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE</TD></TR>
                    <TR><TD BGCOLOR="white">dims: [1, 8, 8, 4]</TD></TR>
                    <TR><TD BGCOLOR="white">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_SCALE_OFFSET</TD></TR>
                </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
        "aten_add_tensor@0" [label=<
                    <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                    <TR><TD BGCOLOR="white">name: aten_add_tensor@0</TD></TR>
                    <TR><TD BGCOLOR="white">data_type: Qnn_DataType_t.QNN_DATATYPE_UFIXED_POINT_8</TD></TR>
                    <TR><TD BGCOLOR="white">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE</TD></TR>
                    <TR><TD BGCOLOR="white">dims: [1, 8, 8, 4]</TD></TR>
                    <TR><TD BGCOLOR="white">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_SCALE_OFFSET</TD></TR>
                </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
        "b__frozen_param4@0" [label=<
                    <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                    <TR><TD BGCOLOR="lightpink">name: b__frozen_param4@0</TD></TR>
                    <TR><TD BGCOLOR="lightpink">data_type: Qnn_DataType_t.QNN_DATATYPE_SFIXED_POINT_8</TD></TR>
                    <TR><TD BGCOLOR="lightpink">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_STATIC</TD></TR>
                    <TR><TD BGCOLOR="lightpink">dims: [1, 1, 4, 4]</TD></TR>
                    <TR><TD BGCOLOR="lightpink">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET</TD></TR>
                </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
        "b__frozen_param5@0" [label=<
                    <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                    <TR><TD BGCOLOR="lightpink">name: b__frozen_param5@0</TD></TR>
                    <TR><TD BGCOLOR="lightpink">data_type: Qnn_DataType_t.QNN_DATATYPE_SFIXED_POINT_32</TD></TR>
                    <TR><TD BGCOLOR="lightpink">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_STATIC</TD></TR>
                    <TR><TD BGCOLOR="lightpink">dims: [4]</TD></TR>
                    <TR><TD BGCOLOR="lightpink">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET</TD></TR>
                </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
        "aten_convolution_default_2@0" [label=<
                    <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                    <TR><TD BGCOLOR="white">name: aten_convolution_default_2@0</TD></TR>
                    <TR><TD BGCOLOR="white">data_type: Qnn_DataType_t.QNN_DATATYPE_UFIXED_POINT_8</TD></TR>
                    <TR><TD BGCOLOR="white">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE</TD></TR>
                    <TR><TD BGCOLOR="white">dims: [1, 8, 8, 4]</TD></TR>
                    <TR><TD BGCOLOR="white">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_SCALE_OFFSET</TD></TR>
                </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
        "aten_permute_copy_default_2@0" [label=<
                    <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                    <TR><TD BGCOLOR="white">name: aten_permute_copy_default_2@0</TD></TR>
                    <TR><TD BGCOLOR="white">data_type: Qnn_DataType_t.QNN_DATATYPE_UFIXED_POINT_8</TD></TR>
                    <TR><TD BGCOLOR="white">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE</TD></TR>
                    <TR><TD BGCOLOR="white">dims: [1, 4, 8, 8]</TD></TR>
                    <TR><TD BGCOLOR="white">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_SCALE_OFFSET</TD></TR>
                </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
        "output_quantized_decomposed_dequantize_per_tensor_default_1@0" [label=<
                    <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                    <TR><TD BGCOLOR="lightgreen">name: output_quantized_decomposed_dequantize_per_tensor_default_1@0</TD></TR>
                    <TR><TD BGCOLOR="lightgreen">data_type: Qnn_DataType_t.QNN_DATATYPE_FLOAT_32</TD></TR>
                    <TR><TD BGCOLOR="lightgreen">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_APP_READ</TD></TR>
                    <TR><TD BGCOLOR="lightgreen">dims: [1, 4, 8, 8]</TD></TR>
                    <TR><TD BGCOLOR="lightgreen">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_UNDEFINED</TD></TR>
                </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
        "input_0_x@0" -> "quantized_decomposed_quantize_per_tensor_default@0"
        "quantized_decomposed_quantize_per_tensor_default@0" -> "aten_permute_copy_default@0"
        "input_1_y@0" -> "quantized_decomposed_quantize_per_tensor_default_1@0"
        "quantized_decomposed_quantize_per_tensor_default_1@0" -> "aten_permute_copy_default_1@0"
        "aten_permute_copy_default@0" -> "aten_convolution_default@0"
        "b__frozen_param0@0" -> "aten_convolution_default@0"
        "b__frozen_param1@0" -> "aten_convolution_default@0"
        "aten_convolution_default@0" -> "aten_relu_default@0"
        "aten_relu_default@0" -> "aten_permute_copy_default_3@0"
        "aten_permute_copy_default_3@0" -> "output_quantized_decomposed_dequantize_per_tensor_default@0"
        "aten_permute_copy_default_1@0" -> "aten_convolution_default_1@0"
        "b__frozen_param2@0" -> "aten_convolution_default_1@0"
        "b__frozen_param3@0" -> "aten_convolution_default_1@0"
        "aten_convolution_default_1@0" -> "aten_relu_default_1@0"
        "aten_relu_default@0" -> "aten_add_tensor@0"
        "aten_relu_default_1@0" -> "aten_add_tensor@0"
        "aten_add_tensor@0" -> "aten_convolution_default_2@0"
        "b__frozen_param4@0" -> "aten_convolution_default_2@0"
        "b__frozen_param5@0" -> "aten_convolution_default_2@0"
        "aten_convolution_default_2@0" -> "aten_permute_copy_default_2@0"
        "aten_permute_copy_default_2@0" -> "output_quantized_decomposed_dequantize_per_tensor_default_1@0"
    }
    """

    @staticmethod
    def _build_op_wrapper_list(module, inputs):
        delegated_program = capture_program(module, inputs)
        graph_module = get_qnn_pass_manager_cls()().transform_for_preprocess_pipeline(
            delegated_program.exported_program
        )
        nodes_to_wrappers = defaultdict(dict)
        node_visitors = get_node_visitors(
            delegated_program.exported_program,
            enable_tensor_dump=False,
            backend_type=QnnExecuTorchBackendType.kHtpBackend,
        )
        py_op_wrapper_list = []
        for node in graph_module.graph.nodes:
            if node.op == "call_function" and node.target.__name__ in node_visitors:
                wrapper = node_visitors[node.target.__name__].define_node(
                    node, nodes_to_wrappers
                )
                if wrapper is not None:
                    if isinstance(wrapper, list):
                        py_op_wrapper_list.extend(wrapper)
                    else:
                        py_op_wrapper_list.append(wrapper)
        return py_op_wrapper_list

    @staticmethod
    def test(quantizer):
        module = _UtilsModel()
        inputs = (torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8))

        with calibrate(module, [inputs], quantizer) as quantized_module:
            op_wrappers = __class__._build_op_wrapper_list(quantized_module, inputs)
        with tempfile.TemporaryDirectory() as tmp_dir:
            _DrawGraphTool("test", tmp_dir, op_wrappers, dot_string=True)
            with open(os.path.join(tmp_dir, "test.dot")) as f:
                result = f.read()
            assert sorted(__class__._golden.split()) == sorted(
                result.split()
            ), "Generated .dot file does not match the golden file."


class DilatedConvVtcmWarning:
    """The partitioner's advisory warning for dilated convs that may not tile.

    fp16 HTP does not reject a dilated convolution it failed to tile into VTCM;
    it emits a context binary that stops the DSP at execute. The partitioner
    therefore logs a warning naming the operator, without changing whether it is
    delegated. See https://github.com/pytorch/executorch/issues/23096.
    """

    _VTCM_8MB = 8

    @staticmethod
    def _conv_node(cin, cout, kernel, dilation, hw, groups=1, padding=None):
        """One `aten.convolution` node with the metadata the check reads.

        Traced rather than hand-built so the argument order and `val` metadata
        come from the real decomposition. Meta device: only shapes are needed,
        and these convs reach several MB of weights.
        """
        if padding is None:
            padding = dilation * (kernel - 1) // 2

        class _Conv(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(
                    cin,
                    cout,
                    kernel_size=kernel,
                    padding=padding,
                    dilation=dilation,
                    groups=groups,
                    bias=False,
                )

            def forward(self, x):
                return self.conv(x)

        with torch.device("meta"):
            module = _Conv().eval()
            inputs = (torch.randn(1, cin, hw, hw),)

        edge = torch.export.export(module, inputs, strict=True).run_decompositions()
        for node in edge.graph_module.graph.nodes:
            if node.target is torch.ops.aten.convolution.default:
                # The partitioner sees the edge dialect's overload.
                node.target = exir_ops.edge.aten.convolution.default
                return node
        raise AssertionError("no convolution node in the exported graph")

    @staticmethod
    def test(subtests, caplog):
        vtcm = __class__._VTCM_8MB
        # The reported convolution: 960 -> 256, 3x3, dilation 36, 65x65 input.
        reported = {"cin": 960, "cout": 256, "kernel": 3, "dilation": 36, "hw": 65}

        with subtests.test(msg="warns_and_names_the_operator"):
            node = __class__._conv_node(**reported)
            with caplog.at_level(logging.WARNING):
                caplog.clear()
                estimate = warn_if_dilated_conv_may_not_fit_vtcm(node, vtcm)
            assert estimate is not None
            # Must be actionable: the node, both byte counts, and the issue.
            for expected in (
                node.name,
                str(estimate),
                str(vtcm * 1024 * 1024),
                "23096",
            ):
                assert expected in caplog.text

        # Anything that is not the pathological shape must stay silent, or the
        # warning becomes noise in every export log.
        silent_cases = [
            # The Conv2d shape the op tests already sweep.
            (
                "small_dilated",
                {"cin": 1, "cout": 6, "kernel": 3, "dilation": 2, "hw": 8},
                vtcm,
            ),
            # Wide and heavy, but dilation 1 tiles down to the kernel.
            ("undilated", {**reported, "dilation": 1, "padding": 1}, vtcm),
            # Depthwise: the channel volume driving the failure is not present.
            (
                "grouped",
                {
                    "cin": 960,
                    "cout": 960,
                    "kernel": 3,
                    "dilation": 36,
                    "hw": 65,
                    "groups": 960,
                },
                vtcm,
            ),
            # SocInfo defaults vtcm_size_in_mb to 0, which means "unknown" and
            # must not be read as "no space available".
            ("unknown_vtcm_size", reported, 0),
        ]
        for label, kwargs, vtcm_mb in silent_cases:
            with subtests.test(msg=label):
                node = __class__._conv_node(**kwargs)
                with caplog.at_level(logging.WARNING):
                    caplog.clear()
                    assert (
                        warn_if_dilated_conv_may_not_fit_vtcm(node, vtcm_mb) is None
                    ), f"{label} should not warn"
                assert caplog.text == ""

        with subtests.test(msg="threshold_follows_the_soc"):
            # 4 MB parts (e.g. SAR2230P, SW6100) hit this at lower cin, so the
            # check must read VTCM from the SoC rather than hardcode 8 MB.
            node = __class__._conv_node(cin=256, cout=64, kernel=3, dilation=36, hw=65)
            assert warn_if_dilated_conv_may_not_fit_vtcm(node, 8) is None
            assert warn_if_dilated_conv_may_not_fit_vtcm(node, 1) is not None


class DilatedConvTcmFitSentinel:
    """Alarm for when HTP learns to tile the convolution from #23096.

    This asserts the *desired* end state -- that the reported convolution
    compiles -- so it fails today and is marked xfail at the call site. When the
    backend fix lands it starts passing, and `xfail(strict=True)` turns that
    XPASS into a failure, which is the notification to delete this, the
    partitioner warning in `warn_if_dilated_conv_may_not_fit_vtcm`, and the
    troubleshooting entry in `docs/source/backends-qualcomm.md`.

    a16w8 rather than fp16 because the quantized path is where the TCM-fit check
    actually runs: it fails on the x86 host at finalize with `not sufficiently
    tiled to fit in TCM`, so no device is involved. The fp16 path skips the check
    and only fails on-device, which would mean deliberately hanging a DSP on
    every CI run.

    Two things this does not cover:

    * It only fires when the test runs against a QNN SDK carrying the fix. With
      a pinned SDK version it stays xfail however long the backend takes, so the
      real trigger is an SDK upgrade rather than the fix itself.
    * It watches the tiling defect. If the backend instead only makes fp16
      perform the check it currently skips -- the cheaper of the two fixes --
      a16w8 keeps failing and this stays xfail, even though the warning has by
      then become redundant, since users would get a compile error.

    It is also a sentinel rather than a correctness test: it flips for any change
    that stops this shape raising, including one in the quantizer path or in how
    the SDK reports the failure.
    """

    @staticmethod
    def test():
        # The reported shape. padding == dilation keeps the output spatially the
        # same size as the input, which is what ASPP does.
        module = torch.nn.Sequential(
            torch.nn.Conv2d(
                960, 256, kernel_size=3, padding=36, dilation=36, bias=False
            )
        ).eval()
        inputs = (torch.randn(1, 960, 65, 65),)

        quantizer = make_quantizer(
            quant_dtype=QuantDtype.use_16a8w,
            soc_model=default_property().soc_model,
        )
        compile_spec = generate_qnn_executorch_compiler_spec(
            soc_model=getattr(QcomChipset, default_property().soc_model),
            backend_options=generate_htp_compiler_spec(use_fp16=False),
        )

        with calibrate(module, [inputs], quantizer) as quantized:
            # Raises today: graph prepare cannot tile this into VTCM and reports
            # `Requires 8638464 bytes` against 8388608 available on an 8 MB part.
            to_edge_transform_and_lower_to_qnn(quantized, inputs, compile_spec)


class FixedPointFloatingPointMixedPrecision:
    # test specifically for graph which owns floating point / fixed point
    # operators simultaneously
    @staticmethod
    def test(subtests, quantizer, compile_spec):
        module = _UtilsModel()
        inputs = (torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8))

        def calibrator(gm):
            gm(*inputs)

        for fallback_to_cpu, expected_partitions in [
            (True, 2),
            (False, 3),
        ]:
            with subtests.test(msg=f"fallback_to_cpu={fallback_to_cpu}"):
                _, edge_prog_mgrs = skip_annotation(
                    nn_module=module,
                    quantizer=quantizer,
                    compiler_specs=compile_spec,
                    sample_input=inputs,
                    calibration_cb=calibrator,
                    fp_node_id_set={"add"},
                    fallback_to_cpu=fallback_to_cpu,
                )
                assert len(edge_prog_mgrs) == expected_partitions


class MultiContextsComposite:
    @staticmethod
    def test(compile_spec):
        module = _CompositeDelegateModule(
            compiler_specs=compile_spec,
            to_edge_transform_and_lower_method=to_edge_transform_and_lower_to_qnn,
        )
        sample_input = module.get_random_input()
        edge_prog = to_edge(
            torch.export.export(module, sample_input, strict=True),
        )
        # should complete without error
        edge_prog.to_executorch()


class RewritePreparedObserver:
    @staticmethod
    def test(quantizer):
        import math

        from torchao.quantization.pt2e import FixedQParamsObserver

        module = _UtilsModel()
        inputs = (torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8))
        exported = torch.export.export(module, inputs, strict=True).module()
        prepared = prepare_pt2e(exported, quantizer)
        prepared(*inputs)

        new_obs = FixedQParamsObserver(
            scale=0.004,
            zero_point=0,
            dtype=torch.uint8,
            quant_min=0,
            quant_max=255,
            qscheme=torch.per_tensor_affine,
        )
        rewrite_prepared_observer(prepared, {"activation_post_process_3": new_obs})
        assert (
            prepared.activation_post_process_3 is new_obs
        ), "observer is not overridden correctly"
        # should complete without error
        converted = convert_pt2e(prepared)
        q_node = [
            n
            for n in converted.graph.nodes
            if n.name == "quantize_per_tensor_default_2"
        ][0]
        assert (
            math.isclose(q_node.args[1], 0.004, abs_tol=1e-8) and q_node.args[2] == 0
        ), "scale / offset do not match the overridden values"


class SkipNodePartitioner:
    @staticmethod
    def _count_lowered_modules(edge_prog_mgr):
        gm = edge_prog_mgr.exported_program().graph_module
        return len([k for k in gm._modules if k.startswith("lowered_module")])

    @staticmethod
    def test(subtests, quantizer, compile_spec):
        module = _UtilsModel()
        inputs = (torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8))

        cases = [
            # skip add by node id: [conv1+relu1 / conv2+relu2], [conv3] → 2 partitions
            ("node_id", {"skip_node_id_set": {"aten_add_tensor"}}, 2),
            # skip add by op: same split → 2 partitions
            ("node_op", {"skip_node_op_set": {"aten.add.Tensor"}}, 2),
        ]

        for label, skip_kwargs, expected in cases:
            with subtests.test(msg=label):
                with calibrate(module, [inputs], quantizer) as quantized:
                    edge_prog_mgr = to_edge_transform_and_lower_to_qnn(
                        quantized, inputs, compile_spec, **skip_kwargs
                    )
                assert __class__._count_lowered_modules(edge_prog_mgr) == expected

        # expected failure due to fallback per-channel weight required
        # a per-chennel dequantized op which is unavailable in QNN
        cases = [
            ("node_id", {"skip_node_id_set": {"aten_convolution_default"}}, 2),
        ]
        for label, skip_kwargs, _ in cases:
            with subtests.test(msg=label):
                with pytest.raises(  # noqa: B017
                    Exception, check=check_exception(EXCEPTION_FROM_PREPROCESS)
                ):
                    with calibrate(module, [inputs], quantizer) as quantized:
                        edge_prog_mgr = to_edge_transform_and_lower_to_qnn(
                            quantized, inputs, compile_spec, **skip_kwargs
                        )


class SkipNodeQuantizer:
    @staticmethod
    def test(subtests, quantizer, compile_spec):
        module = _UtilsModel()
        inputs = (torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8))

        def calibrator(gm):
            gm(*inputs)

        cases = [
            ("node_id", {"fp_node_id_set": {"add"}}, 2),
            ("node_id", {"fp_node_id_set": {"conv2d"}}, 1),
            ("node_op", {"fp_node_op_set": {torch.ops.aten.add.Tensor}}, 2),
        ]

        for label, skip_kwargs, expected_partitions in cases:
            with subtests.test(msg=label):
                graph_module, edge_prog_mgrs = skip_annotation(
                    nn_module=module,
                    quantizer=quantizer,
                    compiler_specs=compile_spec,
                    sample_input=inputs,
                    calibration_cb=calibrator,
                    **skip_kwargs,
                )
                assert len(edge_prog_mgrs) == expected_partitions

                # skipped nodes must not be annotated
                skipped_targets = set(skip_kwargs.get("fp_node_id_set", set())) | {
                    op.__name__ if hasattr(op, "__name__") else str(op)
                    for op in skip_kwargs.get("fp_node_op_set", set())
                }
                for node in graph_module.graph.nodes:
                    name_matches = node.name in skipped_targets
                    op_matches = (
                        hasattr(node.target, "__name__")
                        and node.target.__name__ in skipped_targets
                    ) or str(node.target) in skipped_targets
                    if name_matches or op_matches:
                        annotated = (
                            Q_ANNOTATION_KEY in node.meta
                            and node.meta[Q_ANNOTATION_KEY]._annotated
                        )
                        assert (
                            not annotated
                        ), f"node {node.name} should not be annotated"


class QAT:
    @staticmethod
    def _make_qat_quantizer(quant_dtype, block_size_map=None):
        quantizer = make_quantizer(
            quant_dtype=quant_dtype,
            per_channel_conv=True,
            is_qat=True,
            soc_model="SM8650",
        )
        if block_size_map:
            quantizer.set_block_size_map(block_size_map)
        return quantizer

    @staticmethod
    def _get_converted_module(
        ori_module: torch.nn.Module,
        prepared: torch.nn.Module,
        inputs: Tuple[torch.Tensor],
    ) -> torch.fx.GraphModule:
        optimizer = torch.optim.SGD(prepared.parameters(), lr=0.0001)
        criterion = torch.nn.CrossEntropyLoss()
        output = prepared(*inputs)
        loss = reduce(
            operator.add,
            [criterion(qdq, ref) for qdq, ref in zip(output, ori_module(*inputs))],
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return convert_pt2e(prepared)

    @staticmethod
    def test(subtests):
        from executorch.backends.qualcomm.quantizer.observers.per_block_param_observer import (
            PerBlockParamFakeQuantize,
        )
        from torchao.quantization.pt2e import (
            FakeQuantizeBase,
            FusedMovingAvgObsFakeQuantize,
        )

        module = _UtilsModel()
        inputs = (torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8))

        with subtests.test(msg="16a4w_pcq"):
            # activation: FusedMovingAvgObsFakeQuantize (uint16 range, per-tensor)
            # weight: FusedMovingAvgObsFakeQuantize (int4 range [-7,7], per-channel)
            quantizer = __class__._make_qat_quantizer(QuantDtype.use_16a4w)
            exported = torch.export.export(module, inputs, strict=True).module()
            prepared = prepare_qat_pt2e(exported, quantizer)
            fq_modules = [
                m for m in prepared.modules() if isinstance(m, FakeQuantizeBase)
            ]
            assert len(fq_modules) > 0, "no FakeQuantizeBase found"
            # activation FQs have uint16 range (quant_max=65535)
            act_fqs = [m for m in fq_modules if m.quant_max == 65535]
            # weight FQs have int4 range (quant_max=7)
            weight_fqs = [m for m in fq_modules if m.quant_max == 7]
            assert len(act_fqs) > 0, "no uint16-range activation FQ found for 16a4w"
            assert len(weight_fqs) > 0, "no int4-range weight FQ found for 16a4w"
            # should complete without error
            __class__._get_converted_module(module, prepared, inputs)

        with subtests.test(msg="16a2w_pcq"):
            # activation: FusedMovingAvgObsFakeQuantize (uint16 range, per-tensor)
            # weight: FakeQuantize (int2 range [-2,1], per-channel)
            quantizer = __class__._make_qat_quantizer(QuantDtype.use_16a2w)
            exported = torch.export.export(module, inputs, strict=True).module()
            prepared = prepare_qat_pt2e(exported, quantizer)
            fq_modules = [
                m for m in prepared.modules() if isinstance(m, FakeQuantizeBase)
            ]
            act_fqs = [m for m in fq_modules if m.quant_max == 65535]
            weight_fqs = [
                m
                for m in fq_modules
                if (m.quant_min, m.quant_max) == (-2, 1)
                and m.qscheme == torch.per_channel_symmetric
            ]
            assert len(act_fqs) > 0, "no uint16-range activation FQ found for 16a2w"
            assert len(weight_fqs) > 0, "no per-channel int2 weight FQ found for 16a2w"
            # should complete without error
            __class__._get_converted_module(module, prepared, inputs)

        with subtests.test(msg="16a4w_block"):
            # activation: FusedMovingAvgObsFakeQuantize (uint16 range)
            # weight: PerBlockParamFakeQuantize (int4 range)
            quantizer = __class__._make_qat_quantizer(
                QuantDtype.use_16a4w_block,
                block_size_map={"conv2d": (1, 4, 1, 1)},
            )
            exported = torch.export.export(module, inputs, strict=True).module()
            prepared = prepare_qat_pt2e(exported, quantizer)
            act_fqs = [
                m
                for m in prepared.modules()
                if isinstance(m, FusedMovingAvgObsFakeQuantize) and m.quant_max == 65535
            ]
            block_fqs = [
                m
                for m in prepared.modules()
                if isinstance(m, PerBlockParamFakeQuantize)
            ]
            assert (
                len(act_fqs) > 0
            ), "no uint16-range activation FQ found for 16a4w_block"
            assert (
                len(block_fqs) > 0
            ), "no PerBlockParamFakeQuantize found for 16a4w_block"
            # should complete without error
            __class__._get_converted_module(module, prepared, inputs)

        with subtests.test(msg="fp16a8w"):
            # activation: None (FP16 — no activation quantization)
            # weight: FusedMovingAvgObsFakeQuantize (int8 range [-127,127], per-tensor or per-channel)
            quantizer = __class__._make_qat_quantizer(QuantDtype.use_fp16a8w)
            exported = torch.export.export(module, inputs, strict=True).module()
            prepared = prepare_qat_pt2e(exported, quantizer)
            fq_modules = [
                m
                for m in prepared.modules()
                if isinstance(m, FusedMovingAvgObsFakeQuantize)
            ]
            # no activation FQ: quant_max==65535 or quant_max==255 nodes must be absent
            act_fqs = [m for m in fq_modules if m.quant_max in (255, 65535)]
            # weight FQ: int8 range (quant_max=127)
            weight_fqs = [m for m in fq_modules if m.quant_max == 127]
            assert len(act_fqs) == 0, "fp16a8w should have no activation FQ"
            assert len(weight_fqs) > 0, "no int8-range weight FQ found for fp16a8w"
            # should complete without error
            __class__._get_converted_module(module, prepared, inputs)


class ConcatObserverDeepcopy:
    """copy.deepcopy of a prepared model, as done before convert_pt2e by
    training frameworks, must not walk the graph through ConcatObserver's
    fx.Node references.
    """

    class _DeepCat(torch.nn.Module):
        def __init__(self, depth: int = 300):
            super().__init__()
            self.depth = depth

        def forward(self, x, y):
            for _ in range(self.depth):
                x = x + 0.5
            return torch.cat([x, y], dim=1)

    @staticmethod
    def test(subtests):
        from executorch.backends.qualcomm.quantizer.observers.concat_observer import (
            ConcatObserver,
        )

        module = __class__._DeepCat()
        inputs = (torch.randn(1, 4, 8), torch.randn(1, 4, 8))
        quantizer = make_quantizer(quant_dtype=QuantDtype.use_8a8w, soc_model="SM8650")
        exported = torch.export.export(module, inputs, strict=True).module()
        prepared = prepare_pt2e(exported, quantizer)
        prepared(*inputs)

        with subtests.test(msg="deepcopy_and_convert"):
            copied = copy.deepcopy(prepared)
            convert_pt2e(copied)

        with subtests.test(msg="copy_input_observers_point_into_the_copy"):
            [(name, observer)] = [
                (n, m)
                for n, m in prepared.named_modules()
                if isinstance(m, ConcatObserver)
            ]
            assert len(observer.input_observers) == 2
            names = {id(m): n for n, m in prepared.named_modules() if n}
            input_names = [names[id(obs)] for obs in observer.input_observers]

            copied = copy.deepcopy(prepared)
            copied_observer = copied.get_submodule(name)
            for input_name, copied_input in zip(
                input_names, copied_observer.input_observers
            ):
                assert copied_input is copied.get_submodule(input_name)
            assert copied_observer.concat_node is observer.concat_node
            torch.testing.assert_close(copied_observer.min_val, observer.min_val)
            torch.testing.assert_close(copied_observer.max_val, observer.max_val)

        with subtests.test(
            msg="deepcopy_before_first_forward_does_not_leak_into_original"
        ):
            fresh_module = __class__._DeepCat()
            fresh_exported = torch.export.export(
                fresh_module, inputs, strict=True
            ).module()
            fresh_prepared = prepare_pt2e(fresh_exported, quantizer)

            # deepcopy before input_observers has ever been lazily populated
            fresh_copy = copy.deepcopy(fresh_prepared)
            fresh_copy(*inputs)

            for n, m in fresh_prepared.named_modules():
                if hasattr(m, "min_val"):
                    assert m.min_val == float("inf") and m.max_val == float(
                        "-inf"
                    ), f"original model's {n} was mutated by calibrating its copy"


class QATConcat:
    """Multiple QAT steps with per-step shifting input ranges."""

    class _ConcatQatModel(torch.nn.Module):
        def forward(self, x, y):
            return torch.cat([x, y], dim=1)

    @staticmethod
    def test(subtests):
        module = __class__._ConcatQatModel()
        # step 1 sets a wide baseline, step 2 is narrower than history
        # (shared range must not shrink), step 3 widens again on the
        # *other* input (union must keep growing on either side).
        steps = [
            (torch.ones(1, 4, 8) * 1.0, torch.ones(1, 4, 8) * 4.0),
            (torch.ones(1, 4, 8) * 0.1, torch.ones(1, 4, 8) * 0.1),
            (torch.ones(1, 4, 8) * 8.0, torch.ones(1, 4, 8) * 0.5),
        ]

        quantizer = QAT._make_qat_quantizer(QuantDtype.use_8a8w)
        exported = torch.export.export(module, steps[0], strict=True).module()
        prepared = prepare_qat_pt2e(exported, quantizer)

        [cat] = [
            n for n in prepared.graph.nodes if n.target == torch.ops.aten.cat.default
        ]
        output_module = prepared.get_submodule(list(cat.users)[0].target)
        input_modules = [prepared.get_submodule(n.target) for n in cat.args[0]]
        concat_observer = output_module.activation_post_process

        running_min, running_max = float("inf"), float("-inf")
        prev_shared_min, prev_shared_max = float("inf"), float("-inf")
        prior_running_min, prior_running_max = running_min, running_max
        for step_idx, (x, y) in enumerate(steps):
            prepared(x, y)
            running_min = min(running_min, x.min().item(), y.min().item())
            running_max = max(running_max, x.max().item(), y.max().item())

            with subtests.test(msg=f"step_{step_idx}_shared_range_never_shrinks"):
                assert concat_observer.min_val.item() <= prev_shared_min
                assert concat_observer.max_val.item() >= prev_shared_max

            if step_idx > 0:
                with subtests.test(
                    msg=f"step_{step_idx}_shared_range_covers_prior_union"
                ):
                    # EMA observers need a step to settle after a sudden
                    # widen, so only require the shared range to have
                    # caught up with the union as of the *previous* step,
                    # not this step's own fresh extremes.
                    quant_step = (prior_running_max - prior_running_min) / 255
                    assert (
                        concat_observer.min_val.item() <= prior_running_min + quant_step
                    )
                    assert (
                        concat_observer.max_val.item() >= prior_running_max - quant_step
                    )

            prev_shared_min = concat_observer.min_val.item()
            prev_shared_max = concat_observer.max_val.item()
            prior_running_min, prior_running_max = running_min, running_max

            with subtests.test(msg=f"step_{step_idx}_every_input_exactly_synced"):
                for input_module in input_modules:
                    target = input_module.activation_post_process
                    torch.testing.assert_close(target.min_val, concat_observer.min_val)
                    torch.testing.assert_close(target.max_val, concat_observer.max_val)

        with subtests.test(msg="convert_after_multi_step_gives_one_qparam"):
            converted = convert_pt2e(prepared)
            [cat] = [
                n
                for n in converted.graph.nodes
                if n.target == torch.ops.aten.cat.default
            ]
            cat_users = list(cat.users)
            assert (
                len(cat_users) == 1
            ), f"Expected 1 user of cat, got {len(cat_users)}: {cat_users}"
            dequant = cat_users[0]
            qparam_nodes = list(cat.args[0]) + [dequant]
            qparams = {tuple(n.args[1:3]) for n in qparam_nodes}
            assert len(qparams) == 1, qparams


class QATConcatWithFixedQParamsInputs:
    """A cat() input coming straight from a fixed-qparams op (sigmoid) has
    no min_val/max_val of its own: ConcatObserver's range-sharing hack must
    skip it instead of stomping its fixed scale/zero_point, while the
    regular input still gets synced to the shared range as usual.
    """

    class _ConcatSigmoidModel(torch.nn.Module):
        def forward(self, x, y):
            return torch.cat([torch.sigmoid(x), y], dim=1)

    @staticmethod
    def test(subtests):
        from torchao.quantization.pt2e import FixedQParamsObserver

        module = __class__._ConcatSigmoidModel()
        # y's range is far outside sigmoid's [0, 1] output, so the shared
        # concat range the regular input gets synced to looks nothing like
        # the fixed input's own qparams.
        inputs = (torch.randn(1, 4, 8), torch.randn(1, 4, 8) * 5)

        quantizer = QAT._make_qat_quantizer(QuantDtype.use_8a8w)
        exported = torch.export.export(module, inputs, strict=True).module()
        prepared = prepare_qat_pt2e(exported, quantizer)

        [cat] = [
            n for n in prepared.graph.nodes if n.target == torch.ops.aten.cat.default
        ]
        input_modules = [prepared.get_submodule(n.target) for n in cat.args[0]]
        fixed_idx = next(
            i
            for i, m in enumerate(input_modules)
            if isinstance(m, FixedQParamsObserver)
        )
        fixed_module = input_modules[fixed_idx]
        regular_module = input_modules[1 - fixed_idx]
        concat_observer = prepared.get_submodule(
            list(cat.users)[0].target
        ).activation_post_process
        initial_scale, initial_zero_point = fixed_module.calculate_qparams()

        with subtests.test(msg="no_crash_with_fixed_qparams_input"):
            for _ in range(3):
                prepared(*inputs)

        with subtests.test(msg="fixed_input_qparams_untouched_by_shared_range"):
            scale, zero_point = fixed_module.calculate_qparams()
            torch.testing.assert_close(scale, initial_scale)
            torch.testing.assert_close(zero_point, initial_zero_point)

        with subtests.test(msg="regular_input_still_synced_to_shared_range"):
            target = regular_module.activation_post_process
            torch.testing.assert_close(target.min_val, concat_observer.min_val)
            torch.testing.assert_close(target.max_val, concat_observer.max_val)

        with subtests.test(msg="convert_requantizes_only_the_fixed_input"):
            converted = convert_pt2e(prepared)
            [cat] = [
                n
                for n in converted.graph.nodes
                if n.target == torch.ops.aten.cat.default
            ]
            [dequant] = list(cat.users)
            fixed_arg = cat.args[0][fixed_idx]
            regular_arg = cat.args[0][1 - fixed_idx]
            assert tuple(fixed_arg.args[1:3]) == (
                initial_scale.item(),
                initial_zero_point.item(),
            )
            assert tuple(regular_arg.args[1:3]) == tuple(dequant.args[1:3])


class LoweringWithExportedProgram:
    @staticmethod
    def test(compile_spec):
        from unittest import mock

        module = _UtilsModel()
        inputs = (torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8))
        exported = torch.export.export(module, inputs, strict=True)
        with mock.patch("torch.export.export", wraps=torch.export.export) as export_spy:
            to_edge_transform_and_lower_to_qnn(exported, None, compile_spec)
            export_spy.assert_not_called()


class NonFloatActivationAnnotation:
    @staticmethod
    def test(quantizer):
        # Observers only handle float tensors, so a spec on an int64 activation makes
        # convert_pt2e emit a quantize_per_tensor whose dtype assert fires at export.
        # slice_scatter over an int64 index - the shape HuggingFace's cache_position
        # update takes - is annotated whole, with no per-operand guard to catch it.
        class _SliceScatterInt64(torch.nn.Module):
            def forward(self, x, ids):
                updated = torch.slice_scatter(ids, ids[:2] + 1, dim=0, start=0, end=2)
                return x * updated.to(torch.float32)

        inputs = (torch.randn(4), torch.arange(4, dtype=torch.int64))
        module = _SliceScatterInt64().eval()
        gm = torch.export.export(module, inputs, strict=True).module()
        gm = quantizer.transform_for_annotation(gm)
        quantizer.annotate(gm)

        def _is_non_float(node):
            val = node.meta.get("val") if isinstance(node, torch.fx.Node) else None
            return isinstance(val, torch.Tensor) and not val.dtype.is_floating_point

        # Guard against a vacuous test.
        assert any(
            n.target == torch.ops.aten.slice_scatter.default and _is_non_float(n)
            for n in gm.graph.nodes
        ), "expected an int64 aten.slice_scatter.default in the graph"

        annotated_float_nodes = 0
        for node in gm.graph.nodes:
            annotation = node.meta.get(Q_ANNOTATION_KEY)
            if annotation is None:
                continue
            if _is_non_float(node):
                assert (
                    annotation.output_qspec is None
                ), f"non-float node {node.name} carries an output_qspec"
            else:
                annotated_float_nodes += 1
            for arg in annotation.input_qspec_map:
                assert not _is_non_float(
                    arg
                ), f"{node.name} quantizes non-float input {arg.name}"

        # The float half of the graph must still be quantized.
        assert annotated_float_nodes > 0, "no float node was annotated"
