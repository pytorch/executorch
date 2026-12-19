# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

load("@fbcode_macros//build_defs:python_unittest.bzl", "python_unittest")
load("@fbcode_macros//build_defs:python_library.bzl", "python_library")
load("@fbcode_macros//build_defs:python_pytest.bzl", "python_pytest")
load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "runtime")
load("@fbsource//tools/build_defs:platform_defs.bzl", "CXX")

OPERATOR_TESTS = {
    "dequantize_per_tensor": ["dequantize_per_tensor", "quantize_per_tensor"],
    "elementwise": ["maximum", "minimum", "quantized_activation", "quantized_div"],
    "layout": ["pad", "transpose"],
    "quantize_per_tensor": ["dequantize_per_tensor", "quantize_per_tensor"],
    "quantized_batch_matmul": ["quantized_batch_matmul"],
    "quantized_conv2d": ["quantized_conv2d", "quantized_depthwise_conv2d", "quantized_transpose_conv2d"],
    "quantized_linear": ["quantized_linear"],
    "quantized_pool2d": ["quantized_avg_pool2d", "quantized_max_pool2d"],
    "softmax": ["softmax"],
}

def define_operator_test_target(test, operators, is_fbcode):
    executorch_root = "//executorch" if is_fbcode else "//xplat/executorch"
    runtime.cxx_test(
        name = "op_{}_test".format(test),
        srcs = [
            "{}/backends/cortex_m/tests/kernels:op_{}_test.cpp".format(executorch_root, test),
        ],
        platforms = CXX,
        compatible_with = [] if test in ("dequantize_per_tensor", "quantize_per_tensor") else [
            "ovr_config//cpu:arm32-embedded",
            "ovr_config//cpu:arm32-embedded-fpu",
        ],
        deps = [
            "//executorch/runtime/kernel:kernel_includes",
            "//executorch/kernels/test:test_util",
            "//executorch/backends/cortex_m/ops:cortex_m_generated_lib_headers",
        ] + ["//executorch/backends/cortex_m/ops:op_{}".format(op) for op in operators],
    )

def define_common_targets(is_fbcode = False):
    """Defines targets that should be shared between fbcode and xplat."""
    for test, operators in OPERATOR_TESTS.items():
        define_operator_test_target(test, operators, is_fbcode)

    if is_fbcode:
        python_library(
            name = "tester",
            srcs = ["tester.py"],
            deps = [
                "//caffe2:torch",
                "//executorch/backends/arm/test:arm_tester_serialize",
                "//executorch/backends/arm/test:common",
                "//executorch/backends/cortex_m:edge_compile_config",
                "//executorch/backends/cortex_m:target_config",
                "//executorch/backends/cortex_m/passes:cortex_passes",
                "//executorch/backends/cortex_m/quantizer:quantizer",
                "//executorch/backends/test/harness:tester",
                "//executorch/exir:lib",
            ],
        )

        python_unittest(
            name = "test_activation_lut",
            srcs = [
                "test_activation_lut.py",
            ],
            deps = [
                "//caffe2:torch",
                "//executorch/backends/arm/_passes:core",
                "//executorch/backends/cortex_m/passes:cortex_passes",
                "//executorch/backends/cortex_m:utils",
                "//executorch/backends/cortex_m/quantizer:quantizer",
                "//executorch/exir:lib",
                "//executorch/exir/dialects:lib",
            ],
        )

        python_pytest(
            name = "test_cortex_m_fuse_elementwise_to_lut",
            srcs = ["test_cortex_m_fuse_elementwise_to_lut.py"],
            compile = "with-source",
            typing = False,
            deps = [
                "//caffe2:torch",
                "//pytorch/ao:torchao",  # @manual
                "//executorch/backends/arm/_passes:core",
                "//executorch/backends/cortex_m:cmsis_nn",
                "//executorch/backends/cortex_m:edge_compile_config",
                "//executorch/backends/cortex_m:target_config",
                "//executorch/backends/cortex_m:utils",
                "//executorch/backends/cortex_m/passes:cortex_passes",
                "//executorch/backends/cortex_m/quantizer:quantizer",
                "//executorch/backends/transforms:utils",
                "//executorch/exir:lib",
                "//executorch/exir/dialects:lib",
                ":tester",
                "fbsource//third-party/pypi/pytest:pytest",
            ],
        )

        python_pytest(
            name = "test_explicit_layout_pipeline",
            srcs = ["test_explicit_layout_pipeline.py"],
            compile = "with-source",
            typing = False,
            # Implementation tests require the Cortex-M FVP runner, which Buck does not provide.
            env = {"PYTEST_ADDOPTS": "-k 'not test_implementation'"},
            deps = [
                "//caffe2:torch",
                "//executorch/backends/cortex_m:target_config",
                "//executorch/backends/cortex_m/ops:ops",
                "//executorch/backends/cortex_m/passes:cortex_passes",
                "//executorch/backends/cortex_m/quantizer:quantizer",
                "//executorch/backends/test/harness:tester",
                "//executorch/backends/transforms:remove_unused_constants_pass",
                "//executorch/exir:lib",
                "//executorch/exir/dialects:lib",
                ":tester",
                "fbsource//third-party/pypi/pytest:pytest",
            ],
        )

        python_unittest(
            name = "test_replace_quant_nodes",
            srcs = [
                "test_helpers_passes_utils.py",
                "test_replace_quant_nodes.py",
            ],
            deps = [
                "//pytorch/ao:torchao",  # @manual
                "//caffe2:torch",
                "//executorch/backends/cortex_m/passes:replace_quant_nodes_pass",
                "//executorch/backends/cortex_m/ops:ops",
            ],
        )

        python_pytest(
            name = "test_attention",
            srcs = ["ops/test_attention.py"],
            resources = ["conftest.py"],
            compile = "with-source",
            typing = False,
            # Implementation tests require the Cortex-M FVP runner, which Buck does not provide.
            env = {"PYTEST_ADDOPTS": "-k 'not test_implementation'"},
            deps = [
                "//caffe2:torch",
                "//executorch/backends/arm/test:common",
                "//executorch/backends/cortex_m:target_config",
                "//executorch/backends/test:zephyr_bundleio",
                ":tester",
                "fbsource//third-party/pypi/pytest:pytest",
            ],
        )

        python_pytest(
            name = "test_cortex_m_zephyr_bundleio",
            srcs = ["test_cortex_m_zephyr_bundleio.py"],
            compile = "with-source",
            typing = False,
            deps = [
                ":tester",
                "//executorch/backends/arm/test:arm_tester_serialize",
                "//executorch/backends/cortex_m:target_config",
                "//executorch/backends/test:zephyr_bundleio",
                "fbsource//third-party/pypi/pytest:pytest",
            ],
        )

        python_pytest(
            name = "test_pass_manager",
            srcs = ["test_pass_manager.py"],
            compile = "with-source",
            typing = False,
            deps = [
                "//caffe2:torch",
                "//pytorch/ao:torchao",  # @manual
                "//executorch/backends/cortex_m:edge_compile_config",
                "//executorch/backends/cortex_m:target_config",
                "//executorch/backends/cortex_m/passes:cortex_passes",
                "//executorch/backends/cortex_m/quantizer:quantizer",
                "//executorch/exir:lib",
                "//executorch/exir:memory",
                "//executorch/exir:pass_base",
                "//executorch/exir/_serialize:lib",
                "//executorch/exir/dialects:lib",
                "fbsource//third-party/pypi/pytest:pytest",
            ],
        )

        python_pytest(
            name = "test_fuse_conv_padding",
            srcs = ["test_fuse_conv_padding.py"],
            compile = "with-source",
            typing = False,
            env = {"PYTEST_ADDOPTS": "-k 'not test_implementation'"},
            deps = [
                "//caffe2:torch",
                "//executorch/backends/test/harness:tester",
                "//executorch/exir/dialects:lib",
                ":tester",
                "fbsource//third-party/pypi/pytest:pytest",
            ],
        )
