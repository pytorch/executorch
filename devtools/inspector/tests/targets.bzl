# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

load("@fbcode_macros//build_defs:python_unittest.bzl", "python_unittest")
load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "runtime")
load("@fbsource//tools/target_determinator/macros:ci.bzl", "ci")

def define_common_targets(is_fbcode = False):
    if not is_fbcode:
        return

    python_unittest(
        name = "inspector_test",
        srcs = ["inspector_test.py"],
        labels = ci.labels(
            ci.buckconfig("executorch.event_tracer_enabled", "true"),
        ),
        deps = [
            "//executorch/backends/xnnpack/partition:xnnpack_partitioner",
            "//executorch/backends/xnnpack/utils:xnnpack_utils",
            "//executorch/devtools:lib",
            "//executorch/devtools/debug_format:et_schema",
            "//executorch/devtools/etdump:schema_flatcc",
            "//executorch/devtools/etrecord/tests:etrecord_test_library",
            "//executorch/devtools/inspector:inspector",
            "//executorch/devtools/inspector:lib",
            "//executorch/devtools/inspector/tests:inspector_test_utils",
            "//executorch/exir:lib",
            "//executorch/runtime:runtime",
        ],
    )

    python_unittest(
        name = "event_blocks_test",
        srcs = ["event_blocks_test.py"],
        deps = [
            "//executorch/devtools/etdump:schema_flatcc",
            "//executorch/devtools/inspector:inspector",
            "//executorch/devtools/inspector:lib",
        ],
    )

    python_unittest(
        name = "inspector_utils_test",
        srcs = ["inspector_utils_test.py"],
        deps = [
            "//caffe2:torch",
            "//executorch/devtools:lib",
            "//executorch/devtools/debug_format:base_schema",
            "//executorch/devtools/debug_format:et_schema",
            "//executorch/devtools/etdump:schema_flatcc",
            "//executorch/devtools/etrecord/tests:etrecord_test_library",
            "//executorch/devtools/inspector:inspector_utils",
        ],
    )

    python_unittest(
        name = "intermediate_output_capturer_test",
        srcs = ["intermediate_output_capturer_test.py"],
        deps = [
            "//executorch/devtools/inspector:inspector",
            "//executorch/devtools/inspector:lib",
            "//executorch/devtools/inspector:intermediate_output_capturer",
            "//executorch/exir:lib",
            "//executorch/devtools/inspector/tests:inspector_test_utils",
        ],
    )

    python_unittest(
        name = "l1_comparator_test",
        srcs = ["l1_comparator_test.py"],
        deps = [
            "//executorch/devtools/inspector/numerical_comparator:lib",
        ],
    )

    python_unittest(
        name = "mse_comparator_test",
        srcs = ["mse_comparator_test.py"],
        deps = [
            "//executorch/devtools/inspector/numerical_comparator:lib",
        ],
    )

    python_unittest(
        name = "snr_comparator_test",
        srcs = ["snr_comparator_test.py"],
        deps = [
            "//executorch/devtools/inspector/numerical_comparator:lib",
        ],
    )

    python_unittest(
        name = "vgf_neural_statistics_test",
        srcs = ["vgf_neural_statistics_test.py"],
        deps = [
            "//executorch/devtools/inspector:inspector",
            "//executorch/devtools/inspector:lib",
            "//executorch/devtools/inspector:vgf_neural_statistics",
        ],
    )

    python_unittest(
        name = "xnnpack_operator_metadata_test",
        srcs = ["xnnpack_operator_metadata_test.py"],
        deps = [
            "//executorch/devtools/etdump:schema_flatcc",
            "//executorch/devtools/inspector:inspector",
            "//executorch/devtools/inspector:lib",
            "//executorch/devtools/inspector:xnnpack_operator_metadata",
        ],
    )

    runtime.python_library(
        name = "inspector_test_utils",
        srcs = [
            "inspector_test_utils.py",
        ],
        deps = [
            "//caffe2:torch",
        ],
    )
