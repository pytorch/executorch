# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "runtime")

def define_common_targets(is_fbcode = False):
    if not is_fbcode:
        return

    runtime.python_library(
        name = "inspector",
        srcs = [
            "_inspector.py",
        ],
        deps = [
            "fbsource//third-party/pypi/ipython:ipython",
            "fbsource//third-party/pypi/numpy:numpy",
            "fbsource//third-party/pypi/pandas:pandas",
            "fbsource//third-party/pypi/tabulate:tabulate",
            ":inspector_utils",
            ":vgf_neural_statistics",
            "//executorch/devtools/debug_format:et_schema",
            "//executorch/devtools/etdump:schema_flatcc",
            "//executorch/devtools/etrecord:etrecord",
            "//executorch/exir:lib",
            "//executorch/devtools/inspector:intermediate_output_capturer",
            "//executorch/devtools/inspector/numerical_comparator:lib",
        ],
    )

    runtime.python_library(
        name = "vgf_neural_statistics",
        srcs = [
            "vgf_neural_statistics.py",
        ],
    )

    runtime.python_library(
        name = "xnnpack_operator_metadata",
        srcs = ["xnnpack_operator_metadata.py"],
    )

    runtime.python_binary(
        name = "inspector_cli",
        main_function = ".inspector_cli.main",
        main_src = "inspector_cli.py",
        deps = [
            "//executorch/devtools:lib",
            "//executorch/devtools/inspector:lib",
        ],
    )

    runtime.python_library(
        name = "inspector_utils",
        srcs = [
            "_inspector_utils.py",
        ],
        deps = [
            "fbsource//third-party/pypi/matplotlib:matplotlib",
            "fbsource//third-party/pypi/numpy:numpy",
            "//caffe2:torch",
            "//executorch/devtools/debug_format:base_schema",
            "//executorch/devtools/debug_format:et_schema",
            "//executorch/devtools/etdump:schema_flatcc",
            "//executorch/devtools/etdump:serialize",
            "//executorch/devtools/etrecord:etrecord",
        ],
    )

    runtime.python_library(
        name = "intermediate_output_capturer",
        srcs = [
            "_intermediate_output_capturer.py",
        ],
        deps = [
            "//executorch/devtools/inspector:inspector_utils",
        ],
    )

    runtime.python_library(
        name = "lib",
        srcs = ["__init__.py"],
        deps = [
            ":inspector",
            ":inspector_utils",
            ":vgf_neural_statistics",
            ":xnnpack_operator_metadata",
        ],
    )
