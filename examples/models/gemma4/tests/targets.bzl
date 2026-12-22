# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

load("@fbcode_macros//build_defs:build_file_migration.bzl", "fbcode_target")
load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "runtime")

def define_common_targets(is_fbcode = False):
    if not is_fbcode:
        return

    fbcode_target(_kind = runtime.python_test,
        name = "test_speech_transform",
        srcs = ["test_speech_transform.py"],
        deps = [
            "//executorch/examples/models/gemma4:speech_transform",
            "fbsource//third-party/pypi/transformers:transformers",
        ],
    )

    fbcode_target(_kind = runtime.python_test,
        name = "test_gemma4_model",
        srcs = ["test_gemma4_model.py"],
        deps = [
            "//caffe2:torch",
            "//executorch/examples/models/gemma4:text_decoder",
            "//executorch/extension/llm/export/config:llm_config",
        ],
    )
