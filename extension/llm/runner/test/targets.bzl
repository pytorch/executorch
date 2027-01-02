# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.)
load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "runtime")

def define_common_targets():
    runtime.cxx_test(
        name = "test_generation_config",
        srcs = ["test_generation_config.cpp"],
        deps = [
            "//executorch/extension/llm/runner:irunner",
            "//executorch/extension/llm/runner:stats",
            "//executorch/runtime/core:core",
            "//executorch/runtime/platform:platform",
        ],
    )

    runtime.cxx_library(
        name = "runner_test_helpers",
        exported_headers = ["runner_test_helpers.h"],
        visibility = ["PUBLIC"],
        exported_deps = [
            "//executorch/extension/llm/runner:runner_lib",
            "//executorch/runtime/core/exec_aten/testing_util:tensor_util",
        ],
        exported_external_deps = [
            "gtest",
            "gmock",
        ],
    )

    runtime.cxx_test(
        name = "test_text_llm_runner",
        srcs = ["test_text_llm_runner.cpp"],
        deps = [
            ":runner_test_helpers",
            "//executorch/extension/llm/runner:irunner",
            "//executorch/extension/llm/runner:runner_lib",
            "//executorch/runtime/core/exec_aten/testing_util:tensor_util",
        ],
    )

    runtime.cxx_test(
        name = "test_multimodal_runner",
        srcs = ["test_multimodal_runner.cpp"],
        deps = [
            ":runner_test_helpers",
            "//executorch/extension/llm/runner:multimodal_runner_lib",
            "//executorch/extension/llm/runner:runner_lib",
        ],
    )

    runtime.cxx_test(
        name = "test_text_prefiller",
        srcs = ["test_text_prefiller.cpp"],
        deps = [
            "//executorch/extension/llm/runner:runner_lib",
            "//executorch/runtime/core/exec_aten/testing_util:tensor_util",
        ],
    )

    runtime.cxx_test(
        name = "test_multimodal_input",
        srcs = ["test_multimodal_input.cpp"],
        deps = [
            "//executorch/extension/llm/runner:multimodal_runner_lib",
        ],
    )

    runtime.cxx_test(
        name = "test_util",
        srcs = ["test_util.cpp"],
        deps = [
            "//executorch/extension/llm/runner:stats",
            "//executorch/extension/tensor:tensor",
            "//executorch/runtime/core:core",
        ],
    )

    runtime.cxx_test(
        name = "test_wav_loader",
        srcs = ["test_wav_loader.cpp"],
        deps = [
            "//executorch/extension/testing_util:temp_file",
            "//executorch/extension/llm/runner:multimodal_runner_lib",
            "//executorch/runtime/platform:platform",
        ],
        platforms = ["CXX", "ANDROID"],
    )
