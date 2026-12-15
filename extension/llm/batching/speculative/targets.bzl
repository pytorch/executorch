load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "runtime")

def define_common_targets():
    """Mirrors the extension_llm_batching_speculative CMake targets.

    `speculative_interface` is what a target or a drafter implements;
    `speculative` is the executor built from them.
    """
    runtime.cxx_library(
        name = "speculative_interface",
        exported_headers = ["speculative.h"],
        visibility = ["PUBLIC"],
        exported_deps = [
            "//executorch/extension/llm/batching:batching",
            "//executorch/runtime/platform:compiler",
        ],
    )

    runtime.cxx_library(
        name = "speculative",
        srcs = ["speculative_executor.cpp"],
        visibility = ["PUBLIC"],
        deps = ["//executorch/runtime/platform:platform"],
        exported_deps = [":speculative_interface"],
    )
