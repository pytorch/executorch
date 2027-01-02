load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "runtime")

def define_common_targets():
    runtime.cxx_library(
        name = "sampling",
        exported_headers = ["sampling.h"],
        visibility = [
            ":native_executor",
            "//executorch/backends/native/test/llm/batching:native_sampling_test",
        ],
        exported_deps = ["//executorch/extension/llm/batching:batching"],
    )

    runtime.cxx_library(
        name = "native_executor",
        srcs = [
            "native_embedding_prefill.cpp",
            "native_executor.cpp",
        ],
        exported_headers = [
            "native_embedding_prefill.h",
            "native_executor.h",
        ],
        visibility = ["PUBLIC"],
        exported_deps = [
            "//executorch/backends/native/runtime:imports",
            "//executorch/backends/native/runtime/engine:engine",
            "//executorch/backends/native/runtime/graph:scalar_type",
            "//executorch/extension/llm/batching:batching",
            "//executorch/extension/llm/batching/speculative:speculative_interface",
            "//executorch/extension/llm/cache:kv_cache",
            "//executorch/runtime/core:core",
        ],
        deps = [
            ":sampling",
            "//executorch/backends/native/runtime:annotations",
            "//executorch/backends/native/runtime:offgraph_cache",
            "//executorch/backends/native/runtime:runtime",
            "//executorch/backends/native/runtime/deserialize:package",
            "//executorch/extension/llm/batching:session_table",
            "//executorch/extension/llm/runner:constants",
            "//executorch/extension/tensor:tensor",
            "//executorch/runtime/backend:interface",
            "//executorch/runtime/platform:platform",
        ],
    )
