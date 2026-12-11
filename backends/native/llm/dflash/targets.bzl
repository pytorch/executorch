load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "runtime")

def define_common_targets():
    runtime.cxx_library(
        name = "dflash_draft",
        srcs = [
            "DFlashDraft.cpp",
        ],
        exported_headers = [
            "DFlashDraft.h",
        ],
        visibility = ["PUBLIC"],
        exported_deps = [
            "//executorch/backends/native/runtime:imports",
            "//executorch/backends/native/runtime/engine:engine",
        ],
        deps = [
            "//executorch/backends/native/runtime:annotations",
            "//executorch/backends/native/runtime:offgraph_cache",
            "//executorch/backends/native/runtime:runtime",
            "//executorch/backends/native/runtime/deserialize:package",
            "//executorch/backends/native/runtime/deserialize:samples",
            "//executorch/backends/native/runtime/deserialize:zip_reader",
            "//executorch/backends/native/runtime/graph:scalar_type",
            "//executorch/extension/llm/cache:kv_cache",
            "//executorch/runtime/backend:interface",
        ],
    )

    runtime.cxx_library(
        name = "native_dflash_drafter",
        srcs = [
            "NativeDFlashDrafter.cpp",
        ],
        exported_headers = [
            "NativeDFlashDrafter.h",
        ],
        visibility = ["PUBLIC"],
        exported_deps = [
            ":dflash_draft",
            "//executorch/backends/native/runtime/engine:engine",
            "//executorch/extension/llm/batching/speculative:speculative_interface",
        ],
        deps = [
            "//executorch/backends/native/llm/batching:native_executor",
            "//executorch/backends/native/runtime:offgraph_cache",
            "//executorch/backends/native/runtime/deserialize:package",
            "//executorch/runtime/platform:platform",
        ],
    )

    runtime.cxx_library(
        name = "native_dflash_executor",
        srcs = [
            "NativeDFlashExecutor.cpp",
        ],
        exported_headers = [
            "NativeDFlashExecutor.h",
        ],
        visibility = ["PUBLIC"],
        exported_deps = [
            ":native_dflash_drafter",
            "//executorch/backends/native/llm/batching:native_executor",
            "//executorch/backends/native/runtime/graph:scalar_type",
            "//executorch/extension/llm/batching:batching",
            "//executorch/extension/llm/batching/speculative:speculative_interface",
        ],
        deps = [
            "//executorch/backends/native/runtime:annotations",
            "//executorch/backends/native/runtime:imports",
            "//executorch/backends/native/runtime:offgraph_cache",
            "//executorch/backends/native/runtime:runtime",
            "//executorch/backends/native/runtime/deserialize:package",
            "//executorch/extension/llm/batching/speculative:speculative",
            "//executorch/extension/llm/runner:constants",
            "//executorch/runtime/platform:platform",
        ],
    )
