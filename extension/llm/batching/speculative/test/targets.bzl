load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "runtime")

def define_common_targets():
    """Mirrors extension_llm_batching_speculative_test in CMakeLists.txt."""
    runtime.cxx_test(
        name = "test",
        srcs = ["speculative_executor_test.cpp"],
        deps = [
            "//executorch/extension/llm/batching:batching",
            "//executorch/extension/llm/batching/speculative:speculative",
            "//executorch/extension/llm/batching/test:script_constraint",
            "//executorch/extension/llm/sampler:sampler",
            "//executorch/runtime/platform:platform",
        ],
    )
