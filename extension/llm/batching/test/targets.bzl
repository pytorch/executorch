load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "runtime")

def define_common_targets():
    """Mirrors extension_llm_batching_test in CMakeLists.txt."""
    runtime.cxx_library(
        name = "script_constraint",
        exported_headers = ["script_constraint.h"],
        exported_deps = ["//executorch/extension/llm/batching:batching"],
        visibility = ["PUBLIC"],
    )
    runtime.cxx_library(
        name = "fake_executor",
        exported_headers = ["fake_executor.h"],
        exported_deps = ["//executorch/extension/llm/batching:batching"],
        visibility = ["//executorch/examples/models/muse-glimmer/tests:atem_scripted_http_worker"],
    )
    runtime.cxx_test(
        name = "test",
        srcs = [
            "opaque_input_test.cpp",
            "prefix_cache_test.cpp",
            "runner_test.cpp",
            "scheduler_test.cpp",
        ],
        headers = [
            "fake_executor.h",
        ],
        deps = [
            "//executorch/extension/llm/batching:batching",
            "//executorch/runtime/platform:platform",
        ],
    )

    runtime.cxx_test(
        name = "executor_utils_test",
        srcs = ["executor_utils_test.cpp"],
        deps = ["//executorch/extension/llm/batching:executor_utils"],
    )

    runtime.cxx_test(
        name = "session_table_test",
        srcs = [
            "session_table_test.cpp",
        ],
        deps = [
            "//executorch/extension/llm/batching:session_table",
            "//executorch/extension/llm/cache:kv_cache",
            "//executorch/extension/tensor:tensor",
            "//executorch/runtime/platform:platform",
        ],
    )

    runtime.python_test(
        name = "test_sampler",
        srcs = [
            "test_sampler.py",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/extension/llm/batching:sampler",
        ],
    )
