load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "runtime")

def define_common_targets(is_fbcode = False):
    if not is_fbcode:
        return

    runtime.cxx_test(
        name = "cache_test",
        srcs = [
            "cache_test.cpp",
            "cell_cache_tree_test.cpp",
            "tree_step_test.cpp",
        ],
        deps = [
            ":cell_cache_test_peer",
            "//executorch/extension/llm/cache:kv_cache",
            "//executorch/test/utils:utils",
        ],
    )

    runtime.cxx_library(
        name = "cell_cache_test_peer",
        exported_headers = ["cell_cache_test_peer.h"],
        visibility = ["PUBLIC"],
        exported_deps = ["//executorch/extension/llm/cache:kv_cache"],
    )
