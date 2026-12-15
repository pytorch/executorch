load("@fbsource//tools/build_defs:default_platform_defs.bzl", "ANDROID", "APPLE", "CXX")
load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "runtime")

def define_common_targets():
    runtime.cxx_test(
        name = "enn_executor_allocator_test",
        srcs = [
            "enn_executor.cpp",
            "enn_shared_memory_manager.cpp",
            "logging.cpp",
            "test/enn_executor_allocator_test.cpp",
            "test/enn_executor_test.cpp",
            "test/logging_header_test.cpp",
        ],
        headers = glob(["*.h", "*.hpp"]) + ["test/logging_header_test_utils.h"],
        platforms = [APPLE, CXX],
        deps = [
            "//executorch/backends/samsung:schema",
            "//executorch/runtime/backend:interface",
            "//executorch/runtime/core:memory_allocator",
        ],
    )
    runtime.cxx_library(
        name = "enn_backend",
        srcs = [
            "enn_api_implementation.cpp",
            "enn_backend.cpp",
            "enn_executor.cpp",
            "enn_shared_memory_manager.cpp",
            "extension/exynos_file_data_loader.cpp",
            "logging.cpp",
        ],
        headers = glob(["*.h", "*.hpp"]),
        exported_headers = ["extension/exynos_file_data_loader.h"],
        modifiers = ["ovr_config//os/version/android/constraints:api-level-26"],
        external_deps = ["log"],
        deps = [
            "//executorch/backends/samsung:schema",
            "//executorch/runtime/backend:interface",
            "//executorch/runtime/core:core",
            "//executorch/runtime/core:memory_allocator",
            "//third-party/toolchains:dl",
        ],
        define_static_target = True,
        link_whole = True,
        platforms = [ANDROID],
        visibility = ["PUBLIC"],
    )
    runtime.cxx_test(
        name = "enn_backend_link_test",
        srcs = ["test/enn_backend_link_test.cpp"],
        modifiers = ["ovr_config//os/version/android/constraints:api-level-26"],
        use_static_deps = True,
        deps = [
            ":enn_backend",
            "//executorch/runtime/backend:interface",
        ],
        platforms = [ANDROID],
    )
