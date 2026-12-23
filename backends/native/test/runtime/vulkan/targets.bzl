load("@fbsource//tools/target_determinator/macros:ci.bzl", "ci")
load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "is_xplat", "runtime")

def define_common_targets():
    runtime.cxx_test(
        name = "vulkan_constant_materialization_tracker_test",
        srcs = ["test_vulkan_constant_materialization_tracker.cpp"],
        deps = [
            "//executorch/backends/native/runtime/vulkan:constant_materialization_tracker",
        ],
    )

    runtime.cxx_test(
        name = "vulkan_passes_test",
        srcs = [
            "test_flatten_linear_batch.cpp",
            "test_fuse_quantized_embedding.cpp",
            "test_fuse_quantized_linear.cpp",
            "test_insert_prepack.cpp",
            "test_lower_hf_attention.cpp",
            "test_lower_rms_norm.cpp",
            "test_lower_sdpa.cpp",
            "test_materialize_view_copies.cpp",
            "test_normalize_dims.cpp",
        ],
        deps = [
            "//executorch/backends/native/runtime/vulkan:vulkan_passes",
            "//executorch/backends/native/runtime/graph:argument",
            "//executorch/backends/native/runtime/graph:graph",
            "//executorch/backends/native/runtime/graph:graph_utils",
            "//executorch/backends/native/runtime/graph:node",
            "//executorch/backends/native/runtime/graph:scalar_type",
            "//executorch/backends/native/runtime/graph:value",
            "//executorch/backends/native/runtime/graph:tensor_meta",
        ],
    )

    if is_xplat():
        return

    runtime.python_test(
        name = "test_prepack_registry",
        srcs = ["test_prepack_registry.py"],
        env = {
            "ETVK_INSERT_PREPACK_SOURCE": "$(location //executorch/backends/native/runtime/vulkan:insert_prepack_source)",
        },
        deps = ["//executorch/backends/vulkan:op_registry"],
    )

    runtime.genrule(
        name = "vulkan_test_driver",
        out = "vulkan_test_driver",
        visibility = ["//executorch/backends/native/test/..."],
        cmd = "mkdir -p $OUT && cp $(location fbsource//third-party/swiftshader/lib/linux-x64:libvk_swiftshader_so)/libvulkan.so.1 $OUT/libvk_swiftshader.so",
    )

    runtime.cxx_library(
        name = "vulkan_engine_host",
        srcs = ["vulkan_ptn_runner.cpp"],
        link_whole = True,
        visibility = ["//executorch/backends/native/test/..."],
        exported_deps = ["//executorch/backends/native/test/runtime:engine_host"],
        deps = ["//executorch/backends/native/runtime/vulkan:vulkan_engine"],
    )

    runtime.cxx_binary(
        name = "vulkan_ptn_runner",
        visibility = ["//executorch/backends/native/test/..."],
        deps = [
            ":vulkan_engine_host",
            "//executorch/backends/native/test/runtime:ptn_runner_main",
            "fbsource//third-party/swiftshader/lib/linux-x64:libvk_swiftshader_fbcode",
        ],
    )

    # TODO: run in CI once it passes on SwiftShader.
    runtime.cxx_test(
        name = "vulkan_sample_test",
        args = ["--packages=$(location //executorch/backends/native/test/samples:op_samples)"],
        env = {
            "ASAN_OPTIONS": "detect_leaks=0",
            "LD_LIBRARY_PATH": "$(location :vulkan_test_driver)",
        },
        labels = ci.labels(ci.map(ci.skip_test())),
        test_main = "//executorch/backends/native/test/samples:sample_test_main",
        deps = [
            ":vulkan_engine_host",
            "fbsource//third-party/swiftshader/lib/linux-x64:libvk_swiftshader_fbcode",
        ],
    )

    runtime.cxx_test(
        name = "vulkan_engine_test",
        srcs = [
            "test_vulkan_attention.cpp",
            "test_vulkan_engine.cpp",
            "test_vulkan_prepack.cpp",
            "test_vulkan_rope.cpp",
            "test_vulkan_state.cpp",
            "test_vulkan_views.cpp",
            "test_vulkan_weights.cpp",
        ],
        headers = ["VulkanTestProgram.h"],
        env = {
            "ASAN_OPTIONS": "detect_leaks=0",
            "LD_LIBRARY_PATH": "$(location :vulkan_test_driver)",
        },
        deps = [
            "//executorch/backends/native/runtime:native_graph_schema",
            "//executorch/backends/native/runtime:runtime",
            "//executorch/backends/native/runtime/deserialize:owned_bytes",
            "//executorch/backends/native/runtime/deserialize:package",
            "//executorch/backends/native/runtime/deserialize:package_test_data",
            "//executorch/backends/native/runtime/engine:engine",
            "//executorch/backends/native/runtime/vulkan:vulkan_engine",
            "//executorch/backends/native/runtime/vulkan:xplat_vulkan_runtime",
            "fbsource//third-party/swiftshader/lib/linux-x64:libvk_swiftshader_fbcode",
        ],
    )
