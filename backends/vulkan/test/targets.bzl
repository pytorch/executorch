load("@fbsource//tools/build_defs:fb_native_wrapper.bzl", "fb_native")
load(":compute_api_tests.bzl", "define_compute_api_test_targets", "vulkan_lavapipe_test")
load("@fbcode_macros//build_defs:python_unittest.bzl", "python_unittest")
load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "runtime")

def define_common_targets(is_fbcode = False):
    """Combined fbcode + xplat targets for backends/vulkan/test."""
    if is_fbcode:
        runtime.export_file(
            name = "swiftshader_lsan_suppressions",
            src = "SwiftShaderLSANSuppressions.txt",
            visibility = ["//executorch/backends/vulkan/..."],
        )

        vulkan_lavapipe_test(
            name = "vulkan_fp16_staging_test",
            srcs = ["float_to_half_staging_test.cpp"],
            env = {"ETVK_REQUIRE_FP16_BUFFERS": "1"},
        )

        python_unittest(
            name = "test_vulkan_shader_names",
            srcs = ["test_vulkan_shader_names.py"],
            env = {
                "ETVK_SHADER_TEST_ROOT": "$(location //executorch/backends/vulkan:shader_name_test_sources)",
                "ETVK_NATIVE_SHADER_ROOT": "$(location //executorch/backends/native/runtime/vulkan:vulkan_shaders)",
            },
            deps = ["//executorch/backends/vulkan:gen_vulkan_spv_lib"],
        )

        python_unittest(
            name = "test_vulkan_delegate",
            srcs = [
                "test_vulkan_delegate.py",
            ],
            preload_deps = [
                "fbsource//third-party/swiftshader/lib/linux-x64:libvk_swiftshader_fbcode",
                "//executorch/backends/vulkan:vulkan_backend_lib",
                "//executorch/kernels/portable:custom_ops_generated_lib",
            ],
            deps = [
                ":test_utils",
                "//caffe2:torch",
                "//executorch/backends/transforms:convert_dtype_pass",
                "//executorch/backends/vulkan:vulkan_preprocess",
                "//executorch/backends/vulkan/partitioner:vulkan_partitioner",
                "//executorch/backends/vulkan/quantizer:vulkan_quantizer",
                "//executorch/exir:lib",
                "//executorch/exir/passes:init_mutable_pass",
                "//executorch/extension/pybindings:portable_lib",  # @manual
                "//executorch/extension/pytree:pylib",
                "//executorch/kernels/portable:custom_ops_generated_lib",
                "//pytorch/ao:torchao",  # @manual
            ],
        )

        python_unittest(
            name = "test_vulkan_dynamic",
            srcs = ["test_vulkan_dynamic.py"],
            env = {"ETVK_USING_SWIFTSHADER": "1"},
            preload_deps = [
                "fbsource//third-party/swiftshader/lib/linux-x64:libvk_swiftshader_fbcode",
                "//executorch/backends/vulkan:vulkan_backend_lib",
                "//executorch/kernels/portable:custom_ops_generated_lib",
            ],
            deps = [
                "//caffe2:torch",
                "//executorch/backends/vulkan/partitioner:vulkan_partitioner",
                "//executorch/backends/vulkan/serialization:lib",
                "//executorch/exir:lib",
                "//executorch/extension/pybindings:portable_lib",  # @manual
            ],
        )

        python_unittest(
            name = "test_vulkan_graph_builder",
            srcs = ["test_vulkan_graph_builder.py"],
            deps = [
                "//executorch/backends/vulkan/_passes:vulkan_passes",
                "//caffe2:torch",
                "//executorch/backends/vulkan/serialization:lib",
                "//executorch/backends/vulkan:vulkan_preprocess",
                "//executorch/exir:lib",
            ],
        )

        python_unittest(
            name = "test_vulkan_passes",
            srcs = [
                "test_vulkan_passes.py",
            ],
            preload_deps = [
                "//executorch/extension/llm/custom_ops:custom_ops_aot_lib",
                "//executorch/extension/llm/custom_ops:custom_ops_aot_py",
            ],
            deps = [
                "//caffe2:torch",
                "//executorch/backends/vulkan/_passes:vulkan_passes",
                "//executorch/backends/vulkan/partitioner:vulkan_partitioner",
                "//executorch/backends/vulkan/serialization:lib",
                "//executorch/backends/vulkan:vulkan_preprocess",
                "//executorch/backends/xnnpack/quantizer:xnnpack_quantizer",
                "//executorch/exir:lib",
                "//executorch/extension/llm/custom_ops:custom_ops_aot_py",
                "//executorch/extension/pybindings:portable_lib",  # @manual
                "//executorch/kernels/portable:custom_ops_generated_lib",
                "//pytorch/ao:torchao",  # @manual
            ]
        )

        python_unittest(
            name = "test_sdpa_patterns",
            srcs = ["test_sdpa_patterns.py"],
            preload_deps = [
                "//executorch/extension/llm/custom_ops:custom_ops_aot_lib",
                "//executorch/extension/llm/custom_ops:custom_ops_aot_py",
            ],
            deps = [
                "//caffe2:torch",
                "//executorch/backends/vulkan/patterns:vulkan_patterns",
                "//executorch/backends/vulkan:vulkan_preprocess",
                "//executorch/backends/vulkan:op_registry",
                "//executorch/backends/vulkan:utils_lib",
                "//executorch/backends/vulkan/partitioner:vulkan_partitioner",
                "//executorch/exir:lib",
                "//executorch/extension/llm/custom_ops:custom_ops_aot_py",
                "//executorch/extension/pybindings:portable_lib",  # @manual
                "//executorch/kernels/portable:custom_ops_generated_lib",
            ],
        )

        python_unittest(
            name = "test_vulkan_delegate_header",
            srcs = [
                "test_vulkan_delegate_header.py",
            ],
            deps = [
                "//executorch/backends/vulkan:vulkan_preprocess",
            ],
        )

        python_unittest(
            name = "test_vulkan_compile_options",
            srcs = [
                "test_vulkan_compile_options.py",
            ],
            deps = [
                "//caffe2:torch",
                "//executorch/backends/vulkan:vulkan_preprocess",
                "//executorch/backends/vulkan/partitioner:vulkan_partitioner",
                "//executorch/exir/_serialize:lib",
                "//executorch/exir:lib",
            ],
        )

        python_unittest(
            name = "test_serialization",
            srcs = [
                "test_serialization.py",
            ],
            deps = [
                "//caffe2:torch",
                "//executorch/backends/vulkan:vulkan_preprocess",
            ],
        )

        python_unittest(
            name = "test_vulkan_tensor_repr",
            srcs = [
                "test_vulkan_tensor_repr.py",
            ],
            deps = [
                "//caffe2:torch",
                "//executorch/backends/vulkan:vulkan_preprocess",
            ],
        )

        python_unittest(
            name = "test_vulkan_quantizer",
            srcs = [
                "quantizer/test_vulkan_quantizer.py",
            ],
            deps = [
                "//caffe2:torch",
                "//executorch/backends/vulkan/quantizer:vulkan_quantizer",
                "//pytorch/ao:torchao",  # @manual
            ],
        )

        runtime.python_library(
            name = "tester",
            srcs = ["tester.py"],
            deps = [
                "//executorch/backends/vulkan/partitioner:vulkan_partitioner",
                "//executorch/backends/vulkan:vulkan_preprocess",
            ]
        )

        runtime.python_library(
            name = "test_utils",
            srcs = [
                "utils.py",
            ],
            deps = [
                "//caffe2:torch",
                "//executorch/backends/vulkan:vulkan_preprocess",
                "//executorch/backends/vulkan/partitioner:vulkan_partitioner",
                "//executorch/backends/xnnpack:xnnpack_preprocess",
                "//executorch/backends/xnnpack/quantizer:xnnpack_quantizer",
                "//executorch/backends/xnnpack/partition:xnnpack_partitioner",
                "//executorch/devtools:lib",
                "//executorch/devtools/bundled_program/serialize:lib",
                "//executorch/exir:lib",
                "//executorch/extension/pybindings:portable_lib",  # @manual
                "//executorch/extension/pytree:pylib",
            ],
        )
    else:
        fb_native.filegroup(
            name = "test_shaders",
            srcs = glob([
                "glsl/**/*",
            ]),
            visibility = [
                "PUBLIC",
            ],
        )

        define_compute_api_test_targets()

    runtime.python_test(
        name = "test_gen_vulkan_spv",
        srcs = ["spv_codegen/test_gen_vulkan_spv.py"],
        deps = ["//executorch/backends/vulkan:gen_vulkan_spv_lib"],
    )
