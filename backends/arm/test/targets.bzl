# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# load("//caffe2/test/fb:defs.bzl", "define_tests")
load("@fbcode_macros//build_defs:python_pytest.bzl", "python_pytest")
load("@bazel_skylib//lib:paths.bzl", "paths")
load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "runtime")

def _vgf_zero_copy_test_flags():
    if native.read_config("executorch", "vgf_zero_copy_io", "false") == "true":
        return ["-DEXECUTORCH_VGF_ZERO_COPY_IO=1"]
    return ["-DEXECUTORCH_VGF_ZERO_COPY_IO=0"]

_ENABLE_VGF = True

# Executables the tests look up on PATH; conftest.py prepends their directories.
_ARM_TEST_TOOLS = [
    "$(exe_target fbsource//third-party/shaderc/v2026.4:glslc)",
]

def define_arm_tests():
    # TODO [fbonly] Add more tests
    test_files = []

    # Passes
    test_files += native.glob(["passes/test_*.py"])

    # Operators
    test_files += [
        "ops/test_add.py",
        "ops/test_addmm.py",
        "ops/test_avg_pool2d.py",
        "ops/test_cat.py",
        "ops/test_conv2d.py",
        "ops/test_isinf.py",
        "ops/test_isnan.py",
        "ops/test_linear.py",
        "ops/test_log10.py",
        "ops/test_max_pool1d.py",
        "ops/test_max_pool.py",
        "ops/test_mul.py",
        "ops/test_mxfp_conv2d.py",
        "ops/mxfp/test_mxfp_linear.py",
        "ops/test_permute.py",
        "ops/test_rsqrt.py",
        "ops/test_slice.py",
        "ops/test_sigmoid.py",
        "ops/test_softmax.py",
        "ops/test_softplus.py",
        "ops/test_sub.py",
        "ops/test_sum.py",
        "ops/test_tanh.py",
        "ops/test_view.py",
        "ops/test_cos.py",
        "ops/test_to_copy.py",
        "ops/test_topk.py",
        "ops/test_exp.py",
        "ops/test_fft.py",
        "ops/test_flip.py",
        "ops/test_reciprocal.py",
        "ops/test_mean_dim.py",
        "ops/test_mish.py",
        "ops/test_var.py",
        "ops/test_conv1d.py",
        "ops/test_gelu.py",
        "ops/test_bmm.py",
        "ops/test_split.py",
    ]

    # Models
    test_files += [
        "models/test_upsample_slice_concat.py",
    ]

    # Modules
    test_files += [
        "modules/test_moe.py",
        "modules/test_qwen_delta_gate.py",
    ]

    # Export recipes
    test_files += [
        "recipes/test_arm_recipes.py",
    ]

    # Quantization
    test_files += [
        "quantizer/test_generic_annotater.py",
        "quantizer/test_quantization_config.py",
        "quantizer/test_sdpa_quantization.py",
        "quantizer/test_uint8_io_quantization.py",
        "quantizer/test_vgf_snorm_quantization.py",
    ]

    # Misc tests
    test_files += [
        "misc/test_arm_runner_server.py",
        "misc/test_version_xfail.py",
        "misc/test_compile_spec.py",
        "misc/test_runner_utils.py",
        "misc/test_conv1d_activation_partitioning.py",
        "misc/test_diff_pte.py",
        "misc/test_aot_arm_compiler_security.py",
        "misc/test_parse_ethosu_delegate_metadata.py",
        "misc/test_external_vela_blocks.py",
        "misc/test_generate_ethosu_linux_pmu_events.py",
        "misc/test_vela_persistent_region.py",
        "misc/test_delegated_state_partitioning.py",
        # "misc/test_evaluate_model.py",
        "misc/test_pass_pipeline_config.py",
        "misc/test_pool_padding_lowering.py",
        "misc/test_process_node.py",
        "misc/test_reshape_permute_5d_regression.py",
        "misc/test_tosa_constant_pool.py",
        "misc/test_tosa_mx_tensor.py",
        "misc/test_tosa_mx_serialization.py",
        "misc/test_tosa_operator_support.py",
        "misc/tosa_dialect/test_data_layout_ops.py",
        "misc/tosa_dialect/test_tosa_dialect_constants.py",
        "misc/tosa_dialect/test_tosa_dialect_conversion_ops.py",
        "misc/tosa_dialect/test_tosa_dialect_max_pool2d.py",
        "misc/tosa_dialect/test_tosa_dialect_mxfp_conv2d.py",
        "misc/tosa_dialect/test_tosa_dialect_mxfp_linear.py",
        "misc/tosa_dialect/test_tosa_emitter.py",
        "misc/tosa_dialect/test_tosa_resize.py",
        "misc/tosa_dialect/test_tosa_shape_node_visitors.py",
        "misc/tosa_dialect/test_tosa_spec.py",
        "misc/test_bn_relu_folding_qat.py",
        "misc/test_custom_partition.py",
        "misc/test_debug_hook.py",
        "misc/test_mxfp_conv2d_ao.py",
        "misc/test_mxfp_linear_ao.py",
        "misc/test_mxfp_conversion.py",
        "misc/test_mxfp_scaling.py",
        "misc/test_post_quant_device_switch.py",
        "misc/test_vgf_check_env.py",
        "misc/test_vulkan_validation_layer.py",
        "misc/test_vgf_backend.py",
        "misc/test_vgf_quantization_quality.py",
        "misc/test_vgf_quantization_assessment.py",
        "misc/test_vgf_quantization_sensitivity.py",
        "misc/test_vgf_quantization_visualization.py",
        "misc/test_vgf_smoke.py",
        # "misc/test_dim_order.py", (TODO - T238390249)
    ]


    # These import the top-level executorch.backends.arm package, whose
    # __init__ eagerly imports torch. Pulling that into pytest collection fails
    # in the packaged (non-OSS) build, so build them in OSS only; the public API
    # surface is covered by a dedicated backward-compatibility CI job.
    if runtime.is_oss:
        test_files += [
            "misc/test_docgen_op_support.py",
            "misc/test_etdump_to_chrome_trace.py",
            "misc/test_public_api_manifest.py",
            "misc/test_validate_public_api_manifest.py",
        ]

    TESTS = {}

    for test_file in test_files:
        test_file_name = paths.basename(test_file)
        test_name = test_file_name.replace("test_", "").replace(".py", "")
        if test_file == "misc/test_runner_utils.py":
            test_name = "runner_utils_test"
        preload_custom_sdpa = test_file == "passes/test_rewrite_custom_sdpa_to_tosa_custom_pass.py"
        test_env = {
            "TEST_RUNTIME_IS_NOT_OSS": "1" if not runtime.is_oss else "0",
        }
        if preload_custom_sdpa:
            test_env["TEST_CUSTOM_SDPA_NATIVE_PRELOADED"] = "1"
        if not runtime.is_oss:
            test_env["ARM_TEST_TOOL_PATHS"] = ":".join(_ARM_TEST_TOOLS)
        if not runtime.is_oss and _ENABLE_VGF:
            test_env.update({
                "MODEL_CONVERTER_LIB_DIR": "$(location fbsource//third-party/nvidia-nsight-systems:linux-x86_64)/host-linux-x64",
                "LAVAPIPE_LIB_PATH": "$(location fbsource//third-party/mesa:vulkan_lvp)",
                "EMULATION_LAYER_TENSOR_SO": "$(location fbsource//third-party/arm-ml-emulation-layer/v0.9.0/src:libVkLayer_Tensor)",
                "EMULATION_LAYER_GRAPH_SO": "$(location fbsource//third-party/arm-ml-emulation-layer/v0.9.0/src:libVkLayer_Graph)",
                "EMULATION_LAYER_TENSOR_JSON": "$(location fbsource//third-party/arm-ml-emulation-layer/v0.9.0/src:VkLayer_Tensor_json)",
                "EMULATION_LAYER_GRAPH_JSON": "$(location fbsource//third-party/arm-ml-emulation-layer/v0.9.0/src:VkLayer_Graph_json)",
                "EMULATION_LAYER_VERSION": "0.9.0",
            })

        python_pytest(
            name = test_name,
            srcs = [test_file],
            pytest_config = "pytest.ini",
            resources = ["conftest.py"],
            compile = "with-source",
            typing = False,
            skip_on_mode_mac = True,
            env = test_env,
            preload_deps = [
                "//executorch/kernels/quantized:custom_ops_generated_lib",
            ] + ([
                "//executorch/extension/llm/custom_ops:custom_ops_aot_lib",
            ] if preload_custom_sdpa else []) + ([] if runtime.is_oss or not _ENABLE_VGF else [
                "fbsource//third-party/khronos:vulkan",
                "//executorch/backends/arm/runtime:vgf_backend",
            ]),
            deps = ([] if runtime.is_oss or not _ENABLE_VGF else [
                "//executorch/backends/arm/test:model_converter_resource",
            ]) + ([
                "//executorch/backends/arm/scripts:etdump_to_chrome_trace",
                "//executorch/devtools/etdump:schema_flatcc",
                "//executorch/devtools/etdump:serialize",
            ] if test_name == "etdump_to_chrome_trace" else []) + ([
                "//executorch/backends/arm/tosa:emitter",
            ] if test_name == "tosa_emitter" else []) + ([
                "//executorch/backends/arm/tosa/dialect:lib",
            ] if test_file.startswith("misc/tosa_dialect/") else []) + ([
                "//executorch/backends/arm/tosa:tosa_mx_tensor",
            ] if test_file in (
                "misc/test_tosa_mx_tensor.py",
                "misc/test_tosa_mx_serialization.py",
                "misc/tosa_dialect/test_data_layout_ops.py",
                "misc/tosa_dialect/test_tosa_emitter.py",
                "misc/tosa_dialect/test_tosa_resize.py",
            ) else []) + ([
                "//executorch/extension/llm/custom_ops:custom_ops_aot_py",
            ] if preload_custom_sdpa else []) + ([
                "//executorch/backends/arm/scripts:generate_ethosu_linux_pmu_events",
            ] if test_name == "generate_ethosu_linux_pmu_events" else []) + ([
                "//executorch/backends/arm/scripts:mlsdk_utils",
            ] if test_name == "runner_utils_test" else []) + [
                "//executorch/backends/arm/test:arm_tester" if runtime.is_oss else "//executorch/backends/arm/test/tester/fb:arm_tester_fb",
                "//executorch/backends/arm/test:conftest",
                "//executorch/backends/arm/test:mxfp_test_common",
                "//executorch/backends/arm/test/misc:dw_convs_shared_weights_module",
                "//executorch/backends/arm:ao_ext",
                "//executorch/backends/arm:ethosu",
                "//executorch/backends/arm/recipes:recipes",
                "//executorch/backends/arm/tosa:compile_spec",
                "//executorch/backends/arm/tosa:partitioner",
                "//executorch/backends/arm:vgf",
                "//executorch/backends/test:graph_builder",
                "//executorch/backends/test:program_builder",
                "//executorch/extension/export_util:export_util",
                "//executorch/exir:lib",
                "fbsource//third-party/pypi/pytest:pytest",
                "fbsource//third-party/pypi/parameterized:parameterized",
                "fbsource//third-party/tosa_tools:serializer",
                "fbsource//third-party/tosa_tools:tosa_reference_model",
            ] + ([
                "fbsource//third-party/tosa_tools:tosa_reference_model_cli",
            ] if not runtime.is_oss and test_file == "misc/test_mxfp_conversion.py" else []) + ([
                # Needed only by the OSS-only public API manifest tests above.
                # Depending on them everywhere drags the top-level package
                # __init__ (and its torch import) into pytest collection.
                "//executorch/backends/arm/scripts/public_api_manifest:public_api_manifest",
                "//executorch/backends/arm:public_api",
            ] if runtime.is_oss else []) + ([
                "//executorch/backends/arm/scripts/docgen:generate_op_support",
            ] if test_file == "misc/test_docgen_op_support.py" else []) + ([
                "//executorch/examples/models/llama:llama_transformer",
                "//executorch/examples/models/llama:transformer_modules",
                "fbsource//third-party/pypi/transformers:transformers",
                "fbsource//third-party/pypi/typing-extensions:typing-extensions",
            ] if test_file == "modules/test_moe.py" else []) + ([
                "//executorch/examples/models/llama:custom_kv_cache",
                "//executorch/examples/models/llama:transformer_modules",
                "fbsource//third-party/pypi/ethos-u-vela:ethos-u-vela",
            ] if test_file == "quantizer/test_sdpa_quantization.py" else []) + ([
                "fbsource//third-party/pypi/ethos-u-vela:ethos-u-vela",
                "fbsource//third-party/pypi/packaging:packaging",
            ] if test_file == "misc/test_version_xfail.py" else []) + ([
                "//executorch/backends/arm/scripts:aot_arm_compiler_backend",
            ] if test_file == "misc/test_aot_arm_compiler_security.py" else []) + ([
                "//executorch/exir:schema",
                "//executorch/exir/_serialize:lib",
            ] if test_file == "misc/test_diff_pte.py" else []) + ([
                "//executorch/backends/arm/_passes:passes",
            ] if test_file == "passes/test_integer_bounds.py" else []) + ([
                "//executorch/backends/transforms:fuse_identical_input_transforms_pass",
                "//executorch/backends/transforms:utils",
            ] if test_file == "passes/test_propagate_permutes_views_pass.py" else []) + ([
                "//executorch/backends/transforms:exported_program_graph_pass",
            ] if test_file in [
                "passes/test_arm_pass_manager_errors.py",
                "passes/test_fold_scalar_mul_into_conv_pass.py",
            ] else []),
        )

    runtime.cxx_test(
        name = "vela_external_blocks_test",
        srcs = ["vela_external_blocks_test.cpp"],
        deps = [
            "//executorch/backends/arm/runtime:vela_bin_stream",
            "//executorch/runtime/core:core",
            "//executorch/runtime/core:named_data_map",
            "//executorch/runtime/platform:platform",
        ],
    )

    if not runtime.is_oss and _ENABLE_VGF:
        runtime.cxx_test(
            name = "vgf_validation_test",
            srcs = ["vgf_validation_test.cpp"],
            deps = [
                "//executorch/backends/arm/runtime:vgf_backend",
                "//executorch/runtime/platform:platform",
                "fbsource//third-party/pypi/ai-ml-sdk-vgf-library/0.11.0:vgf",
            ],
        )

    if not runtime.is_oss and _ENABLE_VGF:
        runtime.cxx_test(
            name = "vgf_process_validation_test",
            srcs = ["vgf_process_validation_test.cpp"],
            compiler_flags = [
                "-DUSE_VULKAN_WRAPPER",
                "-DUSE_VULKAN_VOLK",
            ],
            deps = [
                "//executorch/backends/arm/runtime:vgf_backend",
                "//executorch/runtime/platform:platform",
                "fbsource//third-party/pypi/ai-ml-sdk-vgf-library/0.11.0:vgf",
                "fbsource//third-party/vulkan-headers-1.4.343/v1.4.343/src:volk_arm",
                "fbsource//third-party/vulkan-headers-1.4.343/v1.4.343/src:vulkan-headers",
            ],
        )

    if not runtime.is_oss and _ENABLE_VGF:
        runtime.cxx_test(
            name = "vgf_neural_statistics_test",
            srcs = ["//executorch/backends/arm/runtime:vgf_neural_statistics_test.cpp"],
            compiler_flags = [
                "-DUSE_VULKAN_WRAPPER",
                "-DUSE_VULKAN_VOLK",
            ],
            deps = [
                "//executorch/backends/arm/runtime:vgf_backend",
                "//executorch/runtime/core:core",
                "fbsource//third-party/pypi/ai-ml-sdk-vgf-library/0.11.0:vgf",
                "fbsource//third-party/vulkan-headers-1.4.343/v1.4.343/src:volk_arm",
                "fbsource//third-party/vulkan-headers-1.4.343/v1.4.343/src:vulkan-headers",
            ],
        )

    if not runtime.is_oss and _ENABLE_VGF:
        runtime.cxx_test(
            name = "vgf_shape_utils_test",
            srcs = ["//executorch/backends/arm/runtime:vgf_shape_utils_test.cpp"],
            deps = [
                "//executorch/backends/arm/runtime:vgf_backend",
            ],
        )

    if not runtime.is_oss and _ENABLE_VGF:
        runtime.cxx_test(
            name = "vgf_vulkan_features_test",
            srcs = ["//executorch/backends/arm/runtime:vgf_vulkan_features_test.cpp"],
            compiler_flags = [
                "-DUSE_VULKAN_WRAPPER",
                "-DUSE_VULKAN_VOLK",
            ],
            deps = [
                "//executorch/backends/arm/runtime:vgf_backend",
                "fbsource//third-party/vulkan-headers-1.4.343/v1.4.343/src:volk_arm",
                "fbsource//third-party/vulkan-headers-1.4.343/v1.4.343/src:vulkan-headers",
            ],
        )

    if not runtime.is_oss and _ENABLE_VGF:
        runtime.cxx_test(
            name = "vgf_zero_copy_test",
            srcs = ["//executorch/backends/arm/runtime:vgf_zero_copy_test.cpp"],
            compiler_flags = [
                "-DUSE_VULKAN_WRAPPER",
                "-DUSE_VULKAN_VOLK",
            ],
            preprocessor_flags = _vgf_zero_copy_test_flags(),
            deps = [
                "//executorch/backends/arm/runtime:vgf_backend",
                "fbsource//third-party/vulkan-headers-1.4.343/v1.4.343/src:volk_arm",
                "fbsource//third-party/vulkan-headers-1.4.343/v1.4.343/src:vulkan-headers",
            ],
        )
