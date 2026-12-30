load("@fbsource//xplat/executorch/backends/vulkan/test:compute_api_tests.bzl", "vulkan_lavapipe_test")
load("@fbsource//tools/build_defs:platform_defs.bzl", "ANDROID")
load("@fbcode_macros//build_defs:python_unittest.bzl", "python_unittest")
load("@fbsource//xplat/caffe2:pt_defs.bzl", "get_pt_ops_deps")
load("@fbsource//xplat/caffe2:pt_ops.bzl", "pt_operator_library")
load("@fbsource//xplat/executorch/backends/xnnpack/third-party:third_party_libs.bzl", "third_party_dep")
load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "runtime")
load(
    "@fbsource//xplat/executorch/backends/vulkan:targets.bzl",
    "get_platforms",
)

def define_generator_test_targets(is_fbcode = False):
    if is_fbcode:
        python_unittest(
            name = "test_generator",
            srcs = ["test_generator.py"],
            deps = ["fbsource//xplat/executorch/backends/vulkan/test/op_tests:generate_op_correctness_tests_lib"],
        )

def define_test_targets(test_name, extra_deps = [], src_file = None, is_fbcode = False):
    deps_list = [
        "//third-party/googletest:gtest_main",
        "//executorch/backends/vulkan:vulkan_graph_runtime",
        runtime.external_dep_location("libtorch"),
    ] + extra_deps

    src_file_str = src_file if src_file else "{}.cpp".format(test_name)

    runtime.cxx_binary(
        name = "{}_bin".format(test_name),
        srcs = [
            src_file_str,
        ],
        compiler_flags = [
            "-Wno-unused-variable",
        ],
        platforms = get_platforms(),
        define_static_target = False,
        deps = deps_list,
    )

    runtime.cxx_test(
        name = test_name,
        srcs = [
            src_file_str,
        ],
        contacts = ["oncall+ai_infra_mobile_platform@xmail.facebook.com"],
        fbandroid_additional_loaded_sonames = [
            "torch-code-gen",
            "vulkan_graph_runtime",
            "vulkan_graph_runtime_shaderlib",
        ],
        platforms = [ANDROID],
        use_instrumentation_test = True,
        deps = deps_list,
    )


def define_common_targets(is_fbcode = False):
    runtime.python_library(
        name = "generate_op_correctness_tests_lib",
        srcs = native.glob(["utils/*.py"]) + [
            "generate_op_correctness_tests.py",
            "cases.py",
        ],
        base_module = "executorch.backends.vulkan.test.op_tests",
        deps = [
            "fbsource//third-party/pypi/expecttest:expecttest",
        ],
        external_deps = ["torchgen"],
    )

    if is_fbcode:
        vulkan_lavapipe_test(
            name = "cat_test",
            srcs = ["cat_test.cpp"],
        )
        return

    runtime.python_library(
        name = "generate_op_benchmarks_lib",
        srcs = native.glob(["utils/*.py"]) + [
            "generate_op_benchmarks.py",
            "cases.py",
        ],
        base_module = "executorch.backends.vulkan.test.op_tests",
        deps = [
            "fbsource//third-party/pypi/expecttest:expecttest",
        ],
        external_deps = ["torchgen"],
    )

    runtime.python_binary(
        name = "generate_op_correctness_tests",
        main_module = "executorch.backends.vulkan.test.op_tests.generate_op_correctness_tests",
        deps = [
            ":generate_op_correctness_tests_lib",
        ],
    )

    runtime.python_binary(
        name = "generate_op_benchmarks",
        main_module = "executorch.backends.vulkan.test.op_tests.generate_op_benchmarks",
        deps = [
            ":generate_op_benchmarks_lib",
        ],
    )

    aten_src_path = runtime.external_dep_location("aten-src-path")
    genrule_cmd = [
        "$(exe :generate_op_correctness_tests)",
        "--tags-path $(location {})/aten/src/ATen/native/tags.yaml".format(aten_src_path),
        "--aten-yaml-path $(location {})/aten/src/ATen/native/native_functions.yaml".format(aten_src_path),
        "-o $OUT",
    ]

    runtime.genrule(
        name = "generated_op_correctness_tests_cpp",
        outs = {
            "op_tests.cpp": ["op_tests.cpp"],
        },
        cmd = " ".join(genrule_cmd),
        default_outs = ["."],
    )

    benchmarks_genrule_cmd = [
        "$(exe :generate_op_benchmarks)",
        "--tags-path $(location {})/aten/src/ATen/native/tags.yaml".format(aten_src_path),
        "--aten-yaml-path $(location {})/aten/src/ATen/native/native_functions.yaml".format(aten_src_path),
        "-o $OUT",
    ]

    runtime.genrule(
        name = "generated_op_benchmarks_cpp",
        outs = {
            "op_benchmarks.cpp": ["op_benchmarks.cpp"],
        },
        cmd = " ".join(benchmarks_genrule_cmd),
        default_outs = ["."],
    )

    runtime.cxx_binary(
        name = "compute_graph_op_benchmarks_bin",
        srcs = [
            ":generated_op_benchmarks_cpp[op_benchmarks.cpp]",
        ],
        compiler_flags = [
            "-Wno-unused-variable",
        ],
        define_static_target = False,
        deps = [
            "//third-party/benchmark:benchmark",
            "//executorch/backends/vulkan:vulkan_graph_runtime",
            runtime.external_dep_location("libtorch"),
        ],
        platforms = get_platforms(),
    )

    runtime.cxx_library(
        name = "test_utils",
        srcs = [
            "test_utils.cpp",
        ],
        headers = [
            "test_utils.h",
        ],
        exported_headers = [
            "test_utils.h",
        ],
        deps = [
            "//executorch/backends/vulkan:vulkan_graph_runtime",
            "//executorch/runtime/core/exec_aten:lib",
            runtime.external_dep_location("libtorch"),
        ],
        visibility = ["PUBLIC"],
    )

    define_test_targets(
        "compute_graph_op_tests",
        src_file=":generated_op_correctness_tests_cpp[op_tests.cpp]"
    )

    define_test_targets("cat_test")

    runtime.cxx_binary(
        name = "sdpa_bench",
        srcs = ["sdpa_bench.cpp"],
        platforms = get_platforms(),
        define_static_target = False,
        deps = [
            "//executorch/backends/vulkan:vulkan_graph_runtime",
            "//executorch/runtime/core/exec_aten:lib",
            "//executorch/runtime/platform:platform",
        ],
    )
    define_test_targets(
        "sdpa_cache_update_test",
        extra_deps = [
            "//executorch/runtime/core/exec_aten:lib",
            "//executorch/runtime/platform:platform",
        ],
    )
    define_test_targets(
        "sdpa_av_test",
        extra_deps = [
            "//executorch/runtime/core/exec_aten:lib",
            "//executorch/runtime/platform:platform",
        ],
    )
    define_test_targets(
        "sdpa_test",
        extra_deps = [
            ":test_utils",
            "//executorch/extension/llm/custom_ops:custom_ops_aot_lib",
            "//executorch/extension/tensor:tensor",
        ]
    )
    define_test_targets(
        "quantized_linear_test",
        extra_deps = [
            ":test_utils",
        ]
    )
    define_test_targets(
        "adamw_step_test",
        extra_deps = [
            ":test_utils",
        ]
    )
    define_test_targets(
        "linear_dW_test",
        extra_deps = [
            ":test_utils",
        ]
    )
    define_test_targets(
        "fused_ce_test",
        extra_deps = [
            ":test_utils",
        ]
    )
    define_test_targets(
        "quantized_linear_backward_test",
        extra_deps = [
            ":test_utils",
        ]
    )
    define_test_targets(
        "q4gsw_requant_test",
        extra_deps = [
            ":test_utils",
        ]
    )
    define_test_targets(
        "rms_norm_test",
        extra_deps = [
            "//executorch/runtime/core/exec_aten/testing_util:tensor_util",
        ]
    )
    define_test_targets(
        "rotary_embedding_test",
        extra_deps = [
            ":test_utils",
        ]
    )
    define_test_targets(
        "conv2d_gemm_dynamic_test",
        extra_deps = [
            "//executorch/runtime/core/exec_aten/testing_util:tensor_util",
            third_party_dep("XNNPACK"),
        ]
    )
