load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "runtime")
load("@fbsource//xplat/executorch/codegen:codegen.bzl", "copy_files", "get_portable_lib_deps")

def define_common_targets():
    runtime.cxx_test(
        name = "broadcast_test",
        srcs = ["broadcast_test.cpp"],
        deps = [
            "//executorch/runtime/core/exec_aten:lib",
            "//executorch/runtime/core/exec_aten/testing_util:tensor_util",
            "//executorch/runtime/core:evalue",
            "//executorch/kernels/portable/cpu/util:broadcast_util",
        ],
    )

    runtime.cxx_test(
        name = "broadcast_indexes_range_test",
        srcs = ["broadcast_indexes_range_test.cpp"],
        deps = [
            "//executorch/kernels/portable/cpu/util:broadcast_util",
            "//executorch/kernels/portable/cpu/util:broadcast_indexes_range",
            "//executorch/runtime/core/exec_aten:lib",
            "//executorch/runtime/core/exec_aten/testing_util:tensor_util",
        ],
    )

    runtime.cxx_test(
        name = "reduce_test",
        srcs = ["reduce_test.cpp"],
        deps = [
            "//executorch/runtime/core/exec_aten:lib",
            "//executorch/runtime/core/exec_aten/testing_util:tensor_util",
            "//executorch/kernels/portable/cpu/util:reduce_util",
        ],
    )

    # this test requires ET_USE_PYTORCH_HEADERS, which doesn't work in OSS Buck.
    if not runtime.is_oss:
        runtime.cxx_test(
            name = "vectorized_math_test",
            srcs = ["vectorized_math_test.cpp"],
            deps = [
                "//executorch/kernels/portable/cpu/util:vectorized_math",
                "//executorch/runtime/core/portable_type/c10/c10:aten_headers_for_executorch",
            ],
        )

    dtype_selection_kernels = ["op_add.cpp", "op_cat.cpp", "op_eq.cpp", "op_flip.cpp", "op_mm.cpp"]
    copy_files(
        "dtype_selection_kernels",
        "//executorch/kernels/portable/cpu:portable_source_files",
        dtype_selection_kernels,
    )

    # The headers a dtype selective build of the portable kernels gets for
    # the test selection, generated the same way.
    aten_src_path = runtime.external_dep_location("aten-src-path")
    runtime.genrule(
        name = "dtype_selection_headers",
        srcs = ["dtype_selection/selected_operators.yaml"],
        cmd = " && ".join([
            "$(exe //executorch/codegen/tools:gen_selected_op_variants) " +
            "--yaml_file_path $SRCS --output_dir $OUT",
            "$(exe //executorch/codegen:gen) " +
            "--source-path=$(location //executorch/codegen:templates) " +
            "--tags-path $(location {})/aten/src/ATen/native/tags.yaml ".format(aten_src_path) +
            "--aten_yaml_path $(location {})/aten/src/ATen/native/native_functions.yaml ".format(aten_src_path) +
            "--scalar_type_header $(location //executorch/runtime/core/portable_type:scalar_type.h) " +
            "--functions_yaml_path=$(location //executorch/kernels/portable:functions.yaml) " +
            "--op_selection_yaml_path=$SRCS --install_dir=$OUT",
        ]),
        outs = {
            "selected_dtype_calls.h": ["selected_dtype_calls.h"],
            "selected_op_variants.h": ["selected_op_variants.h"],
        },
        default_outs = ["."],
    )

    runtime.cxx_library(
        name = "dtype_selection_fixture",
        exported_headers = {
            "selected_dtype_calls.h": ":dtype_selection_headers[selected_dtype_calls.h]",
            "selected_op_variants.h": ":dtype_selection_headers[selected_op_variants.h]",
        },
        header_namespace = "",
    )

    runtime.cxx_test(
        name = "dtype_selection_test",
        srcs = ["dtype_selection_test.cpp"] + [
            ":dtype_selection_kernels[{}]".format(src)
            for src in dtype_selection_kernels
        ],
        preprocessor_flags = [
            "-DEXECUTORCH_SELECTIVE_BUILD_DTYPE",
            "-DEXECUTORCH_SELECTIVE_BUILD_DTYPE_V2",
        ],
        compiler_flags = select({
            "DEFAULT": ["-Wno-missing-prototypes"],
            # GCC's C++ frontend rejects this C-only flag under -Werror.
            "ovr_config//compiler:gcc": [],
        }) if not runtime.is_oss else ["-Wno-missing-prototypes"],
        deps = get_portable_lib_deps() + [
            ":dtype_selection_fixture",
            "//executorch/runtime/core/exec_aten/testing_util:tensor_util",
            "//executorch/runtime/kernel:dtype_selection",
        ],
    )
