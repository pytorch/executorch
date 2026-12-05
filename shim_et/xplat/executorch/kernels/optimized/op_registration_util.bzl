# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under both the MIT license found in the
# LICENSE-MIT file in the root directory of this source tree and the Apache
# License, Version 2.0 found in the LICENSE-APACHE file in the root directory
# of this source tree.

load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "runtime")
load("@fbsource//xplat/executorch/build:selects.bzl", "selects")
load(
    "@fbsource//xplat/executorch/kernels/optimized:lib_defs.bzl",
    "get_vec_deps",
    "get_vec_preprocessor_flags",
)
load(
    "@fbsource//xplat/executorch/kernels/portable:op_registration_util.bzl",
    "get_compiler_optimization_flags",
)

def op_target(name, deps = [], compiler_flags = []):
    """Registers an optimized implementation for an operator overload group.

    An operator overload group is a set of operator overloads with a common
    operator name. That common operator name should be the base name of this
    target.

    E.g., the "add" operator overload group, named "op_add" in this target,
    might implement:
    - add.Tensor
    - add_.Tensor
    - add.out
    - add.Scalar

    If an op target would like to share a header/sources with a different op
    target (e.g., helpers/utilities), it should declare a separate cxx_library
    and add it as a dep.

    Args:
        name: The name of the operator overload group; e.g.,
            "op_add". This directory must contain a source file named
            "<name>.cpp"; e.g., "op_add.cpp".
        deps: Optional extra deps to add to the cxx_library(). Note:
            - op targets may not depend on other op targets, to keep the
              dependencies manageable. If two op targets would like to share
              code, define a separate runtime.cxx_library that they both depend
              on.
        compiler_flags: Optional compiler flags to add to the cxx_library().
    """

    # Note that this doesn't actually define the target, but helps register
    # it in a table that's used to define the target.
    return {
        "compiler_flags": compiler_flags,
        "deps": deps,
        "name": name,
    }

def _enforce_deps(deps, name):
    """Fails if any of the deps are not allowed.

    Args:
        deps: A list of build target strings.
        name: The name of the target; e.g., "op_add"
    """
    for dep in deps:
        if dep.startswith(":op_"):
            # op targets may not depend on other op targets, to keep the
            # dependencies manageable. If two op targets would like to share
            # code, define a separate runtime.cxx_library that they both depend
            # on.
            fail("op_target {} may not depend on other op_target {}".format(
                name,
                dep,
            ))

def define_op_library(name, compiler_flags, deps):
    """Defines a cxx_library target for the named operator overload group.

    Args:
        name: The name of the target; e.g., "op_add"
        deps: List of deps for the target.
    """
    selects.apply(obj = deps, function = native.partial(_enforce_deps, name = name))

    augmented_deps = deps + [
        "//executorch/kernels/optimized:libvec",
        "//executorch/kernels/optimized:libutils",
    ]

    runtime.cxx_library(
        name = "{}".format(name),
        srcs = [
            "{}.cpp".format(name),
        ],
        visibility = ["PUBLIC"],
        compiler_flags = (select({
            # kernels often have helpers with no prototypes just disabling the warning here as the headers
            # are codegend and linked in later
            # GCC's C++ frontend rejects this C-only flag under -Werror. Nested
            # under DEFAULT so the windows (OS) and gcc keys can't both match.
            "DEFAULT": select({
                "DEFAULT": [
                    "-Wno-missing-prototypes",
                    # pragma unroll fails with -Os, don't need to warn us and
                    # fail Werror builds; see https://godbolt.org/z/zvf85vTsr
                    "-Wno-pass-failed",
                ],
                "ovr_config//compiler:gcc": [
                    "-Wno-pass-failed",
                ],
            }),
            # The vendored ATen vec headers trip several -Werror warnings on
            # the Windows (clang) host, so disable warnings-as-errors there.
            "ovr_config//os:windows": select({
                "DEFAULT": [
                    "-Wno-missing-prototypes",
                    "-Wno-pass-failed",
                    "-Wno-error",
                ],
                # MSVC cl.exe rejects the gcc-style flags above.
                "ovr_config//compiler:msvc": [],
            }),
        }) if not runtime.is_oss else [
            "-Wno-missing-prototypes",
            "-Wno-pass-failed",
        ]) + compiler_flags + get_compiler_optimization_flags(),
        # sleef needs to be added as a direct dependency of the operator target when building for Android,
        # or a linker error may occur. Not sure why this happens; it seems that fbandroid_platform_deps of
        # dependencies are not transitive
        deps = [
            "//executorch/runtime/kernel:kernel_includes",
        ] + augmented_deps + get_vec_deps() + select({
            "DEFAULT": [],
            "ovr_config//os:android-arm64": [
                "fbsource//third-party/sleef:sleef",
            ],
        }),
        preprocessor_flags = get_vec_preprocessor_flags(),
        # link_whole is necessary because the operators register themselves
        # via static initializers that run at program startup.
        # @lint-ignore BUCKLINT link_whole
        link_whole = True,
    )

def define_op_target(name, compiler_flags, deps):
    """Possibly defines cxx_library targets for the named operator group.

    Args:
        name: The base name of the target; e.g., "op_add"
        deps: List of deps for the targets.
    """

    # When building in ATen mode, ATen-compatible (non-custom) operators will
    # use the implementations provided by ATen, so we should not build the
    # versions defined here.
    define_op_library(
        name = name,
        compiler_flags = compiler_flags,
        deps = deps,
    )

OPTIMIZED_ATEN_OPS = (
    op_target(
        name = "op_add",
        deps = [
            ":binary_ops",
            ":add_sub_impl",
            "//executorch/kernels/portable/cpu:scalar_utils",
            "//executorch/kernels/portable/cpu/util:broadcast_util",
            "//executorch/kernels/portable/cpu/util:dtype_util",
            "//executorch/kernels/portable/cpu/util:elementwise_util",
            "//executorch/kernels/portable/cpu/util:kernel_ops_util",
            "//executorch/runtime/core/portable_type/c10/c10:aten_headers_for_executorch",
        ],
    ),
    op_target(
        name = "op_bmm",
        deps = [
            "//executorch/kernels/optimized:libblas",
            "//executorch/kernels/portable/cpu/util:matmul_ops_util",
        ],
    ),
    op_target(
        name = "op_div",
        # A bug in instruction selection in clang 19 for android seems to trigger some
        # terrible, multiple hour, backend generation when building for asan with thinlto.
        # generally maybe a good idea to just make this fully optimized anyway, but -O2
        # is not sufficient to avoid it.
        compiler_flags = [] if runtime.is_oss else select({
            "DEFAULT": [],
            "ovr_config//os:android": select({
                "DEFAULT": [],
                "ovr_config//toolchain/clang/constraints:17": ["-O3"],
                "ovr_config//toolchain/clang/constraints:19": ["-O3"],
            }),
        }),
        deps = [
            ":binary_ops",
            "//executorch/kernels/portable/cpu:scalar_utils",
            "//executorch/kernels/portable/cpu/util:broadcast_util",
            "//executorch/kernels/portable/cpu/util:dtype_util",
            "//executorch/kernels/portable/cpu/util:elementwise_util",
            "//executorch/runtime/core/portable_type/c10/c10:aten_headers_for_executorch",
        ],
    ),
    op_target(
        name = "op_elu",
        deps = [
            "//executorch/extension/threadpool:threadpool",
            "//executorch/kernels/portable/cpu:scalar_utils",
            "//executorch/runtime/core/portable_type/c10/c10:aten_headers_for_executorch",
        ],
    ),
    op_target(
        name = "op_embedding_bag",
        deps = [
            "//executorch/extension/threadpool:threadpool",
            "//executorch/kernels/portable/cpu:op_embedding_bag",
            "//executorch/kernels/portable/cpu/util:embedding_bag_util",
            "//executorch/runtime/core/portable_type/c10/c10:aten_headers_for_executorch",
        ],
    ),
    op_target(
        name = "op_exp",
        deps = [
            "//executorch/runtime/core/portable_type/c10/c10:aten_headers_for_executorch",
        ],
    ),
    op_target(
        name = "op_fft_c2r",
        compiler_flags = [] if runtime.is_oss else [
            "-Wno-global-constructors",
            "-Wno-shadow",
        ],
        deps = [":fft_utils"],
    ),
    op_target(
        name = "op_fft_r2c",
        compiler_flags = [] if runtime.is_oss else [
            "-Wno-global-constructors",
            "-Wno-shadow",
        ],
        deps = [":fft_utils"],
    ),
    op_target(
        name = "op_gelu",
        deps = [
            "//executorch/kernels/portable/cpu/util:activation_ops_util",
            "//executorch/runtime/core/portable_type/c10/c10:aten_headers_for_executorch",
        ],
    ),
    op_target(
        name = "op_grid_sampler_2d",
        deps = [
            "//executorch/kernels/portable/cpu:op_grid_sampler_2d",
            "//executorch/kernels/portable/cpu/util:grid_sampler_2d_util",
            # Hardware fp16 path lives in a separate translation unit so the
            # ARMv8.2-a+fp16 compile flag can be scoped locally. A runtime
            # cpuinfo_has_arm_neon_fp16() check in op_grid_sampler_2d.cpp
            # picks between it and the software-convert fp16 path. Named
            # without the "op_" prefix so _enforce_deps doesn't reject it
            # as an op_target-to-op_target edge.
            ":grid_sampler_2d_fp16_hw_impl",
            "fbsource//third-party/cpuinfo:cpuinfo",
            "//executorch/runtime/core/portable_type/c10/c10:aten_headers_for_executorch",
        ],
    ),
    op_target(
        name = "op_le",
        deps = [
            ":binary_ops",
            "//executorch/kernels/portable/cpu:scalar_utils",
            "//executorch/kernels/portable/cpu/util:broadcast_util",
            "//executorch/kernels/portable/cpu/pattern:comparison_op",
            "//executorch/kernels/portable/cpu/util:elementwise_util",
            "//executorch/runtime/core/portable_type/c10/c10:aten_headers_for_executorch",
        ],
    ),
    op_target(
        name = "op_linear",
        deps = [
            "//executorch/kernels/optimized:libblas",
            "//executorch/kernels/portable/cpu/util:matmul_ops_util",
        ],
    ),
    op_target(
        name = "op_log_softmax",
        deps = [
            "//executorch/extension/threadpool:threadpool",
            "//executorch/kernels/portable/cpu/util:activation_ops_util",
            "//executorch/runtime/core/portable_type/c10/c10:aten_headers_for_executorch",
        ],
    ),
    op_target(
        name = "op_mm",
        deps = [
            "//executorch/kernels/optimized:libblas",
            "//executorch/kernels/portable/cpu/util:matmul_ops_util",
        ],
    ),
    op_target(
        name = "op_mul",
        deps = [
            ":binary_ops",
            "//executorch/kernels/portable/cpu:scalar_utils",
            "//executorch/kernels/portable/cpu/util:broadcast_util",
            "//executorch/kernels/portable/cpu/util:dtype_util",
            "//executorch/kernels/portable/cpu/util:elementwise_util",
            "//executorch/runtime/core/exec_aten/util:tensor_util",
            "//executorch/runtime/core/portable_type/c10/c10:aten_headers_for_executorch",
        ],
    ),
    op_target(
        name = "op_native_layer_norm",
        deps = [
            ":moments_utils",
            "//executorch/extension/threadpool:threadpool",
            "//executorch/kernels/portable/cpu/util:normalization_ops_util",
            "//executorch/runtime/core/portable_type/c10/c10:aten_headers_for_executorch",
        ],
    ),
    op_target(
        name = "op_sort",
        deps = ["//executorch/kernels/portable/cpu/util:sort_util"],
    ),
    op_target(
        name = "op_sub",
        deps = [
            ":binary_ops",
            ":add_sub_impl",
            "//executorch/kernels/portable/cpu:scalar_utils",
            "//executorch/kernels/portable/cpu/util:broadcast_util",
            "//executorch/kernels/portable/cpu/util:dtype_util",
            "//executorch/kernels/portable/cpu/util:elementwise_util",
            "//executorch/runtime/core/portable_type/c10/c10:aten_headers_for_executorch",
        ],
    ),
    op_target(
        name = "op_sum",
        deps = [
            "//executorch/kernels/portable/cpu:op_sum",
            "//executorch/kernels/portable/cpu/util:reduce_util",
        ],
    ),
    op_target(
        name = "op_to_copy",
        deps = [
            "//executorch/extension/threadpool:threadpool",
            "//executorch/kernels/portable/cpu:op_to_copy",
            "//executorch/kernels/portable/cpu/util:copy_ops_util",
        ],
    ),
    op_target(
        name = "op_where",
        deps = [
            "//executorch/extension/threadpool:threadpool",
            "//executorch/kernels/portable/cpu/util:elementwise_util",
        ],
    ),
)

def optimized_source_list():
    """All the source file names from //executorch/kernels/optimized/cpu"""
    return [op["name"] + ".cpp" for op in OPTIMIZED_ATEN_OPS]
