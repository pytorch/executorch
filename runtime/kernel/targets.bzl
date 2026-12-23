load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "get_aten_mode_options", "runtime")

def _operator_registry_preprocessor_flags():
    max_kernel_num = native.read_config("executorch", "max_kernel_num", None)
    if max_kernel_num != None:
        return select({
            "DEFAULT": ["-DMAX_KERNEL_NUM=" + max_kernel_num],
            "ovr_config//build_mode/constraints:arvr_is_host_or_target_platform[arvr_is_host_platform]": []
        })
    elif not runtime.is_oss:
        return select({
            "DEFAULT": [],
            "fbsource//xplat/executorch/tools/buck/constraints:executorch-max-kernel-num-256": ["-DMAX_KERNEL_NUM=256"],
            "fbsource//xplat/executorch/tools/buck/constraints:executorch-max-kernel-num-128": ["-DMAX_KERNEL_NUM=128"],
            "fbsource//xplat/executorch/tools/buck/constraints:executorch-max-kernel-num-64": ["-DMAX_KERNEL_NUM=64"],
        })
    else:
        return []

def define_common_targets():
    """Defines targets that should be shared between fbcode and xplat.

    The directory containing this targets.bzl file should also contain both
    TARGETS and BUCK files that call this function.
    """

    runtime.cxx_library(
        name = "operator_registry_MAX_NUM_KERNELS_TEST_ONLY",
        srcs = ["operator_registry.cpp"],
        exported_headers = ["operator_registry.h"],
        visibility = ["PUBLIC"],
        exported_deps = [
            "//executorch/runtime/core:core",
            "//executorch/runtime/core:evalue",
        ],
        preprocessor_flags = ["-DMAX_KERNEL_NUM=1"],
    )

    runtime.cxx_library(
        name = "thread_parallel_interface",
        exported_headers = ["thread_parallel_interface.h"],
        exported_deps = [
            "//executorch/runtime/core:core",
            "//executorch/runtime/core/portable_type/c10/c10:c10",
            "//executorch/runtime/platform:platform",
        ],
        # Don't depend on this target, depend on //executorch/extension/threadpool:threadpool.
        visibility = [
            "//executorch/extension/threadpool/...",
        ],
    )

    runtime.cxx_library(
        name = "dtype_dispatch",
        exported_headers = ["dtype_dispatch.h", "dtype_group.h", "dtype_mask.h"],
        visibility = ["PUBLIC"],
        exported_deps = [":kernel_includes"],
    )

    runtime.cxx_library(
        name = "dtype_selection",
        exported_headers = ["dtype_selection.h"],
        visibility = ["PUBLIC"],
        exported_deps = [":dtype_dispatch"],
    )

    for aten_mode in get_aten_mode_options():
        aten_suffix = "_aten" if aten_mode else ""

        runtime.cxx_library(
            name = "operator_registry" + aten_suffix,
            srcs = ["operator_registry.cpp"],
            exported_headers = ["operator_registry.h"],
            visibility = ["PUBLIC"],
            exported_deps = [
                "//executorch/runtime/core:core",
                "//executorch/runtime/core:evalue" + aten_suffix,
            ],
            preprocessor_flags = _operator_registry_preprocessor_flags(),
        )

        # The same registry, linked whole. A shared library that must keep its own registry
        # depends on the `_static` flavor of this target: a lazily linked registry object is
        # dropped when another shared library on the link line already defines its symbols.
        runtime.cxx_library(
            name = "operator_registry_link_whole" + aten_suffix,
            srcs = ["operator_registry.cpp"],
            visibility = ["PUBLIC"],
            exported_deps = [
                "//executorch/runtime/kernel:operator_registry" + aten_suffix,
            ],
            preprocessor_flags = _operator_registry_preprocessor_flags(),
            # @lint-ignore BUCKLINT link_whole
            link_whole = True,
        )

        runtime.cxx_library(
            name = "kernel_runtime_context" + aten_suffix,
            exported_headers = [
                "kernel_runtime_context.h",
            ],
            visibility = ["PUBLIC"],
            exported_deps = [
                "//executorch/runtime/core:core",
                "//executorch/runtime/platform:platform",
                "//executorch/runtime/core:memory_allocator",
                "//executorch/runtime/core:event_tracer" + aten_suffix,
                # TODO(T147221312): This will eventually depend on exec_aten
                # once KernelRuntimeContext support tensor resizing, which is
                # why this target supports aten mode.
            ],
        )

        runtime.cxx_library(
            name = "kernel_includes" + aten_suffix,
            exported_headers = [
                "kernel_includes.h",
            ],
            visibility = ["PUBLIC"],
            exported_deps = [
                ":kernel_runtime_context" + aten_suffix,
                "//executorch/runtime/core/exec_aten:lib" + aten_suffix,
                "//executorch/runtime/core/exec_aten/util:scalar_type_util" + aten_suffix,
                "//executorch/runtime/core/exec_aten/util:tensor_util" + aten_suffix,
            ],
        )
