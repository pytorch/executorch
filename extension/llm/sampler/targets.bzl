load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "get_aten_mode_options", "runtime")

def define_common_targets():
    for aten in get_aten_mode_options():
        aten_suffix = "_aten" if aten else ""

        runtime.cxx_library(
            name = "sampler" + aten_suffix,
            exported_headers = [
                "logit_processor.h",
                "sampler.h",
                "util.h",
            ],
            preprocessor_flags = [
                "-DUSE_ATEN_LIB",
            ] if aten else [],
            srcs = [
                "sampler.cpp",
            ],
            visibility = ["PUBLIC"],
            external_deps = [
                "libtorch",
            ] if aten else [],
            exported_deps = [
                "//executorch/runtime/core/exec_aten:lib" + aten_suffix,
                "//executorch/runtime/core/exec_aten/util:scalar_type_util" + aten_suffix,
                "//executorch/runtime/platform:compiler",
            ],
        )
