load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "runtime")

def define_common_targets():
    runtime.genrule(
        name = "compile_options_generated",
        srcs = ["serialization/compile_options_def.fbs"],
        outs = {"compile_options_def_generated.h": ["compile_options_def_generated.h"]},
        default_outs = ["compile_options_def_generated.h"],
        cmd = " ".join([
            "$(exe {})".format(runtime.external_dep_location("flatc")),
            "--cpp --cpp-std c++11 --scoped-enums",
            "-o ${OUT} ${SRCS}",
            "&& echo // @" + "generated >> ${OUT}/compile_options_def_generated.h",
        ]),
    )
    runtime.cxx_library(
        name = "schema",
        srcs = [],
        exported_headers = {
            "compile_options_def_generated.h": ":compile_options_generated[compile_options_def_generated.h]",
        },
        exported_external_deps = ["flatbuffers-api"],
        visibility = ["PUBLIC"],
    )
