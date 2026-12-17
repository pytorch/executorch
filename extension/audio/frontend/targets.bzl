load("@fbcode_macros//build_defs:python_binary.bzl", "python_binary")
load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "runtime")

def define_common_targets(is_fbcode = False):
    if not is_fbcode:
        return

    runtime.python_library(
        name = "whisper_log_mel_lib",
        srcs = ["whisper_log_mel.py"],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/xnnpack/partition:xnnpack_partitioner",
            "//executorch/exir:lib",
        ],
    )

    python_binary(
        name = "whisper_log_mel",
        main_module = "executorch.extension.audio.frontend.whisper_log_mel",
        deps = [
            ":whisper_log_mel_lib",
        ],
    )
