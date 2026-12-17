load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "runtime")

def define_common_targets():

    runtime.python_test(
        name = "test_io_layout",
        srcs = ["test_io_layout.py"],
        typing = True,
        preload_deps = ["//executorch/kernels/quantized:aot_lib"],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/transforms/fused_quant:passes",
            "//executorch/exir:lib",
            "//executorch/exir:pass_manager",
            "//executorch/exir/dialects:lib",
            "//executorch/export:lib",
            "//executorch/frontends/fused_quant:io_layout",
            "//executorch/frontends/fused_quant:quantizer",
            "//executorch/frontends/fused_quant:recipe",
            "//executorch/runtime:runtime",
        ],
    )

    runtime.python_test(
        name = "test_recipe",
        srcs = ["test_recipe.py"],
        preload_deps = ["//executorch/kernels/quantized:aot_lib"],
        deps = [
            "fbsource//third-party/pypi/parameterized:parameterized",
            "//caffe2:torch",
            "//executorch/backends/transforms/fused_quant:decompose_fused_quant",
            "//executorch/backends/transforms/fused_quant:passes",
            "//executorch/backends/transforms/fused_quant:to_channels_first",
            "//executorch/backends/transforms:permute_pass_utils",
            "//executorch/exir:_warnings",
            "//executorch/exir:lib",
            "//executorch/exir:pass_manager",
            "//executorch/export:lib",
            "//executorch/frontends/fused_quant:quantizer",
            "//executorch/frontends/fused_quant:recipe",
            "//executorch/runtime:runtime",
            "//pytorch/ao:torchao",
        ],
    )

    runtime.python_test(
        name = "test_quick_start",
        srcs = ["test_quick_start.py"],
        preload_deps = ["//executorch/kernels/quantized:aot_lib"],
        deps = [
            "//executorch/frontends/fused_quant:quick_start",
            "//executorch/runtime:runtime",
        ],
    )

    runtime.python_test(
        name = "test_quantizer",
        srcs = ["test_quantizer.py"],
        deps = [
            "fbsource//third-party/pypi/parameterized:parameterized",
            "//caffe2:torch",
            "//executorch/backends/test:program_builder",
            "//executorch/backends/transforms:permute_pass_utils",
            "//executorch/backends/transforms/fused_quant:graph_utils",
            "//executorch/exir/dialects/fused_quant:ops",
            "//executorch/frontends/fused_quant:quantizer",
            "//pytorch/ao:torchao",
        ],
    )

    runtime.python_test(
        name = "test_qspecs",
        srcs = ["test_qspecs.py"],
        deps = [
            "fbsource//third-party/pypi/parameterized:parameterized",
            "//caffe2:torch",
            "//executorch/frontends/fused_quant:quantizer",
            "//pytorch/ao:torchao",
        ],
    )

    runtime.python_test(
        name = "test_scheme",
        srcs = ["test_scheme.py"],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/transforms:permute_pass_utils",
            "//executorch/exir/dialects/fused_quant:ops",
            "//executorch/frontends/fused_quant:quantizer",
            "//pytorch/ao:torchao",
        ],
    )

    runtime.python_test(
        name = "test_colorer",
        srcs = ["test_colorer.py"],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/test:program_builder",
            "//executorch/backends/transforms/fused_quant:decompose_fused_quant",
            "//executorch/backends/transforms/fused_quant:to_channels_first",
            "//executorch/backends/transforms/fused_quant/test:test_helpers",
            "//executorch/exir:lib",
            "//executorch/exir/backend:partitioner",
            "//executorch/exir/dialects:lib",
            "//executorch/exir/dialects/edge:lib",
            "//executorch/exir/dialects/fused_quant:ops",
            "//executorch/frontends/fused_quant:colorer",
        ],
    )
