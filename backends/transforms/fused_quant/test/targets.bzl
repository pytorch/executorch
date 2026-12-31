load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "runtime")

_VISIBILITY = ["PUBLIC"]

def define_common_targets():

    runtime.python_library(
        name = "test_helpers",
        srcs = ["helpers.py"],
        visibility = _VISIBILITY,
        deps = [
            "//caffe2:torch",
            "//executorch/backends/test:program_builder",
            "//executorch/exir:pass_base",
        ],
    )

    runtime.python_test(
        name = "test_pass_base",
        srcs = ["test_pass_base.py"],
        deps = [
            "fbsource//third-party/pypi/parameterized:parameterized",
            "//executorch/backends/transforms/fused_quant:pass_base",
            "//caffe2:torch",
            "//executorch/backends/test:program_builder",
            "//executorch/exir:pass_base",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_test(
        name = "test_decompose_fused_quant",
        srcs = ["test_decompose_fused_quant.py"],
        deps = [
            "//executorch/frontends/fused_quant:colorer",
            "//executorch/backends/transforms/fused_quant:decompose_fused_quant",
            "//executorch/exir/dialects/fused_quant:ops",
            ":test_helpers",
            "//caffe2:torch",
            "//executorch/backends/test:program_builder",
            "//executorch/backends/transforms:permute_pass_utils",
            "//executorch/backends/transforms:utils",
            "//executorch/exir:lib",
            "//executorch/exir/dialects:lib",
            "//executorch/exir/verification:verifier",
        ],
    )


    runtime.python_test(
        name = "test_tensor_constants",
        srcs = ["test_tensor_constants.py"],
        deps = [
            ":test_helpers",
            "fbsource//third-party/pypi/parameterized:parameterized",
            "//executorch/backends/transforms/fused_quant:tensor_constants",
            "//caffe2:torch",
        ],
    )

    runtime.python_test(
        name = "test_replace_shared_slope_prelu_with_leaky_relu",
        srcs = ["test_replace_shared_slope_prelu_with_leaky_relu.py"],
        deps = [
            ":test_helpers",
            "//executorch/exir/dialects/fused_quant:ops",
            "//executorch/backends/transforms/fused_quant:replace_shared_slope_prelu_with_leaky_relu",
            "//caffe2:torch",
            "//executorch/backends/test:program_builder",
            "//executorch/backends/transforms:permute_pass_utils",
            "//executorch/exir/dialects:lib",
            "fbsource//third-party/pypi/parameterized:parameterized",
        ],
    )

    runtime.python_test(
        name = "test_replace_sub_constant_with_add",
        srcs = ["test_replace_sub_constant_with_add.py"],
        deps = [
            ":test_helpers",
            "//executorch/exir/dialects/fused_quant:ops",
            "//executorch/backends/transforms/fused_quant:replace_sub_constant_with_add",
            "//caffe2:torch",
            "//executorch/backends/test:program_builder",
            "//executorch/backends/transforms:permute_pass_utils",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_test(
        name = "test_hoist_activations",
        srcs = ["test_hoist_activations.py"],
        deps = [
            "//executorch/backends/transforms/fused_quant:hoist_activations",
            "//executorch/exir/dialects/fused_quant:ops",
            ":test_helpers",
            "//caffe2:torch",
            "//executorch/backends/test:program_builder",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_test(
        name = "test_fuse_cascaded_upsample_nearest",
        srcs = ["test_fuse_cascaded_upsample_nearest.py"],
        deps = [
            "//executorch/exir/dialects/fused_quant:ops",
            ":test_helpers",
            "//executorch/backends/transforms/fused_quant:decompose_fused_quant",
            "//executorch/backends/transforms/fused_quant:fuse_cascaded_upsample_nearest",
            "//executorch/backends/transforms/fused_quant:to_channels_first",
            "//executorch/backends/transforms/fused_quant:to_channels_last",
            "//caffe2:torch",
            "//executorch/backends/test:program_builder",
            "//executorch/backends/transforms:permute_pass_utils",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_test(
        name = "test_remove_nop_upsample",
        srcs = ["test_remove_nop_upsample.py"],
        deps = [
            "//executorch/exir/dialects/fused_quant:ops",
            ":test_helpers",
            "//executorch/backends/transforms/fused_quant:remove_nop_upsample",
            "//caffe2:torch",
            "//executorch/backends/test:program_builder",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_test(
        name = "test_to_channels_last",
        srcs = ["test_to_channels_last.py"],
        deps = [
            "fbsource//third-party/pypi/parameterized:parameterized",
            "//executorch/exir/dialects/fused_quant:ops",
            ":test_helpers",
            "//executorch/frontends/fused_quant:colorer",
            "//executorch/backends/transforms/fused_quant:to_channels_last",
            "//caffe2:torch",
            "//executorch/backends/test:program_builder",
            "//executorch/backends/transforms:permute_pass_utils",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_test(
        name = "test_to_channels_first",
        srcs = ["test_to_channels_first.py"],
        deps = [
            "//executorch/exir/dialects/fused_quant:ops",
            ":test_helpers",
            "//executorch/frontends/fused_quant:colorer",
            "//executorch/backends/transforms/fused_quant:to_channels_first",
            "//caffe2:torch",
            "//executorch/backends/test:program_builder",
            "//executorch/backends/transforms:permute_pass_utils",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_test(
        name = "test_to_convolution",
        srcs = ["test_to_convolution.py"],
        deps = [
            "fbsource//third-party/pypi/parameterized:parameterized",
            "//executorch/exir/dialects/fused_quant:ops",
            ":test_helpers",
            "//executorch/backends/transforms/fused_quant:to_convolution",
            "//caffe2:torch",
            "//executorch/backends/test:program_builder",
            "//executorch/backends/transforms:permute_pass_utils",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_test(
        name = "test_fuse_add_into_linear",
        srcs = ["test_fuse_add_into_linear.py"],
        deps = [
            "fbsource//third-party/pypi/parameterized:parameterized",
            "//executorch/backends/transforms/fused_quant:fuse_add_into_linear",
            "//executorch/exir/dialects/fused_quant:ops",
            ":test_helpers",
            "//caffe2:torch",
            "//executorch/backends/test:program_builder",
            "//executorch/backends/transforms:permute_pass_utils",
            "//executorch/backends/transforms:utils",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_test(
        name = "test_fuse_mul_into_linear",
        srcs = ["test_fuse_mul_into_linear.py"],
        deps = [
            "fbsource//third-party/pypi/parameterized:parameterized",
            "//executorch/backends/transforms/fused_quant:fuse_mul_into_linear",
            "//executorch/exir/dialects/fused_quant:ops",
            ":test_helpers",
            "//caffe2:torch",
            "//executorch/backends/test:program_builder",
            "//executorch/backends/transforms:permute_pass_utils",
            "//executorch/backends/transforms:utils",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_test(
        name = "test_canonicalize_linear_input_rank",
        srcs = ["test_canonicalize_linear_input_rank.py"],
        deps = [
            "fbsource//third-party/pypi/parameterized:parameterized",
            "//executorch/backends/transforms/fused_quant:canonicalize_linear_input_rank",
            "//executorch/exir/dialects/fused_quant:ops",
            ":test_helpers",
            "//caffe2:torch",
            "//executorch/backends/test:program_builder",
            "//executorch/backends/transforms:permute_pass_utils",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_test(
        name = "test_split_linear_at_slices",
        srcs = ["test_split_linear_at_slices.py"],
        deps = [
            "//executorch/backends/transforms/fused_quant:constant_fold",
            "//executorch/exir/dialects/fused_quant:ops",
            "//executorch/backends/transforms/fused_quant:split_linear_at_slices",
            ":test_helpers",
            "//caffe2:torch",
            "//executorch/backends/test:program_builder",
            "//executorch/backends/transforms:permute_pass_utils",
            "//executorch/backends/transforms:utils",
            "//executorch/exir:pass_base",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_test(
        name = "test_replace_dequant_quant_with_requantize",
        srcs = ["test_replace_dequant_quant_with_requantize.py"],
        deps = [
            "//executorch/backends/transforms/fused_quant:graph_utils",
            "//executorch/exir/dialects/fused_quant:ops",
            "//executorch/backends/transforms/fused_quant:replace_dequant_quant_with_requantize",
            "//caffe2:torch",
            "//executorch/backends/test:program_builder",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_test(
        name = "test_quant_absorption",
        srcs = ["test_quant_absorption.py"],
        deps = [
            "//executorch/backends/transforms/fused_quant:graph_utils",
            "//executorch/exir/dialects/fused_quant:ops",
            "//executorch/backends/transforms/fused_quant:quant_absorption",
            ":test_helpers",
            "//caffe2:torch",
            "//executorch/backends/test:program_builder",
            "//executorch/backends/transforms:permute_pass_utils",
            "//executorch/backends/transforms:utils",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_test(
        name = "test_fold_scalar_mul",
        srcs = ["test_fold_scalar_mul.py"],
        deps = [
            ":test_helpers",
            "//executorch/exir/dialects/fused_quant:ops",
            "//executorch/backends/transforms/fused_quant:fold_scalar_mul",
            "//executorch/backends/transforms/fused_quant:quant_absorption",
            "//executorch/backends/transforms:utils",
            "//caffe2:torch",
            "//executorch/backends/test:program_builder",
            "//executorch/exir:lib",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_test(
        name = "test_sink_constant_cat",
        srcs = ["test_sink_constant_cat.py"],
        deps = [
            ":test_helpers",
            "//executorch/exir/dialects/fused_quant:ops",
            "//executorch/backends/transforms/fused_quant:sink_constant_cat",
            "//caffe2:torch",
            "//executorch/backends/test:program_builder",
            "//executorch/exir:lib",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_test(
        name = "test_prequantize_embedding",
        srcs = ["test_prequantize_embedding.py"],
        deps = [
            "//executorch/exir/dialects/fused_quant:ops",
            "//executorch/backends/transforms/fused_quant:prequantize_embedding",
            "//caffe2:torch",
            "//executorch/backends/test:program_builder",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_test(
        name = "test_passes",
        srcs = ["test_passes.py"],
        deps = [
            "fbsource//third-party/pypi/parameterized:parameterized",
            ":test_helpers",
            "//caffe2:torch",
            "//executorch/backends/test:program_builder",
            "//executorch/backends/transforms/fused_quant:fuse_add_into_linear",
            "//executorch/backends/transforms/fused_quant:fuse_mul_into_linear",
            "//executorch/backends/transforms/fused_quant:passes",
            "//executorch/backends/transforms/fused_quant:prequantize_embedding",
            "//executorch/backends/transforms/fused_quant:split_linear_at_slices",
            "//executorch/backends/transforms/fused_quant:to_channels_last",
            "//executorch/exir:lib",
            "//executorch/exir/dialects:lib",
            "//executorch/exir/dialects/fused_quant:ops",
        ],
    )

    runtime.python_test(
        name = "test_op_numerics",
        srcs = ["test_op_numerics.py"],
        deps = [
            "fbsource//third-party/pypi/parameterized:parameterized",
            "//executorch/backends/transforms/fused_quant:decompose_fused_quant",
            "//executorch/backends/transforms/fused_quant:graph_utils",
            "//executorch/exir/dialects/fused_quant:ops",
            "//executorch/backends/transforms/fused_quant:to_channels_first",
            ":test_helpers",
            "//caffe2:torch",
            "//executorch/backends/test:program_builder",
            "//executorch/exir:pass_manager",
            "//executorch/exir/dialects:lib",
        ],
    )
