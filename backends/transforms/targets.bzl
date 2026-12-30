load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "runtime")

def define_common_targets():
    """Defines targets that should be shared between fbcode and xplat.
    The directory containing this targets.bzl file should also contain both
    TARGETS and BUCK files that call this function.
    """

    runtime.python_library(
        name = "lib",
        srcs = [
            "__init__.py",
        ],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            ":addmm_mm_to_linear",
        ],
    )

    runtime.python_library(
        name = "addmm_mm_to_linear",
        srcs = ["addmm_mm_to_linear.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir:pass_base",
            "//executorch/exir:sym_util",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_test(
        name = "test_addmm_mm_to_linear",
        srcs = ["test/test_addmm_mm_to_linear.py"],
        deps = [
            ":addmm_mm_to_linear",
            "//caffe2:torch",
            "//executorch/exir:lib",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_library(
        name = "decompose_sdpa",
        srcs = ["decompose_sdpa.py"],
        visibility = ["PUBLIC"],
        deps = [
            ":utils",
            "//caffe2:torch",
            "//executorch/exir:pass_base",
        ],
    )

    runtime.python_library(
        name = "fuse_gqa_with_sdpa",
        srcs = ["fuse_gqa_with_sdpa.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir:pass_base",
        ],
    )

    runtime.python_test(
        name = "test_fuse_gqa_with_sdpa",
        srcs = ["test/test_fuse_gqa_with_sdpa.py"],
        deps = [
            ":fuse_gqa_with_sdpa",
            ":normalize_sdpa_input_rank",
            "//caffe2:torch",
            "//executorch/exir:lib",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_library(
        name = "fuse_rms_norm",
        srcs = ["fuse_rms_norm.py"],
        visibility = ["//executorch/backends/..."],
        deps = [
            ":utils",
            "//caffe2:torch",
            "//executorch/exir:_program_utils",
            "//executorch/exir:pass_base",
            "//executorch/exir/dialects:lib",
            "//executorch/exir/dialects/edge:lib",
            "//executorch/exir/passes:constant_prop_pass",
        ],
    )

    runtime.python_test(
        name = "test_transforms_utils",
        srcs = ["test/test_transforms_utils.py"],
        deps = [
            ":utils",
            "//caffe2:torch",
            "//executorch/backends/test:graph_builder",
            "//executorch/backends/test:program_builder",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_test(
        name = "test_fuse_rms_norm",
        srcs = ["test/test_fuse_rms_norm.py"],
        deps = [
            ":fuse_rms_norm",
            ":utils",
            "//caffe2:torch",
            "//executorch/exir:lib",
            "//executorch/exir:pass_base",
            "//executorch/exir:pass_manager",
            "//executorch/exir/dialects:lib",
            "//executorch/exir/passes:remove_graph_asserts_pass",
        ],
    )

    runtime.python_library(
        name = "normalize_sdpa_input_rank",
        srcs = ["normalize_sdpa_input_rank.py"],
        visibility = ["//executorch/backends/..."],
        deps = [
            "//caffe2:torch",
            "//executorch/exir:pass_base",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_test(
        name = "test_normalize_sdpa_input_rank",
        srcs = ["test/test_normalize_sdpa_input_rank.py"],
        deps = [
            ":normalize_sdpa_input_rank",
            "//caffe2:torch",
            "//executorch/exir:lib",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_library(
        name = "fuse_batch_norm_with_conv",
        srcs = ["fuse_batch_norm_with_conv.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            ":utils",
            "//caffe2:torch",
            "//executorch/exir:pass_base",
            "//executorch/exir/dialects:lib",
            "//executorch/exir/dialects/edge:lib",
        ],
    )

    runtime.python_library(
        name = "aten_affine_utils",
        srcs = ["aten_affine_utils.py"],
        deps = ["//caffe2:torch"],
    )

    runtime.python_library(
        name = "expose_conv_bn_fusion",
        srcs = ["expose_conv_bn_fusion.py"],
        visibility = ["//executorch/backends/..."],
        deps = ["//caffe2:torch"],
    )

    runtime.python_test(
        name = "test_expose_conv_bn_fusion",
        srcs = ["test/test_expose_conv_bn_fusion.py"],
        deps = [
            ":expose_conv_bn_fusion",
            "//caffe2:torch",
        ],
    )

    runtime.python_library(
        name = "move_relu_before_permute",
        srcs = ["move_relu_before_permute.py"],
        visibility = ["//executorch/backends/..."],
        deps = ["//caffe2:torch"],
    )

    runtime.python_library(
        name = "fuse_consecutive_linears",
        srcs = ["fuse_consecutive_linears.py"],
        visibility = ["//executorch/backends/..."],
        deps = [
            ":aten_affine_utils",
            "//caffe2:torch",
        ],
    )

    runtime.python_library(
        name = "fuse_depthwise_conv_affine",
        srcs = ["fuse_depthwise_conv_affine.py"],
        visibility = ["//executorch/backends/..."],
        deps = [
            ":aten_affine_utils",
            "//caffe2:torch",
        ],
    )

    runtime.python_test(
        name = "test_fuse_depthwise_conv_affine",
        srcs = ["test/test_fuse_depthwise_conv_affine.py"],
        deps = [
            ":fuse_depthwise_conv_affine",
            "//caffe2:torch",
        ],
    )

    runtime.python_test(
        name = "test_fuse_consecutive_linears",
        srcs = ["test/test_fuse_consecutive_linears.py"],
        deps = [
            ":fuse_consecutive_linears",
            "//caffe2:torch",
        ],
    )

    runtime.python_library(
        name = "fuse_batch_norm_with_linear",
        srcs = ["fuse_batch_norm_with_linear.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            ":utils",
            "//caffe2:torch",
            "//executorch/exir:pass_base",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_library(
        name = "fuse_conv_with_clamp",
        srcs = ["fuse_conv_with_clamp.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            ":utils",
            "//caffe2:torch",
            "//executorch/backends/vulkan:custom_ops_lib",
            "//executorch/exir:pass_base",
            "//executorch/exir:sym_util",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_library(
        name = "view_copy_to_squeeze_unsqueeze",
        srcs = ["view_copy_to_squeeze_unsqueeze.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            ":utils",
            "//caffe2:torch",
            "//executorch/exir:pass_base",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_library(
        name = "collapse_view_copy",
        srcs = ["collapse_view_copy.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir:pass_base",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_library(
        name = "fuse_view_copy",
        srcs = ["fuse_view_copy.py"],
        visibility = [
            "//executorch/backends/...",
            "@EXECUTORCH_CLIENTS",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir:debug_handle_utils",
            "//executorch/exir:pass_base",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_test(
        name = "test_fuse_view_copy",
        srcs = ["test/test_fuse_view_copy.py"],
        deps = [
            ":fuse_view_copy",
            "//caffe2:torch",
            "//executorch/exir:lib",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_library(
        name = "replace_inplace_ops",
        srcs = ["replace_inplace_ops.py"],
        visibility = ["PUBLIC"],
        deps = [
            "//caffe2:torch",
        ],
    )

    runtime.python_library(
        name = "remove_clone_ops",
        srcs = ["remove_clone_ops.py"],
        visibility = ["PUBLIC"],
        deps = [
            ":permute_pass_utils",
            ":utils",
            "//caffe2:torch",
            "//executorch/exir:pass_base",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_library(
        name = "remove_getitem_op",
        srcs = ["remove_getitem_op.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir:pass_base",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_library(
        name = "remove_unused_constants_pass",
        srcs = ["remove_unused_constants_pass.py"],
        visibility = ["PUBLIC"],
        deps = [
            "//caffe2:torch",
            "//executorch/exir:pass_base",
        ],
    )

    runtime.python_library(
        name = "mean_to_sum_div",
        srcs = ["mean_to_sum_div.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir:pass_base",
            "//executorch/exir:sym_util",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_library(
        name = "utils",
        srcs = ["utils.py"],
        visibility = [
            "//executorch/backends/...",
            "@EXECUTORCH_CLIENTS",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir:lib",
            "//executorch/exir:pass_manager",
            "//executorch/exir/backend/canonical_partitioners:canonical_partitioner_lib",
            "//executorch/exir/dialects:lib",
            "//pytorch/ao:torchao",  # @manual
        ],
    )

    runtime.python_library(
        name = "duplicate_dynamic_quant_chain",
        srcs = ["duplicate_dynamic_quant_chain.py"],
        visibility = ["PUBLIC"],
        deps = [
            "//caffe2:torch",
        ],
    )

    runtime.python_library(
        name = "convert_dtype_pass",
        srcs = [
            "convert_dtype_pass.py",
        ],
        visibility = ["PUBLIC"],
        deps = [
            "//caffe2:torch",
            "//executorch/exir:pass_base",
        ],
    )

    runtime.python_library(
        name = "aten_to_dialect_pass",
        srcs = [
            "aten_to_dialect_pass.py",
        ],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/backends/xnnpack/_passes:xnnpack_passes",
            "//executorch/exir:lib",
        ],
    )

    runtime.python_library(
        name = "permute_view_meta",
        srcs = [
            "permute_view_meta.py",
        ],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            ":dim_maps",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_library(
        name = "fuse_duplicate_users_pass",
        srcs = ["fuse_duplicate_users_pass.py"],
        visibility = ["//executorch/backends/..."],
        deps = [
            "//caffe2:torch",
            "//executorch/exir:debug_handle_utils",
            "//executorch/exir:pass_base",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_library(
        name = "exported_program_graph_pass",
        srcs = ["exported_program_graph_pass.py"],
        visibility = ["//executorch/backends/..."],
        deps = [
            "//caffe2:torch",
            "//executorch/exir:_program_utils",
            "//executorch/exir:lib",
            "//executorch/exir:pass_base",
        ],
    )

    runtime.python_library(
        name = "fuse_elementwise_to_lut",
        srcs = ["fuse_elementwise_to_lut.py"],
        visibility = ["//executorch/backends/..."],
        deps = [
            ":utils",
            "//caffe2:torch",
            "//executorch/exir:pass_base",
        ],
    )

    runtime.python_test(
        name = "test_fuse_elementwise_to_lut",
        srcs = ["test/test_fuse_elementwise_to_lut.py"],
        deps = [
            ":fuse_elementwise_to_lut",
            ":utils",
            "//caffe2:torch",
            "//executorch/exir:lib",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_library(
        name = "fuse_identical_input_transforms_pass",
        srcs = ["fuse_identical_input_transforms_pass.py"],
        visibility = ["//executorch/backends/..."],
        deps = [
            "//caffe2:torch",
            ":dim_maps",
            ":permute_view_meta",
            "//executorch/exir:debug_handle_utils",
            "//executorch/exir:pass_base",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_library(
        name = "propagate_view_copy_permute_pass",
        srcs = ["propagate_view_copy_permute_pass.py"],
        visibility = ["//executorch/backends/..."],
        deps = [
            "//caffe2:torch",
            ":canonicalize_view_copy_permute_pass",
            ":dim_maps",
            ":fuse_duplicate_users_pass",
            ":fuse_identical_input_transforms_pass",
            ":permute_view_meta",
            ":utils",
            "//executorch/exir:lib",
            "//executorch/exir:pass_base",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_test(
        name = "test_propagate_view_copy_permute_pass",
        srcs = [
            "test/test_propagate_view_copy_permute_pass.py",
        ],
        deps = [
            "//caffe2:torch",
            ":propagate_view_copy_permute_pass",
            ":remove_permutes_around_elementwise_ops",
            "//executorch/exir:lib",
            "//executorch/exir/dialects:lib",
            "fbsource//third-party/pypi/pytest:pytest",
        ],
    )

    runtime.python_library(
        name = "canonicalize_view_copy_permute_pass",
        srcs = [
            "canonicalize_view_copy_permute_pass.py",
        ],
        visibility = [
            "//executorch/backends/...",
            "@EXECUTORCH_CLIENTS",
        ],
        deps = [
            "//caffe2:torch",
            ":dim_maps",
            ":symbolic_shape_utils",
            "//executorch/exir:pass_base",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_library(
        name = "symbolic_shape_utils",
        srcs = ["symbolic_shape_utils.py"],
        visibility = ["//executorch/backends/..."],
        deps = [
            "//caffe2:torch",
        ],
    )

    runtime.python_library(
        name = "dim_maps",
        srcs = [
            "dim_maps.py",
        ],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_library(
        name = "channels_last_ops",
        srcs = [
            "channels_last_ops.py",
        ],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
        ],
    )

    runtime.python_library(
        name = "convert_conv1d_to_conv2d_pass",
        srcs = [
            "convert_conv1d_to_conv2d_pass.py",
        ],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            ":utils",
            "//executorch/exir:lib",
            "//executorch/exir:pass_base",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_library(
        name = "channels_last_layout",
        srcs = [
            "channels_last_layout.py",
        ],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            ":channels_last_ops",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_library(
        name = "decompose_channels_last_pass",
        srcs = [
            "decompose_channels_last_pass.py",
        ],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            ":channels_last_ops",
            "//executorch/exir:pass_base",
        ],
    )

    runtime.python_library(
        name = "rank_0_to_rank_1",
        srcs = [
            "rank_0_to_rank_1.py",
        ],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir:pass_base",
        ],
    )

    runtime.python_library(
        name = "replace_scalar_with_tensor",
        srcs = [
            "replace_scalar_with_tensor.py",
        ],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir:pass_base",
        ],
    )

    runtime.python_library(
        name = "quantize_fused_convbn_bias_pass",
        srcs = ["quantize_fused_convbn_bias_pass.py"],
        visibility = ["PUBLIC"],
        deps = [
            "//caffe2:torch",
        ],
    )

    runtime.python_test(
        name = "test_fuse_batch_norm_with_conv",
        srcs = [
            "test/test_fuse_batch_norm_with_conv.py",
        ],
        deps = [
            "//caffe2:torch",
            ":fuse_batch_norm_with_conv",
            "//executorch/exir:lib",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_test(
        name = "test_fuse_batch_norm_with_linear",
        srcs = [
            "test/test_fuse_batch_norm_with_linear.py",
        ],
        deps = [
            "//caffe2:torch",
            ":fuse_batch_norm_with_linear",
            "//executorch/exir:lib",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_test(
        name = "test_quantize_fused_convbn_bias_pass",
        srcs = [
            "test/test_quantize_fused_convbn_bias_pass.py",
        ],
        deps = [
            "//caffe2:torch",
            ":quantize_fused_convbn_bias_pass",
            "//executorch/backends/arm/quantizer:lib",
            "//executorch/backends/arm/test:common",
            "//executorch/backends/arm/tosa:tosa",
            "//executorch/kernels/quantized:custom_ops_generated_lib",
            "fbsource//third-party/pypi/pytest:pytest",
        ],
    )

    runtime.python_test(
        name = "test_duplicate_dynamic_quant_chain",
        srcs = [
            "test/test_duplicate_dynamic_quant_chain.py",
        ],
        deps = [
            "fbsource//third-party/pypi/expecttest:expecttest",  # @manual
            ":duplicate_dynamic_quant_chain",
            "//executorch/backends/xnnpack/quantizer:xnnpack_quantizer",
            "//caffe2:torch",
            "//executorch/exir:lib",
        ],
    )

    runtime.python_test(
        name = "test_aten_to_dialect_pass",
        srcs = [
            "test/test_aten_to_dialect_pass.py",
        ],
        deps = [
            "//caffe2:torch",
            ":aten_to_dialect_pass",
        ],
    )

    runtime.python_test(
        name = "test_channels_last_ops",
        srcs = [
            "test/test_channels_last_ops.py",
        ],
        deps = [
            "//caffe2:torch",
            ":channels_last_ops",
            "//executorch/exir:lib",
            "fbsource//third-party/pypi/pytest:pytest",
        ],
    )

    runtime.python_test(
        name = "test_decompose_channels_last_pass",
        srcs = [
            "test/test_decompose_channels_last_pass.py",
        ],
        deps = [
            "//caffe2:torch",
            ":channels_last_ops",
            ":decompose_channels_last_pass",
            "//executorch/exir:lib",
            "//executorch/extension/pybindings:portable_lib",
            "fbsource//third-party/pypi/pytest:pytest",
        ],
    )

    runtime.python_test(
        name = "test_reserve_node_names",
        srcs = [
            "test/test_reserve_node_names.py",
        ],
        deps = [
            "//caffe2:torch",
            ":utils",
        ],
    )

    runtime.python_test(
        name = "test_convert_dtype_pass",
        srcs = [
            "test/test_convert_dtype_pass.py",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir:lib",
            ":convert_dtype_pass",
        ],
    )

    runtime.python_test(
        name = "test_collapse_view_copy",
        srcs = [
            "test/test_collapse_view_copy.py",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir:lib",
            ":collapse_view_copy",
        ],
    )

    runtime.python_test(
        name = "test_rank_0_to_rank_1",
        srcs = [
            "test/test_rank_0_to_rank_1.py",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir:lib",
            ":rank_0_to_rank_1",
        ],
    )

    runtime.python_test(
        name = "test_replace_inplace_ops",
        srcs = [
            "test/test_replace_inplace_ops.py",
        ],
        deps = [
            "fbsource//third-party/pypi/parameterized:parameterized",
            "//caffe2:torch",
            ":replace_inplace_ops",
        ],
    )

    runtime.python_test(
        name = "test_remove_clone_ops",
        srcs = [
            "test/test_remove_clone_ops.py",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir:lib",
            ":remove_clone_ops",
            "//executorch/exir/tests:test_memory_format_ops_pass_utils",
        ],
    )

    # Shared permute optimization passes (used by both Cadence and Arm backends)
    runtime.python_library(
        name = "permute_pass_utils",
        srcs = ["permute_pass_utils.py"],
        visibility = [
            "//executorch/backends/...",
            "//executorch/frontends/...",
            "@EXECUTORCH_CLIENTS",
        ],
        deps = [
            ":channels_last_layout",
            "//caffe2:torch",
            "//executorch/exir:pass_base",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_library(
        name = "merge_split_concat_chain",
        srcs = ["merge_split_concat_chain.py"],
        visibility = ["PUBLIC"],
        deps = [
            ":permute_pass_utils",
            "//caffe2:torch",
            "//executorch/exir:pass_base",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_test(
        name = "test_merge_split_concat_chain",
        srcs = ["test/test_merge_split_concat_chain.py"],
        deps = [
            ":merge_split_concat_chain",
            "//caffe2:torch",
            "//executorch/backends/test:graph_builder",
            "//executorch/exir:pass_base",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_library(
        name = "fuse_cascaded_transpose_or_permute_ops",
        srcs = ["fuse_cascaded_transpose_or_permute_ops.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            ":channels_last_layout",
            "//caffe2:torch",
            "//executorch/exir/dialects:lib",
            ":permute_pass_utils",
        ],
    )

    runtime.python_library(
        name = "fuse_cascaded_view_ops",
        srcs = ["fuse_cascaded_view_ops.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir/dialects:lib",
            ":permute_pass_utils",
        ],
    )

    runtime.python_library(
        name = "fuse_transpose_or_permute_op_pairs_pass",
        srcs = ["fuse_transpose_or_permute_op_pairs_pass.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            ":channels_last_layout",
            "//caffe2:torch",
            "//executorch/exir:pass_base",
            "//executorch/exir/dialects:lib",
            ":permute_pass_utils",
        ],
    )

    runtime.python_library(
        name = "remove_permutes_around_elementwise_ops",
        srcs = ["remove_permutes_around_elementwise_ops.py"],
        visibility = [
            "//executorch/backends/...",
            "@EXECUTORCH_CLIENTS",
        ],
        deps = [
            ":canonicalize_view_copy_permute_pass",
            ":channels_last_layout",
            ":permute_pass_utils",
            "//caffe2:torch",
            "//executorch/exir:lib",
            "//executorch/exir:pass_base",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_library(
        name = "postpone_permute_below_squeeze_view",
        srcs = ["postpone_permute_below_squeeze_view.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            ":channels_last_layout",
            ":dim_maps",
            "//caffe2:torch",
            "//executorch/exir:pass_base",
            "//executorch/exir/dialects:lib",
            ":permute_pass_utils",
        ],
    )

    runtime.python_library(
        name = "replace_nop_transpose_or_permute_with_view",
        srcs = ["replace_nop_transpose_or_permute_with_view.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            ":channels_last_layout",
            "//caffe2:torch",
            "//executorch/exir/dialects:lib",
            ":permute_pass_utils",
        ],
    )

    runtime.python_library(
        name = "replace_squeeze_unsqueeze_with_view",
        srcs = ["replace_squeeze_unsqueeze_with_view.py"],
        visibility = [
            "//executorch/backends/...",
            "@EXECUTORCH_CLIENTS",
        ],
        deps = [
            ":permute_pass_utils",
            "//caffe2:torch",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_test(
        name = "test_permute_optimization_passes",
        srcs = [
            "test/test_permute_optimization_passes.py",
        ],
        deps = [
            "fbsource//third-party/pypi/parameterized:parameterized",
            "//caffe2:torch",
            "//executorch/backends/test:graph_builder",
            "//executorch/backends/transforms/fused_quant:graph_utils",
            "//executorch/exir:lib",
            "//executorch/exir:pass_base",
            "//executorch/exir/dialects:lib",
            ":fuse_cascaded_transpose_or_permute_ops",
            ":fuse_cascaded_view_ops",
            ":fuse_transpose_or_permute_op_pairs_pass",
            ":permute_pass_utils",
            ":postpone_permute_below_squeeze_view",
            ":remove_permutes_around_elementwise_ops",
            ":replace_nop_transpose_or_permute_with_view",
            ":replace_squeeze_unsqueeze_with_view",
        ],
    )

    runtime.python_library(
        name = "replace_ops_with_channels_last_variants",
        srcs = [
            "replace_ops_with_channels_last_variants.py",
        ],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            ":channels_last_layout",
            ":channels_last_ops",
            "//executorch/exir:pass_base",
            "//executorch/exir:lib",
        ],
    )

    runtime.python_test(
        name = "test_replace_ops_with_channels_last_variants",
        srcs = [
            "test/test_replace_ops_with_channels_last_variants.py",
        ],
        deps = [
            "//caffe2:torch",
            ":channels_last_ops",
            ":remove_getitem_op",
            ":replace_ops_with_channels_last_variants",
            "//executorch/exir:lib",
            "fbsource//third-party/pypi/pytest:pytest",
        ],
    )

    runtime.python_test(
        name = "test_convert_conv1d_to_conv2d_pass",
        srcs = [
            "test/test_convert_conv1d_to_conv2d_pass.py",
        ],
        deps = [
            "//caffe2:torch",
            ":convert_conv1d_to_conv2d_pass",
            ":utils",
            "//executorch/exir:lib",
            "//executorch/exir/dialects:lib",
            "fbsource//third-party/pypi/pytest:pytest",
        ],
    )

    runtime.python_library(
        name = "enforce_contiguous_dim_order",
        srcs = ["enforce_contiguous_dim_order.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir:pass_base",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_test(
        name = "test_enforce_contiguous_dim_order",
        srcs = [
            "test/test_enforce_contiguous_dim_order.py",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir:lib",
            "//executorch/exir/dialects:lib",
            ":enforce_contiguous_dim_order",
        ],
    )

    runtime.python_library(
        name = "replace_channels_last_input_clones",
        srcs = ["replace_channels_last_input_clones.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            ":channels_last_ops",
            "//executorch/exir:pass_base",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_test(
        name = "test_replace_channels_last_input_clones",
        srcs = [
            "test/test_replace_channels_last_input_clones.py",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir:lib",
            ":channels_last_ops",
            ":enforce_contiguous_dim_order",
            ":replace_channels_last_input_clones",
            "fbsource//third-party/pypi/pytest:pytest",
        ],
    )

    runtime.python_library(
        name = "quantize_reorder_utils",
        srcs = ["quantize_reorder_utils.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_library(
        name = "fuse_quant_dequant_to_requantize",
        srcs = ["fuse_quant_dequant_to_requantize.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir/dialects/edge:lib",
            "//executorch/exir/dialects:lib",
            "//executorch/exir:pass_base",
            ":permute_pass_utils",
        ],
    )

    runtime.python_library(
        name = "remove_alias_copy_op",
        srcs = ["remove_alias_copy_op.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir/dialects/edge:lib",
            "//executorch/exir/dialects:lib",
            ":permute_pass_utils",
        ],
    )

    runtime.python_library(
        name = "remove_branched_quant_dequant",
        srcs = ["remove_branched_quant_dequant.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir/dialects/edge:lib",
            "//executorch/exir/dialects:lib",
            "//executorch/exir:pass_base",
            ":permute_pass_utils",
        ],
    )

    runtime.python_library(
        name = "remove_cat_from_slice_copy",
        srcs = ["remove_cat_from_slice_copy.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir/dialects/edge:lib",
            "//executorch/exir/dialects:lib",
            ":permute_pass_utils",
        ],
    )

    runtime.python_library(
        name = "remove_redundant_scatter_gather",
        srcs = ["remove_redundant_scatter_gather.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            ":permute_pass_utils",
            ":utils",
            "//caffe2:torch",
            "//executorch/exir:pass_base",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_test(
        name = "test_remove_redundant_scatter_gather",
        srcs = ["test/test_remove_redundant_scatter_gather.py"],
        deps = [
            ":remove_redundant_scatter_gather",
            "//caffe2:torch",
            "//executorch/backends/test:program_builder",
            "//executorch/exir:lib",
            "//executorch/exir/dialects:lib",
        ],
    )

    runtime.python_library(
        name = "remove_clone_ops_transform_imported",
        srcs = ["remove_clone_ops_transform_imported.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir/passes:lib",
            "//executorch/exir:pass_base",
            "//executorch/exir:pass_manager",
            ":remove_clone_ops",
        ],
    )

    runtime.python_library(
        name = "remove_nop_expand_op",
        srcs = ["remove_nop_expand_op.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir/dialects/edge:lib",
            "//executorch/exir/dialects:lib",
            ":permute_pass_utils",
        ],
    )

    runtime.python_library(
        name = "remove_nop_slice_or_view_op",
        srcs = ["remove_nop_slice_or_view_op.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir/dialects/edge:lib",
            "//executorch/exir/dialects:lib",
            ":permute_pass_utils",
        ],
    )

    runtime.python_library(
        name = "remove_permute_before_mean",
        srcs = ["remove_permute_before_mean.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir/dialects/edge:lib",
            "//executorch/exir/dialects:lib",
            ":permute_pass_utils",
        ],
    )

    runtime.python_library(
        name = "remove_zero_sized_cat_args",
        srcs = ["remove_zero_sized_cat_args.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir/dialects/edge:lib",
            "//executorch/exir/dialects:lib",
            ":permute_pass_utils",
        ],
    )

    runtime.python_library(
        name = "advance_quantize_op_above_def_in_branch",
        srcs = ["advance_quantize_op_above_def_in_branch.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir/dialects:lib",
            "//executorch/exir:pass_base",
            ":permute_pass_utils",
            ":quantize_reorder_utils",
        ],
    )

    runtime.python_library(
        name = "advance_quantize_op_above_def_chain",
        srcs = ["advance_quantize_op_above_def_chain.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir/dialects/edge:lib",
            "//executorch/exir/dialects:lib",
            "//executorch/exir:pass_base",
            ":permute_pass_utils",
            ":quantize_reorder_utils",
        ],
    )

    runtime.python_library(
        name = "postpone_dequantize_op_below_use_chain",
        srcs = ["postpone_dequantize_op_below_use_chain.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir/dialects:lib",
            "//executorch/exir:pass_base",
            "//executorch/exir:tensor",
            ":permute_pass_utils",
            ":quantize_reorder_utils",
        ],
    )

    runtime.python_library(
        name = "move_permute_after_concat",
        srcs = ["move_permute_after_concat.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir/dialects/edge:lib",
            "//executorch/exir/dialects:lib",
            ":permute_pass_utils",
        ],
    )

    runtime.python_library(
        name = "move_slice_before_permute",
        srcs = ["move_slice_before_permute.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir/dialects/edge:lib",
            "//executorch/exir/dialects:lib",
            ":permute_pass_utils",
        ],
    )

    runtime.python_library(
        name = "move_slice_before_view",
        srcs = ["move_slice_before_view.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir/dialects/edge:lib",
            "//executorch/exir/dialects:lib",
            ":permute_pass_utils",
        ],
    )

    runtime.python_library(
        name = "propagate_slice",
        srcs = ["propagate_slice.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir/dialects/edge:lib",
            "//executorch/exir/dialects:lib",
            ":permute_pass_utils",
        ],
    )

    runtime.python_library(
        name = "split_dequantized_cat",
        srcs = ["split_dequantized_cat.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir/dialects/edge:lib",
            "//executorch/exir/dialects:lib",
            ":permute_pass_utils",
        ],
    )

    runtime.python_library(
        name = "replace_select_with_view_op",
        srcs = ["replace_select_with_view_op.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir/dialects/edge:lib",
            "//executorch/exir/dialects:lib",
            ":permute_pass_utils",
        ],
    )

    runtime.python_library(
        name = "replace_split_with_slice",
        srcs = ["replace_split_with_slice.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir/dialects/edge:lib",
            "//executorch/exir/dialects:lib",
            ":permute_pass_utils",
        ],
    )

    runtime.python_library(
        name = "remove_nop_as_strided_copy_op",
        srcs = ["remove_nop_as_strided_copy_op.py"],
        visibility = [
            "//executorch/backends/...",
        ],
        deps = [
            "//caffe2:torch",
            "//executorch/exir/dialects:lib",
            "//executorch/exir/dialects/edge:lib",
            ":permute_pass_utils",
        ],
    )
