# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

idf_component_register(
  SRCS
  "ops/op_quantized_lut.cpp"
  "ops/op_quantized_mul.cpp"
  "ops/op_quantized_mul_broadcast.cpp"
  "ops/op_quantized_add.cpp"
  "ops/op_quantized_max_pool2d.cpp"
  "ops/op_quantized_avg_pool2d.cpp"
  "ops/op_quantized_mean.cpp"
  "ops/op_quantized_softmax.cpp"
  "ops/op_quantized_linear.cpp"
  "ops/op_quantized_conv2d.cpp"
  "ops/op_quantized_depthwise_conv2d.cpp"
  PRIV_REQUIRES
  esp-nn
  WHOLE_ARCHIVE
)

get_filename_component(
  EXECUTORCH_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE
)
idf_build_get_property(PYTHON_EXECUTABLE PYTHON)
include(${EXECUTORCH_ROOT}/tools/cmake/Codegen.cmake)

set(_out_dir "${CMAKE_CURRENT_BINARY_DIR}/espressif_ops_lib")
set(_esp_yaml "${CMAKE_CURRENT_SOURCE_DIR}/ops/operators.yaml")
set(_quantized_yaml "${EXECUTORCH_ROOT}/kernels/quantized/quantized.yaml")
if(EXECUTORCH_SELECT_OPS_MODEL)
  gen_selected_ops(
    LIB_NAME espressif_ops_lib OPS_FROM_MODEL "${EXECUTORCH_SELECT_OPS_MODEL}"
  )
else()
  # Boundary operations and portable fallbacks for the ESP operator library.
  set(_default_ops
      aten::_native_batch_norm_legit_no_training.out
      aten::_softmax.out
      aten::_to_copy.out
      aten::add.out
      aten::add.Scalar_out
      aten::addmm.out
      aten::alias_copy.out
      aten::avg_pool2d.out
      aten::bmm.out
      aten::cat.out
      aten::clamp.out
      aten::clamp.Tensor_out
      aten::clone.out
      aten::constant_pad_nd.out
      aten::convolution.out
      aten::div.out
      aten::div.Scalar_out
      aten::expand_copy.out
      aten::gelu.out
      aten::hardtanh.out
      aten::max_pool2d_with_indices.out
      aten::mean.out
      aten::mean.dtype_out
      aten::mm.out
      aten::mul.out
      aten::mul.Scalar_out
      aten::neg.out
      aten::permute_copy.out
      aten::relu.out
      aten::select_copy.int_out
      aten::sigmoid.out
      aten::slice_copy.Tensor_out
      aten::split_copy.Tensor_out
      aten::split_with_sizes_copy.out
      aten::squeeze_copy.dim_out
      aten::squeeze_copy.dims_out
      aten::sub.out
      aten::sub.Scalar_out
      aten::t_copy.out
      aten::tanh.out
      aten::transpose_copy.int_out
      aten::unbind_copy.int_out
      aten::unsqueeze_copy.out
      aten::view_copy.out
      quantized_decomposed::dequantize_per_channel.out
      quantized_decomposed::dequantize_per_tensor.out
      quantized_decomposed::quantize_per_channel.out
      quantized_decomposed::quantize_per_tensor.out
  )
  list(JOIN _default_ops "," _default_ops)
  gen_selected_ops(
    LIB_NAME espressif_ops_lib OPS_SCHEMA_YAML "${_esp_yaml}" ROOT_OPS
    "${_default_ops}"
  )
endif()
merge_yaml(
  FUNCTIONS_YAML "${_esp_yaml}" FALLBACK_YAML "${_quantized_yaml}" OUTPUT_DIR
  "${_out_dir}"
)
generate_bindings_for_kernels(
  LIB_NAME espressif_ops_lib FUNCTIONS_YAML
  "${EXECUTORCH_ROOT}/kernels/portable/functions.yaml" CUSTOM_OPS_YAML
  "${_out_dir}/merged.yaml"
)

target_sources(
  ${COMPONENT_LIB}
  PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/espressif_ops_lib/RegisterCodegenUnboxedKernelsEverything.cpp"
)
target_include_directories(
  ${COMPONENT_LIB} PRIVATE "${EXECUTORCH_ROOT}/.."
                           "${EXECUTORCH_ROOT}/runtime/core/portable_type/c10"
)
target_compile_definitions(
  ${COMPONENT_LIB} PRIVATE C10_USING_CUSTOM_GENERATED_MACROS
)
target_link_libraries(
  ${COMPONENT_LIB} PUBLIC executorch_core portable_kernels quantized_kernels
)
