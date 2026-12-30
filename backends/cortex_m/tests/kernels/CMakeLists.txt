# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

include(${EXECUTORCH_ROOT}/tools/cmake/Test.cmake)

# Expose the generated declarations under the same include path as Buck.
get_target_property(backend_build_dir cortex_m_ops_lib BINARY_DIR)
set(generated_header ${backend_build_dir}/cortex_m_ops_lib/NativeFunctions.h)
set(native_header
    ${CMAKE_CURRENT_BINARY_DIR}/include/executorch/backends/cortex_m/ops/NativeFunctions.h
)
add_custom_command(
  OUTPUT ${native_header}
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${generated_header}
          ${native_header}
  DEPENDS cortex_m_ops_lib ${generated_header}
  VERBATIM
)

et_cxx_test(
  cortex_m_kernel_tests
  SOURCES
  ${EXECUTORCH_ROOT}/test/utils/UnitTestMain.cpp
  op_dequantize_per_tensor_test.cpp
  op_elementwise_test.cpp
  op_layout_test.cpp
  op_quantized_add_test.cpp
  op_quantize_per_tensor_test.cpp
  op_quantized_batch_matmul_test.cpp
  op_quantized_conv2d_test.cpp
  op_quantized_linear_test.cpp
  op_quantized_pool2d_test.cpp
  op_softmax_test.cpp
  ${native_header}
  EXTRA_LIBS
  cortex_m_kernels
)
target_include_directories(
  cortex_m_kernel_tests PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/include
)
