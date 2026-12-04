# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

cmake_minimum_required(VERSION 3.19)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

# Source root directory for executorch
if(NOT EXECUTORCH_ROOT)
  set(EXECUTORCH_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../..)
endif()

include(${EXECUTORCH_ROOT}/tools/cmake/Utils.cmake)
include(${EXECUTORCH_ROOT}/tools/cmake/Codegen.cmake)
include(FetchContent)

# CMSIS-NN configuration with dynamic path detection
set(CMSIS_NN_VERSION
    "63119cb8e783f4bd2bf9ac84e0a1a4bc9c6d6919"
    CACHE STRING "CMSIS-NN version to download"
)
set(CMSIS_NN_LOCAL_PATH
    ""
    CACHE PATH "Path to existing local CMSIS-NN installation"
)
option(CORTEX_M_ENABLE_RUNTIME_CHECKS
       "Enable additional Cortex-M runtime assertions and validation checks"
       OFF
)
option(ARM_NN_ENABLE_AOT "Enable CMSIS-NN AOT support such as weight packing"
       ON
)

set(CMSISNN_BUILD_PYBIND
    ${EXECUTORCH_BUILD_CMSIS_NN_PYBINDS}
    CACHE BOOL "Build CMSIS-NN Python bindings" FORCE
)

# Try to find existing / local CMSIS-NN installation. This is useful for
# debugging and testing with local changes. This is not common, as the CMSIS-NN
# library is downloaded via FetchContent in the default/regular case.
if(CMSIS_NN_LOCAL_PATH AND EXISTS "${CMSIS_NN_LOCAL_PATH}")
  message(STATUS "Using CMSIS-NN from specified path: ${CMSIS_NN_LOCAL_PATH}")
  add_subdirectory(
    ${CMSIS_NN_LOCAL_PATH} ${CMAKE_CURRENT_BINARY_DIR}/cmsis_nn-build
  )
else()
  # Use FetchContent with automatic fallback
  message(STATUS "Using CMSIS-NN via FetchContent")

  FetchContent_Declare(
    cmsis_nn
    GIT_REPOSITORY https://github.com/ARM-software/CMSIS-NN.git
    GIT_TAG ${CMSIS_NN_VERSION}
    SOURCE_DIR ${CMAKE_CURRENT_BINARY_DIR}/cmsis_nn-src BINARY_DIR
    ${CMAKE_CURRENT_BINARY_DIR}/cmsis_nn-build SUBBUILD_DIR
    ${CMAKE_CURRENT_BINARY_DIR}/cmsis_nn-subbuild
  )

  FetchContent_MakeAvailable(cmsis_nn)
endif()

if(TARGET cmsis-nn)
  if(CMSIS_NN_LOCAL_PATH AND EXISTS "${CMSIS_NN_LOCAL_PATH}")
    set(cmsis_nn_source_dir "${CMSIS_NN_LOCAL_PATH}")
  else()
    set(cmsis_nn_source_dir "${cmsis_nn_SOURCE_DIR}")
  endif()
  if(cmsis_nn_source_dir)
    set(cmsis_nn_include_dir "${cmsis_nn_source_dir}/Include")
    set_target_properties(
      cmsis-nn
      PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES
        "$<BUILD_INTERFACE:${cmsis_nn_include_dir}>;$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/cmsis-nn>"
    )
    install(DIRECTORY "${cmsis_nn_include_dir}/"
            DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/cmsis-nn"
    )
  endif()
endif()

if(EXECUTORCH_BUILD_CMSIS_NN_PYBINDS)
  if(NOT TARGET cmsis_nn)
    message(
      FATAL_ERROR
        "EXECUTORCH_BUILD_CMSIS_NN_PYBINDS is ON, but CMSIS-NN did not define the cmsis_nn pybind target."
    )
  endif()
  # CMSIS-NN's test-only shared library takes the static library's name, so on
  # Windows its import library is cmsis-nn.lib as well: two rules for one file,
  # which Ninja refuses. Only the import library needs another name.
  if(WIN32 AND TARGET cmsis-nn-shared)
    set_target_properties(
      cmsis-nn-shared PROPERTIES ARCHIVE_OUTPUT_NAME cmsis-nn-shared
    )
  endif()
endif()
if(EXECUTORCH_BUILD_CORTEX_M)
  # Cortex-M ops kernel sources
  set(_cortex_m_kernels__srcs
      ${CMAKE_CURRENT_SOURCE_DIR}/ops/op_dequantize_per_tensor.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/ops/op_maximum.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/ops/op_minimum.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/ops/op_pad.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/ops/op_quantize_per_tensor.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/ops/op_quantized_activation.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/ops/op_quantized_add.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/ops/op_quantized_avg_pool2d.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/ops/op_quantized_batch_matmul.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/ops/op_quantized_conv2d.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/ops/op_quantized_depthwise_conv2d.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/ops/op_quantized_div.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/ops/op_quantized_linear.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/ops/op_quantized_max_pool2d.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/ops/op_quantized_mul.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/ops/op_quantized_transpose_conv2d.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/ops/op_softmax.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/ops/op_strided_copy.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/ops/op_transpose.cpp
  )

  # Generate C++ bindings to register kernels into Executorch
  set(_yaml_file ${CMAKE_CURRENT_LIST_DIR}/ops/operators.yaml)
  gen_selected_ops(LIB_NAME "cortex_m_ops_lib" OPS_SCHEMA_YAML "${_yaml_file}")
  generate_bindings_for_kernels(
    LIB_NAME "cortex_m_ops_lib" CUSTOM_OPS_YAML "${_yaml_file}"
  )

  # Build library for cortex_m_kernels
  add_library(cortex_m_kernels ${_cortex_m_kernels__srcs})

  target_link_libraries(
    cortex_m_kernels
    PRIVATE cmsis-nn
    PRIVATE executorch_core
    PRIVATE kernels_util_all_deps
  )
  target_compile_definitions(
    cortex_m_kernels
    PRIVATE
      $<$<BOOL:${CORTEX_M_ENABLE_RUNTIME_CHECKS}>:CORTEX_M_ENABLE_RUNTIME_CHECKS>
  )

  target_include_directories(
    cortex_m_kernels PRIVATE ${EXECUTORCH_ROOT}/..
                             ${EXECUTORCH_ROOT}/runtime/core/portable_type/c10
  )

  gen_operators_lib(
    LIB_NAME "cortex_m_ops_lib" KERNEL_LIBS cortex_m_kernels DEPS
    executorch_core
  )

  install(
    TARGETS cortex_m_kernels cortex_m_ops_lib cmsis-nn
    EXPORT ExecuTorchTargets
    DESTINATION ${CMAKE_INSTALL_LIBDIR}
    PUBLIC_HEADER
      DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/executorch/backends/cortex_m/ops/
  )

  if(EXECUTORCH_BUILD_TESTS AND NOT CMAKE_CROSSCOMPILING)
    add_subdirectory(tests/kernels)
  endif()
endif()
