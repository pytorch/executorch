# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

cmake_minimum_required(VERSION 3.19)

set(EXECUTORCH_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../../../..)

include(${EXECUTORCH_ROOT}/tools/cmake/Test.cmake)
include(${EXECUTORCH_ROOT}/tools/cmake/Utils.cmake)

set(_test_srcs broadcast_indexes_range_test.cpp broadcast_test.cpp
               reduce_test.cpp vectorized_math_test.cpp
)

et_cxx_test(
  kernels_portable_cpu_util_test SOURCES ${_test_srcs} EXTRA_LIBS
  portable_kernels portable_ops_lib
)

find_package_torch_headers()
target_include_directories(
  kernels_portable_cpu_util_test PRIVATE ${TORCH_INCLUDE_DIRS}
)
target_compile_definitions(
  kernels_portable_cpu_util_test PRIVATE ET_USE_PYTORCH_HEADERS
)

set(_dtype_selection_kernels op_add.cpp op_cat.cpp op_eq.cpp op_flip.cpp
                             op_mm.cpp
)
list(TRANSFORM _dtype_selection_kernels
     PREPEND ${EXECUTORCH_ROOT}/kernels/portable/cpu/
)
et_cxx_test(
  kernels_portable_cpu_util_dtype_selection_test SOURCES
  dtype_selection_test.cpp ${_dtype_selection_kernels} EXTRA_LIBS
  kernels_util_all_deps
)
target_compile_definitions(
  kernels_portable_cpu_util_dtype_selection_test
  PRIVATE EXECUTORCH_SELECTIVE_BUILD_DTYPE EXECUTORCH_SELECTIVE_BUILD_DTYPE_V2
)
# Generate the headers a dtype selective build of portable_kernels gets for the
# test selection.
set(_dtype_selection_yaml
    ${CMAKE_CURRENT_SOURCE_DIR}/dtype_selection/selected_operators.yaml
)
set(_dtype_selection_dir ${CMAKE_CURRENT_BINARY_DIR}/dtype_selection)
file(MAKE_DIRECTORY ${_dtype_selection_dir})
set(_dtype_selection_headers ${_dtype_selection_dir}/selected_op_variants.h
                             ${_dtype_selection_dir}/selected_dtype_calls.h
)
execute_process(
  COMMAND "${PYTHON_EXECUTABLE}" -c
          "import os, torchgen; print(os.path.dirname(torchgen.__file__))"
  OUTPUT_VARIABLE _torchgen_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
add_custom_command(
  OUTPUT ${_dtype_selection_headers}
  COMMAND
    "${PYTHON_EXECUTABLE}" -m codegen.tools.gen_selected_op_variants
    --yaml-file-path=${_dtype_selection_yaml}
    --output-dir=${_dtype_selection_dir}
  COMMAND
    "${PYTHON_EXECUTABLE}" -m codegen.gen
    --source-path=${EXECUTORCH_ROOT}/codegen
    --install-dir=${_dtype_selection_dir}
    --tags-path=${_torchgen_dir}/packaged/ATen/native/tags.yaml
    --aten-yaml-path=${_torchgen_dir}/packaged/ATen/native/native_functions.yaml
    --functions-yaml-path=${EXECUTORCH_ROOT}/kernels/portable/functions.yaml
    --op-selection-yaml-path=${_dtype_selection_yaml}
  DEPENDS ${_dtype_selection_yaml} ${EXECUTORCH_ROOT}/codegen/gen.py
          ${EXECUTORCH_ROOT}/codegen/templates/selected_dtype_calls.h
          ${EXECUTORCH_ROOT}/codegen/tools/gen_selected_op_variants.py
  WORKING_DIRECTORY ${EXECUTORCH_ROOT}
)
target_sources(
  kernels_portable_cpu_util_dtype_selection_test
  PRIVATE ${_dtype_selection_headers}
)
target_include_directories(
  kernels_portable_cpu_util_dtype_selection_test
  PRIVATE ${_dtype_selection_dir}
)
