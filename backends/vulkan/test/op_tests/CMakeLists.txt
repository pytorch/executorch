# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# ### Editing this file ###
#
# This file should be formatted with
# ~~~
# cmake-format -i CMakeLists.txt
# ~~~
# It should also be cmake-lint clean.
#
# The targets in this file will be built if EXECUTORCH_BUILD_VULKAN is ON

cmake_minimum_required(VERSION 3.19)
project(executorch)

if(ANDROID)
  set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY BOTH)
  set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE BOTH)
endif()

find_package(executorch CONFIG REQUIRED COMPONENTS vulkan_backend)

if(NOT EXECUTORCH_ROOT)
  set(EXECUTORCH_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../../..)
endif()

# Keep GoogleTest's headers and library on the same pinned revision.
if(NOT TARGET GTest::gtest_main)
  set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
  add_subdirectory(
    ${EXECUTORCH_ROOT}/third-party/googletest
    ${CMAKE_CURRENT_BINARY_DIR}/googletest EXCLUDE_FROM_ALL
  )
endif()

# Include this file to access executorch_target_link_options_shared_lib This is
# required to provide access to executorch_target_link_options_shared_lib which
# allows libraries to be linked with the --whole-archive flag. This is required
# for libraries that perform dynamic registration via static initialization.
include(${EXECUTORCH_ROOT}/tools/cmake/Utils.cmake)

get_torch_base_path(TORCH_BASE_PATH)
if(NOT TORCH_INSTALL_PREFIX)
  set(TORCH_INSTALL_PREFIX ${TORCH_BASE_PATH})
endif()

# libtorch is needed for Vulkan correctness tests
find_library(LIB_TORCH torch HINTS ${TORCH_INSTALL_PREFIX}/lib)
find_library(LIB_TORCH_CPU torch_cpu HINTS ${TORCH_INSTALL_PREFIX}/lib)
find_library(LIB_C10 c10 HINTS ${TORCH_INSTALL_PREFIX}/lib)

# Third party include paths

set(VULKAN_THIRD_PARTY_PATH ${EXECUTORCH_ROOT}/backends/vulkan/third-party)

set(VULKAN_HEADERS_PATH ${VULKAN_THIRD_PARTY_PATH}/Vulkan-Headers/include)
set(VOLK_PATH ${VULKAN_THIRD_PARTY_PATH}/volk)
set(VMA_PATH ${VULKAN_THIRD_PARTY_PATH}/VulkanMemoryAllocator)

set(COMMON_INCLUDES
    ${EXECUTORCH_ROOT}/.. ${VULKAN_HEADERS_PATH} ${VOLK_PATH} ${VMA_PATH}
    ${TORCH_BASE_PATH}/include
    ${TORCH_BASE_PATH}/include/torch/csrc/api/include
)

executorch_target_link_options_shared_lib(vulkan_backend)

function(vulkan_op_test test_name test_src)
  cmake_parse_arguments(OP_TEST "BENCHMARK" "" "" ${ARGN})

  add_executable(${test_name} ${test_src})
  target_include_directories(${test_name} PRIVATE ${COMMON_INCLUDES})
  # ATen headers require C++20.
  set_target_properties(${test_name} PROPERTIES CXX_STANDARD 20)
  target_link_libraries(
    ${test_name} PRIVATE vulkan_backend executorch_core
                         ${OP_TEST_UNPARSED_ARGUMENTS}
  )
  if(LIB_TORCH)
    target_link_libraries(
      ${test_name} PRIVATE ${LIB_TORCH} ${LIB_TORCH_CPU} ${LIB_C10}
    )
  endif()

  if(OP_TEST_BENCHMARK)
    target_link_libraries(${test_name} PRIVATE benchmark::benchmark_main)
  else()
    target_link_libraries(${test_name} PRIVATE GTest::gtest_main)
    add_test(${test_name} ${test_name})
  endif()
endfunction()

if(TARGET vulkan_backend)
  vulkan_op_test(vulkan_cat_storage_test cat_test.cpp)

  add_executable(vulkan_sdpa_cache_update_test sdpa_cache_update_test.cpp)
  target_include_directories(
    vulkan_sdpa_cache_update_test PRIVATE ${COMMON_INCLUDES}
  )
  target_link_libraries(
    vulkan_sdpa_cache_update_test PRIVATE GTest::gtest_main vulkan_backend
                                          executorch_core
  )
  add_test(vulkan_sdpa_cache_update_test vulkan_sdpa_cache_update_test)

  add_executable(vulkan_sdpa_bench sdpa_bench.cpp)
  target_include_directories(vulkan_sdpa_bench PRIVATE ${COMMON_INCLUDES})
  target_link_libraries(
    vulkan_sdpa_bench PRIVATE vulkan_backend executorch_core
  )
endif()

if(TARGET vulkan_backend AND LIB_TORCH)
  vulkan_op_test(
    vulkan_sdpa_av_test ${CMAKE_CURRENT_SOURCE_DIR}/sdpa_av_test.cpp
  )
  add_library(test_utils ${CMAKE_CURRENT_SOURCE_DIR}/test_utils.cpp)
  target_include_directories(test_utils PRIVATE ${COMMON_INCLUDES})
  # ATen headers require C++20.
  set_target_properties(test_utils PROPERTIES CXX_STANDARD 20)
  target_link_libraries(
    test_utils PRIVATE vulkan_backend ${LIB_TORCH} ${LIB_TORCH_CPU}
  )

  find_library(
    CUSTOM_OPS_LIB custom_ops_aot_lib
    HINTS ${CMAKE_INSTALL_PREFIX}/executorch/extension/llm/custom_ops
  )
  if(CUSTOM_OPS_LIB)
    vulkan_op_test(
      vulkan_sdpa_test ${CMAKE_CURRENT_SOURCE_DIR}/sdpa_test.cpp
      ${CUSTOM_OPS_LIB} test_utils
    )
  else()
    message(
      STATUS "Skip building sdpa_test because custom_ops_aot_lib is not found"
    )
  endif()
  vulkan_op_test(
    vulkan_rope_test ${CMAKE_CURRENT_SOURCE_DIR}/rotary_embedding_test.cpp
    test_utils
  )
  vulkan_op_test(
    quantized_linear_test ${CMAKE_CURRENT_SOURCE_DIR}/quantized_linear_test.cpp
    test_utils
  )
  vulkan_op_test(
    adamw_step_test ${CMAKE_CURRENT_SOURCE_DIR}/adamw_step_test.cpp test_utils
  )
  vulkan_op_test(
    linear_dW_test ${CMAKE_CURRENT_SOURCE_DIR}/linear_dW_test.cpp test_utils
  )
  vulkan_op_test(
    fused_ce_test ${CMAKE_CURRENT_SOURCE_DIR}/fused_ce_test.cpp test_utils
  )
  vulkan_op_test(
    quantized_linear_backward_test
    ${CMAKE_CURRENT_SOURCE_DIR}/quantized_linear_backward_test.cpp test_utils
  )
  vulkan_op_test(
    q4gsw_requant_test ${CMAKE_CURRENT_SOURCE_DIR}/q4gsw_requant_test.cpp
    test_utils
  )

  resolve_python_executable()
  file(GLOB generator_utils CONFIGURE_DEPENDS
       ${CMAKE_CURRENT_SOURCE_DIR}/utils/*.py
  )

  function(generated_vulkan_op_test target yaml_dir)
    set(gen_dir ${CMAKE_CURRENT_BINARY_DIR}/${target}_gen)
    add_custom_command(
      OUTPUT ${gen_dir}/op_tests.cpp
      COMMAND
        ${PYTHON_EXECUTABLE} -m
        executorch.backends.vulkan.test.op_tests.generate_op_correctness_tests
        -o ${gen_dir} --tags-path ${yaml_dir}/tags.yaml --aten-yaml-path
        ${yaml_dir}/native_functions.yaml ${ARGN}
      WORKING_DIRECTORY ${EXECUTORCH_ROOT}/src
      DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_op_correctness_tests.py
              ${CMAKE_CURRENT_SOURCE_DIR}/cases.py ${generator_utils}
              ${yaml_dir}/tags.yaml ${yaml_dir}/native_functions.yaml
      VERBATIM
    )
    vulkan_op_test(${target} ${gen_dir}/op_tests.cpp)
  endfunction()

  if(TORCH_OPS_YAML_PATH)
    set(torch_ops_yaml_dir ${TORCH_OPS_YAML_PATH})
  else()
    find_path(
      torch_ops_yaml_dir native_functions.yaml
      PATHS ${TORCH_BASE_PATH}/../torchgen/packaged/ATen/native
            ${TORCH_BASE_PATH}/../aten/src/ATen/native
      NO_DEFAULT_PATH
    )
  endif()
  if(torch_ops_yaml_dir)
    generated_vulkan_op_test(
      vulkan_cat_test ${torch_ops_yaml_dir} --op aten.cat.default
    )
  else()
    message(STATUS "Set TORCH_OPS_YAML_PATH to build vulkan_cat_test")
  endif()

  if(TORCH_OPS_YAML_PATH)
    generated_vulkan_op_test(vulkan_op_correctness_tests ${TORCH_OPS_YAML_PATH})

    # Generated operator benchmarks require Google Benchmark.
    find_package(benchmark CONFIG)

    if(benchmark_FOUND)
      set(benchmark_gen_dir ${CMAKE_CURRENT_BINARY_DIR}/vk_gen_cpp)
      set(generated_benchmark_cpp ${benchmark_gen_dir}/op_benchmarks.cpp)

      add_custom_command(
        COMMENT "Generating Vulkan operator benchmarks"
        OUTPUT ${generated_benchmark_cpp}
        COMMAND
          ${PYTHON_EXECUTABLE} -m
          executorch.backends.vulkan.test.op_tests.generate_op_benchmarks -o
          ${benchmark_gen_dir} --tags-path ${TORCH_OPS_YAML_PATH}/tags.yaml
          --aten-yaml-path ${TORCH_OPS_YAML_PATH}/native_functions.yaml
        WORKING_DIRECTORY ${EXECUTORCH_ROOT}/src
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/generate_op_benchmarks.py
                ${CMAKE_CURRENT_SOURCE_DIR}/cases.py
                ${generator_utils}
                ${TORCH_OPS_YAML_PATH}/tags.yaml
                ${TORCH_OPS_YAML_PATH}/native_functions.yaml
        VERBATIM
      )

      vulkan_op_test(vulkan_op_benchmarks ${generated_benchmark_cpp} BENCHMARK)
    endif()
  else()
    message(
      STATUS
        "Skipping full operator correctness tests and benchmarks. Please specify TORCH_OPS_YAML_PATH to build these tests."
    )
  endif()
endif()
