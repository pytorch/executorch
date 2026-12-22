# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# MLX backend tests

# Strict compiler flags for the test runner — mlxdelegate uses PRIVATE so these
# don't propagate to downstream consumers
set(_mlx_test_compile_options -Wall -Werror -Wconversion -Wsign-conversion
                              -Wshorten-64-to-32
)

# Sanitizers are inherited from parent via EXECUTORCH_MLX_ENABLE_SANITIZERS
if(EXECUTORCH_MLX_ENABLE_SANITIZERS)
  list(APPEND _mlx_test_compile_options -fsanitize=address,undefined
       -fno-omit-frame-pointer
  )
endif()

# Op test runner - generic test binary for testing individual ops
add_executable(op_test_runner op_test_runner.cpp)

target_compile_options(op_test_runner PRIVATE ${_mlx_test_compile_options})
if(EXECUTORCH_MLX_ENABLE_SANITIZERS)
  target_link_options(op_test_runner PRIVATE ${_mlx_sanitizer_link_options})
endif()

target_link_libraries(
  op_test_runner PRIVATE extension_module extension_tensor executorch
                         mlxdelegate mlx extension_llm_cache
)

# --------------------------------------------------------------------------
# Compile-only strict warnings test for delegate headers
#
# Verifies MLXExecutor.h, MLXInterpreter.h, MLXLoader.h compile cleanly under
# -Wconversion -Wsign-conversion -Wshorten-64-to-32 -Werror. ExecuTorch and MLX
# headers are suppressed via pragma in the source file. This target is never
# linked or run — a successful compile is the test.
# --------------------------------------------------------------------------
add_library(strict_compile_test OBJECT strict_compile_test.cpp)
target_compile_options(strict_compile_test PRIVATE ${_mlx_test_compile_options})
target_include_directories(
  strict_compile_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../runtime
)
target_link_libraries(
  strict_compile_test PRIVATE mlx_schema executorch_core mlx
)
add_dependencies(op_test_runner strict_compile_test)

# Multi-threaded inference test
include(${EXECUTORCH_ROOT}/tools/cmake/Test.cmake)

et_cxx_test(
  mlx_speculative_ops_test
  SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/mlx_speculative_ops_test.cpp
  EXTRA_LIBS
  mlxdelegate
  mlx_schema
  mlx
)
target_include_directories(
  mlx_speculative_ops_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../runtime
)
set_tests_properties(
  mlx_speculative_ops_test PROPERTIES ENVIRONMENT "MLX_ENABLE_TF32=1"
)
add_test(NAME mlx_speculative_ops_fp32_test COMMAND mlx_speculative_ops_test
                                                    "--gtest_filter=*/Float32"
)
set_tests_properties(
  mlx_speculative_ops_fp32_test PROPERTIES ENVIRONMENT "MLX_ENABLE_TF32=0"
)
if(EXECUTORCH_MLX_ENABLE_SANITIZERS)
  target_compile_options(
    mlx_speculative_ops_test PRIVATE -fsanitize=address,undefined
                                     -fno-omit-frame-pointer
  )
  target_link_options(
    mlx_speculative_ops_test PRIVATE ${_mlx_sanitizer_link_options}
  )
endif()

et_cxx_test(
  mlx_index_ops_test
  SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/mlx_index_ops_test.cpp
  EXTRA_LIBS
  mlxdelegate
  mlx_schema
  mlx
)
target_include_directories(
  mlx_index_ops_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../runtime
)
if(EXECUTORCH_MLX_ENABLE_SANITIZERS)
  target_compile_options(
    mlx_index_ops_test PRIVATE -fsanitize=address,undefined
                               -fno-omit-frame-pointer
  )
  target_link_options(mlx_index_ops_test PRIVATE ${_mlx_sanitizer_link_options})
endif()

if(APPLE)
  et_cxx_test(
    mlx_metallib_path_test SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/mlx_metallib_path_test.mm
    ${CMAKE_CURRENT_LIST_DIR}/../runtime/SwiftPMMetallibPath.mm
  )
  target_include_directories(
    mlx_metallib_path_test PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../runtime
  )
  set_source_files_properties(
    ${CMAKE_CURRENT_LIST_DIR}/mlx_metallib_path_test.mm
    ${CMAKE_CURRENT_LIST_DIR}/../runtime/SwiftPMMetallibPath.mm
    PROPERTIES COMPILE_FLAGS "-fobjc-arc"
  )
  if(EXECUTORCH_MLX_ENABLE_SANITIZERS)
    target_compile_options(
      mlx_metallib_path_test PRIVATE -fsanitize=address,undefined
                                     -fno-omit-frame-pointer
    )
    target_link_options(
      mlx_metallib_path_test PRIVATE ${_mlx_sanitizer_link_options}
    )
  endif()
  target_link_libraries(mlx_metallib_path_test ${FOUNDATION_FRAMEWORK})
endif()

et_cxx_test(
  multi_thread_test_runner
  SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/multi_thread_test_runner.cpp
  EXTRA_LIBS
  extension_module
  extension_tensor
  mlxdelegate
)

# Add sanitizer link flags to multi_thread_test_runner if enabled
if(EXECUTORCH_MLX_ENABLE_SANITIZERS)
  target_link_options(
    multi_thread_test_runner PRIVATE ${_mlx_sanitizer_link_options}
  )
endif()

# Per-session mutable-state manager unit test (no model/tokenizer needed).
add_executable(mlx_mutable_state_test mlx_mutable_state_test.cpp)
target_include_directories(
  mlx_mutable_state_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../runtime
)
target_link_libraries(
  mlx_mutable_state_test PRIVATE mlxdelegate mlx_schema mlx executorch_core
)
if(EXECUTORCH_MLX_ENABLE_SANITIZERS)
  target_compile_options(
    mlx_mutable_state_test PRIVATE -fsanitize=address,undefined
                                   -fno-omit-frame-pointer
  )
  target_link_options(
    mlx_mutable_state_test PRIVATE ${_mlx_sanitizer_link_options}
  )
endif()
add_test(NAME mlx_mutable_state COMMAND mlx_mutable_state_test)

# Lazy-graph evaluation threshold (kEvalThresholdBytesKey). Drives the
# interpreter over hand-built programs; no model/tokenizer needed.
et_cxx_test(
  mlx_eval_threshold_test
  SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/mlx_eval_threshold_test.cpp
  EXTRA_LIBS
  mlxdelegate
  mlx_schema
  mlx
)
target_include_directories(
  mlx_eval_threshold_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../runtime
)
if(EXECUTORCH_MLX_ENABLE_SANITIZERS)
  target_compile_options(
    mlx_eval_threshold_test PRIVATE -fsanitize=address,undefined
                                    -fno-omit-frame-pointer
  )
  target_link_options(
    mlx_eval_threshold_test PRIVATE ${_mlx_sanitizer_link_options}
  )
endif()

# Buffer cache limit (kCacheLimitBytesKey). Sets the backend option directly; no
# model/tokenizer needed.
et_cxx_test(
  mlx_cache_limit_test
  SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/mlx_cache_limit_test.cpp
  EXTRA_LIBS
  mlxdelegate
  mlx
)
if(EXECUTORCH_MLX_ENABLE_SANITIZERS)
  target_compile_options(
    mlx_cache_limit_test PRIVATE -fsanitize=address,undefined
                                 -fno-omit-frame-pointer
  )
  target_link_options(
    mlx_cache_limit_test PRIVATE ${_mlx_sanitizer_link_options}
  )
endif()

# Temp-slot release. Drives the interpreter over hand-built programs; no
# model/tokenizer needed.
et_cxx_test(
  mlx_temp_release_test
  SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/mlx_temp_release_test.cpp
  EXTRA_LIBS
  mlxdelegate
  mlx_schema
  mlx
)
target_include_directories(
  mlx_temp_release_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../runtime
)
if(EXECUTORCH_MLX_ENABLE_SANITIZERS)
  target_compile_options(
    mlx_temp_release_test PRIVATE -fsanitize=address,undefined
                                  -fno-omit-frame-pointer
  )
  target_link_options(
    mlx_temp_release_test PRIVATE ${_mlx_sanitizer_link_options}
  )
endif()

# MetalKernelNode kernel-function reuse across nodes and executions. Drives the
# interpreter over hand-built programs; no model/tokenizer needed.
et_cxx_test(
  mlx_metal_kernel_reuse_test
  SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/mlx_metal_kernel_reuse_test.cpp
  EXTRA_LIBS
  mlxdelegate
  mlx_schema
  mlx
)
target_include_directories(
  mlx_metal_kernel_reuse_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../runtime
)
if(ET_MLX_ALLOW_CUSTOM_KERNEL_EXECUTION)
  target_compile_definitions(
    mlx_metal_kernel_reuse_test PRIVATE ET_MLX_ALLOW_CUSTOM_KERNEL_EXECUTION
  )
endif()
if(EXECUTORCH_MLX_ENABLE_SANITIZERS)
  target_compile_options(
    mlx_metal_kernel_reuse_test PRIVATE -fsanitize=address,undefined
                                        -fno-omit-frame-pointer
  )
  target_link_options(
    mlx_metal_kernel_reuse_test PRIVATE ${_mlx_sanitizer_link_options}
  )
endif()

# Built-in cache kernel chains: registration and binding, matching, and a chain
# run over a staged write by the interpreter.
et_cxx_test(
  mlx_cache_kernel_test
  SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/mlx_cache_kernel_test.cpp
  EXTRA_LIBS
  mlxdelegate
  mlx_schema
  mlx
  extension_llm_cache
)
target_include_directories(
  mlx_cache_kernel_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../runtime
)
if(EXECUTORCH_MLX_ENABLE_SANITIZERS)
  target_compile_options(
    mlx_cache_kernel_test PRIVATE -fsanitize=address,undefined
                                  -fno-omit-frame-pointer
  )
  target_link_options(
    mlx_cache_kernel_test PRIVATE ${_mlx_sanitizer_link_options}
  )
endif()

# Generated cache kernel sources to compile into a test of their own, relative
# to the ExecuTorch root: each must build and register its chains. CI names the
# checked-in ones, which the backend does not build in.
set(ET_MLX_TEST_CACHE_KERNEL_SOURCES
    ""
    CACHE
      STRING
      "Generated cache kernel sources to build into mlx_cache_kernel_sources_test"
)
if(ET_MLX_TEST_CACHE_KERNEL_SOURCES)
  set(_mlx_test_cache_kernel_sources)
  foreach(_src IN LISTS ET_MLX_TEST_CACHE_KERNEL_SOURCES)
    get_filename_component(
      _src "${_src}" ABSOLUTE BASE_DIR "${EXECUTORCH_ROOT}"
    )
    list(APPEND _mlx_test_cache_kernel_sources "${_src}")
  endforeach()
  list(LENGTH _mlx_test_cache_kernel_sources
       _mlx_test_cache_kernel_source_count
  )
  et_cxx_test(
    mlx_cache_kernel_sources_test
    SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/mlx_cache_kernel_sources_test.cpp
    ${_mlx_test_cache_kernel_sources}
    EXTRA_LIBS
    mlxdelegate
    mlx_schema
    mlx
    extension_llm_cache
  )
  target_include_directories(
    mlx_cache_kernel_sources_test
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../runtime
  )
  target_compile_definitions(
    mlx_cache_kernel_sources_test
    PRIVATE
      ET_MLX_TEST_CACHE_KERNEL_SOURCE_COUNT=${_mlx_test_cache_kernel_source_count}
  )
endif()

et_cxx_test(
  mlx_batch_control_test
  SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/mlx_batch_control_test.cpp
  EXTRA_LIBS
  mlxdelegate
  mlx_schema
  mlx
  extension_llm_cache
)
target_include_directories(
  mlx_batch_control_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../runtime
)
if(EXECUTORCH_MLX_ENABLE_SANITIZERS)
  target_compile_options(
    mlx_batch_control_test PRIVATE -fsanitize=address,undefined
                                   -fno-omit-frame-pointer
  )
  target_link_options(
    mlx_batch_control_test PRIVATE ${_mlx_sanitizer_link_options}
  )
endif()

et_cxx_test(
  mlx_sequence_control_test
  SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/mlx_sequence_control_test.cpp
  EXTRA_LIBS
  mlxdelegate
  mlx_schema
  mlx
  extension_llm_cache
)
# Cache lifecycle tests use strict FP32 oracles; primitive tests cover TF32.
set_tests_properties(
  mlx_batch_control_test mlx_sequence_control_test
  PROPERTIES ENVIRONMENT "MLX_ENABLE_TF32=0"
)
target_include_directories(
  mlx_sequence_control_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../runtime
)
if(EXECUTORCH_MLX_ENABLE_SANITIZERS)
  target_compile_options(
    mlx_sequence_control_test PRIVATE -fsanitize=address,undefined
                                      -fno-omit-frame-pointer
  )
  target_link_options(
    mlx_sequence_control_test PRIVATE ${_mlx_sanitizer_link_options}
  )
endif()
