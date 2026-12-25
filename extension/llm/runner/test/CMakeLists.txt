# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# This file should be formatted with
# ~~~
# cmake-format -i CMakeLists.txt
# ~~~
# It should also be cmake-lint clean.
#

cmake_minimum_required(VERSION 3.19)

set(EXECUTORCH_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../../..)

include(${EXECUTORCH_ROOT}/tools/cmake/Test.cmake)

set(_test_srcs
    test_generation_config.cpp
    test_model_metadata.cpp
    test_text_llm_runner.cpp
    test_text_prefiller.cpp
    test_text_decoder_runner.cpp
    test_multimodal_input.cpp
    test_multimodal_runner.cpp
    test_text_stream.cpp
    test_util.cpp
    test_wav_loader.cpp
)

# Add LSan stub for Apple platforms
if(APPLE)
  list(APPEND _test_srcs lsan_stub.cpp)
endif()

# Each fixture's path reaches the test as ET_MODEL_METADATA_<NAME>_PATH.
set(_metadata_fixtures
    full
    last
    selected
    invalid_context
    invalid_prefill
    invalid_vocab
    missing
    geometry_wrong_type
    geometry_mismatched
    geometry_invalid_heads
    geometry_invalid_dims
    geometry_invalid_windows
    geometry_empty
    offgraph_kv_formats
    offgraph_kv_formats_empty
    offgraph_kv_formats_unknown
)
set(_metadata_pte_files)
set(_metadata_environment)
foreach(_fixture ${_metadata_fixtures})
  set(_pte "${CMAKE_CURRENT_BINARY_DIR}/ModelMetadata_${_fixture}.pte")
  string(TOUPPER ${_fixture} _name)
  list(APPEND _metadata_pte_files ${_pte})
  list(APPEND _metadata_environment "ET_MODEL_METADATA_${_name}_PATH=${_pte}")
endforeach()
add_custom_command(
  OUTPUT ${_metadata_pte_files}
  # Run against the installed executorch (which stages exir/_serialize/*.fbs at
  # install time). Do NOT prepend the source tree to PYTHONPATH: it shadows the
  # installed package with a source copy that lacks the staged .fbs, breaking
  # to_executorch() under a non-editable install.
  COMMAND
    ${PYTHON_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/export_model_metadata.py
    --outdir ${CMAKE_CURRENT_BINARY_DIR}
  WORKING_DIRECTORY ${EXECUTORCH_ROOT}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/export_model_metadata.py
          ${EXECUTORCH_ROOT}/extension/llm/export/model_metadata.py
)
add_custom_target(
  generated_model_metadata_test_files DEPENDS ${_metadata_pte_files}
)

et_cxx_test(
  test_runner SOURCES ${_test_srcs} EXTRA_LIBS executorch extension_llm_runner
)
add_dependencies(test_runner generated_model_metadata_test_files)
set_property(TEST test_runner PROPERTY ENVIRONMENT ${_metadata_environment})
if(TARGET portable_kernels AND TARGET portable_ops_lib)
  target_link_libraries(test_runner portable_kernels portable_ops_lib)
  set(_token_pte_files
      "${CMAKE_CURRENT_BINARY_DIR}/static_int32.pte"
      "${CMAKE_CURRENT_BINARY_DIR}/kv_int32.pte"
      "${CMAKE_CURRENT_BINARY_DIR}/static_int64.pte"
      "${CMAKE_CURRENT_BINARY_DIR}/kv_int64.pte"
      "${CMAKE_CURRENT_BINARY_DIR}/cache_position_int32.pte"
      "${CMAKE_CURRENT_BINARY_DIR}/cache_position_int64.pte"
      "${CMAKE_CURRENT_BINARY_DIR}/multimodal_int32.pte"
      "${CMAKE_CURRENT_BINARY_DIR}/multimodal_int64.pte"
      "${CMAKE_CURRENT_BINARY_DIR}/multimodal_vector_int32.pte"
      "${CMAKE_CURRENT_BINARY_DIR}/multimodal_vector_int64.pte"
      "${CMAKE_CURRENT_BINARY_DIR}/factory_prefill_decode_int32.pte"
  )
  add_custom_command(
    OUTPUT ${_token_pte_files}
    COMMAND
      ${PYTHON_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/export_token_runner_models.py --outdir
      ${CMAKE_CURRENT_BINARY_DIR}
    WORKING_DIRECTORY ${EXECUTORCH_ROOT}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/export_token_runner_models.py
  )
  add_custom_target(generated_token_runner_models DEPENDS ${_token_pte_files})
  add_dependencies(test_runner generated_token_runner_models)

  set_property(
    TEST test_runner
    APPEND
    PROPERTY
      ENVIRONMENT
      "ET_STATIC_INT32_PATH=${CMAKE_CURRENT_BINARY_DIR}/static_int32.pte"
      "ET_KV_INT32_PATH=${CMAKE_CURRENT_BINARY_DIR}/kv_int32.pte"
      "ET_STATIC_INT64_PATH=${CMAKE_CURRENT_BINARY_DIR}/static_int64.pte"
      "ET_KV_INT64_PATH=${CMAKE_CURRENT_BINARY_DIR}/kv_int64.pte"
      "ET_CACHE_POSITION_INT32_PATH=${CMAKE_CURRENT_BINARY_DIR}/cache_position_int32.pte"
      "ET_CACHE_POSITION_INT64_PATH=${CMAKE_CURRENT_BINARY_DIR}/cache_position_int64.pte"
      "ET_MULTIMODAL_INT32_PATH=${CMAKE_CURRENT_BINARY_DIR}/multimodal_int32.pte"
      "ET_MULTIMODAL_INT64_PATH=${CMAKE_CURRENT_BINARY_DIR}/multimodal_int64.pte"
      "ET_MULTIMODAL_VECTOR_INT32_PATH=${CMAKE_CURRENT_BINARY_DIR}/multimodal_vector_int32.pte"
      "ET_MULTIMODAL_VECTOR_INT64_PATH=${CMAKE_CURRENT_BINARY_DIR}/multimodal_vector_int64.pte"
      "ET_FACTORY_PREFILL_DECODE_INT32_PATH=${CMAKE_CURRENT_BINARY_DIR}/factory_prefill_decode_int32.pte"
  )
else()
  message(
    WARNING
      "Portable kernel targets are absent: typed token runner fixtures and execution tests are disabled."
  )
endif()

# Override sanitizer to this issue:
# https://github.com/abseil/abseil-cpp/issues/841 Root issue:
# https://github.com/llvm/llvm-project/issues/16778
if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  target_link_options(test_runner PUBLIC --rtlib=compiler-rt)
endif()
