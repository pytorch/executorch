# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

cmake_minimum_required(VERSION 3.24)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(audio_server_frontend)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(EXECUTORCH_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../../../..)
  find_package(executorch CONFIG REQUIRED)
  enable_testing()
endif()

find_package(Threads REQUIRED)
if(NOT TARGET nlohmann_json::nlohmann_json)
  find_package(nlohmann_json CONFIG QUIET)
endif()

add_library(audio_server_frontend STATIC log_mel.cpp)
target_compile_features(audio_server_frontend PUBLIC cxx_std_20)
target_include_directories(
  audio_server_frontend
  PUBLIC $<BUILD_INTERFACE:${EXECUTORCH_ROOT}/..>
  PRIVATE "${EXECUTORCH_ROOT}/third-party/pocketfft"
)
target_link_libraries(
  audio_server_frontend PRIVATE executorch_core Threads::Threads
)
target_compile_definitions(
  audio_server_frontend
  PRIVATE $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:POCKETFFT_USE_POSIX_MEMALIGN>
)
if(TARGET nlohmann_json::nlohmann_json)
  target_link_libraries(
    audio_server_frontend PRIVATE nlohmann_json::nlohmann_json
  )
else()
  target_include_directories(
    audio_server_frontend
    PRIVATE
      ${EXECUTORCH_ROOT}/extension/llm/tokenizers/third-party/json/single_include
  )
endif()
target_compile_options(
  audio_server_frontend PUBLIC $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
                               $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>
)

if(EXECUTORCH_BUILD_TESTS OR CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  if(NOT TARGET GTest::gtest_main)
    find_package(GTest CONFIG QUIET)
    if(NOT TARGET GTest::gtest_main)
      add_subdirectory(
        ${EXECUTORCH_ROOT}/third-party/googletest
        ${CMAKE_CURRENT_BINARY_DIR}/googletest EXCLUDE_FROM_ALL
      )
    endif()
  endif()
  add_executable(test_audio_frontend tests/test_audio_frontend.cpp)
  target_link_libraries(
    test_audio_frontend PRIVATE audio_server_frontend GTest::gtest_main
  )
  add_test(NAME test_audio_frontend COMMAND test_audio_frontend)
  add_executable(log_mel_cli tests/log_mel_cli.cpp)
  target_link_libraries(log_mel_cli PRIVATE audio_server_frontend)
endif()
