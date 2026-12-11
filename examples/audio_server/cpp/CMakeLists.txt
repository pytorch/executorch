# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

cmake_minimum_required(VERSION 3.24)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(audio_server_workers)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(EXECUTORCH_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../..)
  find_package(executorch CONFIG REQUIRED)
  find_package(gflags REQUIRED)
  enable_testing()
endif()

find_package(Threads REQUIRED)

if(NOT TARGET nlohmann_json::nlohmann_json)
  find_package(nlohmann_json CONFIG QUIET)
endif()

add_library(audio_worker_loop INTERFACE)
target_compile_features(audio_worker_loop INTERFACE cxx_std_20)
target_include_directories(
  audio_worker_loop INTERFACE $<BUILD_INTERFACE:${EXECUTORCH_ROOT}/..>
)
target_link_libraries(
  audio_worker_loop INTERFACE extension_audio_native Threads::Threads
)
if(TARGET nlohmann_json::nlohmann_json)
  target_link_libraries(
    audio_worker_loop INTERFACE nlohmann_json::nlohmann_json
  )
else()
  target_include_directories(
    audio_worker_loop
    INTERFACE
      ${EXECUTORCH_ROOT}/extension/llm/tokenizers/third-party/json/single_include
  )
endif()

if(TARGET gflags::gflags)
  set(_audio_worker_gflags gflags::gflags)
elseif(TARGET gflags)
  set(_audio_worker_gflags gflags)
elseif(DEFINED _native_runner_gflags)
  set(_audio_worker_gflags ${_native_runner_gflags})
else()
  find_package(gflags REQUIRED)
  if(TARGET gflags::gflags)
    set(_audio_worker_gflags gflags::gflags)
  else()
    set(_audio_worker_gflags gflags)
  endif()
endif()

add_executable(audio_worker audio_worker_main.cpp)
target_link_libraries(
  audio_worker PRIVATE audio_worker_loop native_ggml_engine
                       ${_audio_worker_gflags}
)
target_compile_options(
  audio_worker PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
                       $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>
)
install(TARGETS audio_worker RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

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
  add_executable(test_audio_worker_loop test_audio_worker_loop.cpp)
  target_link_libraries(
    test_audio_worker_loop PRIVATE audio_worker_loop GTest::gtest_main
  )
  target_compile_options(
    test_audio_worker_loop
    PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>
  )
  add_test(NAME test_audio_worker_loop COMMAND test_audio_worker_loop)
endif()

option(
  EXECUTORCH_AUDIO_SERVER_PYTHON_TESTS
  "Run Python audio server tests via ctest (requires Python test dependencies)"
  OFF
)
if(EXECUTORCH_AUDIO_SERVER_PYTHON_TESTS)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(_python_tests ${CMAKE_CURRENT_SOURCE_DIR}/../python/tests)
  add_test(
    NAME audio_server_python_tests
    COMMAND
      ${CMAKE_COMMAND} -E env "PYTHONPATH=${EXECUTORCH_ROOT}/.."
      ${Python3_EXECUTABLE} -m pytest -q ${_python_tests}
  )
  set_tests_properties(audio_server_python_tests PROPERTIES TIMEOUT 120)
endif()
