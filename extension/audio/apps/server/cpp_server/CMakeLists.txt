# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

cmake_minimum_required(VERSION 3.24)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(audio_cpp_server)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(EXECUTORCH_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../../../..)
  enable_testing()
endif()

if(NOT UNIX)
  message(STATUS "Skipping audio_server: POSIX sockets/pipes required")
  return()
endif()

find_package(Threads REQUIRED)

if(NOT TARGET nlohmann_json::nlohmann_json)
  find_package(nlohmann_json CONFIG QUIET)
endif()

add_library(
  audio_server_cpp_lib STATIC http_server.cpp server.cpp thread_worker.cpp
                              worker_client.cpp
)
target_compile_features(audio_server_cpp_lib PUBLIC cxx_std_20)
target_include_directories(
  audio_server_cpp_lib PUBLIC $<BUILD_INTERFACE:${EXECUTORCH_ROOT}/..>
)
target_link_libraries(audio_server_cpp_lib PUBLIC Threads::Threads)
if(TARGET nlohmann_json::nlohmann_json)
  target_link_libraries(
    audio_server_cpp_lib PUBLIC nlohmann_json::nlohmann_json
  )
else()
  target_include_directories(
    audio_server_cpp_lib
    PUBLIC
      ${EXECUTORCH_ROOT}/extension/llm/tokenizers/third-party/json/single_include
  )
endif()
target_compile_options(audio_server_cpp_lib PUBLIC -fexceptions)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  add_executable(audio_server main.cpp)
  target_link_libraries(audio_server PRIVATE audio_server_cpp_lib)
  if(TARGET audio_worker)
    set_target_properties(
      audio_server PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                              $<TARGET_FILE_DIR:audio_worker>
    )
  endif()
  install(TARGETS audio_server RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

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

  add_executable(mock_audio_worker_cpp tests/mock_worker_main.cpp)
  target_compile_features(mock_audio_worker_cpp PRIVATE cxx_std_20)
  if(TARGET nlohmann_json::nlohmann_json)
    target_link_libraries(
      mock_audio_worker_cpp PRIVATE nlohmann_json::nlohmann_json
    )
  else()
    target_include_directories(
      mock_audio_worker_cpp
      PRIVATE
        ${EXECUTORCH_ROOT}/extension/llm/tokenizers/third-party/json/single_include
    )
  endif()
  target_compile_options(mock_audio_worker_cpp PRIVATE -fexceptions)

  add_executable(test_audio_server_cpp tests/test_audio_server.cpp)
  target_link_libraries(
    test_audio_server_cpp PRIVATE audio_server_cpp_lib GTest::gtest_main
  )
  if(TARGET audio_worker_loop)
    target_compile_definitions(
      test_audio_server_cpp PRIVATE EXECUTORCH_AUDIO_SERVER_TEST_WORKER_LOOP
    )
    target_link_libraries(test_audio_server_cpp PRIVATE audio_worker_loop)
  else()
    message(
      STATUS
        "Skipping in-process worker tests in test_audio_server_cpp: audio_worker_loop unavailable"
    )
  endif()
  add_dependencies(test_audio_server_cpp mock_audio_worker_cpp)
  add_test(NAME test_audio_server_cpp COMMAND test_audio_server_cpp)
  set_tests_properties(
    test_audio_server_cpp
    PROPERTIES ENVIRONMENT
               "MOCK_AUDIO_WORKER=$<TARGET_FILE:mock_audio_worker_cpp>" TIMEOUT
               120
  )
endif()
