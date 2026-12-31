# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

find_package(Threads REQUIRED)

add_library(audio_worker_loop INTERFACE)
target_compile_features(audio_worker_loop INTERFACE cxx_std_20)
target_link_libraries(
  audio_worker_loop INTERFACE audio_server_frontend extension_audio_runtime
                              nlohmann_json::nlohmann_json Threads::Threads
)

add_library(audio_ggml_host STATIC audio_ggml_host.cpp)
target_compile_features(audio_ggml_host PRIVATE cxx_std_20)
target_compile_options(
  audio_ggml_host PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
                          $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>
)
target_include_directories(audio_ggml_host PRIVATE ${EXECUTORCH_ROOT}/..)
target_link_libraries(audio_ggml_host PRIVATE native_ggml_engine)

add_library(audio_worker_runtime STATIC audio_worker.cpp)
target_link_libraries(
  audio_worker_runtime
  PUBLIC audio_worker_loop
  PRIVATE audio_ggml_host
)
if(EXECUTORCH_BUILD_XNNPACK)
  target_link_libraries(audio_worker_runtime PRIVATE extension_audio_pte)
endif()

if(NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  add_executable(audio_worker audio_worker_main.cpp)
  target_link_libraries(
    audio_worker PRIVATE audio_worker_runtime ${_native_runner_gflags}
  )
  install(TARGETS audio_worker RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

option(EXECUTORCH_BUILD_AUDIO_PYBIND "Build ExecuTorch Audio Python bindings"
       OFF
)
if(EXECUTORCH_BUILD_AUDIO_PYBIND)
  add_subdirectory(
    ${EXECUTORCH_ROOT}/extension/audio/apps/python
    ${CMAKE_CURRENT_BINARY_DIR}/python_bindings
  )
endif()

if(EXECUTORCH_BUILD_TESTS)
  add_executable(test_audio_worker_loop test_audio_worker_loop.cpp)
  target_link_libraries(
    test_audio_worker_loop PRIVATE audio_worker_loop GTest::gtest_main
  )
  add_test(NAME test_audio_worker_loop COMMAND test_audio_worker_loop)
endif()
