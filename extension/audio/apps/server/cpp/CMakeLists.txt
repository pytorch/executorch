# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

find_package(Threads REQUIRED)

add_library(audio_worker_loop INTERFACE)
target_compile_features(audio_worker_loop INTERFACE cxx_std_20)
target_link_libraries(
  audio_worker_loop INTERFACE extension_audio_runtime
                              nlohmann_json::nlohmann_json Threads::Threads
)

add_executable(audio_worker audio_worker_main.cpp)
target_link_libraries(
  audio_worker PRIVATE audio_worker_loop native_ggml_engine
                       ${_native_runner_gflags}
)
if(EXECUTORCH_BUILD_XNNPACK)
  target_link_libraries(audio_worker PRIVATE extension_audio_pte)
endif()
install(TARGETS audio_worker RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

if(EXECUTORCH_BUILD_TESTS)
  add_executable(test_audio_worker_loop test_audio_worker_loop.cpp)
  target_link_libraries(
    test_audio_worker_loop PRIVATE audio_worker_loop GTest::gtest_main
  )
  add_test(NAME test_audio_worker_loop COMMAND test_audio_worker_loop)
endif()
