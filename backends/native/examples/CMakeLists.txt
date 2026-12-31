# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

if(NOT TARGET gflags AND NOT TARGET gflags::gflags)
  find_package(gflags REQUIRED)
endif()
if(TARGET gflags::gflags)
  set(_native_runner_gflags gflags::gflags)
else()
  set(_native_runner_gflags gflags)
endif()

add_subdirectory(runner_utils)
if(EXECUTORCH_BUILD_NATIVE_VISION_RUNNER)
  add_subdirectory(vision)
endif()
if(EXECUTORCH_BUILD_NATIVE_TTS_RUNNER)
  add_subdirectory(
    ${EXECUTORCH_ROOT}/extension/audio/runtime
    ${CMAKE_CURRENT_BINARY_DIR}/extension_audio_runtime
  )
  add_subdirectory(
    ${EXECUTORCH_ROOT}/extension/audio/apps/cli ${CMAKE_CURRENT_BINARY_DIR}/tts
  )
  add_subdirectory(
    ${EXECUTORCH_ROOT}/extension/audio/apps/server/frontend
    ${CMAKE_CURRENT_BINARY_DIR}/audio_server_frontend
  )
  if(EXECUTORCH_BUILD_NATIVE_GGML)
    add_subdirectory(
      ${EXECUTORCH_ROOT}/extension/audio/apps/server/cpp
      ${CMAKE_CURRENT_BINARY_DIR}/audio_server
    )
  endif()
  add_subdirectory(
    ${EXECUTORCH_ROOT}/extension/audio/apps/server/cpp_server
    ${CMAKE_CURRENT_BINARY_DIR}/audio_cpp_server
  )
endif()
if(EXECUTORCH_BUILD_NATIVE_LLM_RUNNER)
  add_subdirectory(hf_llm/runtime)
endif()
