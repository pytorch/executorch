# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

if(EXECUTORCH_BUILD_NATIVE_GGML)
  add_executable(et_audio et_audio.cpp)
  target_link_libraries(
    et_audio PRIVATE extension_audio_runtime native_ggml_engine
                     native_runner_utils ${_native_runner_gflags}
  )
  if(EXECUTORCH_BUILD_XNNPACK)
    target_link_libraries(et_audio PRIVATE extension_audio_pte)
  endif()
  install(TARGETS et_audio RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

if(EXECUTORCH_BUILD_NATIVE_VULKAN)
  add_executable(et_audio_vulkan et_audio.cpp)
  target_compile_definitions(et_audio_vulkan PRIVATE ET_AUDIO_USE_VULKAN)
  target_link_libraries(
    et_audio_vulkan PRIVATE extension_audio_runtime native_vulkan_engine
                            native_runner_utils ${_native_runner_gflags}
  )
  install(TARGETS et_audio_vulkan RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
