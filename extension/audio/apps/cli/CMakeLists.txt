# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

add_executable(et_audio et_audio.cpp)
target_link_libraries(
  et_audio PRIVATE extension_audio_runtime native_ggml_engine
                   ${_native_runner_gflags}
)
if(EXECUTORCH_BUILD_XNNPACK)
  target_link_libraries(et_audio PRIVATE extension_audio_pte)
endif()
install(TARGETS et_audio RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
