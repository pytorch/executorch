# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

add_executable(et_audio et_audio.cpp)
target_link_libraries(
  et_audio PRIVATE extension_audio_native native_ggml_engine
                     ${_native_runner_gflags}
)
if(EXECUTORCH_BUILD_XNNPACK)
  target_compile_definitions(et_audio PRIVATE TTS_WITH_PTE)
  target_link_libraries(
    et_audio PRIVATE xnnpack_backend optimized_native_cpu_ops_lib
                     $<LINK_LIBRARY:WHOLE_ARCHIVE,custom_ops> extension_threadpool
  )
endif()
target_compile_options(
  et_audio PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
                     $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>
)
install(TARGETS et_audio RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
