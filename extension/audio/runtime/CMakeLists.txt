# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

if(NOT TARGET tokenizers::tokenizers)
  if(EXISTS "${EXECUTORCH_ROOT}/extension/llm/tokenizers/CMakeLists.txt")
    set(SUPPORT_REGEX_LOOKAHEAD ON)
    add_subdirectory(
      ${EXECUTORCH_ROOT}/extension/llm/tokenizers
      ${CMAKE_CURRENT_BINARY_DIR}/tokenizers
    )
  else()
    find_package(tokenizers CONFIG REQUIRED)
  endif()
endif()

add_library(
  extension_audio_runtime STATIC
  AudioModelDir.cpp
  common/ModelIo.cpp
  common/NoiseGenerator.cpp
  common/Program.cpp
  common/Tensors.cpp
  common/Text.cpp
  models/components/flow_lm/FlowLm.cpp
  models/components/mimi/Mimi.cpp
  models/phonon/PhononModel.cpp
  models/pocket_tts/PocketTtsModel.cpp
  tts/TtsModel.cpp
  tts/TtsModels.cpp
  tts/TtsProfile.cpp
)
target_compile_features(extension_audio_runtime PUBLIC cxx_std_20)
target_compile_options(
  extension_audio_runtime PUBLIC $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
                                 $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>
)
target_include_directories(
  extension_audio_runtime PUBLIC $<BUILD_INTERFACE:${EXECUTORCH_ROOT}/..>
)
target_link_libraries(
  extension_audio_runtime PUBLIC native_api tokenizers::tokenizers
)

if(EXECUTORCH_BUILD_XNNPACK)
  target_sources(
    extension_audio_runtime PRIVATE PteModelDir.cpp common/PteProgram.cpp
  )
  target_link_libraries(
    extension_audio_runtime
    PUBLIC extension_module
    PRIVATE extension_tensor
  )

  add_library(extension_audio_pte INTERFACE)
  target_compile_definitions(extension_audio_pte INTERFACE TTS_WITH_PTE)
  target_link_libraries(
    extension_audio_pte
    INTERFACE xnnpack_backend optimized_native_cpu_ops_lib
              $<LINK_LIBRARY:WHOLE_ARCHIVE,custom_ops> extension_threadpool
  )
endif()

if(EXECUTORCH_BUILD_TESTS)
  add_executable(
    extension_audio_runtime_test
    test/AudioModelDirTest.cpp
    common/test/NoiseGeneratorTest.cpp
    common/test/ProgramTest.cpp
    common/test/TextTest.cpp
    models/phonon/test/PhononModelTest.cpp
    models/pocket_tts/test/PocketTtsModelTest.cpp
    tts/test/TtsModelTest.cpp
    tts/test/TtsProfileTest.cpp
  )
  target_link_libraries(
    extension_audio_runtime_test PRIVATE extension_audio_runtime native_package
                                         native_graph_schema GTest::gtest_main
  )
  if(EXECUTORCH_BUILD_XNNPACK)
    target_compile_definitions(extension_audio_runtime_test PRIVATE TTS_WITH_PTE)
  endif()
  add_dependencies(extension_audio_runtime_test native_graph_schema_gen)
  add_test(NAME extension_audio_runtime_test
           COMMAND extension_audio_runtime_test
  )
endif()
