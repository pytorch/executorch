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
  extension_audio_native STATIC
  AudioModelDir.cpp
  common/ModelIo.cpp
  common/NoiseGenerator.cpp
  common/Program.cpp
  common/Tensors.cpp
  common/Text.cpp
  models/components/flow_lm/FlowLm.cpp
  models/components/mimi/Mimi.cpp
  models/phonon/PhononModel.cpp
  tts/TtsModel.cpp
  tts/TtsModels.cpp
)
target_compile_features(extension_audio_native PUBLIC cxx_std_20)
target_compile_options(
  extension_audio_native
  PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
          $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>
)
target_include_directories(
  extension_audio_native PUBLIC $<BUILD_INTERFACE:${EXECUTORCH_ROOT}/..>
)
target_link_libraries(
  extension_audio_native PUBLIC native_api tokenizers::tokenizers
)

if(EXECUTORCH_BUILD_XNNPACK)
  target_sources(
    extension_audio_native PRIVATE PteModelDir.cpp common/PteProgram.cpp
  )
  target_link_libraries(
    extension_audio_native PUBLIC extension_module PRIVATE extension_tensor
  )
endif()

if(EXECUTORCH_BUILD_TESTS)
  add_executable(
    extension_audio_native_test
    test/AudioModelDirTest.cpp
    common/test/NoiseGeneratorTest.cpp
    common/test/TextTest.cpp
    models/phonon/test/PhononModelTest.cpp
    tts/test/TtsModelTest.cpp
  )
  target_link_libraries(
    extension_audio_native_test PRIVATE extension_audio_native native_package
                                        native_graph_schema GTest::gtest_main
  )
  add_dependencies(extension_audio_native_test native_graph_schema_gen)
  add_test(NAME extension_audio_native_test
           COMMAND extension_audio_native_test
  )
  target_compile_options(
    extension_audio_native_test
    PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>
  )
endif()
