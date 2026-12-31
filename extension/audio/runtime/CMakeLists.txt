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
  AudioPackage.cpp
  asr/AsrGeneration.cpp
  asr/AsrModel.cpp
  asr/AsrModels.cpp
  common/Choices.cpp
  common/ModelIo.cpp
  common/NoiseGenerator.cpp
  common/Program.cpp
  common/Tensors.cpp
  common/Text.cpp
  models/components/flow_lm/FlowLm.cpp
  models/components/mimi/Mimi.cpp
  models/phonon/PhononModel.cpp
  models/phonon/PhononTextNormalizer.cpp
  models/pocket_tts/PocketTtsModel.cpp
  models/pocket_tts/PocketTtsText.cpp
  models/pocket_tts/PocketTtsTextNormalizer.cpp
  models/qwen3_tts/Qwen3TtsModel.cpp
  models/supertonic/SupertonicModel.cpp
  models/supertonic/text_processor.cpp
  models/supertonic/unicode_token_table.cpp
  models/whisper/WhisperModel.cpp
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
  target_compile_definitions(extension_audio_runtime PRIVATE TTS_WITH_PTE)
  target_sources(
    extension_audio_runtime PRIVATE PteModelDir.cpp common/PteProgram.cpp
  )
  target_link_libraries(
    extension_audio_runtime
    PUBLIC extension_module
    PRIVATE extension_tensor extension_threadpool
  )

  add_library(extension_audio_pte INTERFACE)
  target_compile_definitions(extension_audio_pte INTERFACE TTS_WITH_PTE)
  target_link_libraries(
    extension_audio_pte
    INTERFACE xnnpack_backend optimized_native_cpu_ops_lib
              $<LINK_LIBRARY:WHOLE_ARCHIVE,custom_ops> extension_threadpool
  )
  # libexecutorch.so already registers the primitive operators.
  if(NOT EXECUTORCH_BUILD_SHARED)
    target_link_libraries(extension_audio_pte INTERFACE executorch)
  endif()
endif()

if(EXECUTORCH_BUILD_TESTS)
  add_library(extension_audio_testing STATIC tts/testing/PcmComparison.cpp)
  target_link_libraries(extension_audio_testing PUBLIC extension_audio_runtime)

  if(EXECUTORCH_BUILD_NATIVE_GGML)
    add_executable(
      compare_ptn
      tts/testing/compare_tts.cpp
      ${EXECUTORCH_ROOT}/backends/native/runtime/engine/ggml/GgmlEngineFlags.cpp
    )
    target_link_libraries(
      compare_ptn PRIVATE extension_audio_testing native_ggml_engine
                          ${_native_runner_gflags}
    )
  endif()
  if(EXECUTORCH_BUILD_XNNPACK)
    add_executable(compare_pte tts/testing/compare_tts.cpp)
    target_link_libraries(
      compare_pte PRIVATE extension_audio_testing extension_audio_pte
                          ${_native_runner_gflags}
    )
  endif()

  add_executable(
    extension_audio_runtime_test
    test/AudioModelDirTest.cpp
    test/AudioPackageTest.cpp
    asr/test/AsrModelTest.cpp
    common/test/NoiseGeneratorTest.cpp
    common/test/ProgramTest.cpp
    common/test/TextTest.cpp
    models/phonon/test/PhononModelTest.cpp
    models/pocket_tts/test/PocketTtsModelTest.cpp
    models/pocket_tts/test/PocketTtsSessionTest.cpp
    models/pocket_tts/test/PocketTtsTextTest.cpp
    models/qwen3_tts/test/Qwen3TtsModelTest.cpp
    models/supertonic/test/SupertonicModelTest.cpp
    tts/test/TextNormalizerTest.cpp
    tts/test/TtsModelTest.cpp
    tts/test/TtsProfileTest.cpp
    tts/test/VoicesTest.cpp
    tts/testing/test/PcmComparisonTest.cpp
  )
  target_link_libraries(
    extension_audio_runtime_test PRIVATE extension_audio_testing native_package
                                         native_graph_schema GTest::gtest_main
  )
  if(EXECUTORCH_BUILD_XNNPACK)
    target_compile_definitions(
      extension_audio_runtime_test PRIVATE TTS_WITH_PTE
    )
  endif()
  add_dependencies(extension_audio_runtime_test native_graph_schema_gen)
  add_test(NAME extension_audio_runtime_test
           COMMAND extension_audio_runtime_test
  )
  set_tests_properties(
    extension_audio_runtime_test
    PROPERTIES
      ENVIRONMENT
      "TOKENIZER_RESOURCES=${EXECUTORCH_ROOT}/extension/llm/tokenizers/test/resources"
  )
endif()
