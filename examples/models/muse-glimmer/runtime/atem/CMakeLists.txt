# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

cmake_minimum_required(VERSION 3.24)

# The provider and its replay gate do not execute a model. Build the same
# targets in isolation for offline CPU validation or from the model runner.
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  project(muse_glimmer_atem LANGUAGES C CXX)
  include(CTest)
  include(GNUInstallDirs)
  get_filename_component(
    EXECUTORCH_ROOT "../../../../.." ABSOLUTE BASE_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/include")
  file(CREATE_LINK "${EXECUTORCH_ROOT}"
       "${CMAKE_BINARY_DIR}/include/executorch" SYMBOLIC
  )
  set(_common_include_directories "${CMAKE_BINARY_DIR}/include")
  set(_build_atem_tests "${BUILD_TESTING}")
else()
  set(_build_atem_tests "${MUSE_GLIMMER_BUILD_BATCHING_TESTS}")
endif()

set(EXECUTORCH_TOKENIZERS_SOURCE
    "${EXECUTORCH_ROOT}/extension/llm/tokenizers"
    CACHE PATH "Matching populated ExecuTorch tokenizer gitlink"
)
if(NOT TARGET tokenizers::tokenizers)
  if(tokenizers_DIR)
    find_package(tokenizers CONFIG REQUIRED)
  else()
    set(SUPPORT_REGEX_LOOKAHEAD ON)
    set(TOKENIZERS_LOG_LEVEL Info)
    add_subdirectory(
      "${EXECUTORCH_TOKENIZERS_SOURCE}" tokenizers EXCLUDE_FROM_ALL
    )
  endif()
endif()
find_package(Threads REQUIRED)
if(NOT TARGET extension_llm_llguidance)
  add_subdirectory(
    "${EXECUTORCH_ROOT}/extension/llm/llguidance" llguidance EXCLUDE_FROM_ALL
  )
endif()

add_library(muse_glimmer_atem STATIC header_plan.cpp atem_provider.cpp)
target_compile_features(muse_glimmer_atem PUBLIC cxx_std_17)
# The pinned tokenizer exports unicode_cpt_flags in its library, but does not
# install unicode.h. The scanner header is also used by the native model tests.
target_include_directories(
  muse_glimmer_atem
  PUBLIC ${_common_include_directories} ${_json_include}
         ${TOKENIZERS_INCLUDE_DIRS}
         "${EXECUTORCH_TOKENIZERS_SOURCE}/third-party/llama.cpp-unicode/include"
)
target_link_libraries(
  muse_glimmer_atem PRIVATE extension_llm_llguidance tokenizers::tokenizers
                            Threads::Threads
)
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  # Standalone consumers use the portable runtime headers, not an installed
  # serving library. This is the same c10 header configuration as
  # executorch_core.
  target_include_directories(
    muse_glimmer_atem
    PUBLIC "${EXECUTORCH_ROOT}/runtime/core/portable_type/c10"
  )
  target_compile_definitions(
    muse_glimmer_atem PUBLIC C10_USING_CUSTOM_GENERATED_MACROS
  )
else()
  target_link_libraries(muse_glimmer_atem PUBLIC extension_llm_serving)
endif()

set(_tests "${CMAKE_CURRENT_SOURCE_DIR}/../../tests")
add_executable(
  atem_reference_gate EXCLUDE_FROM_ALL "${_tests}/atem_reference_gate.cpp"
)
target_link_libraries(
  atem_reference_gate PRIVATE muse_glimmer_atem tokenizers::tokenizers
)

if(_build_atem_tests)
  enable_testing()
  if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR AND NOT TARGET
                                                            GTest::gtest_main
  )
    set(EXECUTORCH_GOOGLETEST_SOURCE
        "${EXECUTORCH_ROOT}/third-party/googletest"
        CACHE PATH "Matching GoogleTest gitlink for the standalone model tests"
    )
    add_subdirectory(
      "${EXECUTORCH_GOOGLETEST_SOURCE}" googletest EXCLUDE_FROM_ALL
    )
    target_compile_definitions(gtest PUBLIC GTEST_HAS_POSIX_RE=0)
  endif()
  add_executable(
    muse_glimmer_atem_test
    "${_tests}/atem_provider_test.cpp" "${_tests}/atem_body_grammar_test.cpp"
    "${_tests}/atem_prose_test.cpp"
  )
  target_link_libraries(
    muse_glimmer_atem_test PRIVATE muse_glimmer_atem tokenizers::tokenizers
                                   GTest::gtest_main
  )
  add_test(NAME muse_glimmer_atem COMMAND muse_glimmer_atem_test)
endif()
