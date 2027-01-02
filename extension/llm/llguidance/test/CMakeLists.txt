# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the BSD-style license found in the root LICENSE file.
add_executable(llguidance_constraint_test constraint_test.cpp)
target_compile_features(llguidance_constraint_test PRIVATE cxx_std_20)
target_link_libraries(
  llguidance_constraint_test PRIVATE extension_llm_llguidance
                                     tokenizers::tokenizers Threads::Threads
)
add_test(NAME llguidance_constraint_test
         COMMAND llguidance_constraint_test
                 "${CMAKE_CURRENT_SOURCE_DIR}/bytelevel.json"
)
