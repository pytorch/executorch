# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

cmake_minimum_required(VERSION 3.19)

set(EXECUTORCH_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../../..)

include(${EXECUTORCH_ROOT}/tools/cmake/Test.cmake)

set(_test_srcs cache_test.cpp cell_cache_tree_test.cpp
               sequence_clone_attention_test.cpp tree_step_test.cpp
)

et_cxx_test(
  extension_llm_cache_test SOURCES ${_test_srcs} EXTRA_LIBS extension_llm_cache
)
