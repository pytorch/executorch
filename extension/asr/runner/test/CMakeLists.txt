# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# This file should be formatted with
# ~~~
# cmake-format -i CMakeLists.txt
# ~~~
# It should also be cmake-lint clean.
#

cmake_minimum_required(VERSION 3.19)

set(EXECUTORCH_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../../..)

include(${EXECUTORCH_ROOT}/tools/cmake/Test.cmake)

set(_transducer_pte "${CMAKE_CURRENT_BINARY_DIR}/transducer.pte")
set(_tokenizer "${CMAKE_CURRENT_BINARY_DIR}/tokenizer.bin")
add_custom_command(
  OUTPUT ${_transducer_pte} ${_tokenizer}
  COMMAND
    ${PYTHON_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/export_transducer_fixture.py --outdir
    ${CMAKE_CURRENT_BINARY_DIR}
  WORKING_DIRECTORY ${EXECUTORCH_ROOT}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/export_transducer_fixture.py
)
add_custom_target(
  generated_transducer_test_files DEPENDS ${_transducer_pte} ${_tokenizer}
)

et_cxx_test(
  test_transducer_runner
  SOURCES
  test_transducer_runner.cpp
  EXTRA_LIBS
  extension_asr_runner
  portable_kernels
  portable_ops_lib
)
add_dependencies(test_transducer_runner generated_transducer_test_files)
set_property(
  TEST test_transducer_runner
  PROPERTY ENVIRONMENT "ET_TRANSDUCER_PATH=${_transducer_pte}"
           "ET_TRANSDUCER_TOKENIZER_PATH=${_tokenizer}"
)
