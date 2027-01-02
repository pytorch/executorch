# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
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

set(EXECUTORCH_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../..)

include(${EXECUTORCH_ROOT}/tools/cmake/Test.cmake)

set(_test_srcs runtime/test_xnnexecutor.cpp runtime/test_workspace_manager.cpp
               ${EXECUTORCH_ROOT}/extension/threadpool/test/threadpool_test.cpp
)
# The weights cache tests use POSIX headers and the file-backed cache.
if(NOT WIN32)
  list(APPEND _test_srcs runtime/test_xnn_weights_cache.cpp
       runtime/test_xnn_weights_cache_manager.cpp
  )
endif()

et_cxx_test(
  backends_xnnpack_test
  SOURCES
  ${_test_srcs}
  EXTRA_LIBS
  extension_data_loader
  extension_threadpool
  program_schema
  xnnpack_backend
  XNNPACK
  pthreadpool
  cpuinfo
  xnnpack-microkernels-prod
)
target_include_directories(
  backends_xnnpack_test
  PRIVATE ${EXECUTORCH_ROOT}/backends/xnnpack/third-party/XNNPACK/include
          ${EXECUTORCH_ROOT}/backends/xnnpack/third-party/XNNPACK/src
          ${EXECUTORCH_ROOT}/backends/xnnpack/third-party/cpuinfo/include
          ${EXECUTORCH_ROOT}/backends/xnnpack/third-party/pthreadpool/include
)

if(EXECUTORCH_ENABLE_EVENT_TRACER)
  et_cxx_test(
    xnnpack_operator_metadata_test
    SOURCES
    runtime/test_xnn_operator_metadata.cpp
    EXTRA_LIBS
    xnnpack_backend
    xnnpack_profiler
    etdump
    flatccrt
    nlohmann_json::nlohmann_json
  )
  target_include_directories(
    xnnpack_operator_metadata_test
    PRIVATE ${EXECUTORCH_ROOT}/backends/xnnpack/third-party/XNNPACK
  )
endif()
