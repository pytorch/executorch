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

set(EXECUTORCH_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../..)

include(${EXECUTORCH_ROOT}/tools/cmake/Test.cmake)

set(_test_srcs runtime/test_xnnexecutor.cpp runtime/test_workspace_manager.cpp
               ${EXECUTORCH_ROOT}/extension/threadpool/test/threadpool_test.cpp
)

et_cxx_test(
  backends_xnnpack_test
  SOURCES
  ${_test_srcs}
  EXTRA_LIBS
  extension_threadpool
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

if(EXECUTORCH_BUILD_EXTENSION_MODULE AND EXECUTORCH_BUILD_EXTENSION_TENSOR)
  set(_add_pte "${CMAKE_CURRENT_BINARY_DIR}/ModuleAddLarge.pte")
  set(_sub_pte "${CMAKE_CURRENT_BINARY_DIR}/ModuleSubLarge.pte")
  add_custom_command(
    OUTPUT "${_add_pte}" "${_sub_pte}"
    COMMAND
      ${PYTHON_EXECUTABLE} -m test.models.export_delegated_program --modules
      ModuleAddLarge,ModuleSubLarge --backend_id XnnpackBackend --outdir
      "${CMAKE_CURRENT_BINARY_DIR}"
    DEPENDS "${EXECUTORCH_ROOT}/test/models/export_delegated_program.py"
    WORKING_DIRECTORY "${EXECUTORCH_ROOT}"
    VERBATIM
  )
  add_custom_target(
    xnnpack_workspace_models DEPENDS "${_add_pte}" "${_sub_pte}"
  )
  et_cxx_test(
    xnnpack_workspace_sharing_test
    SOURCES
    runtime/test_workspace_sharing.cpp
    EXTRA_LIBS
    extension_module_static
    extension_tensor
    xnnpack_backend
    XNNPACK
    xnnpack-microkernels-prod
  )
  add_dependencies(xnnpack_workspace_sharing_test xnnpack_workspace_models)
  set_property(
    TEST xnnpack_workspace_sharing_test
    PROPERTY ENVIRONMENT "ET_XNNPACK_GENERATED_ADD_LARGE_PTE_PATH=${_add_pte}"
             "ET_XNNPACK_GENERATED_SUB_LARGE_PTE_PATH=${_sub_pte}"
  )
endif()
