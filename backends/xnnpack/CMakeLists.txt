# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2024-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Please this file formatted by running:
# ~~~
# cmake-format -i CMakeLists.txt
# ~~~

cmake_minimum_required(VERSION 3.24)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

# Source root directory for executorch.
if(NOT EXECUTORCH_ROOT)
  set(EXECUTORCH_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../..)
endif()

include(${EXECUTORCH_ROOT}/tools/cmake/Utils.cmake)

if(EXECUTORCH_XNNPACK_ENABLE_WEIGHT_CACHE)
  add_definitions(-DENABLE_XNNPACK_WEIGHTS_CACHE)
endif()
if(EXECUTORCH_XNNPACK_SHARED_WORKSPACE)
  add_definitions(-DENABLE_XNNPACK_SHARED_WORKSPACE)
endif()
if(EXECUTORCH_XNNPACK_ENABLE_KLEIDI)
  add_definitions(-DENABLE_XNNPACK_KLEIDI)
endif()

set(_common_compile_options
    $<$<CXX_COMPILER_ID:MSVC>:/wd4996>
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wno-deprecated-declarations -fPIC>
)

set(_xnnpack_schema__include_dir "${CMAKE_BINARY_DIR}/schema/include")
# Paths to headers generated from the .fbs files.
set(_xnnpack_flatbuffer__outputs)
foreach(fbs_file ${_xnnpack_schema__srcs})
  string(REGEX REPLACE "([^/]+)[.]fbs$" "\\1_generated.h" generated
                       "${fbs_file}"
  )
  list(APPEND _xnnpack_flatbuffer__outputs
       "${_xnnpack_schema__include_dir}/executorch/${generated}"
  )
endforeach()

set(_xnnpack_schema__outputs)
foreach(fbs_file ${_xnnpack_schema__srcs})
  string(REGEX REPLACE "runtime_([^/]+)[.]fbs$" "\\1_generated.h" generated
                       "${fbs_file}"
  )
  list(APPEND _xnnpack_schema__outputs
       "${_xnnpack_schema__include_dir}/executorch/${generated}"
  )
endforeach()

if(CMAKE_HOST_SYSTEM_NAME STREQUAL "Windows")
  set(MV_COMMAND
      powershell -Command
      "Move-Item -Path ${_xnnpack_flatbuffer__outputs} -Destination ${_xnnpack_schema__outputs} -Force"
  )
else()
  set(MV_COMMAND mv ${_xnnpack_flatbuffer__outputs} ${_xnnpack_schema__outputs})
endif()

# Generate the headers from the .fbs files.
add_custom_command(
  OUTPUT ${_xnnpack_schema__outputs}
  COMMAND
    flatc --cpp --cpp-std c++11 --scoped-enums -o
    "${_xnnpack_schema__include_dir}/executorch/backends/xnnpack/serialization"
    ${_xnnpack_schema__srcs}
  COMMAND ${MV_COMMAND}
  WORKING_DIRECTORY ${EXECUTORCH_ROOT}
  DEPENDS flatc
  COMMENT "Generating xnnpack_schema headers"
  VERBATIM
)

unset(MV_COMMAND)

add_library(xnnpack_schema INTERFACE ${_xnnpack_schema__outputs})
set_target_properties(xnnpack_schema PROPERTIES LINKER_LANGUAGE CXX)
target_include_directories(
  xnnpack_schema
  INTERFACE
    $<BUILD_INTERFACE:${_xnnpack_schema__include_dir}>
    $<BUILD_INTERFACE:${EXECUTORCH_ROOT}/third-party/flatbuffers/include>
)

if(EXECUTORCH_BUILD_SHARED)
  # extension_threadpool is a shared library here and already provides
  # pthreadpool and cpuinfo. Naming the static archives as well would give this
  # delegate its own second copy of both, so a process would end up with two
  # thread pools rather than the one the shared library exists to provide.
  set(xnnpack_third_party extension_threadpool)
else()
  set(xnnpack_third_party pthreadpool extension_threadpool cpuinfo)
endif()

include(cmake/Dependencies.cmake)

# The native CPU engine also runs XNNPACK but must not register this delegate.
# When both are shared, XNNPACK moves into its own library so a process loads
# one copy of it.
if(EXECUTORCH_BUILD_SHARED AND EXECUTORCH_BUILD_NATIVE_CPU)
  executorch_add_shared_library(xnnpack_shared extension_threadpool)
  set_target_properties(
    xnnpack_shared PROPERTIES OUTPUT_NAME executorch_xnnpack
  )
  executorch_target_whole_archive(xnnpack_shared XNNPACK EXPORTED)
  executorch_target_whole_archive(
    xnnpack_shared xnnpack-microkernels-prod EXPORTED
  )
  target_include_directories(
    xnnpack_shared
    INTERFACE
      $<BUILD_INTERFACE:$<TARGET_PROPERTY:XNNPACK,INTERFACE_INCLUDE_DIRECTORIES>>
  )
  executorch_target_shipped_runtime_path(xnnpack_shared)
  list(REMOVE_ITEM xnnpack_third_party XNNPACK)
  list(APPEND xnnpack_third_party xnnpack_shared)
endif()

list(TRANSFORM _xnnpack_profiler__srcs PREPEND "${EXECUTORCH_ROOT}/")
# Also linked by the CPU backend's XNNPACK provider, which must not register
# this delegate.
add_library(xnnpack_profiler STATIC ${_xnnpack_profiler__srcs})
if(EXECUTORCH_BUILD_SHARED)
  # Consumers already link the libraries that bundle XNNPACK and pthreadpool.
  # Linking extension_threadpool here would move it after the static pthreadpool
  # and cpuinfo archives on their link lines, so each consumer would bundle its
  # own copy of both.
  target_link_libraries(xnnpack_profiler PUBLIC executorch_shared)
  target_include_directories(
    xnnpack_profiler
    PUBLIC
      $<BUILD_INTERFACE:${XNNPACK_INCLUDE_DIR}>
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third-party/pthreadpool/include>
  )
else()
  target_link_libraries(xnnpack_profiler PUBLIC XNNPACK executorch_core)
endif()
target_compile_options(xnnpack_profiler PRIVATE ${_common_compile_options})
if(EXECUTORCH_ENABLE_EVENT_TRACER)
  target_include_directories(
    xnnpack_profiler PRIVATE $<TARGET_PROPERTY:XNNPACK,SOURCE_DIR>
  )
endif()

list(TRANSFORM _xnnpack_backend__srcs PREPEND "${EXECUTORCH_ROOT}/")
# Build the delegate as a shared library for the wheel so a process has one copy
# of it, and keep it static everywhere else so no other build changes.
if(EXECUTORCH_BUILD_SHARED)
  set(_xnnpack_backend_library_type SHARED)
else()
  set(_xnnpack_backend_library_type STATIC)
endif()
add_library(
  xnnpack_backend ${_xnnpack_backend_library_type} ${_xnnpack_backend__srcs}
)
target_link_libraries(
  xnnpack_backend
  PUBLIC ${xnnpack_third_party} xnnpack_schema extension_threadpool
  PRIVATE xnnpack_profiler
)
if(EXECUTORCH_BUILD_SHARED)
  set_target_properties(
    xnnpack_backend PROPERTIES OUTPUT_NAME executorch_backend_xnnpack
  )
  executorch_target_soname_policy(xnnpack_backend)
  if(NOT TARGET xnnpack_shared)
    # XNNPACK and its microkernels are forced static, so bundle them inside this
    # library instead of making every consumer supply them.
    executorch_target_whole_archive(xnnpack_backend XNNPACK)
    executorch_target_whole_archive(xnnpack_backend xnnpack-microkernels-prod)
  endif()
  target_link_libraries(xnnpack_backend PUBLIC executorch_shared)
  # Ships beside the runtime in the wheel's lib/ directory.
  executorch_target_shipped_runtime_path(xnnpack_backend)
else()
  target_link_libraries(xnnpack_backend PUBLIC executorch_core)
endif()
target_include_directories(
  xnnpack_backend PUBLIC ${_common_include_directories}
)
target_include_directories(xnnpack_backend PRIVATE ${XNNPACK_INCLUDE_DIR})
target_include_directories(
  xnnpack_backend
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third-party/pthreadpool/include
)
target_include_directories(
  xnnpack_backend
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third-party/cpuinfo/include
)
target_compile_options(xnnpack_backend PUBLIC ${_common_compile_options})
executorch_target_link_options_shared_lib(xnnpack_backend)

executorch_move_interface_include_directories_to_build_time_only(XNNPACK)
install(
  TARGETS xnnpack_backend xnnpack_profiler xnnpack_schema
  EXPORT ExecuTorchTargets
  DESTINATION ${CMAKE_INSTALL_LIBDIR}
  INCLUDES
  DESTINATION ${_common_include_directories}
)

# Without this, XNNPACK fails to install because of a failure to find
# backends/xnnpack/include/xnnpack.h.
set_target_properties(XNNPACK PROPERTIES PUBLIC_HEADER "")

set_target_properties(cpuinfo PROPERTIES PUBLIC_HEADER "")
executorch_move_interface_include_directories_to_build_time_only(fxdiv)
executorch_move_interface_include_directories_to_build_time_only(pthreadpool)
executorch_move_interface_include_directories_to_build_time_only(
  pthreadpool_interface
)
install(
  TARGETS XNNPACK
          xnnpack-base
          xnnpack-allocator
          xnnpack-cache
          xnnpack-hardware-config
          xnnpack-indirection
          xnnpack-memory
          xnnpack-microkernel-utils
          xnnpack-microparams-init
          xnnpack-mutex
          xnnpack-normalization
          xnnpack-operators
          xnnpack-operator-run
          xnnpack-operator-delete
          xnnpack-operator-utils
          xnnpack-pack-lh
          xnnpack-packing
          xnnpack-sanitizers
          xnnpack-subgraph
          xnnpack-datatype
          xnnpack-fingerprint-id
          xnnpack-fingerprint-cache
          xnnpack-fingerprint-check
          xnnpack-reference-ukernels
          xnnpack-logging
  EXPORT ExecuTorchTargets
  DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
if(DEFINED EXECUTORCH_XNNPACK_LOG_LEVEL)
  target_compile_definitions(
    xnnpack-logging PUBLIC XNN_LOG_LEVEL=${EXECUTORCH_XNNPACK_LOG_LEVEL}
  )
endif()

if(BUILD_TESTING)
  add_subdirectory(test)
endif()
