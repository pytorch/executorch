# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Desktop (host) build of the core ExecuTorch JNI library. This is the desktop
# counterpart of extension/android/CMakeLists.txt, without the Android
# toolchain, logcat, or LLM and training sources. fbjni is built for the host
# instead of using the Android prefab AAR.

cmake_minimum_required(VERSION 3.24)

project(executorch_jni_desktop)

if(ANDROID)
  message(FATAL_ERROR "Use extension/android for Android builds")
endif()

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

set(EXECUTORCH_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
include(${EXECUTORCH_ROOT}/tools/cmake/Utils.cmake)

# fbjni needs the host JDK's JNI headers.
find_package(JNI REQUIRED)

# Build fbjni from source for the host. The Android build downloads the prefab
# AAR from Maven; there is no published host binary, and fbjni supports host
# builds natively (it is how fbjni's own tests run). Skip fbjni's test suite: it
# downloads googletest at configure time. Keep this version in sync with the
# fbjni-java-only dependency in executorch_jvm/build.gradle.
set(FBJNI_VERSION 0.7.0)
set(FBJNI_SKIP_TESTS
    ON
    CACHE BOOL "We only need libfbjni itself" FORCE
)
include(FetchContent)
FetchContent_Declare(
  fbjni
  URL https://github.com/facebookincubator/fbjni/archive/refs/tags/v${FBJNI_VERSION}.tar.gz
  URL_HASH
    SHA256=9e356cc4db48634cc2b3199305c9f1bad396f5844847ff61ba3b3f8080577059
)
FetchContent_MakeAvailable(fbjni)

# ExecuTorch core + extensions as static libs, in the same build graph so the
# whole-archive link options below see the targets.
add_subdirectory(${EXECUTORCH_ROOT} ${CMAKE_BINARY_DIR}/executorch)

add_library(
  executorch_jni SHARED
  ${EXECUTORCH_ROOT}/extension/android/jni/jni_layer.cpp
  ${EXECUTORCH_ROOT}/extension/android/jni/jni_layer_runtime.cpp
  ${EXECUTORCH_ROOT}/extension/android/jni/jni_helper.cpp
)
target_compile_definitions(executorch_jni PRIVATE EXECUTORCH_JVM_DESKTOP)

# The platform facades load "executorch" (see NativeLoaderFacade.kt), so the
# desktop library keeps the same base name as the Android one. Do not embed
# absolute build-tree RPATHs. Packaging checks the install RPATH statically, and
# the packaged smoke test verifies loading from staged artifacts.
set_target_properties(
  executorch_jni
  PROPERTIES OUTPUT_NAME executorch
             BUILD_WITH_INSTALL_RPATH ON
             LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)
set_target_properties(
  fbjni PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)
if(APPLE)
  set_target_properties(executorch_jni PROPERTIES INSTALL_RPATH "@loader_path")
elseif(UNIX)
  set_target_properties(executorch_jni PROPERTIES INSTALL_RPATH "$ORIGIN")
endif()

set(link_libraries
    executorch
    extension_data_loader
    extension_flat_tensor
    extension_module
    extension_runner_util
    extension_tensor
    extension_threadpool
    fbjni
)

if(TARGET optimized_native_cpu_ops_lib)
  list(APPEND link_libraries optimized_native_cpu_ops_lib)
  executorch_target_link_options_shared_lib(optimized_native_cpu_ops_lib)
else()
  list(APPEND link_libraries portable_ops_lib portable_kernels)
  executorch_target_link_options_shared_lib(portable_ops_lib)
endif()

# jni_layer.cpp includes <cpuinfo.h> under ET_USE_THREADPOOL.
if(TARGET pthreadpool)
  target_include_directories(
    executorch_jni
    PUBLIC ${EXECUTORCH_ROOT}/backends/xnnpack/third-party/cpuinfo/include
           ${EXECUTORCH_ROOT}/backends/xnnpack/third-party/pthreadpool/include
  )
endif()

target_include_directories(
  executorch_jni PRIVATE ${EXECUTORCH_ROOT}/.. ${JNI_INCLUDE_DIRS}
)

target_compile_options(
  executorch_jni
  PRIVATE $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wno-deprecated-declarations -fPIC>
)

if(APPLE)
  target_link_options(
    executorch_jni
    PRIVATE
    "LINKER:-exported_symbols_list,${CMAKE_CURRENT_SOURCE_DIR}/exported_symbols.txt"
  )
elseif(UNIX)
  target_link_options(
    executorch_jni
    PRIVATE
    "LINKER:--version-script,${EXECUTORCH_ROOT}/extension/android/jni/version_script.txt"
  )
endif()
target_link_options_gc_sections(executorch_jni)

target_link_libraries(executorch_jni ${link_libraries})
