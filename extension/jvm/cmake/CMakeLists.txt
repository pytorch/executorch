# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Desktop (host) build of the ExecuTorch JNI library. This is the desktop
# counterpart of extension/android/CMakeLists.txt: same JNI sources, but no
# Android toolchain, no logcat (log.cpp is Android-only by #ifdef), and fbjni
# built from source for the host instead of the Android prefab AAR.

cmake_minimum_required(VERSION 3.24) # 3.24 is required for WHOLE_ARCHIVE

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
# builds natively (it is how fbjni's own tests run).
# Skip fbjni's test suite: it downloads googletest at configure time.
set(FBJNI_SKIP_TESTS ON CACHE BOOL "We only need libfbjni itself" FORCE)
include(FetchContent)
FetchContent_Declare(
  fbjni
  URL https://github.com/facebookincubator/fbjni/archive/refs/tags/v0.7.0.tar.gz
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

# The shared sources load "executorch" (see ExecuTorchRuntime.kt / Module.kt),
# so the desktop library keeps the same base name as the Android one.
set_target_properties(executorch_jni PROPERTIES OUTPUT_NAME executorch)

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
    PUBLIC
      ${EXECUTORCH_ROOT}/backends/xnnpack/third-party/cpuinfo/include
      ${EXECUTORCH_ROOT}/backends/xnnpack/third-party/pthreadpool/include
  )
endif()

target_include_directories(
  executorch_jni PRIVATE ${EXECUTORCH_ROOT}/.. ${JNI_INCLUDE_DIRS}
)

target_compile_options(
  executorch_jni PUBLIC $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wno-deprecated-declarations
                        -fPIC>
)

# Let dependent dylibs (fbjni) resolve from the same directory at load time.
if(APPLE)
  target_link_options(executorch_jni PRIVATE "LINKER:-rpath,@loader_path")
endif()

target_link_libraries(executorch_jni ${link_libraries})
