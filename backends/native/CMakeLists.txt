# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_POSITION_INDEPENDENT_CODE)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

find_package(Threads REQUIRED)

# A CPU backend build without EXECUTORCH_BUILD_NATIVE only needs the graph and
# the program reader, which have no third-party dependencies.
if(EXECUTORCH_BUILD_NATIVE)
  find_package(libzip CONFIG REQUIRED)
  if(NOT TARGET nlohmann_json::nlohmann_json)
    find_package(nlohmann_json CONFIG REQUIRED)
  endif()
endif()

add_subdirectory(runtime)

if(EXECUTORCH_BUILD_NATIVE_CPU)
  add_subdirectory(runtime/cpu)
endif()

if(EXECUTORCH_BUILD_NATIVE_VULKAN)
  add_subdirectory(runtime/vulkan)
endif()

# A GGML_BACKEND_DL build installs ggml's shared libraries to the library
# directory, and the binaries and backend modules to the binary directory. The
# binaries and modules find the libraries from there, the libraries beside
# themselves; set before ggml's targets and the engine's are created.
if(EXECUTORCH_BUILD_NATIVE_GGML AND GGML_BACKEND_DL)
  if(APPLE)
    set(_native_origin "@loader_path")
  else()
    set(_native_origin "$ORIGIN")
  endif()
  file(RELATIVE_PATH _native_bin_to_lib ${CMAKE_INSTALL_FULL_BINDIR}
       ${CMAKE_INSTALL_FULL_LIBDIR}
  )
  list(APPEND CMAKE_INSTALL_RPATH "${_native_origin}/${_native_bin_to_lib}"
       "${_native_origin}"
  )
endif()

if(EXECUTORCH_BUILD_NATIVE_GGML)
  add_subdirectory(runtime/engine/ggml)
endif()

# The batching executor implements extension/llm/batching's executor seam.
if(EXECUTORCH_BUILD_NATIVE AND TARGET extension_llm_batching_util)
  add_subdirectory(llm/batching)
endif()

# The DFlash drafter, shared by the DFlash runner and speculative serving.
if(EXECUTORCH_BUILD_NATIVE AND TARGET extension_llm_cache)
  add_subdirectory(llm/dflash)
endif()

install(
  DIRECTORY runtime/
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/executorch/backends/native/runtime
  FILES_MATCHING
  PATTERN "*.h"
  PATTERN "test" EXCLUDE
  PATTERN "cpu" EXCLUDE
  PATTERN "vulkan" EXCLUDE
  PATTERN "ggml" EXCLUDE
)

if(EXECUTORCH_BUILD_NATIVE_VISION_RUNNER
   OR EXECUTORCH_BUILD_NATIVE_AUDIO_RUNNER
   OR EXECUTORCH_BUILD_NATIVE_TTS_RUNNER
   OR EXECUTORCH_BUILD_NATIVE_LLM_RUNNER
)
  add_subdirectory(examples)
endif()

if(EXECUTORCH_BUILD_NATIVE AND EXECUTORCH_BUILD_TESTS)
  add_subdirectory(test)
endif()
