# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# The DFlash drafter for native-backend draft packages.

if(NOT EXECUTORCH_ROOT)
  set(EXECUTORCH_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../../..)
endif()

add_library(native_dflash DFlashDraft.cpp)
target_include_directories(
  native_dflash PUBLIC $<BUILD_INTERFACE:${EXECUTORCH_ROOT}/..>
                       $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_options(
  native_dflash PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
                        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>
)
target_link_libraries(
  native_dflash
  PUBLIC native_engine
  PRIVATE native_package native_runtime extension_llm_cache
)

# The speculative drafter over NativeExecutor's taps.
if(TARGET native_batching)
  add_library(native_dflash_drafter NativeDFlashDrafter.cpp)
  target_include_directories(
    native_dflash_drafter
    PUBLIC $<BUILD_INTERFACE:${EXECUTORCH_ROOT}/..>
           $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  )
  target_compile_options(
    native_dflash_drafter
    PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/EHsc>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>
  )
  target_link_libraries(
    native_dflash_drafter
    PUBLIC native_dflash native_engine
    PRIVATE native_batching native_package
  )
  install(
    TARGETS native_dflash_drafter
    EXPORT ExecuTorchTargets
    DESTINATION ${CMAKE_INSTALL_LIBDIR}
    INCLUDES
    DESTINATION ${_common_include_directories}
  )
  install(
    FILES NativeDFlashDrafter.h
    DESTINATION
      ${CMAKE_INSTALL_INCLUDEDIR}/executorch/backends/native/llm/dflash
  )
endif()

install(
  TARGETS native_dflash
  EXPORT ExecuTorchTargets
  DESTINATION ${CMAKE_INSTALL_LIBDIR}
  INCLUDES
  DESTINATION ${_common_include_directories}
)
install(
  FILES DFlashDraft.h
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/executorch/backends/native/llm/dflash
)
