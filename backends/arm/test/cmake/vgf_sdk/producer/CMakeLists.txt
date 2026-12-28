# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

cmake_minimum_required(VERSION 3.24)
project(vgf_backend_fixture C)

set(LIBVGF_PATH "${SDK_ROOT}")
set(VGF_FROM_PACKAGE OFF)
if(SDK_LAYOUT STREQUAL "package")
  set(VGF_DIR "${SDK_ROOT}/lib/cmake/VGF")
  find_package(VGF CONFIG REQUIRED PATHS "${VGF_DIR}" NO_DEFAULT_PATH)
  set(VGF_FROM_PACKAGE ON)
  get_target_property(LIBVGF_STATIC VGF::vgf LOCATION)
  add_library(vgf ALIAS VGF::vgf)
else()
  set(LIBVGF_STATIC "${SDK_ROOT}/lib/libvgf.a")
  if(SDK_LAYOUT STREQUAL "scratch")
    file(MAKE_DIRECTORY "${SDK_ROOT}/build/src")
    configure_file("${LIBVGF_STATIC}" "${SDK_ROOT}/build/src/libvgf.a" COPYONLY)
    set(LIBVGF_STATIC "${SDK_ROOT}/build/src/libvgf.a")
  endif()
  add_library(vgf STATIC IMPORTED)
  set_target_properties(
    vgf PROPERTIES IMPORTED_LOCATION "${LIBVGF_STATIC}"
                   INTERFACE_INCLUDE_DIRECTORIES "${SDK_ROOT}/include"
  )
endif()

file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/core.c" "void core_stub(void) {}\n")
foreach(target executorch executorch_core portable_kernels)
  add_library(${target} STATIC "${CMAKE_CURRENT_BINARY_DIR}/core.c")
endforeach()
file(
  WRITE "${CMAKE_CURRENT_BINARY_DIR}/backend.c"
  "#include <vgf/decoder.hpp>\nint backend_stub(void) { return vgf_stub(); }\n"
)
add_library(vgf_backend "${CMAKE_CURRENT_BINARY_DIR}/backend.c")
target_link_libraries(vgf_backend PRIVATE vgf)
add_library(executorch_backends INTERFACE)
target_link_libraries(executorch_backends INTERFACE vgf_backend)

configure_file(
  "${EXECUTORCH_ROOT}/backends/arm/vgf-dependencies.cmake.in"
  vgf-dependencies.cmake @ONLY
)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/executorch-backend-dependencies.cmake"
     "include(\"\${CMAKE_CURRENT_LIST_DIR}/vgf-dependencies.cmake\")\n"
)
install(
  TARGETS executorch executorch_core portable_kernels vgf_backend
          executorch_backends
  EXPORT ExecuTorchTargets
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(EXPORT ExecuTorchTargets DESTINATION lib/cmake/ExecuTorch)
install(
  FILES "${EXECUTORCH_ROOT}/tools/cmake/executorch-config.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/vgf-dependencies.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/executorch-backend-dependencies.cmake"
  DESTINATION lib/cmake/ExecuTorch
)
