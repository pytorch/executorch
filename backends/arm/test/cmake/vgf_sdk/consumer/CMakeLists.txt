# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

cmake_minimum_required(VERSION 3.24)
project(vgf_consumer_fixture C)

if(SDK_TARGET_ROOT)
  add_library(existing_vgf STATIC IMPORTED)
  set_target_properties(
    existing_vgf PROPERTIES IMPORTED_LOCATION "${SDK_TARGET_ROOT}/lib/libvgf.a"
  )
  add_library(vgf ALIAS existing_vgf)
endif()
find_package(executorch CONFIG REQUIRED)
get_target_property(backends executorch_backends INTERFACE_LINK_LIBRARIES)
if(EXPECT_SDK)
  if(NOT TARGET vgf)
    message(FATAL_ERROR "Expected SDK target is missing")
  endif()
  file(
    GENERATE
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/vgf-library.txt"
    CONTENT "$<TARGET_FILE:vgf>"
  )
elseif(TARGET vgf)
  message(FATAL_ERROR "Unexpected SDK target")
endif()
if(EXPECT_VGF)
  if(NOT "vgf_backend" IN_LIST EXECUTORCH_LIBRARIES OR NOT "vgf_backend"
                                                       IN_LIST backends
  )
    message(FATAL_ERROR "Available backend must remain registered")
  endif()
  file(
    WRITE "${CMAKE_CURRENT_BINARY_DIR}/consumer.c"
    "int backend_stub(void); int main(void) { return backend_stub() != 42; }\n"
  )
else()
  if("vgf_backend" IN_LIST EXECUTORCH_LIBRARIES OR "vgf_backend" IN_LIST
                                                   backends
  )
    message(FATAL_ERROR "Unavailable SDK must not break core-only consumers")
  endif()
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/consumer.c"
       "int main(void) { return 0; }\n"
  )
endif()
add_executable(consumer "${CMAKE_CURRENT_BINARY_DIR}/consumer.c")
target_link_libraries(
  consumer PRIVATE ${EXECUTORCH_LIBRARIES} executorch_backends
)
enable_testing()
add_test(NAME consumer_runs COMMAND consumer)
