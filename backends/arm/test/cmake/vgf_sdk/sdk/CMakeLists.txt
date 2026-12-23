# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

cmake_minimum_required(VERSION 3.24)
project(vgf_sdk_fixture C)

file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/vgf.c"
     "int vgf_stub(void) { return 42; }\n"
)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/decoder.hpp" "int vgf_stub(void);\n")
add_library(vgf STATIC "${CMAKE_CURRENT_BINARY_DIR}/vgf.c")
target_include_directories(vgf INTERFACE "$<INSTALL_INTERFACE:include>")
install(
  TARGETS vgf
  EXPORT VGFConfig
  ARCHIVE DESTINATION lib
)
install(
  EXPORT VGFConfig
  NAMESPACE VGF::
  DESTINATION lib/cmake/VGF
)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/decoder.hpp" DESTINATION include/vgf)
