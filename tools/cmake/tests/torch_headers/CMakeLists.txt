# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

cmake_minimum_required(VERSION 3.24)
project(torch_header_precedence LANGUAGES CXX)
enable_testing()
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
include(${CMAKE_CURRENT_LIST_DIR}/../../Utils.cmake)

set(_graft "${CMAKE_CURRENT_BINARY_DIR}/graft")
set(_torch "${CMAKE_CURRENT_BINARY_DIR}/torch")
file(MAKE_DIRECTORY "${_graft}/torch/headeronly/macros")
file(MAKE_DIRECTORY "${_torch}/torch/headeronly/macros")
file(MAKE_DIRECTORY "${_torch}/torch/headeronly/util")
file(WRITE "${_graft}/torch/headeronly/macros/Macros.h" "#pragma once\n")
file(WRITE "${_torch}/torch/headeronly/macros/Macros.h"
     "#pragma once\n#define __ubsan_ignore_float_divide_by_zero__\n"
)
file(
  WRITE "${_torch}/torch/headeronly/util/Float8.h"
  "#include <torch/headeronly/macros/Macros.h>\ninline int probe() __ubsan_ignore_float_divide_by_zero__ { return 1; }\n"
)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/full_torch.cpp"
     "#include <torch/headeronly/util/Float8.h>\n"
)
file(
  WRITE "${CMAKE_CURRENT_BINARY_DIR}/portable.cpp"
  "#include <torch/headeronly/macros/Macros.h>\n#ifdef __ubsan_ignore_float_divide_by_zero__\n#error Portable target must retain the grafted headers\n#endif\n"
)

add_library(grafted_core INTERFACE)
target_include_directories(grafted_core INTERFACE "${_graft}")
add_library(installed_torch INTERFACE IMPORTED)
target_include_directories(installed_torch INTERFACE "${_torch}")

add_library(full_torch OBJECT "${CMAKE_CURRENT_BINARY_DIR}/full_torch.cpp")
target_include_directories(full_torch PRIVATE "${_graft}" "${_torch}")
target_link_libraries(full_torch PRIVATE grafted_core installed_torch)
set(TORCH_INCLUDE_DIRS "${_torch}")
executorch_target_use_torch_headers(full_torch)

add_library(portable OBJECT "${CMAKE_CURRENT_BINARY_DIR}/portable.cpp")
target_link_libraries(portable PRIVATE grafted_core)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_test(NAME torch_header_precedence
           COMMAND ${CMAKE_COMMAND} -DBUILD_DIR=${CMAKE_CURRENT_BINARY_DIR} -P
                   ${CMAKE_CURRENT_LIST_DIR}/verify.cmake
  )
endif()
