# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# An application of an installed ExecuTorch that links the ggml engine:
#
# cmake -S backends/native/test/install -B <build> -DCMAKE_PREFIX_PATH=<prefix>
# cmake --build <build>

cmake_minimum_required(VERSION 3.24)
project(native_ggml_install_test CXX)

set(CMAKE_CXX_STANDARD 20)
find_package(executorch CONFIG REQUIRED)

add_executable(native_ggml_install_test main.cpp)
target_link_libraries(native_ggml_install_test PRIVATE native_ggml_engine)
