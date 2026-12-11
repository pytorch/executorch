# Copyright (c) 2026 Samsung Electronics Co. LTD
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

get_filename_component(
  EXECUTORCH_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE
)
include(${EXECUTORCH_ROOT}/tools/cmake/Test.cmake)
include(${EXECUTORCH_ROOT}/backends/samsung/serialization/compile_options.cmake)

et_cxx_test(
  enn_executor_allocator_test
  SOURCES
  enn_executor_allocator_test.cpp
  enn_executor_test.cpp
  logging_header_test.cpp
  ../enn_executor.cpp
  ../enn_shared_memory_manager.cpp
  ../logging.cpp
)
enn_target_compile_options(enn_executor_allocator_test ${EXECUTORCH_ROOT})
if(ANDROID)
  find_library(_enn_test_android_log log REQUIRED)
  target_link_libraries(enn_executor_allocator_test ${_enn_test_android_log})
endif()
