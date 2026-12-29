# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

find_package(Threads REQUIRED)

# The test registers a stand-in delegate. Keep the Vulkan backend out of it.
add_executable(
  vgf_gpu_io_contract_test
  vgf_gpu_io_contract_test.cpp
  ${EXECUTORCH_ROOT}/backends/arm/runtime/VGFExternalIO.cpp
  ${EXECUTORCH_ROOT}/backends/arm/runtime/VGFGpuIOLoader.h
)
target_include_directories(
  vgf_gpu_io_contract_test PRIVATE ${_common_include_directories}
                                   ${VULKAN_HEADERS_PATH} ${VOLK_HEADERS_PATH}
)
target_compile_features(vgf_gpu_io_contract_test PRIVATE cxx_std_17)
target_compile_definitions(
  vgf_gpu_io_contract_test
  PRIVATE EXECUTORCH_VGF_ZERO_COPY_IO=$<BOOL:${EXECUTORCH_VGF_ZERO_COPY_IO}>
)
target_link_libraries(
  vgf_gpu_io_contract_test
  PRIVATE executorch_core program_schema executorch_vulkan_shared_runtime
          Threads::Threads
)
add_test(NAME vgf_gpu_io_contract_test COMMAND vgf_gpu_io_contract_test)

foreach(_stats_mode IN ITEMS enabled disabled)
  set(_stats_target vgf_execution_stats_${_stats_mode}_test)
  add_executable(
    ${_stats_target}
    vgf_execution_stats_test.cpp
    ${EXECUTORCH_ROOT}/backends/arm/runtime/VGFExecutionStats.cpp
  )
  target_include_directories(
    ${_stats_target} PRIVATE ${_common_include_directories}
  )
  target_compile_features(${_stats_target} PRIVATE cxx_std_17)
  target_link_libraries(${_stats_target} PRIVATE Threads::Threads)
  if(_stats_mode STREQUAL "enabled")
    target_compile_definitions(
      ${_stats_target} PRIVATE EXECUTORCH_VGF_IO_STATS=1
    )
  else()
    target_compile_definitions(
      ${_stats_target} PRIVATE EXECUTORCH_VGF_IO_STATS=0
    )
  endif()
  add_test(NAME ${_stats_target} COMMAND ${_stats_target})
endforeach()

add_executable(
  vgf_neural_statistics_test
  vgf_neural_statistics_test.cpp
  ${EXECUTORCH_ROOT}/backends/arm/runtime/VGFNeuralStatistics.cpp
  ${EXECUTORCH_ROOT}/backends/vulkan/third-party/volk/volk.c
)
target_include_directories(
  vgf_neural_statistics_test
  PRIVATE ${_common_include_directories} ${VULKAN_HEADERS_PATH}
          ${VOLK_HEADERS_PATH}
)
target_compile_options(
  vgf_neural_statistics_test PRIVATE -DUSE_VULKAN_WRAPPER -DUSE_VULKAN_VOLK
)
target_link_libraries(
  vgf_neural_statistics_test PRIVATE executorch_core ${CMAKE_DL_LIBS}
)
if(TARGET GTest::gtest_main)
  target_link_libraries(vgf_neural_statistics_test PRIVATE GTest::gtest_main)
else()
  target_link_libraries(vgf_neural_statistics_test PRIVATE gtest gtest_main)
endif()
add_test(NAME vgf_neural_statistics_test COMMAND vgf_neural_statistics_test)

add_executable(vgf_shape_utils_test vgf_shape_utils_test.cpp)
target_include_directories(
  vgf_shape_utils_test PRIVATE ${_common_include_directories}
)
if(TARGET GTest::gtest_main)
  target_link_libraries(vgf_shape_utils_test PRIVATE GTest::gtest_main)
else()
  target_link_libraries(vgf_shape_utils_test PRIVATE gtest gtest_main)
endif()
add_test(NAME vgf_shape_utils_test COMMAND vgf_shape_utils_test)

add_executable(vgf_vulkan_features_test vgf_vulkan_features_test.cpp)
target_include_directories(
  vgf_vulkan_features_test PRIVATE ${_common_include_directories}
                                   ${VULKAN_HEADERS_PATH} ${VOLK_HEADERS_PATH}
)
target_compile_options(
  vgf_vulkan_features_test PRIVATE -DUSE_VULKAN_WRAPPER -DUSE_VULKAN_VOLK
)
if(TARGET GTest::gtest_main)
  target_link_libraries(vgf_vulkan_features_test PRIVATE GTest::gtest_main)
else()
  target_link_libraries(vgf_vulkan_features_test PRIVATE gtest gtest_main)
endif()
add_test(NAME vgf_vulkan_features_test COMMAND vgf_vulkan_features_test)

add_executable(vgf_zero_copy_test vgf_zero_copy_test.cpp)
target_include_directories(
  vgf_zero_copy_test PRIVATE ${_common_include_directories}
                             ${VULKAN_HEADERS_PATH} ${VOLK_HEADERS_PATH}
)
target_compile_options(
  vgf_zero_copy_test PRIVATE -DUSE_VULKAN_WRAPPER -DUSE_VULKAN_VOLK
)
target_link_libraries(vgf_zero_copy_test PRIVATE vgf_backend)
if(TARGET GTest::gtest_main)
  target_link_libraries(vgf_zero_copy_test PRIVATE GTest::gtest_main)
else()
  target_link_libraries(vgf_zero_copy_test PRIVATE gtest gtest_main)
endif()
add_test(NAME vgf_zero_copy_test COMMAND vgf_zero_copy_test)

option(EXECUTORCH_VGF_BORROWED_VIEWS_TEST
       "Run synchronous FP32 shader/VGF integration tests" OFF
)
if(EXECUTORCH_VGF_BORROWED_VIEWS_TEST)
  add_subdirectory(borrowed_views)
endif()
