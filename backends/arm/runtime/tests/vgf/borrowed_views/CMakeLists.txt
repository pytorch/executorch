# Copyright 2026 Arm Limited and/or its affiliates.
# SPDX-License-Identifier: BSD-3-Clause

if(NOT EXECUTORCH_BUILD_VULKAN
   OR NOT EXECUTORCH_VGF_IO_STATS
   OR BUILD_SHARED_LIBS
)
  message(
    FATAL_ERROR
      "Borrowed views tests need Vulkan, VGF I/O stats and a static build"
  )
endif()
find_program(
  VGF_VIEW_CONVERTER
  NAMES model-converter model_converter
  NO_CMAKE_FIND_ROOT_PATH REQUIRED
)
find_program(
  VGF_VIEW_GLSLANG
  NAMES glslangValidator glslang
  HINTS "$ENV{VULKAN_SDK}/bin"
  NO_CMAKE_FIND_ROOT_PATH REQUIRED
)
set(_assets)
foreach(_size IN ITEMS 64x64 720x1280)
  foreach(_plan IN ITEMS direct mixed swapped alias layout)
    list(APPEND _assets "${CMAKE_CURRENT_BINARY_DIR}/${_size}/${_plan}.pte")
  endforeach()
endforeach()
add_custom_command(
  OUTPUT ${_assets}
  COMMAND
    "${PYTHON_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/make_programs.py"
    --schema "${EXECUTORCH_ROOT}/schema/program.fbs" --out
    "${CMAKE_CURRENT_BINARY_DIR}" --flatc "$<TARGET_FILE:flatc>" --converter
    "${VGF_VIEW_CONVERTER}"
  DEPENDS flatc make_programs.py "${VGF_VIEW_CONVERTER}"
          "${EXECUTORCH_ROOT}/schema/program.fbs"
          "${EXECUTORCH_ROOT}/schema/scalar_type.fbs"
  VERBATIM
)
foreach(_stage IN ITEMS pre post)
  set(_defines)
  if(_stage STREQUAL "pre")
    set(_defines "-DPRODUCER=1")
  endif()
  set(_spv "${CMAKE_CURRENT_BINARY_DIR}/${_stage}.spv")
  add_custom_command(
    OUTPUT "${_spv}"
    COMMAND "${VGF_VIEW_GLSLANG}" --target-env vulkan1.3 -V ${_defines}
            "${CMAKE_CURRENT_SOURCE_DIR}/boundary.comp" -o "${_spv}"
    DEPENDS boundary.comp "${VGF_VIEW_GLSLANG}"
    VERBATIM
  )
  list(APPEND _assets "${_spv}")
endforeach()

add_executable(vgf_borrowed_views_test vgf_borrowed_views_test.cpp ${_assets})
target_include_directories(
  vgf_borrowed_views_test PRIVATE ${_common_include_directories}
                                  ${VULKAN_HEADERS_PATH} ${VOLK_HEADERS_PATH}
)
target_compile_definitions(
  vgf_borrowed_views_test PRIVATE USE_VULKAN_WRAPPER USE_VULKAN_VOLK
)
target_compile_options(
  vgf_borrowed_views_test
  PRIVATE "$<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fexceptions>"
          "$<$<CXX_COMPILER_ID:MSVC>:/EHsc>"
)
target_link_libraries(
  vgf_borrowed_views_test PRIVATE vgf_backend executorch_core program_schema
)
if(TARGET GTest::gtest_main)
  target_link_libraries(vgf_borrowed_views_test PRIVATE GTest::gtest_main)
else()
  target_link_libraries(vgf_borrowed_views_test PRIVATE gtest gtest_main)
endif()
add_test(NAME vgf_borrowed_views_plans
         COMMAND vgf_borrowed_views_test
                 --gtest_filter=BorrowedViews.Plans:BorrowedViews.LoadScope
)
foreach(_size IN ITEMS 64x64 720x1280)
  add_test(NAME vgf_borrowed_views_${_size}
           COMMAND vgf_borrowed_views_test
                   --gtest_filter=BorrowedViews.Frame${_size}
  )
  set_tests_properties(
    vgf_borrowed_views_${_size} PROPERTIES RUN_SERIAL TRUE TIMEOUT 300
  )
endforeach()
