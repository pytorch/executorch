# Copyright (c) 2026 Samsung Electronics Co. LTD
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

function(enn_target_compile_options target_name executorch_source_dir)
  if(NOT FLATC_EXECUTABLE)
    set(FLATC_EXECUTABLE flatc)
  endif()
  if(FLATC_EXECUTABLE MATCHES "^\\$<TARGET_FILE:([^>]+)>$")
    set(_flatc_dependency "${CMAKE_MATCH_1}")
  elseif(TARGET "${FLATC_EXECUTABLE}" OR IS_ABSOLUTE "${FLATC_EXECUTABLE}")
    set(_flatc_dependency "${FLATC_EXECUTABLE}")
  else()
    find_program(
      _flatc_dependency NAMES "${FLATC_EXECUTABLE}" REQUIRED NO_CACHE
    )
    set(FLATC_EXECUTABLE "${_flatc_dependency}")
  endif()
  set(_schema
      "${executorch_source_dir}/backends/samsung/serialization/compile_options_def.fbs"
  )
  set(_include_dir "${CMAKE_BINARY_DIR}/schema/include")
  set(_output_dir "${_include_dir}/executorch/backends/samsung")
  set(_header "${_output_dir}/compile_options_def_generated.h")
  if(NOT TARGET enn_compile_options_output)
    add_custom_command(
      OUTPUT ${_header}
      COMMAND ${CMAKE_COMMAND} -E make_directory "${_output_dir}"
      COMMAND ${FLATC_EXECUTABLE} --cpp --cpp-std c++11 --scoped-enums -o
              "${_output_dir}" "${_schema}"
      DEPENDS ${_schema} ${_flatc_dependency}
      VERBATIM
    )
    add_custom_target(enn_compile_options_output DEPENDS ${_header})
  endif()
  target_include_directories(
    ${target_name} BEFORE
    PRIVATE ${_include_dir}
            "${executorch_source_dir}/third-party/flatbuffers/include"
  )
  add_dependencies(${target_name} enn_compile_options_output)
endfunction()
