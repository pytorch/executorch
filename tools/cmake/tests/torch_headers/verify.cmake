# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

file(READ "${BUILD_DIR}/compile_commands.json" _commands)
string(JSON _count LENGTH "${_commands}")
math(EXPR _last "${_count} - 1")
foreach(_index RANGE ${_last})
  string(JSON _command GET "${_commands}" ${_index} command)
  string(JSON _directory GET "${_commands}" ${_index} directory)
  string(JSON _source GET "${_commands}" ${_index} file)
  separate_arguments(_args NATIVE_COMMAND "${_command}")
  list(FIND _args "-o" _output_flag)
  if(_output_flag LESS 0)
    message(FATAL_ERROR "Expected an object output flag in ${_command}")
  endif()
  math(EXPR _output_file "${_output_flag} + 1")
  list(REMOVE_AT _args ${_output_file} ${_output_flag})
  list(REMOVE_ITEM _args "-c")
  list(APPEND _args "-fsyntax-only")
  execute_process(
    COMMAND ${_args}
    WORKING_DIRECTORY "${_directory}"
    RESULT_VARIABLE _result
    OUTPUT_VARIABLE _stdout
    ERROR_VARIABLE _stderr
  )
  if(NOT _result EQUAL 0)
    message(
      FATAL_ERROR
        "Header precedence failed for ${_source}:\n${_stdout}\n${_stderr}"
    )
  endif()
endforeach()
