# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

if(BUILD_SHARED_LIBS
   OR EXECUTORCH_BUILD_SHARED
   OR GGML_BACKEND_DL
)
  message(
    FATAL_ERROR
      "Audio Python bindings need static ExecuTorch and GGML libraries"
  )
endif()
find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG QUIET)
if(NOT TARGET pybind11::module)
  add_subdirectory(
    ${EXECUTORCH_ROOT}/third-party/pybind11 pybind11 EXCLUDE_FROM_ALL
  )
endif()
pybind11_add_module(_audio MODULE NO_EXTRAS pybindings.cpp)
set_target_properties(
  _audio PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
)
if(APPLE)
  target_link_options(_audio PRIVATE "LINKER:-exported_symbol,_PyInit__audio")
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_options(
    _audio PRIVATE "LINKER:--exclude-libs,ALL"
    "LINKER:--version-script,${CMAKE_CURRENT_SOURCE_DIR}/audio_exports.map"
  )
  set_property(
    TARGET _audio
    APPEND
    PROPERTY LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/audio_exports.map
  )
  target_compile_definitions(_audio PRIVATE ET_AUDIO_ISOLATED_RUNTIME)
  add_test(
    NAME audio_python_exports
    COMMAND ${CMAKE_COMMAND} -DNM=${CMAKE_NM} -DMODULE=$<TARGET_FILE:_audio> -P
            ${CMAKE_CURRENT_SOURCE_DIR}/check_exports.cmake
  )
endif()
target_compile_options(
  _audio PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/GR>
                 $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-frtti>
)
target_link_libraries(
  _audio PRIVATE audio_ggml_host extension_audio_runtime audio_server_frontend
                 executorch_core
)
if(TARGET extension_audio_pte)
  target_link_libraries(_audio PRIVATE extension_audio_pte)
endif()
install(TARGETS _audio
        LIBRARY DESTINATION executorch/extension/audio/apps/python
                COMPONENT audio_python
)
install(
  FILES __init__.py _audio.pyi wav.py
  DESTINATION executorch/extension/audio/apps/python
  COMPONENT audio_python
)
