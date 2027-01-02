# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the BSD-style license in the root LICENSE file.
cmake_minimum_required(VERSION 3.24)

if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  project(ExecuTorchLLGuidance LANGUAGES C CXX)
  option(EXECUTORCH_BUILD_LLGUIDANCE
         "Build native LLGuidance token constraints" OFF
  )
  if(NOT EXECUTORCH_BUILD_LLGUIDANCE)
    return()
  endif()
  include(CTest)
  include(GNUInstallDirs)
  get_filename_component(
    _et_root "../../.." ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/include")
  file(CREATE_LINK "${_et_root}" "${CMAKE_BINARY_DIR}/include/executorch"
       SYMBOLIC
  )
  set(_common_include_directories
      "$<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/include>"
  )
endif()

set(EXECUTORCH_LLGUIDANCE_ROOT
    ""
    CACHE PATH "Trusted native LLGuidance 1.11.0 SDK prefix (include/, lib/)"
)
set(EXECUTORCH_LLGUIDANCE_LIBRARY_SHA256
    ""
    CACHE
      STRING
      "Expected library digest from the trusted build of commit 59008fe59404acbe2f36a5bb95b491d0f623f31f"
)

# CMAKE_OSX_ARCHITECTURES overrides the default target architecture and may be a
# list (a universal build cannot use a single-slice SDK).
set(_llg_arch "${CMAKE_SYSTEM_PROCESSOR}")
if(CMAKE_SYSTEM_NAME STREQUAL "Darwin" AND CMAKE_OSX_ARCHITECTURES)
  set(_llg_arch "${CMAKE_OSX_ARCHITECTURES}")
endif()
if(CMAKE_SIZEOF_VOID_P EQUAL 8
   AND CMAKE_SYSTEM_NAME STREQUAL "Linux"
   AND _llg_arch MATCHES "^(x86_64|amd64|AMD64)$"
)
  set(_llg_filename "libllguidance.so")
elseif(
  CMAKE_SIZEOF_VOID_P EQUAL 8
  AND CMAKE_SYSTEM_NAME STREQUAL "Darwin"
  AND _llg_arch STREQUAL "arm64"
)
  set(_llg_filename "libllguidance.dylib")
else()
  message(FATAL_ERROR "LLGuidance requires a Linux x86_64 or macOS arm64 SDK")
endif()
if(NOT IS_ABSOLUTE "${EXECUTORCH_LLGUIDANCE_ROOT}"
   OR NOT IS_DIRECTORY "${EXECUTORCH_LLGUIDANCE_ROOT}"
)
  message(FATAL_ERROR "Set EXECUTORCH_LLGUIDANCE_ROOT to a trusted SDK prefix")
endif()
set(_include "${EXECUTORCH_LLGUIDANCE_ROOT}/include")
set(_header "${_include}/llguidance.h")
set(_lib "${EXECUTORCH_LLGUIDANCE_ROOT}/lib/${_llg_filename}")
set(_notice "${EXECUTORCH_LLGUIDANCE_ROOT}/share/licenses/llguidance/LICENSE")
foreach(_file IN ITEMS "${_header}" "${_lib}" "${_notice}")
  if(NOT EXISTS "${_file}" OR IS_DIRECTORY "${_file}")
    message(FATAL_ERROR "Incomplete LLGuidance SDK: missing ${_file}")
  endif()
endforeach()
file(SHA256 "${_header}" _digest)
if(NOT _digest STREQUAL
   "478bf63d6a05b06cd85185fa232dde39e18ad0f98b3e4669ce0c77d3f08c17d4"
)
  message(FATAL_ERROR "LLGuidance header does not match the 1.11.0 source pin")
endif()
file(SHA256 "${_notice}" _digest)
if(NOT _digest STREQUAL
   "c2cfccb812fe482101a8f04597dfc5a9991a6b2748266c47ac91b6a5aae15383"
)
  message(FATAL_ERROR "LLGuidance LICENSE does not match the pinned source")
endif()
file(SHA256 "${_lib}" _digest)
if(NOT _digest STREQUAL EXECUTORCH_LLGUIDANCE_LIBRARY_SHA256)
  message(
    FATAL_ERROR
      "LLGuidance library does not match EXECUTORCH_LLGUIDANCE_LIBRARY_SHA256"
  )
endif()
set_property(
  DIRECTORY
  APPEND
  PROPERTY CMAKE_CONFIGURE_DEPENDS "${_header}" "${_lib}" "${_notice}"
)

add_library(llguidance::llguidance SHARED IMPORTED GLOBAL)
set_target_properties(
  llguidance::llguidance PROPERTIES IMPORTED_LOCATION "${_lib}"
                                    INTERFACE_INCLUDE_DIRECTORIES "${_include}"
)
if(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
  # dyld records the dylib's LC_ID_DYLIB, not its path in the SDK prefix.
  set(_llg_id "@rpath/${_llg_filename}")
  find_program(
    _llg_otool
    NAMES otool REQUIRED
    NO_CMAKE_FIND_ROOT_PATH
  )
  execute_process(
    COMMAND "${_llg_otool}" -arch arm64 -D "${_lib}"
    OUTPUT_VARIABLE _llg_id_output
    OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY
  )
  if(NOT _llg_id_output STREQUAL "${_lib}:\n${_llg_id}")
    message(FATAL_ERROR "LLGuidance dylib must have install name ${_llg_id}")
  endif()
  set_target_properties(
    llguidance::llguidance PROPERTIES IMPORTED_SONAME "${_llg_id}"
  )
else()
  # Upstream's ELF cdylib has no SONAME; avoid an absolute DT_NEEDED.
  set_target_properties(
    llguidance::llguidance PROPERTIES IMPORTED_NO_SONAME TRUE
  )
endif()

find_package(Threads REQUIRED)
add_library(extension_llm_llguidance STATIC constraint.cpp)
set_target_properties(
  extension_llm_llguidance PROPERTIES POSITION_INDEPENDENT_CODE ON
)
target_compile_features(extension_llm_llguidance PUBLIC cxx_std_17)
target_include_directories(
  extension_llm_llguidance PUBLIC ${_common_include_directories}
)
target_link_libraries(
  extension_llm_llguidance PRIVATE llguidance::llguidance Threads::Threads
)

if(BUILD_TESTING)
  if(NOT TARGET tokenizers::tokenizers)
    set(EXECUTORCH_TOKENIZERS_SOURCE
        "${CMAKE_CURRENT_SOURCE_DIR}/../tokenizers"
        CACHE PATH "Populated local tokenizer gitlink used by the offline test"
    )
    set(TOKENIZERS_LOG_LEVEL Info)
    add_subdirectory(
      "${EXECUTORCH_TOKENIZERS_SOURCE}" tokenizers EXCLUDE_FROM_ALL
    )
  endif()
  add_subdirectory(test)
endif()
