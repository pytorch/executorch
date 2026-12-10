# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
cmake_minimum_required(VERSION 3.24)
set(CMAKE_SKIP_INSTALL_RULES
    ON
    CACHE BOOL "" FORCE
)
# The board supplies its J-Link device; this kit uses the JTAG connector.
macro(app_set_runner_args)
  if(BOARD MATCHES "^ensemble_e8_dk")
    board_runner_args(jlink "--iface=jtag" "--tool-opt=-JTAGConf -1,-1")
  endif()
endmacro()
if(BOARD STREQUAL "mps3/corstone300/fvp")
  list(APPEND ARMFVP_EXTRA_FLAGS -C cpu0.INITSVTOR=0x70000000 -C
       mps3_board.sse300.iotss3_systemcontrol.INITSVTOR_RST=0x70000000
  )
endif()
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(executorch_bundleio)

set(EXECUTORCH_DIR ${ZEPHYR_EXECUTORCH_MODULE_DIR})
include(${EXECUTORCH_DIR}/tools/cmake/Utils.cmake)

target_sources(app PRIVATE src/main.cpp)
target_link_libraries(app PRIVATE libexecutorch extension_runner_util)

if(TARGET bundled_program)
  target_link_libraries(app PRIVATE bundled_program)
else()
  # Keep the unprofiled firmware independent of the other devtools libraries.
  set(bundle_schema_source ${EXECUTORCH_DIR}/devtools/bundled_program/schema)
  set(bundle_schema_dir
      ${CMAKE_CURRENT_BINARY_DIR}/include/executorch/devtools/bundled_program/schema
  )
  set(bundle_schemas ${bundle_schema_source}/bundled_program_schema.fbs
                     ${bundle_schema_source}/scalar_type.fbs
  )
  file(MAKE_DIRECTORY ${bundle_schema_dir})
  set(bundle_header ${bundle_schema_dir}/bundled_program_schema_generated.h)
  add_custom_command(
    OUTPUT ${bundle_header} ${bundle_schema_dir}/scalar_type_generated.h
    COMMAND flatc --cpp --cpp-std c++11 --gen-mutable --scoped-enums -o
            ${bundle_schema_dir} ${bundle_schemas}
    DEPENDS flatc ${bundle_schemas}
    VERBATIM
  )
  target_sources(
    app PRIVATE ${bundle_header}
                ${EXECUTORCH_DIR}/devtools/bundled_program/bundled_program.cpp
  )
  target_include_directories(
    app PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/include
                ${EXECUTORCH_DIR}/third-party/flatbuffers/include
  )
endif()

target_link_libraries_ifdef(CONFIG_SAMPLE_BUNDLE_ETDUMP app PRIVATE etdump)

if(CONFIG_SAMPLE_BUNDLE_EMBEDDED)
  dt_nodelabel(bundle_node NODELABEL "bundle_memory")
  if(bundle_node AND NOT CONFIG_SAMPLE_BUNDLE_COPY_TO_RAM)
    zephyr_linker_sources(SECTIONS bundle.ld)
  endif()
  set(ET_PTE_FILE_PATH
      ""
      CACHE STRING "ExecuTorch .pte or BundleIO .bpte to embed"
  )
  if(ET_PTE_FILE_PATH AND NOT IS_ABSOLUTE "${ET_PTE_FILE_PATH}")
    get_filename_component(
      ET_PTE_FILE_PATH "${ET_PTE_FILE_PATH}" ABSOLUTE BASE_DIR
      "${CMAKE_CURRENT_SOURCE_DIR}"
    )
  endif()
  if(NOT EXISTS "${ET_PTE_FILE_PATH}" OR IS_DIRECTORY "${ET_PTE_FILE_PATH}")
    message(FATAL_ERROR "Set -DET_PTE_FILE_PATH=/absolute/path/model.bpte")
  endif()
  generate_inc_file_for_target(
    app ${ET_PTE_FILE_PATH} ${CMAKE_CURRENT_BINARY_DIR}/bundle.inc
  )
  target_include_directories(app PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
endif()

if(TARGET quantized_ops_lib)
  target_link_libraries(app PRIVATE quantized_ops_lib)
endif()
if(TARGET cortex_m_ops_lib)
  target_link_libraries(app PRIVATE cortex_m_ops_lib)
endif()

if(TARGET executorch_delegate_ethos_u)
  executorch_target_link_options_shared_lib(executorch_delegate_ethos_u)
  target_link_libraries(app PRIVATE executorch_delegate_ethos_u)
endif()
if(TARGET ethosu_core_driver)
  if(CONFIG_SAMPLE_ETHOS_U_SRAM_PORT)
    target_compile_definitions(
      ethosu_core_driver PRIVATE NPU_QCONFIG=0 NPU_REGIONCFG_0=0
    )
  endif()
  target_link_libraries(app PRIVATE ethosu_core_driver)
endif()
