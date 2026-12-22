# Copyright 2026 NXP
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

cmake_minimum_required(VERSION 3.16)
project(nxp_executor_runner C CXX)

option(EVENT_TRACER "Build with event tracing support" ON)

# Board mode: build for an i.MX board (Linux) instead of the NSYS simulator.
option(NXP_RUNNER_BOARD "Build the runner for the board, not for NSYS" OFF)

set(NXP_RUNNER_DEFINES)
if(NOT NXP_RUNNER_BOARD)
  list(APPEND NXP_RUNNER_DEFINES NEUTRON_CMODEL)
endif()
set(NXP_RUNNER_LIBS)

# One nxp_executor_runner_<target> is built for each target of the list, e.g.
# -DEIQ_NEUTRON_TARGETS="imxrt700;imx95"
set(EIQ_NEUTRON_TARGETS
    "imxrt700"
    CACHE STRING "Neutron Targets to build the executor_runner for"
)
set(EXECUTORCH_PATH ${CMAKE_CURRENT_LIST_DIR}/../../../)

# Targets whose nsys needs a config file (--nsys_config is mandatory)
set(NXP_RUNNER_NSYS_CONFIG_FILE_TARGETS imxrt700)
# Targets whose nsys is selected by SoC name, built into the driver (no config
# file)
set(NXP_RUNNER_NSYS_SOC_NAME_TARGETS imx95 imx943 s32k5)

find_package(
  Python
  COMPONENTS Interpreter
  REQUIRED
)

# The Neutron Driver of each target is the target neutron-driver-<target>. If
# not defined by the parent project, it is imported from the installed eIQ
# Neutron SDK package.
foreach(target IN LISTS EIQ_NEUTRON_TARGETS)
  message(STATUS "Looking for Neutron Driver neutron-driver-${target}")
  if(NOT TARGET neutron-driver-${target})
    message(
      STATUS "Looking for Neutron Driver neutron-driver-${target} -- not found"
    )

    message(STATUS "Looking for eIQ Neutron SDK")
    execute_process(
      COMMAND
        ${Python_EXECUTABLE} -c
        "import eiq_neutron_sdk, os; print(os.path.dirname(eiq_neutron_sdk.__file__))"
      OUTPUT_VARIABLE EIQ_NEUTRON_SDK_PATH
      OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    message(
      STATUS "Looking for eIQ Neutron SDK -- found: ${EIQ_NEUTRON_SDK_PATH}"
    )
    set(EIQ_NEUTRON_TARGET_DIR "${EIQ_NEUTRON_SDK_PATH}/target/${target}")
    if(NOT EXISTS ${EIQ_NEUTRON_TARGET_DIR})
      message(FATAL_ERROR "Looking for Neutron target ${target} -- not found")
    endif()
    message(
      STATUS
        "Looking for Neutron target ${target} -- found: ${EIQ_NEUTRON_TARGET_DIR}"
    )

    if(NXP_RUNNER_BOARD)
      set(EIQ_NEUTRON_DRIVER_DIR "${EIQ_NEUTRON_TARGET_DIR}/${target}")
    else()
      set(EIQ_NEUTRON_DRIVER_DIR "${EIQ_NEUTRON_TARGET_DIR}/cmodel")
    endif()

    add_library(neutron-driver-${target} STATIC IMPORTED GLOBAL)
    set_target_properties(
      neutron-driver-${target}
      PROPERTIES
        IMPORTED_LOCATION "${EIQ_NEUTRON_DRIVER_DIR}/libNeutronDriver.a"
        INTERFACE_INCLUDE_DIRECTORIES
        "${EIQ_NEUTRON_TARGET_DIR}/common/include;${EIQ_NEUTRON_TARGET_DIR}/driver/include"
    )

    # Add a virtual target to dump the path to corresponding neutron_firmware
    add_custom_target(
      locate_neutron_firmware-${target}
      echo ${EIQ_NEUTRON_DRIVER_DIR}/NeutronFirmware.elf
    )
  else()
    message(
      STATUS "Looking for Neutron Driver neutron-driver-${target} -- found"
    )
  endif()
endforeach()

# Check if the ExecuTorch Target is already defined, what indicate this
# CMakeLists.txt is involved as subproject:
message(STATUS "Looking for executorch target")
if(NOT TARGET executorch)
  message(STATUS "Looking for executorch target -- not found, adding")
  set(EXECUTORCH_BUILD_NXP_NEUTRON ON)
  set(EXECUTORCH_BUILD_KERNELS_QUANTIZED ON)
  set(EXECUTORCH_BUILD_KERNELS_QUANTIZED_AOT ON)
  if(EVENT_TRACER)
    set(EXECUTORCH_BUILD_DEVTOOLS ON)
    set(EXECUTORCH_ENABLE_EVENT_TRACER ON)
  endif()
  add_subdirectory(
    "${EXECUTORCH_PATH}" "${CMAKE_CURRENT_BINARY_DIR}/executorch"
    EXCLUDE_FROM_ALL
  )
else()
  message(STATUS "Looking for executorch target -- found")
endif()

if(EVENT_TRACER)
  list(APPEND NXP_RUNNER_DEFINES ET_EVENT_TRACER_ENABLED)
  list(APPEND NXP_RUNNER_LIBS etdump flatccrt)

  message(STATUS "Looking for flatccrt")
  if(NOT TARGET flatccrt)
    message(STATUS "Looking for flatccrt -- not found, adding")
    add_subdirectory(
      "${EXECUTORCH_PATH}/third-party/flatcc"
      "${CMAKE_CURRENT_BINARY_DIR}/flatcc" EXCLUDE_FROM_ALL
    )
  else()
    message(STATUS "Looking for flatcc -- found")
  endif()
  # flatcc adds the "_d" postfix in Debug, which ExecuTorch sets by default,
  # while this project may link with the plain name.
  set_target_properties(flatccrt PROPERTIES DEBUG_POSTFIX "")
endif()

message(STATUS "Looking for gflags")
if(NOT TARGET gflags::gflags)
  message(STATUS "Looking for gflags -- not found, adding")
  add_subdirectory(
    "${EXECUTORCH_PATH}/third-party/gflags"
    "${CMAKE_CURRENT_BINARY_DIR}/gflags" EXCLUDE_FROM_ALL
  )
else()
  message(STATUS "Looking for gflags -- found")
endif()

set(CMAKE_CXX_STANDARD 17)
foreach(target IN LISTS EIQ_NEUTRON_TARGETS)
  set(NXP_RUNNER_NAME nxp_executor_runner_${target})

  if(${target} IN_LIST NXP_RUNNER_NSYS_CONFIG_FILE_TARGETS)
    set(NXP_RUNNER_NSYS_DEFINE NXP_RUNNER_NSYS_CONFIG_FILE)
  elseif(${target} IN_LIST NXP_RUNNER_NSYS_SOC_NAME_TARGETS)
    set(NXP_RUNNER_NSYS_DEFINE NXP_RUNNER_NSYS_SOC_NAME)
  else()
    message(
      FATAL_ERROR
        "Neutron target ${target} is not in NXP_RUNNER_NSYS_CONFIG_FILE_TARGETS nor NXP_RUNNER_NSYS_SOC_NAME_TARGETS"
    )
  endif()

  add_executable(
    ${NXP_RUNNER_NAME}
    nxp_executor_runner.cpp
    ${EXECUTORCH_PATH}/extension/data_loader/file_data_loader.cpp
  )

  target_compile_definitions(
    ${NXP_RUNNER_NAME} PRIVATE ${NXP_RUNNER_DEFINES} ${NXP_RUNNER_NSYS_DEFINE}
  )

  target_link_libraries(
    ${NXP_RUNNER_NAME}
    PRIVATE executorch
            executorch_kernels
            neutron-driver-${target}
            gflags::gflags
            "-Wl,--whole-archive"
            executorch_delegate_neutron
            "-Wl,--no-whole-archive"
            ${NXP_RUNNER_LIBS}
  )
endforeach()
