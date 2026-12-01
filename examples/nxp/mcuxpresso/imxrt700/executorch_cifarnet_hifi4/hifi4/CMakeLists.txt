# Copyright 2026 NXP
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#
# HiFi4 DSP image of executorch_cifarnet_hifi4. Produces the three
# dsp_{literal,text,data}.bin files that are linked into the Cortex-M33 image.

cmake_minimum_required(VERSION 3.24)

set(CMAKE_EXECUTABLE_LIBRARY_PREFIX)
set(CMAKE_EXECUTABLE_LIBRARY_SUFFIX)
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/${CMAKE_BUILD_TYPE})

project(executorch_cifarnet_hifi4_dsp LANGUAGES C CXX ASM)

foreach(var SdkRootDirPath MODEL_DIR NEUTRON_DIR NEUTRON_LIB_DIR)
  if(NOT ${var})
    message(FATAL_ERROR "${var} must be set")
  endif()
endforeach()

set(EXECUTORCH_ROOT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../../../../..)
get_filename_component(EXECUTORCH_ROOT_DIR ${EXECUTORCH_ROOT_DIR} ABSOLUTE)
set(SDK_EX ${SdkRootDirPath}/examples/eiq_examples)
set(SDK_BOARD ${SdkRootDirPath}/examples/_boards/mimxrt700evk)
set(SDK_BOARD_EX ${SDK_BOARD}/eiq_examples/executorch_cifarnet_hifi4/hifi4)
set(SDK_DEV ${SdkRootDirPath}/devices/RT/RT700/MIMXRT798S)
set(TARGET_NAME executorch_cifarnet_hifi4_dsp.elf)

set(XTENSA_FLAGS "--xtensa-core=$ENV{XTENSA_CORE}")
if(DEFINED ENV{XTENSA_SYSTEM})
  set(XTENSA_FLAGS "${XTENSA_FLAGS} --xtensa-system=$ENV{XTENSA_SYSTEM}")
endif()
set(DSP_DEFINES
    "-DCPU_MIMXRT798SGFOB_hifi4 -DMCUXPRESSO_SDK -DSDK_DEBUGCONSOLE=1 \
     -DNO_HEAP_USAGE=1 -DC10_USING_CUSTOM_GENERATED_MACROS=1 \
     -DXOS_CLOCK_FREQ=237500000 -DPRINTF_ADVANCED_ENABLE=1 \
     -DPRINTF_FLOAT_ENABLE=1 -DNDEBUG -DET_LOG_ENABLED=0"
)
set(DSP_WARN
    "-Wno-sign-compare -Wno-format -Wno-shift-count-overflow -Wno-deprecated-declarations -Wno-int-in-bool-context -Wno-unused-command-line-argument"
)
set(DSP_COMMON
    "${XTENSA_FLAGS} -Os -fsigned-char -mlongcalls ${DSP_DEFINES} ${DSP_WARN}"
)
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${DSP_COMMON} -std=c99")
set(CMAKE_CXX_FLAGS
    "${CMAKE_CXX_FLAGS} ${DSP_COMMON} -stdlib=libc++ -std=c++17 -fno-rtti -fno-exceptions"
)
set(CMAKE_ASM_FLAGS "${CMAKE_ASM_FLAGS} ${XTENSA_FLAGS}")
set(CMAKE_EXE_LINKER_FLAGS
    "${CMAKE_EXE_LINKER_FLAGS} ${XTENSA_FLAGS} -Wl,--orphan-handling=place -mlsp=${SDK_DEV}/xtensa/hifi4/min-rt"
)

add_executable(
  ${TARGET_NAME}
  ${SDK_DEV}/drivers/fsl_clock.c
  ${SDK_DEV}/drivers/fsl_reset.c
  ${SDK_BOARD}/board.c
  ${SDK_BOARD_EX}/pin_mux.c
  ${SDK_BOARD_EX}/hardware_init.c
  ${SdkRootDirPath}/drivers/common/fsl_common.c
  ${SdkRootDirPath}/drivers/common/fsl_common_dsp.c
  ${SdkRootDirPath}/drivers/gpio/fsl_gpio.c
  ${SdkRootDirPath}/drivers/inputmux/fsl_inputmux.c
  ${SdkRootDirPath}/drivers/lpflexcomm/fsl_lpflexcomm.c
  ${SdkRootDirPath}/drivers/lpflexcomm/lpuart/fsl_lpuart.c
  ${SdkRootDirPath}/components/assert/fsl_assert.c
  ${SdkRootDirPath}/components/debug_console_lite/fsl_debug_console.c
  ${SdkRootDirPath}/components/str/fsl_str.c
  ${SdkRootDirPath}/components/uart/fsl_adapter_lpuart.c
  ${SDK_EX}/common/timer_xtensa.c
  ${SDK_EX}/common/sys_info/sys_info.c
  ${SDK_EX}/common/image/image_decode_raw.c
  ${SDK_EX}/common/image/image_load.c
  ${SDK_EX}/executorch_cifarnet_hifi4/hifi4/main.cpp
  ${SDK_EX}/executorch_cifarnet_hifi4/hifi4/RegisterKernels.cpp
  ${EXECUTORCH_ROOT_DIR}/backends/nxp/runtime/NeutronBackend.cpp
)

target_include_directories(
  ${TARGET_NAME}
  PRIVATE ${MODEL_DIR}
          ${SDK_DEV}/drivers
          ${SDK_DEV}
          ${SdkRootDirPath}/devices/RT/RT700/periph
          ${SDK_BOARD}
          ${SDK_BOARD_EX}
          ${SdkRootDirPath}/drivers/common
          ${SdkRootDirPath}/drivers/gpio
          ${SdkRootDirPath}/drivers/inputmux
          ${SdkRootDirPath}/drivers/lpflexcomm
          ${SdkRootDirPath}/drivers/lpflexcomm/lpuart
          ${SdkRootDirPath}/components/assert
          ${SdkRootDirPath}/components/debug_console_lite
          ${SdkRootDirPath}/components/str
          ${SdkRootDirPath}/components/uart
          ${SDK_EX}/executorch_cifarnet_hifi4/hifi4
          ${SDK_EX}/common
          ${SDK_EX}/common/image
          ${NEUTRON_DIR}/driver/include
          ${NEUTRON_DIR}/common/include
)

# sys_info.c needs the version macro supplied by the SDK's normal build system.
include(${SdkRootDirPath}/cmake/extension/mcux_version.cmake)
target_compile_definitions(
  ${TARGET_NAME} PRIVATE "MCUXSDK_VERSION_FULL_STR=\"${MCUXSDK_VERSION_FULL}\""
)

set(EXECUTORCH_BUILD_PYBIND OFF)
set(EXECUTORCH_BUILD_TESTS OFF)
set(EXECUTORCH_BUILD_DEVTOOLS OFF)
set(EXECUTORCH_BUILD_EXECUTOR_RUNNER OFF)
set(EXECUTORCH_BUILD_CPUINFO OFF)
set(EXECUTORCH_BUILD_PTHREADPOOL OFF)
set(EXECUTORCH_BUILD_EXTENSION_RUNNER_UTIL ON)
set(EXECUTORCH_BUILD_PORTABLE_OPS ON)
set(EXECUTORCH_BUILD_KERNELS_QUANTIZED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE OFF)
add_subdirectory(
  ${EXECUTORCH_ROOT_DIR} ${CMAKE_BINARY_DIR}/executorch EXCLUDE_FROM_ALL
)

target_link_libraries(
  ${TARGET_NAME}
  PRIVATE -Wl,--start-group
          -lxos
          executorch
          executorch_core
          extension_runner_util
          quantized_kernels
          portable_kernels
          ${NEUTRON_LIB_DIR}/libNeutronDriver.a
          ${NEUTRON_LIB_DIR}/libNeutronFirmware.a
          -Wl,--end-group
)

# Split the ELF into the three images the Cortex-M33 core copies to the DSP.
set(DSP_BIN_DIR ${CMAKE_BINARY_DIR}/binary)
file(MAKE_DIRECTORY ${DSP_BIN_DIR})
set(OBJCOPY_BASE ${CMAKE_OBJCOPY} --xtensa-params= -Obinary
                 $<TARGET_FILE:${TARGET_NAME}>
)
set(OBJCOPY_CORE --xtensa-core=$ENV{XTENSA_CORE})
if(DEFINED ENV{XTENSA_SYSTEM})
  list(APPEND OBJCOPY_CORE --xtensa-system=$ENV{XTENSA_SYSTEM})
endif()

add_custom_command(
  TARGET ${TARGET_NAME}
  POST_BUILD
  COMMAND
    ${OBJCOPY_BASE} ${DSP_BIN_DIR}/dsp_literal_release.bin ${OBJCOPY_CORE}
    --only-section=.Level3InterruptVector.literal
    --only-section=.DebugExceptionVector.literal
    --only-section=.NMIExceptionVector.literal
    --only-section=.UserExceptionVector.literal
  COMMAND
    ${OBJCOPY_BASE} ${DSP_BIN_DIR}/dsp_text_release.bin ${OBJCOPY_CORE}
    --only-section=.ResetVector.text --only-section=.WindowVectors.text
    --only-section=.Level2InterruptVector.text
    --only-section=.Level3InterruptVector.text
    --only-section=.DebugExceptionVector.text
    --only-section=.NMIExceptionVector.text
    --only-section=.KernelExceptionVector.text
    --only-section=.UserExceptionVector.text
    --only-section=.DoubleExceptionVector.text
  COMMAND
    ${OBJCOPY_BASE} ${DSP_BIN_DIR}/dsp_data_release.bin ${OBJCOPY_CORE}
    --only-section=.clib.rodata --only-section=.rtos.rodata
    --only-section=.rodata --only-section=.text --only-section=.clib.data
    --only-section=.rtos.percpu.data --only-section=.data --only-section=.bss
  VERBATIM
)
