# Copyright 2026 NXP
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#
# Cortex-M33 (core0) image of executorch_cifarnet_hifi4. It boots the HiFi4 DSP
# and embeds the dsp_{literal,text,data}_release.bin images built from ../hifi4.

cmake_minimum_required(VERSION 3.24)

set(CMAKE_EXECUTABLE_LIBRARY_PREFIX)
set(CMAKE_EXECUTABLE_LIBRARY_SUFFIX)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/${CMAKE_BUILD_TYPE})
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

project(executorch_cifarnet_hifi4 LANGUAGES C CXX ASM)

foreach(var SdkRootDirPath DSP_BIN_DIR)
  if(NOT ${var})
    message(FATAL_ERROR "${var} must be set")
  endif()
endforeach()

set(SDK_EX ${SdkRootDirPath}/examples/eiq_examples)
set(SDK_BOARD ${SdkRootDirPath}/examples/_boards/mimxrt700evk)
set(SDK_BOARD_EX ${SDK_BOARD}/eiq_examples/executorch_cifarnet_hifi4)
set(SDK_DEV ${SdkRootDirPath}/devices/RT/RT700/MIMXRT798S)
set(MCUX_SDK_PROJECT_NAME executorch_cifarnet_hifi4.elf)

set(CPU_FLAGS "-mcpu=cortex-m33 -mthumb -mfloat-abi=hard -mfpu=fpv5-sp-d16")
set(CPU_DEFINES
    "-DCPU_MIMXRT798SGFOB_cm33_core0 -DMIMXRT798S_cm33_core0_SERIES \
     -DMCUXPRESSO_SDK -D__STARTUP_CLEAR_BSS -D__STARTUP_INITIALIZE_NONCACHEDATA \
     -DBOOT_HEADER_ENABLE=1 -DDSP_IMAGE_COPY_TO_RAM=1 -DEIQ_EXAMPLE_HSRUN_CLOCK \
     -DSDK_DEBUGCONSOLE=1 -DSDK_I2C_BASED_COMPONENT_USED=1 -DNDEBUG \
     -DPRINTF_ADVANCED_ENABLE=1 -DPRINTF_FLOAT_ENABLE=1"
)
set(COMMON_FLAGS
    "-Os -fno-common -ffunction-sections -fdata-sections -fno-builtin -mapcs"
)
set(CMAKE_C_FLAGS
    "${CMAKE_C_FLAGS} ${CPU_FLAGS} ${CPU_DEFINES} ${COMMON_FLAGS} -std=gnu99"
)
set(CMAKE_ASM_FLAGS "${CMAKE_ASM_FLAGS} ${CPU_FLAGS} ${CPU_DEFINES}")
set(CMAKE_EXE_LINKER_FLAGS
    "${CMAKE_EXE_LINKER_FLAGS} ${CPU_FLAGS} ${COMMON_FLAGS} -Wl,--gc-sections -Wl,-static -Wl,--no-warn-rwx-segments -specs=nano.specs -specs=nosys.specs -T\"${SDK_DEV}/gcc/MIMXRT798Sxxxx_cm33_core0_flash.ld\""
)

add_executable(
  ${MCUX_SDK_PROJECT_NAME}
  ${SDK_BOARD}/flash_config/flash_config.c
  ${SDK_BOARD}/board.c
  ${SDK_BOARD}/pmic_support.c
  ${SDK_BOARD}/common/clock/cm33_core0/clock_config.c
  ${SDK_BOARD_EX}/cm33_core0/hardware_init.c
  ${SDK_BOARD_EX}/cm33_core0/pin_mux.c
  ${SDK_BOARD_EX}/dsp_support.c
  ${SDK_BOARD_EX}/incbin.S
  ${SDK_EX}/executorch_cifarnet_hifi4/cm/main_cm33.c
  ${SDK_DEV}/startup_MIMXRT798S_cm33_core0.c
  ${SDK_DEV}/system_MIMXRT798S_cm33_core0.c
  ${SDK_DEV}/drivers/fsl_clock.c
  ${SDK_DEV}/drivers/fsl_dsp.c
  ${SDK_DEV}/drivers/fsl_power.c
  ${SDK_DEV}/drivers/fsl_reset.c
  ${SdkRootDirPath}/drivers/common/fsl_common.c
  ${SdkRootDirPath}/drivers/common/fsl_common_arm.c
  ${SdkRootDirPath}/drivers/cache/xcache/fsl_cache.c
  ${SdkRootDirPath}/drivers/glikey/fsl_glikey.c
  ${SdkRootDirPath}/drivers/gpio/fsl_gpio.c
  ${SdkRootDirPath}/drivers/lpflexcomm/fsl_lpflexcomm.c
  ${SdkRootDirPath}/drivers/lpflexcomm/lpi2c/fsl_lpi2c.c
  ${SdkRootDirPath}/drivers/lpflexcomm/lpuart/fsl_lpuart.c
  ${SdkRootDirPath}/drivers/xspi/fsl_xspi.c
  ${SdkRootDirPath}/components/assert/fsl_assert.c
  ${SdkRootDirPath}/components/debug_console_lite/fsl_debug_console.c
  ${SdkRootDirPath}/components/misc_utilities/fsl_memcpy.S
  ${SdkRootDirPath}/components/misc_utilities/fsl_memset.S
  ${SdkRootDirPath}/components/misc_utilities/fsl_sbrk.c
  ${SdkRootDirPath}/components/misc_utilities/fsl_syscall_stub.c
  ${SdkRootDirPath}/components/pmic/pca9422/fsl_pca9422.c
  ${SdkRootDirPath}/components/str/fsl_str.c
  ${SdkRootDirPath}/components/uart/fsl_adapter_lpuart.c
)

target_include_directories(
  ${MCUX_SDK_PROJECT_NAME}
  PRIVATE ${DSP_BIN_DIR}
          ${SDK_DEV}/drivers
          ${SDK_DEV}
          ${SDK_DEV}/cm33_core0
          ${SdkRootDirPath}/devices/RT/RT700/periph
          ${SdkRootDirPath}/arch/arm/CMSIS/Core/Include
          ${SdkRootDirPath}/arch/arm/CMSIS/Core/Include/m-profile
          ${SDK_BOARD}/flash_config
          ${SDK_BOARD}
          ${SDK_BOARD}/common/clock/cm33_core0
          ${SDK_BOARD_EX}/cm33_core0
          ${SDK_BOARD_EX}
          ${SdkRootDirPath}/drivers/common
          ${SdkRootDirPath}/drivers/glikey
          ${SdkRootDirPath}/drivers/gpio
          ${SdkRootDirPath}/drivers/lpflexcomm
          ${SdkRootDirPath}/drivers/lpflexcomm/lpi2c
          ${SdkRootDirPath}/drivers/lpflexcomm/lpuart
          ${SdkRootDirPath}/drivers/xspi
          ${SdkRootDirPath}/drivers/cache/xcache
          ${SdkRootDirPath}/components/assert
          ${SdkRootDirPath}/components/debug_console_lite
          ${SdkRootDirPath}/components/pmic/pca9422
          ${SdkRootDirPath}/components/str
          ${SdkRootDirPath}/components/uart
          ${SDK_EX}/common
)

# The SDK sources expect the Kconfig header and the version macro the SDK build
# system normally generates.
include(${SdkRootDirPath}/cmake/extension/mcux_version.cmake)
target_compile_definitions(
  ${MCUX_SDK_PROJECT_NAME}
  PRIVATE "MCUXSDK_VERSION_FULL_STR=\"${MCUXSDK_VERSION_FULL}\""
)
target_compile_options(${MCUX_SDK_PROJECT_NAME} PRIVATE -Wno-attributes)
target_link_libraries(
  ${MCUX_SDK_PROJECT_NAME} PRIVATE -Wl,--start-group -lm -lc -lgcc -lnosys
                                   -Wl,--end-group
)
