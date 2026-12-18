#!/bin/bash
# Copyright 2026 NXP
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#
# Two-stage build of the executorch_cifarnet_hifi4 example:
#   1. HiFi4 DSP application -> dsp_{literal,text,data}_release.bin
#   2. Cortex-M33 (core0) application embedding the three .bin files -> .elf
# Needs: ARMGCC_DIR, SdkRootDirPath, XCC_DIR, XTENSA_CORE (XTENSA_SYSTEM is
# optional) and model_pte.h in the current directory.
#
# Usage: build_example.sh [--neutron-mode irq|polling]
#   irq      Neutron driven by interrupts (default)
#   polling  Neutron driven by polling

set -ue

NEUTRON_MODE=irq
while [ $# -gt 0 ]; do
    case "$1" in
        --neutron-mode)
            NEUTRON_MODE="${2:-}"
            shift 2 || { echo "--neutron-mode needs a value: irq|polling"; exit 1; }
            ;;
        *)
            echo "Unknown argument: $1"
            echo "Usage: $0 [--neutron-mode irq|polling]"
            exit 1
            ;;
    esac
done
if [ "${NEUTRON_MODE}" != "irq" ] && [ "${NEUTRON_MODE}" != "polling" ]; then
    echo "Invalid --neutron-mode '${NEUTRON_MODE}', expected irq or polling"
    exit 1
fi

for v in ARMGCC_DIR SdkRootDirPath XCC_DIR XTENSA_CORE; do
    if [ -z "${!v:-}" ]; then
        echo "$v needs to be set in the environment!"
        exit 1
    fi
done

if [ ! -f "${SdkRootDirPath}/CMakeLists.txt" ]; then
    echo "SdkRootDirPath=${SdkRootDirPath} is not an mcuxsdk root (no CMakeLists.txt)!"
    exit 1
fi

if [ ! -f model_pte.h ]; then
    echo "Cannot find model_pte.h!"
    exit 1
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WORK_DIR=$(pwd)
BUILD_DIR=${WORK_DIR}/cmake-out
JOBS=$(( $(nproc 2>/dev/null || sysctl -n hw.ncpu) + 1 ))
if [ -n "${XTENSA_SYSTEM:-}" ] && [ ! -e "${XTENSA_SYSTEM}/${XTENSA_CORE}-params" ]; then
  echo "Ignoring XTENSA_SYSTEM=${XTENSA_SYSTEM}: no ${XTENSA_CORE}-params registry there"
  unset XTENSA_SYSTEM
fi
export XCC_DIR XTENSA_CORE

# Neutron driver, firmware and headers come from the eiq_neutron_sdk pip package.
NEUTRON_DIR=$(python3 -c "import eiq_neutron_sdk; print(eiq_neutron_sdk.__path__[0])")/target/imxrt700
# Library variant matches the Xtensa tools release, e.g. .../tools/RJ-2025.5-linux/XtensaTools
XTENSA_RELEASE=$(basename "$(dirname "${XCC_DIR}")" | sed 's/-linux$//')
# The variant without the _polling suffix is the interrupt-driven (IRQ) one.
NEUTRON_LIB_SUFFIX=""
if [ "${NEUTRON_MODE}" = "polling" ]; then
    NEUTRON_LIB_SUFFIX="_polling"
fi
NEUTRON_LIB_DIR=${NEUTRON_LIB_DIR:-${NEUTRON_DIR}/rt700/hifi4/${XTENSA_RELEASE}${NEUTRON_LIB_SUFFIX}}
if [ ! -f "${NEUTRON_LIB_DIR}/libNeutronDriver.a" ]; then
    echo "Neutron driver not found in ${NEUTRON_LIB_DIR}!"
    exit 1
fi

# Neutron IRQ mode needs the interrupt setup in the SDK board init. The patch
# is applied if missing in IRQ mode, and reverted if present in polling mode.
HW_INIT=${SdkRootDirPath}/examples/_boards/mimxrt700evk/eiq_examples/executorch_cifarnet_hifi4/hifi4/hardware_init.c
if [ ! -f "${HW_INIT}" ]; then
    echo "Cannot find ${HW_INIT}! Is SdkRootDirPath a complete MCUXpresso SDK?"
    exit 1
fi
if [ "${NEUTRON_MODE}" = "irq" ]; then
    if ! grep -q Neutron_IRQHandler "${HW_INIT}"; then
        patch "${HW_INIT}" "${SCRIPT_DIR}/hifi4_neutron_irq.diff"
    fi
elif grep -q Neutron_IRQHandler "${HW_INIT}"; then
    patch -R --batch "${HW_INIT}" "${SCRIPT_DIR}/hifi4_neutron_irq.diff" \
        || echo "Could not revert the Neutron IRQ patch, continuing"
fi

rm -rf "${BUILD_DIR}" && mkdir -p "${BUILD_DIR}"

echo "Stage 1: building the HiFi4 DSP image"
cmake -DSdkRootDirPath="${SdkRootDirPath}" \
      -DCMAKE_TOOLCHAIN_FILE="${SdkRootDirPath}/cmake/toolchain/xtensa.cmake" \
      -DMODEL_DIR="${WORK_DIR}" \
      -DNEUTRON_DIR="${NEUTRON_DIR}" \
      -DNEUTRON_LIB_DIR="${NEUTRON_LIB_DIR}" \
      -DCMAKE_BUILD_TYPE=release \
      -G "Unix Makefiles" \
      -B "${BUILD_DIR}/hifi4" \
      "${SCRIPT_DIR}/hifi4"
make -C "${BUILD_DIR}/hifi4" -j"${JOBS}" executorch_cifarnet_hifi4_dsp.elf

for part in literal text data; do
    if [ ! -f "${BUILD_DIR}/hifi4/binary/dsp_${part}_release.bin" ]; then
        echo "HiFi4 build did not produce dsp_${part}_release.bin!"
        exit 1
    fi
done

echo "Stage 2: building the Cortex-M33 image linking the HiFi4 binaries"
cmake -DSdkRootDirPath="${SdkRootDirPath}" \
      -DCMAKE_TOOLCHAIN_FILE="${SdkRootDirPath}/cmake/toolchain/armgcc.cmake" \
      -DDSP_BIN_DIR="${BUILD_DIR}/hifi4/binary" \
      -DCMAKE_BUILD_TYPE=flash_release \
      -G "Unix Makefiles" \
      -B "${BUILD_DIR}/cm33_core0" \
      "${SCRIPT_DIR}/cm33_core0"
make -C "${BUILD_DIR}/cm33_core0" -j"${JOBS}" executorch_cifarnet_hifi4.elf
