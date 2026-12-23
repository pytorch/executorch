#!/bin/bash
# Copyright 2026 NXP
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#
# The Xtensa toolchain cannot be downloaded: set XCC_DIR and XTENSA_CORE
# (XTENSA_SYSTEM is optional). Set SdkRootDirPath to reuse an existing mcuxsdk.
# Usage: test_build_from_scratch.sh [--neutron-mode irq|polling]

set -ue
ARM_TOOLCHAIN_URL="${ARM_TOOLCHAIN_URL:-https://developer.arm.com/-/media/Files/downloads/gnu/15.2.rel1/binrel/arm-gnu-toolchain-15.2.rel1-x86_64-arm-none-eabi.tar.xz}"
MCUXSDK_MANIFEST_REV="${MCUXSDK_MANIFEST_REV:-v26.12.00-pvw1}"

for v in XCC_DIR XTENSA_CORE; do
    if [ -z "${!v:-}" ]; then
        echo "$v needs to be set (Xtensa HiFi4 toolchain)!"
        exit 1
    fi
done

# Get arm gcc
echo Downloading ARM GCC toolchain
if [ ! -d arm-toolchain ]; then
    mkdir -p arm-toolchain
    pushd arm-toolchain
    cached_toolchain="${ARM_SETUP_DOWNLOAD_CACHE:-}/$(basename "$ARM_TOOLCHAIN_URL")"
    if [ -n "${ARM_SETUP_DOWNLOAD_CACHE:-}" ] && [ -f "$cached_toolchain" ]; then
        cp "$cached_toolchain" .
    else
        wget "$ARM_TOOLCHAIN_URL"
    fi
    tar -xvf *.tar.xz
    rm *.tar.xz
    popd
fi
export ARMGCC_DIR=$(pwd)/$(find arm-toolchain -maxdepth 1 -type d | tail -1)

# Prepare model
echo Preparing model
"$(dirname "${BASH_SOURCE[0]}")/prepare_model.sh"
if [ ! -f model_pte.h ]; then
    echo "Cannot create the model_pte.h!"
    exit 1
fi

# Get MCUX SDK
if [ -n "${SdkRootDirPath:-}" ] && [ ! -f "${SdkRootDirPath}/CMakeLists.txt" ]; then
    echo "SdkRootDirPath=${SdkRootDirPath} is not an mcuxsdk root (no CMakeLists.txt)."
    echo "Unset it to download the SDK, or point it to the 'mcuxsdk' directory."
    exit 1
fi
if [ -z "${SdkRootDirPath:-}" ]; then
    echo Downloading MCUXpresso SDK
    if [ ! -f mcuxpresso-sdk/mcuxsdk/CMakeLists.txt ]; then
        # west is only used to fetch the SDK, the build itself is plain CMake
        pip install west
        west init -m https://github.com/nxp-mcuxpresso/mcuxsdk-manifests.git \
            --mr "${MCUXSDK_MANIFEST_REV}" mcuxpresso-sdk
        pushd mcuxpresso-sdk
        west update_board --set board mimxrt700evk
        popd
    fi
    export SdkRootDirPath=$(pwd)/mcuxpresso-sdk/mcuxsdk
fi

# Build now
echo Building the example
"$(dirname "${BASH_SOURCE[0]}")/build_example.sh" "$@"

# Test the result: both stages must have produced their outputs
ARTIFACTS=(
    cmake-out/hifi4/release/executorch_cifarnet_hifi4_dsp.elf
    cmake-out/hifi4/binary/dsp_literal_release.bin
    cmake-out/hifi4/binary/dsp_text_release.bin
    cmake-out/hifi4/binary/dsp_data_release.bin
    cmake-out/cm33_core0/flash_release/executorch_cifarnet_hifi4.elf
)
for artifact in "${ARTIFACTS[@]}"; do
    if [ ! -s "${artifact}" ]; then
        echo "Build not successful! Missing ${artifact}"
        exit 1
    fi
done
echo "Build successful. Flash: cmake-out/cm33_core0/flash_release/executorch_cifarnet_hifi4.elf"
exit 0
