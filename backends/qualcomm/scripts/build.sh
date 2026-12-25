#!/usr/bin/env bash
# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
set -e

pip install -r backends/qualcomm/requirements.txt

# Check if running on macOS/Darwin
if [[ "$(uname -s)" == "Darwin" ]]; then
    echo "Error: Qualcomm backend Python interface requires Linux operating system."
    echo "macOS/Darwin is not supported for building the Qualcomm backend."
    echo "Please use a x64 Linux system or x64 Linux container to build this backend."
    exit 1
fi

SCRIPT_DIR="$( cd "$(dirname "$0")" ; pwd -P)"

# If QNN_SDK_ROOT is set, pass it to cmake. Otherwise cmake will
# auto-download the SDK via download_qnn_sdk.py during configure.
if [[ -n ${QNN_SDK_ROOT} ]]; then
    QNN_SDK_CMAKE_FLAG="-DQNN_SDK_ROOT=${QNN_SDK_ROOT}"

    # Ensure LD_LIBRARY_PATH includes QNN SDK libs
    QNN_LIB_DIR="${QNN_SDK_ROOT}/lib/x86_64-linux-clang"
    if [[ -d "${QNN_LIB_DIR}" ]] && [[ ":${LD_LIBRARY_PATH:-}:" != *":${QNN_LIB_DIR}:"* ]]; then
        export LD_LIBRARY_PATH="${QNN_LIB_DIR}:${LD_LIBRARY_PATH:-}"
    fi
else
    QNN_SDK_CMAKE_FLAG=""
    echo "[QNN] QNN_SDK_ROOT not set. SDK will be auto-downloaded during cmake configure."
fi

set -o xtrace

usage() {
  set +x
  echo "Usage: Build the aarch64 version of executor runner or the python interface of Qnn Manager"
  echo ""
  echo "QNN SDK and Android NDK will be auto-downloaded if not set."
  echo "To use a custom SDK, export QNN_SDK_ROOT=/path/to/qnn_sdk"
  echo "To use a custom NDK, export ANDROID_NDK_ROOT=/path/to/android_ndkXX"
  echo "(or export TOOLCHAIN_ROOT_HOST=/path/to/sysroots/xx_host, "
  echo "TOOLCHAIN_ROOT_TARGET=/path/to/sysroots/xx_target for linux embedded with --enable_linux_embedded)"
  echo ""
  echo "e.g.: executorch$ ./backends/qualcomm/scripts/build.sh --skip_x86_64"
  echo ""
  echo "Direct mode: Use --build_direct_mode <dsp_type> --soc_model <model> to enable."
  echo "<dsp_type> id is mapped to Hexagon SDK dsp id. Refer to Hexagon SDK for more info."
  echo "You can choose either LPAI (ADSP) or CDSP (HTP) as the target DSP:"
  echo "  LPAI (ADSP): dsp_type=0"
  echo "  CDSP (HTP):  dsp_type=3"
  echo ""
  echo "e.g. Build with LPAI direct mode for SM8850 device:"
  echo "  executorch$ ./backends/qualcomm/scripts/build.sh --build_direct_mode 0 --soc_model SM8850"
  echo "e.g. Build with CDSP direct mode for SM8750 device:"
  echo "  executorch$ ./backends/qualcomm/scripts/build.sh --build_direct_mode 3 --soc_model SM8750"
  exit 1
}


[ "$1" = -h ] && usage

BUILD_X86_64="true"
CMAKE_X86_64="build-x86"
BUILD_ANDROID="true"
CMAKE_ANDROID="build-android"
BUILD_HEXAGON="false"
CMAKE_HEXAGON="build-direct"
BUILD_OE_LINUX="false"
CMAKE_OE_LINUX="build-oe-linux"
CLEAN="true"
BUILD_TYPE="RelWithDebInfo"
BUILD_JOB_NUMBER="16"

# Default DSP_TYPE=-1 means direct mode is disabled.
DSP_TYPE=-1
SOC_MODEL=""

if [ -z "$PYTHON_EXECUTABLE" ]; then
  PYTHON_EXECUTABLE="python3"
fi

if [ -z "$BUCK2" ]; then
  BUCK2="buck2"
fi

long_options=skip_x86_64,skip_linux_android,enable_linux_embedded,build_direct_mode:,soc_model:,no_clean,release,job_number:

parsed_args=$(getopt -a --options '' --longoptions $long_options --name "$0" -- "$@")
eval set -- "$parsed_args"

while true ; do
    case "$1" in
        --skip_x86_64) BUILD_X86_64="false"; shift;;
        --skip_linux_android) BUILD_ANDROID="false"; shift;;
        --build_direct_mode) DSP_TYPE="$2"; BUILD_HEXAGON="true"; shift 2;;
        --soc_model) SOC_MODEL="$2"; shift 2;;
        --enable_linux_embedded) BUILD_ANDROID="false"; BUILD_OE_LINUX="true"; shift;;
        --no_clean) CLEAN="false"; shift;;
        --release) BUILD_TYPE="Release"; shift;;
        --job_number) BUILD_JOB_NUMBER="$2"; shift 2;;
        --) shift; break;;
    esac
done

PRJ_ROOT="$( cd "$(dirname "$0")/../../.." ; pwd -P)"

if [ "$DSP_TYPE" -ne -1 ]; then
    if [ "$DSP_TYPE" != "0" ] && [ "$DSP_TYPE" != "3" ]; then
        echo "Error: --build_direct_mode only accepts 0 (ADSP/LPAI) or 3 (CDSP/HTP)."
        exit 1
    fi

    if [ -z "$SOC_MODEL" ]; then
        echo "Error: --soc_model <model> is required when using --build_direct_mode."
        echo "e.g. --soc_model SM8850"
        exit 1
    fi

    source "${SCRIPT_DIR}/build_utils.sh"
    resolve_soc_info "$PYTHON_EXECUTABLE" "$SOC_MODEL" "$DSP_TYPE"
    HTP_ARCH="v${HTP_ARCH}"
    if [ -n "$LPAI_HW_VER" ]; then
        LPAI_HW_VER="v${LPAI_HW_VER}"
    fi
    echo "[QNN Direct Mode] SoC model: ${SOC_MODEL}"
    echo "[QNN Direct Mode] HTP arch version: ${HTP_ARCH}"
    echo "[QNN Direct Mode] LPAI hardware version: ${LPAI_HW_VER}"
fi


if [ "$BUILD_ANDROID" = true ]; then
    if [[ -z ${ANDROID_NDK_ROOT} ]]; then
        echo "[QNN] ANDROID_NDK_ROOT not set. Auto-downloading Android NDK..."
        source "${SCRIPT_DIR}/install_qnn_sdk.sh"
        setup_android_ndk
        if [[ -z ${ANDROID_NDK_ROOT} ]]; then
            echo "[QNN] Error: Failed to download Android NDK."
            echo "[QNN] Set ANDROID_NDK_ROOT manually."
            exit 1
        fi
    fi

    BUILD_ROOT=$PRJ_ROOT/$CMAKE_ANDROID
    if [ "$CLEAN" = true ]; then
        rm -rf $BUILD_ROOT && mkdir $BUILD_ROOT
    else
        # Force rebuild flatccrt for the correct platform
        cd $BUILD_ROOT/third-party/flatcc && make clean
    fi

    cd $BUILD_ROOT
    cmake .. \
        -DCMAKE_INSTALL_PREFIX=$BUILD_ROOT \
        -DCMAKE_BUILD_TYPE=$BUILD_TYPE \
        -DEXECUTORCH_BUILD_QNN=ON \
        -DEXECUTORCH_BUILD_DEVTOOLS=ON \
        -DEXECUTORCH_BUILD_EXTENSION_LLM=ON \
        -DEXECUTORCH_BUILD_EXTENSION_LLM_RUNNER=ON \
        -DEXECUTORCH_BUILD_EXTENSION_MODULE=ON \
        -DEXECUTORCH_BUILD_EXTENSION_DATA_LOADER=ON \
        -DEXECUTORCH_BUILD_EXTENSION_FLAT_TENSOR=ON \
        -DEXECUTORCH_BUILD_EXTENSION_NAMED_DATA_MAP=ON \
        -DEXECUTORCH_BUILD_EXTENSION_TENSOR=ON \
        -DEXECUTORCH_ENABLE_EVENT_TRACER=ON \
        -DEXECUTORCH_ENABLE_LOGGING=ON \
        ${QNN_SDK_CMAKE_FLAG} \
        -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK_ROOT/build/cmake/android.toolchain.cmake \
        -DANDROID_ABI='arm64-v8a' \
        -DEXECUTORCH_BUILD_KERNELS_QUANTIZED=ON \
        -DANDROID_PLATFORM=android-30 \
        -DPYTHON_EXECUTABLE=$PYTHON_EXECUTABLE \
        -B$BUILD_ROOT

    cmake --build $BUILD_ROOT -j$BUILD_JOB_NUMBER --target install

    EXAMPLE_ROOT=examples/qualcomm
    CMAKE_PREFIX_PATH="${BUILD_ROOT};${BUILD_ROOT}/third-party/gflags;"

    if [ "$BUILD_HEXAGON" = "true" ]; then
        DIRECT_MODE_FLAG="-DBUILD_DIRECT_MODE=ON"
    else
        DIRECT_MODE_FLAG="-DBUILD_DIRECT_MODE=OFF"
    fi

    cmake $PRJ_ROOT/$EXAMPLE_ROOT \
        -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK_ROOT/build/cmake/android.toolchain.cmake \
        -DCMAKE_BUILD_TYPE=$BUILD_TYPE \
        -DANDROID_ABI='arm64-v8a' \
        -DANDROID_PLATFORM=android-30 \
        -DCMAKE_PREFIX_PATH=$CMAKE_PREFIX_PATH \
        -DSUPPORT_REGEX_LOOKAHEAD=ON \
        -DBUILD_TESTING=OFF \
        -DEXECUTORCH_ENABLE_LOGGING=ON \
        -DEXECUTORCH_BUILD_KERNELS_QUANTIZED=ON \
        -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=BOTH \
        -DPYTHON_EXECUTABLE=$PYTHON_EXECUTABLE \
        -DDSP_TYPE=$DSP_TYPE \
        $DIRECT_MODE_FLAG \
        -B$EXAMPLE_ROOT

    cmake --build $EXAMPLE_ROOT -j$BUILD_JOB_NUMBER

    LLAMA_EXAMPLE_ROOT=examples/models/llama
    cmake $PRJ_ROOT/$LLAMA_EXAMPLE_ROOT \
        -DBUILD_TESTING=OFF \
        -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK_ROOT/build/cmake/android.toolchain.cmake \
        -DCMAKE_BUILD_TYPE=$BUILD_TYPE \
        -DANDROID_ABI='arm64-v8a' \
        -DANDROID_PLATFORM=android-30 \
        -DCMAKE_PREFIX_PATH=$CMAKE_PREFIX_PATH \
        -DEXECUTORCH_ENABLE_LOGGING=ON \
        -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=BOTH \
        -DPYTHON_EXECUTABLE=$PYTHON_EXECUTABLE \
        -B$LLAMA_EXAMPLE_ROOT

    cmake --build $LLAMA_EXAMPLE_ROOT -j$BUILD_JOB_NUMBER
fi


if [ "$BUILD_HEXAGON" = true ]; then
    if [[ -z ${ANDROID_NDK_ROOT} ]]; then
        echo "Please export ANDROID_NDK_ROOT=/path/to/android_ndkXX"
        exit -1
    fi

    if [[ -z ${HEXAGON_SDK_ROOT} ]]; then
        echo "Please export HEXAGON_SDK_ROOT=/path/to/hexagon-sdk-x.x.x"
        exit -1
    fi

    if [[ -z ${HEXAGON_TOOLS_ROOT} ]]; then
        echo "Please export HEXAGON_TOOLS_ROOT=/path/to/hexagon-sdk-x.x.x/tools/HEXAGON_Tools/x.x.x. Please be aware of tools version is dependent on DSP_VERSION version. Refer to README under this folder for more information."
        exit -1
    fi


    BUILD_ROOT=$PRJ_ROOT/$CMAKE_HEXAGON
    if [ "$CLEAN" = true ]; then
        rm -rf $BUILD_ROOT && mkdir $BUILD_ROOT
    else
        # Force rebuild flatccrt for the correct platform
        cd $BUILD_ROOT/third-party/flatcc && make clean
    fi

    # Build direct mode library
    cd $BUILD_ROOT
    cmake .. \
        -DCMAKE_INSTALL_PREFIX=$BUILD_ROOT \
        -DCMAKE_BUILD_TYPE=$BUILD_TYPE \
        -DEXECUTORCH_BUILD_QNN=ON \
        -DEXECUTORCH_BUILD_XNNPACK=OFF\
        -DEXECUTORCH_BUILD_DEVTOOLS=ON \
        -DEXECUTORCH_BUILD_EXTENSION_MODULE=ON \
        -DEXECUTORCH_BUILD_EXTENSION_DATA_LOADER=ON \
        -DEXECUTORCH_BUILD_EXTENSION_FLAT_TENSOR=ON \
        -DEXECUTORCH_BUILD_EXTENSION_NAMED_DATA_MAP=ON \
        -DEXECUTORCH_BUILD_EXTENSION_TENSOR=ON \
        -DEXECUTORCH_ENABLE_EVENT_TRACER=ON \
        -DEXECUTORCH_ENABLE_LOGGING=ON \
        -DEXECUTORCH_BUILD_PTHREADPOOL=OFF \
        -DEXECUTORCH_BUILD_EXECUTOR_RUNNER=OFF \
        -DFLATCC_ALLOW_WERROR=OFF \
        -DQNN_SDK_ROOT=$QNN_SDK_ROOT \
        -DHEXAGON_SDK_ROOT=$HEXAGON_SDK_ROOT \
        -DHEXAGON_TOOLS_ROOT=$HEXAGON_TOOLS_ROOT \
        -DCDSP_VERSION=$HTP_ARCH \
        -DCMAKE_TOOLCHAIN_FILE=$HEXAGON_SDK_ROOT/build/cmake/hexagon_toolchain.cmake \
        -DDSP_TYPE=$DSP_TYPE \
        -DANDROID_ABI='arm64-v8a' \
        -DEXECUTORCH_BUILD_KERNELS_QUANTIZED=ON \
        -DANDROID_PLATFORM=android-30 \
        -DPYTHON_EXECUTABLE=$PYTHON_EXECUTABLE \
        -B$BUILD_ROOT

    cmake --build $BUILD_ROOT -j$BUILD_JOB_NUMBER --target install

    if [ "$DSP_TYPE" = "0" ]; then
        bash $SCRIPT_DIR/sign_library.sh --direct_mode --htp_arch $HTP_ARCH --lpai_arch $LPAI_HW_VER
    fi
fi


if [ "$BUILD_OE_LINUX" = true ]; then
    if [[ -z ${TOOLCHAIN_ROOT_HOST} ]]; then
        echo "Please export e.g. TOOLCHAIN_ROOT_HOST=/path/to/sysroots/x86_64-qtisdk-linux"
        exit -1
    fi
    if [[ -z ${TOOLCHAIN_ROOT_TARGET} ]]; then
        echo "Please export e.g. TOOLCHAIN_ROOT_TARGET=/path/to/sysroots/armv8a-oe-linux"
        exit -1
    fi

    BUILD_ROOT=$PRJ_ROOT/$CMAKE_OE_LINUX
    if [ "$CLEAN" = true ]; then
        rm -rf $BUILD_ROOT && mkdir $BUILD_ROOT
    else
        # Force rebuild flatccrt for the correct platform
        cd $BUILD_ROOT/third-party/flatcc && make clean
    fi

    TOOLCHAN_PREFIX=$TOOLCHAIN_ROOT_HOST/usr/bin/aarch64-oe-linux/aarch64-oe-linux-
    cd $BUILD_ROOT
    cmake .. \
        -DCMAKE_INSTALL_PREFIX=$BUILD_ROOT \
        -DCMAKE_BUILD_TYPE=$BUILD_TYPE \
        -DCMAKE_C_COMPILER=${TOOLCHAN_PREFIX}gcc \
        -DCMAKE_CXX_COMPILER=${TOOLCHAN_PREFIX}g++ \
        -DCMAKE_SYSROOT=$TOOLCHAIN_ROOT_TARGET \
        -DCMAKE_SYSTEM_NAME=Linux \
        -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
        -DCMAKE_FIND_ROOT_PATH_MODE_PROGRAM=NEVER \
        -DEXECUTORCH_BUILD_QNN=ON \
        -DEXECUTORCH_BUILD_DEVTOOLS=ON \
        -DEXECUTORCH_BUILD_EXTENSION_LLM=ON \
        -DEXECUTORCH_BUILD_EXTENSION_LLM_RUNNER=ON \
        -DEXECUTORCH_BUILD_EXTENSION_MODULE=ON \
        -DEXECUTORCH_BUILD_EXTENSION_DATA_LOADER=ON \
        -DEXECUTORCH_BUILD_EXTENSION_FLAT_TENSOR=ON \
        -DEXECUTORCH_BUILD_EXTENSION_NAMED_DATA_MAP=ON \
        -DEXECUTORCH_BUILD_EXTENSION_TENSOR=ON \
        -DEXECUTORCH_ENABLE_EVENT_TRACER=ON \
        -DEXECUTORCH_ENABLE_LOGGING=ON \
        ${QNN_SDK_CMAKE_FLAG} \
        -DEXECUTORCH_BUILD_KERNELS_QUANTIZED=ON \
        -DPYTHON_EXECUTABLE=$PYTHON_EXECUTABLE \
        -B$BUILD_ROOT

    cmake --build $BUILD_ROOT -j$BUILD_JOB_NUMBER --target install

    EXAMPLE_ROOT=examples/qualcomm
    CMAKE_PREFIX_PATH="${BUILD_ROOT};${BUILD_ROOT}/third-party/gflags;"

    cmake $PRJ_ROOT/$EXAMPLE_ROOT \
        -DCMAKE_BUILD_TYPE=$BUILD_TYPE \
        -DCMAKE_PREFIX_PATH=$CMAKE_PREFIX_PATH \
        -DSUPPORT_REGEX_LOOKAHEAD=ON \
        -DBUILD_TESTING=OFF \
        -DEXECUTORCH_ENABLE_LOGGING=ON \
        -DCMAKE_C_COMPILER=${TOOLCHAN_PREFIX}gcc \
        -DCMAKE_CXX_COMPILER=${TOOLCHAN_PREFIX}g++ \
        -DCMAKE_SYSROOT=$TOOLCHAIN_ROOT_TARGET \
        -DCMAKE_SYSTEM_NAME=Linux \
        -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
        -DEXECUTORCH_BUILD_KERNELS_QUANTIZED=ON \
        -DCMAKE_FIND_ROOT_PATH_MODE_PROGRAM=NEVER \
        -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=BOTH \
        -DPYTHON_EXECUTABLE=$PYTHON_EXECUTABLE \
        -B$EXAMPLE_ROOT

    cmake --build $EXAMPLE_ROOT -j$BUILD_JOB_NUMBER

    LLAMA_EXAMPLE_ROOT=examples/models/llama
    cmake $PRJ_ROOT/$LLAMA_EXAMPLE_ROOT \
        -DBUILD_TESTING=OFF \
        -DCMAKE_BUILD_TYPE=$BUILD_TYPE \
        -DCMAKE_C_COMPILER=${TOOLCHAN_PREFIX}gcc \
        -DCMAKE_CXX_COMPILER=${TOOLCHAN_PREFIX}g++ \
        -DCMAKE_SYSROOT=$TOOLCHAIN_ROOT_TARGET \
        -DCMAKE_SYSTEM_NAME=Linux \
        -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
        -DCMAKE_FIND_ROOT_PATH_MODE_PROGRAM=NEVER \
        -DCMAKE_PREFIX_PATH=$CMAKE_PREFIX_PATH \
        -DEXECUTORCH_ENABLE_LOGGING=ON \
        -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=BOTH \
        -DPYTHON_EXECUTABLE=$PYTHON_EXECUTABLE \
        -B$LLAMA_EXAMPLE_ROOT

    cmake --build $LLAMA_EXAMPLE_ROOT -j$BUILD_JOB_NUMBER
fi

if [ "$BUILD_X86_64" = true ]; then
    BUILD_ROOT=$PRJ_ROOT/$CMAKE_X86_64
    if [ "$CLEAN" = true ]; then
        rm -rf $BUILD_ROOT && mkdir $BUILD_ROOT
    else
        # Force rebuild flatccrt for the correct platform
        cd $BUILD_ROOT/third-party/flatcc && make clean
    fi

    cd $BUILD_ROOT
    cmake \
        -DCMAKE_BUILD_TYPE=$BUILD_TYPE \
        -DCMAKE_INSTALL_PREFIX=$BUILD_ROOT \
        ${QNN_SDK_CMAKE_FLAG} \
        -DEXECUTORCH_BUILD_QNN=ON \
        -DEXECUTORCH_BUILD_DEVTOOLS=ON \
        -DEXECUTORCH_BUILD_EXTENSION_LLM=ON \
        -DEXECUTORCH_BUILD_EXTENSION_LLM_RUNNER=ON \
        -DEXECUTORCH_BUILD_EXTENSION_MODULE=ON \
        -DEXECUTORCH_BUILD_EXTENSION_DATA_LOADER=ON \
        -DEXECUTORCH_BUILD_EXTENSION_FLAT_TENSOR=ON \
        -DEXECUTORCH_BUILD_EXTENSION_NAMED_DATA_MAP=ON \
        -DEXECUTORCH_BUILD_KERNELS_QUANTIZED=ON \
        -DEXECUTORCH_BUILD_KERNELS_QUANTIZED_AOT=ON \
        -DEXECUTORCH_BUILD_EXTENSION_TENSOR=ON \
        -DEXECUTORCH_ENABLE_EVENT_TRACER=ON \
        -DEXECUTORCH_ENABLE_LOGGING=ON \
        -DPYTHON_EXECUTABLE=$PYTHON_EXECUTABLE \
        -S $PRJ_ROOT \
        -B $BUILD_ROOT \

    cmake --build $BUILD_ROOT -j$BUILD_JOB_NUMBER --target install

    rm -f $PRJ_ROOT/backends/qualcomm/python/*
    cp -fv $BUILD_ROOT/backends/qualcomm/Py* "$PRJ_ROOT/backends/qualcomm/python"
    # Keep an editable install's copy if it loads: it links the shared quantized
    # kernels, so the Python runtime can run them. The build-x86 copy does not.
    AOT_LIB=kernels/quantized/libquantized_ops_aot_lib.so
    if [ -f "$PRJ_ROOT/$AOT_LIB" ] &&
        readelf -d "$PRJ_ROOT/$AOT_LIB" | grep -q libexecutorch_kernels_quantized &&
        "$PYTHON_EXECUTABLE" -c "import sys, torch; torch.ops.load_library(sys.argv[1])" "$PRJ_ROOT/$AOT_LIB"; then
        echo "[QNN] Keeping $AOT_LIB from the editable install. Rerun ./install_executorch.sh --editable to refresh it."
    else
        cp -fv "$BUILD_ROOT/$AOT_LIB" "$PRJ_ROOT/kernels/quantized"
    fi
    cp -fv "$PRJ_ROOT/schema/program.fbs" "$PRJ_ROOT/exir/_serialize/program.fbs"
    cp -fv "$PRJ_ROOT/schema/scalar_type.fbs" "$PRJ_ROOT/exir/_serialize/scalar_type.fbs"

   EXAMPLE_ROOT=examples/qualcomm
   CMAKE_PREFIX_PATH="${BUILD_ROOT};${BUILD_ROOT}/third-party/gflags;"

   echo "Update tokenizers submodule..."
   pushd $PRJ_ROOT/extension/llm/tokenizers
   git submodule update --init
   popd
   cmake $PRJ_ROOT/$EXAMPLE_ROOT \
       -DCMAKE_BUILD_TYPE=$BUILD_TYPE \
       -DCMAKE_PREFIX_PATH=$CMAKE_PREFIX_PATH \
       -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=BOTH \
       -DPYTHON_EXECUTABLE=$PYTHON_EXECUTABLE \
       -DSUPPORT_REGEX_LOOKAHEAD=ON \
       -DBUILD_TESTING=OFF \
       -DEXECUTORCH_ENABLE_LOGGING=ON \
       -B$EXAMPLE_ROOT

   cmake --build $EXAMPLE_ROOT -j$BUILD_JOB_NUMBER

   LLAMA_EXAMPLE_ROOT=examples/models/llama
    cmake $PRJ_ROOT/$LLAMA_EXAMPLE_ROOT \
        -DBUILD_TESTING=OFF \
        -DCMAKE_BUILD_TYPE=$BUILD_TYPE \
        -DANDROID_ABI='arm64-v8a' \
        -DANDROID_PLATFORM=android-30 \
        -DCMAKE_PREFIX_PATH=$CMAKE_PREFIX_PATH \
        -DEXECUTORCH_ENABLE_LOGGING=ON \
        -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=BOTH \
        -DPYTHON_EXECUTABLE=$PYTHON_EXECUTABLE \
        -B$LLAMA_EXAMPLE_ROOT

    cmake --build $LLAMA_EXAMPLE_ROOT -j$BUILD_JOB_NUMBER
fi
