#!/bin/bash
# Cross-compile nxp executor runner for i.MX95 or i.MX943 (AArch64 Linux).
#
# Usage: cross_build_imx.sh --target=imx95|imx943 [--tools-dir=<dir>] [--clean]
#
# --tools-dir: where the toolchain is downloaded and the build goes (default: <executorch>/cmake-out-imx).
# Requires: the eiq_neutron_sdk Python package, installed for the python in PATH, with the i.MX board library
#           (target/<target>/<target>/libNeutronDriver.a). Install it with: pip install -r backends/nxp/requirements-eiq.txt
# To copy the built runner to an i.MX board and run it there, use run_on_imx.sh (it needs --ip=<board-ip>).

# Stop on the first error, on unset variables and on failed pipes.
set -euo pipefail

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
EXECUTORCH_DIR=$( cd -- "${SCRIPT_DIR}/../../.." &> /dev/null && pwd )

# Arm GNU toolchain (same one for both boards).
TOOLCHAIN_VERSION="13.3.rel1"
TOOLCHAIN_NAME="arm-gnu-toolchain-${TOOLCHAIN_VERSION}-x86_64-aarch64-none-linux-gnu"
# SHA-256 of the tarball for this version (from Arm's published .sha256asc file).
TOOLCHAIN_SHA256="${TOOLCHAIN_SHA256:-322f0b4482fc0d9fa0bb468134841f08d8c554c54ff5aa29a13a7a24bf7e1eb5}"
# Set TOOLCHAIN_URL in the environment to download from a mirror (the tarball must match TOOLCHAIN_SHA256).
TOOLCHAIN_URL="${TOOLCHAIN_URL:-https://developer.arm.com/-/media/Files/downloads/gnu/${TOOLCHAIN_VERSION}/binrel/${TOOLCHAIN_NAME}.tar.xz}"
TRIPLE="aarch64-none-linux-gnu"
SUPPORTED_TARGETS="imx95 imx943"

TARGET=""
TOOLS_DIR="${EXECUTORCH_DIR}/cmake-out-imx"
CLEAN=false

# Print helpers: step heading, detail line, error and exit.
step() { echo; echo "==> $*"; }
info() { echo "    $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

# Name of the running step, printed by the trap below on failure.
CURRENT_STEP="initialization"
# On failure, print the step and the line.
trap 'echo "ERROR: failed during: ${CURRENT_STEP} (line ${LINENO})" >&2' ERR

# Parse the arguments.
for arg in "$@"; do
    case $arg in
        --target=*) TARGET="${arg#*=}" ;;
        --tools-dir=*) TOOLS_DIR="$(realpath -m "${arg#*=}")" ;;
        --clean) CLEAN=true ;;
        -h|--help) sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) die "Unknown argument '$arg'" ;;
    esac
done

# Only the i.MX95 and i.MX943 boards are supported.
[ -n "$TARGET" ] || die "Missing --target. Supported targets: $SUPPORTED_TARGETS"
if [[ ! " $SUPPORTED_TARGETS " =~ " $TARGET " ]]; then
    die "Unsupported target '$TARGET'. Supported targets: $SUPPORTED_TARGETS"
fi

BUILD_DIR="${TOOLS_DIR}/build-${TARGET}-linux"
RUNNER_NAME="nxp_executor_runner_${TARGET}"
RUNNER_PATH="${BUILD_DIR}/${RUNNER_NAME}"

# --clean removes the build folder only, the toolchain is kept.
if [ "$CLEAN" = true ]; then
    step "Removing ${BUILD_DIR}"
    rm -rf "${BUILD_DIR}"
    exit 0
fi

# Check the needed tools (cmake, make, tar, python, sha256sum, curl).
CURRENT_STEP="checking prerequisites"
step "Checking prerequisites (target: ${TARGET})"
for tool in cmake make tar python sha256sum curl; do
    command -v "$tool" > /dev/null || die "Required tool '$tool' not found."
done
info "OK"

# Download the toolchain once.
CURRENT_STEP="downloading the toolchain"
step "Getting the Arm GNU toolchain ${TOOLCHAIN_VERSION}"
mkdir -p "${TOOLS_DIR}"
TOOLCHAIN_ROOT="${TOOLS_DIR}/${TOOLCHAIN_NAME}"
if [ ! -d "${TOOLCHAIN_ROOT}" ]; then
    info "Downloading ${TOOLCHAIN_URL}"
    curl -fL --retry 3 -o "${TOOLS_DIR}/${TOOLCHAIN_NAME}.tar.xz" "${TOOLCHAIN_URL}" \
        || die "Download failed: ${TOOLCHAIN_URL}"
    # Verify the tarball against the pinned checksum.
    CURRENT_STEP="verifying the toolchain checksum"
    ACTUAL_SHA256=$(sha256sum "${TOOLS_DIR}/${TOOLCHAIN_NAME}.tar.xz" | cut -d' ' -f1)
    if [ "${ACTUAL_SHA256}" != "${TOOLCHAIN_SHA256}" ]; then
        rm -f "${TOOLS_DIR}/${TOOLCHAIN_NAME}.tar.xz"
        die "Toolchain checksum mismatch (expected '${TOOLCHAIN_SHA256}', got '${ACTUAL_SHA256}')."
    fi
    info "Checksum OK"
    CURRENT_STEP="downloading the toolchain"
    tar -xJf "${TOOLS_DIR}/${TOOLCHAIN_NAME}.tar.xz" -C "${TOOLS_DIR}"
    rm -f "${TOOLS_DIR}/${TOOLCHAIN_NAME}.tar.xz"
else
    info "Already present: ${TOOLCHAIN_ROOT}"
fi

# The compiler is found through PATH.
CURRENT_STEP="setting up the cross-compiler"
step "Setting up the cross-compiler"
export PATH="${TOOLCHAIN_ROOT}/bin:${PATH}"
"${TRIPLE}-gcc" --version | head -n 1

# The board driver comes with the eiq_neutron_sdk package.
CURRENT_STEP="checking the board Neutron Driver"
step "Checking the board Neutron Driver in eiq_neutron_sdk"
SDK_PATH=$(python -c "import eiq_neutron_sdk, os; print(os.path.dirname(eiq_neutron_sdk.__file__))") \
    || die "eiq_neutron_sdk is not installed for the Python in PATH ($(command -v python)). Install it with: pip install -r ${EXECUTORCH_DIR}/backends/nxp/requirements-eiq.txt"
DRIVER_LIB="${SDK_PATH}/target/${TARGET}/${TARGET}/libNeutronDriver.a"
[ -f "${DRIVER_LIB}" ] || die "Board Neutron Driver not found: ${DRIVER_LIB}"
info "Found: ${DRIVER_LIB}"

# CMAKE_SYSTEM_NAME makes CMake cross-compile.
CURRENT_STEP="configuring the build"
step "Configuring the build in ${BUILD_DIR}"
cmake -S "${SCRIPT_DIR}" \
      -B "${BUILD_DIR}" \
      -DCMAKE_SYSTEM_NAME=Linux \
      -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
      -DCMAKE_C_COMPILER="${TRIPLE}-gcc" \
      -DCMAKE_CXX_COMPILER="${TRIPLE}-g++" \
      -DCMAKE_BUILD_TYPE=Release \
      -DNXP_RUNNER_BOARD=ON \
      -DEIQ_NEUTRON_TARGETS="${TARGET}"

# Build only the runner.
CURRENT_STEP="building ${RUNNER_NAME}"
step "Building ${RUNNER_NAME}"
cmake --build "${BUILD_DIR}" --target "${RUNNER_NAME}" -j "$(nproc)"

# Report where the binary is and how to run it.
[ -f "${RUNNER_PATH}" ] || die "Build finished, but ${RUNNER_PATH} was not found."
step "Build complete"
info "Output: ${RUNNER_PATH}"
file "${RUNNER_PATH}" 2> /dev/null | sed 's/^/    /' || true

echo
echo "To copy the runner to the board and run it (replace <board-ip> with the board's IP address):"
echo "  ${SCRIPT_DIR}/run_on_imx.sh --ip=<board-ip> \\"
echo "      --model=<model.pte> --dataset=<dataset-dir> --workdir=<dir-on-board>"
