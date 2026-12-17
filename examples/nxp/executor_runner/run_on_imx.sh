#!/bin/bash
# Copy nxp executor runner, a model and a dataset to an i.MX board and run it.
#
# Usage: run_on_imx.sh --ip=<board-ip> --model=<model.pte> --dataset=<dir> --workdir=<dir-on-board>
#                      [--user=root] [--runner=<path>]
#
# The board type (i.MX95 or i.MX943) is read from the board to pick the runner built by cross_build_imx.sh.

# Stop on the first error, on unset variables and on failed pipes.
set -euo pipefail

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
EXECUTORCH_DIR=$( cd -- "${SCRIPT_DIR}/../../.." &> /dev/null && pwd )

IP=""
MODEL=""
DATASET=""
WORKDIR=""
TARGET=""
BOARD_USER="root"
RUNNER=""

# Print helpers: step heading, error and exit, usage text.
step() { echo; echo "==> $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }
usage() { sed -n '2,7p' "$0" | sed 's/^# \{0,1\}//'; }

# Name of the running step, printed by the trap below on failure.
CURRENT_STEP="initialization"
# On failure, print the step and the line.
trap 'echo "ERROR: failed during: ${CURRENT_STEP} (line ${LINENO})" >&2' ERR

# Parse the arguments.
for arg in "$@"; do
    case $arg in
        --ip=*) IP="${arg#*=}" ;;
        --model=*) MODEL="${arg#*=}" ;;
        --dataset=*) DATASET="${arg#*=}" ;;
        --workdir=*) WORKDIR="${arg#*=}" ;;
        --user=*) BOARD_USER="${arg#*=}" ;;
        --runner=*) RUNNER="${arg#*=}" ;;
        -h|--help) usage; exit 0 ;;
        *) usage; die "Unknown argument '$arg'" ;;
    esac
done

# Check the mandatory arguments.
for var in IP MODEL DATASET WORKDIR; do
    if [ -z "${!var}" ]; then
        usage
        die "Missing mandatory argument --$(echo "$var" | tr 'A-Z' 'a-z')"
    fi
done

BOARD="${BOARD_USER}@${IP}"

# Check that the model and dataset exist and ssh/scp are installed.
CURRENT_STEP="checking local files"
step "Checking local files"
[ -f "${MODEL}" ] || die "File not found: ${MODEL}"
[ -d "${DATASET}" ] || die "Dataset folder not found: ${DATASET}"
for tool in ssh scp; do
    command -v "$tool" > /dev/null || die "Required tool '$tool' not found."
done

# Check that the board is reachable, create the working directory and read the SoC name (e.g. i.MX95).
CURRENT_STEP="connecting to the board"
step "Connecting to ${BOARD}"
BOARD_SOC=$(ssh -o ConnectTimeout=10 "${BOARD}" "mkdir -p '${WORKDIR}' && { cat /sys/devices/soc0/soc_id 2> /dev/null || true; }") \
    || die "Cannot connect to ${BOARD}."

# The SoC name selects the default runner.
SOC_NAME=$(echo "${BOARD_SOC}" | tr 'A-Z' 'a-z' | tr -d '.[:space:]-')
case "${SOC_NAME}" in
    imx95*) TARGET="imx95" ;;
    imx943*) TARGET="imx943" ;;
esac
if [ -z "${RUNNER}" ] && [ -z "${TARGET}" ]; then
    die "Cannot detect the board type (soc_id: '${BOARD_SOC}'). Pass --runner=<path>."
fi
[ -z "${TARGET}" ] || echo "    Board: ${TARGET}"

# Default runner: the one built by cross_build_imx.sh.
RUNNER="${RUNNER:-${EXECUTORCH_DIR}/cmake-out-imx/build-${TARGET}-linux/nxp_executor_runner_${TARGET}}"
RUNNER_NAME="$(basename "${RUNNER}")"
[ -f "${RUNNER}" ] || die "File not found: ${RUNNER}"

# Copy the runner, the model and the dataset.
CURRENT_STEP="copying files"
step "Copying files to ${BOARD}:${WORKDIR}"
scp -r "${RUNNER}" "${MODEL}" "${DATASET}" "${BOARD}:${WORKDIR}/" || die "Copy to the board failed."

# Run the runner from the working directory.
CURRENT_STEP="running on the board"
step "Running ${RUNNER_NAME} on the board"
ssh "${BOARD}" "cd '${WORKDIR}' && chmod +x './${RUNNER_NAME}' && './${RUNNER_NAME}' --model='$(basename "${MODEL}")' --dataset='$(basename "${DATASET}")'" \
    || die "Running ${RUNNER_NAME} on the board failed."

step "Done"
echo "    Output tensors are in ${BOARD}:${WORKDIR}/results"
