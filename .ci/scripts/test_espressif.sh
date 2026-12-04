#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

set -euo pipefail

et_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
espnn_kernels="${ESPRESSIF_NN_KERNELS:-optimized}"
target="${ESPRESSIF_TARGET:-esp32s3}"
case "${target}" in
    esp32s3|esp32p4) default_idf_version=v6.1 ;;
    # ESP-IDF supports the ESP32-S31 from v6.2.
    esp32s31) default_idf_version=release/v6.2 ;;
    *) echo "ESPRESSIF_TARGET must be esp32s3, esp32p4 or esp32s31" >&2; exit 1 ;;
esac
idf_version="${ESPRESSIF_IDF_VERSION:-${default_idf_version}}"
idf_version_dir="${idf_version//\//-}"
build_dir="${ESPRESSIF_BUILD_DIR:-${et_root}/cmake-out-esp-emulator/${target}/${idf_version_dir}}"
export ESPRESSIF_TARGET="${target}"
case "${espnn_kernels}" in
    optimized) espnn_config=CONFIG_NN_OPTIMIZED ;;
    ansi) espnn_config=CONFIG_NN_ANSI_C ;;
    *) echo "ESPRESSIF_NN_KERNELS must be optimized or ansi" >&2; exit 1 ;;
esac
export ESPRESSIF_TOOLS_DIR="${ESPRESSIF_TOOLS_DIR:-${RUNNER_TEMP:-/tmp}/executorch-espressif/${idf_version_dir}}"
mkdir -p "${build_dir}"
build_dir=$(cd "${build_dir}" && pwd)
cd "${et_root}"

collect_artifacts() {
    local file operator_dir artifact_dir
    if [[ -n "${RUNNER_ARTIFACT_DIR:-}" ]]; then
        mkdir -p "${RUNNER_ARTIFACT_DIR}/${target}"
        for file in "${build_dir}"/*.log "${build_dir}"/*.bpte \
            "${build_dir}"/espnn-*-sdkconfig \
            "${build_dir}/espnn-tests"/*.bpte \
            "${build_dir}/espnn-tests/manifest.json" \
            "${build_dir}/espnn-tests/operators.txt" \
            "${et_root}/examples/espressif/project/dependencies.lock" \
            "${build_dir}/firmware/merged-binary.bin" \
            "${build_dir}/firmware/executorch_esp_runner.elf"; do
            if [[ -f "${file}" ]]; then
                cp "${file}" "${RUNNER_ARTIFACT_DIR}/${target}/"
            fi
        done
        for operator_dir in "${build_dir}"/operator-library-*; do
            [[ -d "${operator_dir}" ]] || continue
            artifact_dir="${RUNNER_ARTIFACT_DIR}/${target}/${operator_dir##*/}"
            mkdir -p "${artifact_dir}"
            for file in "${operator_dir}"/*.log "${operator_dir}"/*.bpte \
                "${operator_dir}"/*.pte \
                "${operator_dir}/sdkconfig" "${operator_dir}"/*.elf \
                "${operator_dir}/merged-binary.bin"; do
                if [[ -f "${file}" ]]; then
                    cp "${file}" "${artifact_dir}/"
                fi
            done
        done
    fi
}
trap collect_artifacts EXIT

bash examples/espressif/setup.sh --minimal --targets="${target}" \
    --idf-version="${idf_version}" 2>&1 | tee "${build_dir}/setup.log"
# shellcheck source=/dev/null
source "${ESPRESSIF_TOOLS_DIR}/setup_path.sh"

python examples/espressif/export_smoke_model.py \
    --output "${build_dir}/smoke.bpte" 2>&1 | tee "${build_dir}/export.log"
python examples/espressif/export_espnn_test_programs.py \
    --output-dir "${build_dir}/espnn-tests" 2>&1 | tee "${build_dir}/espnn-export.log"

# One runtime serves the smoke, delegate and operator-library tests.
# quantized_ops_lib registers kernels outside the selected list, so the registry is sized
# explicitly instead of from the list. The quantized kernels' parallel_for
# runs inline without pthreadpool, which needs POSIX calls ESP-IDF lacks.
espnn_ops=$(tr -d '\n' < "${build_dir}/espnn-tests/operators.txt" \
    | tr ',' '\n' | grep -v '^quantized_decomposed::' | paste -sd, -)

toolchain_file="${IDF_PATH}/tools/cmake/toolchain-${target}.cmake"
if [[ "${target}" != esp32s3 ]]; then
    # ESP-IDF derives the RISC-V -march and -mabi from the chip's config and
    # writes them next to a copy of the toolchain file when a project
    # configures. The example project needs the runtime to configure, so
    # configure hello_world with the same target defaults and build the runtime
    # with its toolchain copy. Otherwise the runtime is soft-float and does not
    # link with the firmware.
    idf.py -C "${IDF_PATH}/examples/get-started/hello_world" \
        -B "${build_dir}/toolchain-flags" \
        -DIDF_TARGET="${target}" \
        -DSDKCONFIG="${build_dir}/toolchain-flags/sdkconfig" \
        -DSDKCONFIG_DEFAULTS="${et_root}/examples/espressif/project/sdkconfig.defaults.${target}" \
        reconfigure 2>&1 | tee "${build_dir}/toolchain-flags.log"
    toolchain_file="${build_dir}/toolchain-flags/toolchain/toolchain-${target}.cmake"
fi
cmake --preset esp-baremetal -G Ninja -B "${build_dir}/runtime" \
    -DCMAKE_TOOLCHAIN_FILE="${toolchain_file}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DEXECUTORCH_BUILD_DEVTOOLS=ON \
    -DEXECUTORCH_BUILD_KERNELS_QUANTIZED=ON \
    -DEXECUTORCH_SELECT_OPS_LIST="aten::add.out,aten::mul.out,${espnn_ops}" \
    -DMAX_KERNEL_NUM=256 \
    -DEXECUTORCH_BUILD_PTHREADPOOL=OFF -DEXECUTORCH_BUILD_CPUINFO=OFF \
    2>&1 | tee "${build_dir}/runtime-configure.log"
cmake --build "${build_dir}/runtime" \
    2>&1 | tee "${build_dir}/runtime-build.log"
cmake --install "${build_dir}/runtime" \
    2>&1 | tee "${build_dir}/runtime-install.log"

idf.py -C examples/espressif/project -B "${build_dir}/firmware" \
    -DIDF_TARGET="${target}" \
    -DSDKCONFIG="${build_dir}/sdkconfig" \
    -DET_BUILD_DIR_PATH="${build_dir}/runtime" \
    -DET_PTE_FILE_PATH="${build_dir}/smoke.bpte" \
    -DET_BUNDLE_IO=ON -DET_NUM_INFERENCES=3 \
    -DET_ATOL=0.000001 -DET_RTOL=0.000001 reconfigure \
    2>&1 | tee "${build_dir}/firmware-configure.log"
cmake --build "${build_dir}/firmware" \
    2>&1 | tee "${build_dir}/firmware-build.log"
idf.py -C examples/espressif/project -B "${build_dir}/firmware" merge-bin \
    2>&1 | tee "${build_dir}/firmware-merge.log"

timeout 130s esp-emu --chip "${target}" \
    --firmware "${build_dir}/firmware/merged-binary.bin" \
    --elf "${build_dir}/firmware/executorch_esp_runner.elf" \
    --net user --psram-size 8M --timeout 120s --exit-on 'Program complete.' \
    2>&1 | tee "${build_dir}/emulator.log"
python examples/espressif/test_emulator.py --chip "${target}" "${build_dir}/emulator.log"

# ESP-NN backend: run every exported program through the ExecuTorch runtime
# and the ESP-NN delegate, and check it against the bundled host reference.
espnn_firmware_dir="${build_dir}/espnn-${espnn_kernels}-firmware"
espnn_sdkconfig="${build_dir}/espnn-${espnn_kernels}-sdkconfig"
espnn_defaults="${build_dir}/espnn-${espnn_kernels}.defaults"
printf '%s=y\n' "${espnn_config}" > "${espnn_defaults}"
# Runs a command with its output in a log, and shows the log's tail on failure.
logged() {
    local log="${build_dir}/$1"
    local start="${SECONDS}"
    shift
    if ! "$@" > "${log}" 2>&1; then
        tail -n 60 "${log}"
        echo "FAIL: see ${log}" >&2
        return 1
    fi
    echo "${log##*/}: $((SECONDS - start))s"
}
# The cases share one firmware directory, but only the tolerances need a
# reconfigure: they are compile definitions, while the model is a build-time
# dependency of the generated header. Group the cases by tolerance, stage
# each case's program at one fixed path, and reconfigure only when the
# tolerance group changes; the manifest is sorted by tolerance below,
# stably, so cases in a group stay in export order.
espnn_staged="${build_dir}/espnn-staged.bpte"
group_atol=""
group_rtol=""
while read -r -u 3 name atol rtol; do
    espnn_log_prefix="espnn-${espnn_kernels}-${name}"
    cp "${build_dir}/espnn-tests/${name}.bpte" "${espnn_staged}"
    if [[ "${atol} ${rtol}" != "${group_atol} ${group_rtol}" ]]; then
        group_atol="${atol}"
        group_rtol="${rtol}"
        logged "${espnn_log_prefix}-configure.log" \
            idf.py -C examples/espressif/project -B "${espnn_firmware_dir}" \
            -DIDF_TARGET="${target}" \
            -DSDKCONFIG="${espnn_sdkconfig}" \
            "-DSDKCONFIG_DEFAULTS=sdkconfig.defaults;${espnn_defaults}" \
            -DET_ESPNN_BACKEND=ON \
            -DET_BUILD_DIR_PATH="${build_dir}/runtime" \
            -DET_PTE_FILE_PATH="${espnn_staged}" \
            -DET_BUNDLE_IO=ON -DET_NUM_INFERENCES=1 \
            -DET_ATOL="${atol}" -DET_RTOL="${rtol}" reconfigure
    fi
    if ! grep -qx "${espnn_config}=y" "${espnn_sdkconfig}"; then
        echo "Expected ${espnn_config}=y in ${espnn_sdkconfig}" >&2
        exit 1
    fi
    logged "${espnn_log_prefix}-build.log" cmake --build "${espnn_firmware_dir}"
    logged "${espnn_log_prefix}-merge.log" \
        idf.py -C examples/espressif/project -B "${espnn_firmware_dir}" merge-bin
    logged "${espnn_log_prefix}-emulator.log" \
        timeout 90s esp-emu --chip "${target}" \
        --firmware "${espnn_firmware_dir}/merged-binary.bin" \
        --elf "${espnn_firmware_dir}/executorch_esp_runner.elf" \
        --net user --psram-size 8M --timeout 60s --exit-on 'Program complete.'
    echo -n "${espnn_kernels}/${name}: "
    python examples/espressif/test_emulator.py --chip "${target}" "${build_dir}/${espnn_log_prefix}-emulator.log"
done 3< <(python -c '
import json, sys
entries = sorted(
    json.load(open(sys.argv[1])), key=lambda e: (e["atol"], e["rtol"])
)
for entry in entries:
    print(entry["name"], entry["atol"], entry["rtol"])
' "${build_dir}/espnn-tests/manifest.json")

if [[ "${espnn_kernels}" == optimized ]]; then
    # Cap pytest-xdist's -n auto to the container's CPU quota below: xdist
    # counts the whole node. Sourced once for every pytest call in this block.
    source .ci/scripts/pytest-parallelism.sh
    esp_python_dir=$(python -c 'import executorch.backends.espressif as esp; print(next(iter(esp.__path__)))')
    logged "scratch-configure.log" cmake -S . \
        -B "${build_dir}/scratch-sizing" -DCMAKE_BUILD_TYPE=Release \
        -DEXECUTORCH_BUILD_ESP_NN_PYBINDS=ON -DEXECUTORCH_OPTIMIZE_SIZE=ON \
        -DESPNN_LOCAL_PATH="${PWD}/examples/espressif/project/managed_components/espressif__esp-nn" \
        -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="${esp_python_dir}"
    logged "scratch-build.log" cmake --build "${build_dir}/scratch-sizing" \
        --target _esp_nn_scratch
    logged "scratch-tests.log" env EXECUTORCH_REQUIRE_ESP_NN_SCRATCH=1 \
        python -m pytest -q backends/espressif/test/test_scratch.py
    # Pure host exports with no firmware directory, emulator, or other
    # shared writable state, so run them in parallel like the cases below.
    logged "operator-library-host-tests.log" env OMP_NUM_THREADS=1 \
        python -m pytest -n auto -q --durations=10 \
        backends/espressif/test/test_pass_manager.py \
        backends/espressif/test/ops -k 'not implementation'
    logged "model-coverage-tests.log" python -m pytest -q -s \
        backends/espressif/test/models -k 'not implementation'
    # Stop on failure so later cases cannot overwrite its firmware and logs.
    # Each case builds firmware and runs the emulator in its own per-worker
    # directory (see EspTester.test_implementation), so run the cases in
    # parallel. Workers are capped to the container's CPU quota above. One
    # torch thread per worker: a thread per core in every worker
    # oversubscribes the machine, as in test_backend.sh's Cadence suite.
    ESPRESSIF_BUILD_DIR="${build_dir}" OMP_NUM_THREADS=1 python -m pytest \
        -n auto -x -v --tb=short --durations=10 backends/espressif/test/ops \
        backends/espressif/test/models -k implementation \
        2>&1 | tee "${build_dir}/operator-library-tests.log"
    for sdkconfig in "${build_dir}"/operator-library-*/sdkconfig; do
        expected_config=CONFIG_NN_OPTIMIZED
        if [[ "${sdkconfig}" == *-ansi/sdkconfig ]]; then
            expected_config=CONFIG_NN_ANSI_C
        fi
        if ! grep -qx "${expected_config}=y" "${sdkconfig}"; then
            echo "Expected ${expected_config}=y in ${sdkconfig}" >&2
            exit 1
        fi
    done
fi
