#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Runs the Espressif Python suite, then builds the ESP-NN delegate for the host,
# plain and with ASan/UBSan, and checks fully delegated programs against the
# bit-exact Python reference on both. The sanitized build also turns on the
# delegate's non-default options. Needs no ESP-IDF toolchain or emulator.

set -euo pipefail

et_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
build_dir="${ESPRESSIF_HOST_BUILD_DIR:-${et_root}/cmake-out-espnn-host}"
cd "${et_root}"

# Cap pytest-xdist's -n auto to the container's CPU quota. The suite is
# pure host work with no shared writable state, so it runs in parallel
# like the emulator tests in test_espressif.sh.
source .ci/scripts/pytest-parallelism.sh

EXECUTORCH_REQUIRE_ESP_NN_SCRATCH=1 OMP_NUM_THREADS=1 python -m pytest \
    -n auto -q --durations=10 backends/espressif/test -k 'not implementation'

for variant in plain sanitized; do
    sanitize=OFF
    if [[ "${variant}" == sanitized ]]; then
        sanitize=ON
    fi
    options=(-DESPNN_HOST_SANITIZE="${sanitize}"
        -DESPNN_DELEGATE_SCRATCH_IN_ARENA="${sanitize}"
        -DESPNN_DELEGATE_PROFILE="${sanitize}")
    cmake -S backends/espressif/test/host -B "${build_dir}/${variant}" -G Ninja \
        -DCMAKE_BUILD_TYPE=RelWithDebInfo \
        -DPYTHON_EXECUTABLE="$(command -v python)" "${options[@]}"
    cmake --build "${build_dir}/${variant}"
    ESPNN_HOST_RUNNER="${build_dir}/${variant}/espnn_host_runner" \
        ESPNN_HOST_INTERPRETER="${build_dir}/${variant}/espnn_host_interpreter" \
        OMP_NUM_THREADS=1 \
        python -m pytest -n auto -v --tb=short --durations=10 \
        backends/espressif/test/test_host_runtime.py \
        backends/espressif/test/test_host_interpreter.py
done
