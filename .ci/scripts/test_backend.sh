#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
set -eux

# Cap pytest-xdist's `auto` workers to the container's CPU quota.
source .ci/scripts/pytest-parallelism.sh

SUITE=$1
FLOW=$2
ARTIFACT_DIR=$3

REPORT_FILE="$ARTIFACT_DIR/test-report-$FLOW-$SUITE.json"

echo "Running backend test job for suite $SUITE, flow $FLOW."
echo "Saving job artifacts to $ARTIFACT_DIR."

eval "$(conda shell.bash hook)"
CONDA_ENV=$(conda env list --json | jq -r ".envs | .[-1]")
conda activate "${CONDA_ENV}"

if [[ "$(uname)" == "Darwin" ]]; then
    bash .ci/scripts/setup-conda.sh
    eval "$(conda shell.bash hook)"
    CONDA_RUN_CMD="${CONDA_RUN} --no-capture-output"
    ${CONDA_RUN_CMD} pip install awscli==1.37.21
    IS_MACOS=1
else
    CONDA_RUN_CMD=""
    IS_MACOS=0
fi

export PYTHON_EXECUTABLE=python

# CMake options to use, in addition to the defaults.
EXTRA_BUILD_ARGS=""
PYTEST_RETRY_ARGS=()

if [[ "$FLOW" == *qnn* ]]; then
    # Setup QNN sdk and deps - note that this is a bit hacky due to the nature of the
    # Qualcomm build. TODO (gjcomer) Clean this up once the QNN pybinding integration is
    # cleaned up.
    PYTHON_EXECUTABLE=python bash .ci/scripts/setup-linux.sh --build-tool cmake
    PYTHON_EXECUTABLE=python source .ci/scripts/build-qnn-sdk.sh
    QNN_X86_LIB_DIR=`realpath build-x86/lib/`
    export LD_LIBRARY_PATH"=$QNN_X86_LIB_DIR:$QNN_SDK_ROOT/lib/x86_64-linux-clang/:${LD_LIBRARY_PATH:-}"

    # TODO Get SDK root from install scripts
    EXTRA_BUILD_ARGS+=" -DEXECUTORCH_BUILD_QNN=ON -DQNN_SDK_ROOT=$QNN_SDK_ROOT -DEXECUTORCH_BUILD_EXTENSION_TENSOR=ON"
fi

if [[ "$FLOW" == *cpu* ]]; then
    EXTRA_BUILD_ARGS+=" -DEXECUTORCH_BUILD_CPU=ON -DEXECUTORCH_BUILD_XNNPACK=ON -DEXECUTORCH_BUILD_KERNELS_OPTIMIZED=ON"
fi

if [[ "$FLOW" == *vulkan* ]]; then
    # CPU runners can have Mesa ICDs installed without a usable hardware GPU.
    source .ci/scripts/setup-vulkan-linux-deps.sh "swiftshader"

    EXTRA_BUILD_ARGS+=" -DEXECUTORCH_BUILD_VULKAN=ON"
fi

if [[ "$FLOW" == *webgpu* ]]; then
    # Dawn (Tint) + SwiftShader, the spec-faithful headless WebGPU backend.
    source .ci/scripts/setup-webgpu-linux-deps.sh

    EXTRA_BUILD_ARGS+=" -DEXECUTORCH_BUILD_WEBGPU=ON -DDawn_DIR=$Dawn_DIR"
fi

if [[ "$FLOW" == *arm* ]]; then
    if [[ "$SUITE" == "operators" ]]; then
        PYTEST_RETRY_ARGS=(--reruns 2 --reruns-delay 1)
    fi

    # Setup ARM deps. Only the Ethos-U flows run on an FVP.
    if [[ "$FLOW" == *vgf* ]]; then
        .ci/scripts/setup-arm-baremetal-tools.sh --disable-ethos-u-deps --enable-mlsdk-deps --install-mlsdk-deps-with-pip
    elif [[ "$FLOW" == *ethos_u* ]]; then
        .ci/scripts/setup-arm-baremetal-tools.sh
    else
        .ci/scripts/setup-arm-baremetal-tools.sh --disable-ethos-u-deps
    fi
    source examples/arm/arm-scratch/setup_path.sh

    if [[ "$FLOW" == *ethos_u* ]]; then
        # Prepare a test runner binary that can run on the Corstone-3x0 FVPs
        backends/arm/test/setup_testing.sh
    fi

    if [[ "$FLOW" == *vgf* ]]; then
        # Prepare a test runner binary for VKML runtime
        backends/arm/test/setup_testing_vkml.sh
    fi
fi

if [[ "$FLOW" == *cortex_m* ]]; then
    # Cortex-M runs on the Corstone-300 FVP, using the same Arm toolchain as the
    # Ethos-U flows but its own semihosting runner.
    .ci/scripts/setup-arm-baremetal-tools.sh --fvp corstone300
    source examples/arm/arm-scratch/setup_path.sh

    backends/cortex_m/test/build_test_runner.sh
fi

if [[ "$FLOW" == *nxp* ]]; then
    # Install the eIQ Toolkit Python packages (NSYS simulator and Neutron converter).
    pip install -r backends/nxp/requirements-eiq.txt

    # Enable the Neutron delegate, portable kernels, pybindings and extensions
    # required by the operator test suite.
    EXTRA_BUILD_ARGS+=" -DEXECUTORCH_BUILD_NXP_NEUTRON=ON"
    EXTRA_BUILD_ARGS+=" -DEXECUTORCH_BUILD_NXP_NEUTRON_RUNNER=ON"
    EXTRA_BUILD_ARGS+=" -DEXECUTORCH_BUILD_KERNELS_PORTABLE=ON"
    EXTRA_BUILD_ARGS+=" -DEXECUTORCH_BUILD_PYBIND=ON"
    EXTRA_BUILD_ARGS+=" -DEXECUTORCH_BUILD_EXTENSION_MODULE=ON"
    EXTRA_BUILD_ARGS+=" -DEXECUTORCH_BUILD_EXTENSION_DATA_LOADER=ON"
    EXTRA_BUILD_ARGS+=" -DEXECUTORCH_BUILD_EXTENSION_FLAT_TENSOR=ON"
    EXTRA_BUILD_ARGS+=" -DEXECUTORCH_BUILD_EXTENSION_TENSOR=ON"
    EXTRA_BUILD_ARGS+=" -DEXECUTORCH_BUILD_EXTENSION_NAMED_DATA_MAP=ON"

    # Some operator tests (e.g. LSTM) exceed the default 120 s limit on CI runners.
    export EXECUTORCH_OPERATORS_TEST_TIMEOUT_S="${EXECUTORCH_OPERATORS_TEST_TIMEOUT_S:-240}"
fi

if [[ "$FLOW" == *openvino* ]]; then
    # Setup OpenVINO environment
    source .ci/scripts/setup-openvino.sh
    EXTRA_BUILD_ARGS+=" -DEXECUTORCH_BUILD_OPENVINO=ON"
fi

if [[ $IS_MACOS -eq 1 ]]; then
    SETUP_SCRIPT=.ci/scripts/setup-macos.sh
else
    SETUP_SCRIPT=.ci/scripts/setup-linux.sh
fi
CMAKE_ARGS="$EXTRA_BUILD_ARGS" ${CONDA_RUN_CMD} $SETUP_SCRIPT --build-tool cmake --build-mode Release --editable true

if [[ "$FLOW" == *nxp* ]]; then
    # Install test-time Python requirements (neutron-test helpers, etc.).
    pip install -r backends/nxp/requirements-tests-pypi.txt
    PYTHON_EXECUTABLE=python bash examples/nxp/setup.sh

    # Build nxp_executor_runner as a standalone binary. The cmake-out subproject
    # build may produce a differently-linked binary; the standalone build is known
    # to work correctly with the NSYS simulator firmware.
    mkdir -p examples/nxp/executor_runner/build
    pushd examples/nxp/executor_runner/build
    cmake -DCMAKE_BUILD_TYPE=Release ..
    make -j"$(nproc)" nxp_executor_runner_imxrt700
    popd

    export NXP_RUNNER_PATH="$(pwd)/examples/nxp/executor_runner/build/nxp_executor_runner_imxrt700"
fi

if [[ "$FLOW" == *cadence* ]]; then
    # Every Cadence case runs on the x86 cadence_runner. The suite sets per-test
    # timeouts, which take effect only with pytest-timeout installed.
    backends/cadence/build_cadence_runner.sh
    pip install pytest-timeout==2.4.0
    # pytest-xdist runs a worker per core. Torch's default of a thread per core in
    # each worker oversubscribes the machine, and large models then run past the
    # suite's timeout.
    export OMP_NUM_THREADS=1
fi

EXIT_CODE=0
# An Ethos-U failure captures a few hundred thousand lines of Vela operator
# listings, and the runner agent throws System.OutOfMemoryException processing
# a step that size, taking the whole job down before pytest can report. The
# reason for each failure is in its exception message and traceback, which are
# unaffected.
# faulthandler_timeout is pytest's built-in stack dumper, so this adds no
# dependency and fails nothing: after 15 minutes in one test case it prints
# every thread's traceback and the case keeps running. A case that wedges
# otherwise leaves no trace at all - the job is cancelled at the job cap, the
# JSON report below is never written, and the artifact upload fails - which is
# how (coreml, models) spent a month at the 180 minute cap with no one able to
# say which model was stuck or where. Raise the value if a legitimate case ever
# runs this long.
PYTEST_ARGS=(-c /dev/null -o faulthandler_timeout=900 -n auto --show-capture=no)
if [[ ${#PYTEST_RETRY_ARGS[@]} -gt 0 ]]; then
    PYTEST_ARGS+=("${PYTEST_RETRY_ARGS[@]}")
fi
PYTEST_ARGS+=("backends/test/suite/$SUITE/" -m "flow_$FLOW" --json-report --json-report-file="$REPORT_FILE")
if [[ -n "${RUNNER_TEST_RUN_REPORTS_DIR:-}" ]]; then
    # The root conftest.py adds the test-run reporter. With -c /dev/null pytest
    # roots node IDs at /dev; keep the reported test files repo-relative.
    PYTEST_ARGS+=(--rootdir=.)
fi
${CONDA_RUN_CMD} pytest "${PYTEST_ARGS[@]}" || EXIT_CODE=$?
# Generate markdown summary.
${CONDA_RUN_CMD} python -m executorch.backends.test.suite.generate_markdown_summary_json "$REPORT_FILE" > ${GITHUB_STEP_SUMMARY:-"step_summary.md"} --exit-code $EXIT_CODE

# The Cadence flows list their known failures as strict xfails, so any other
# failure, an unexpected pass or an empty selection fails the job.
if [[ "$FLOW" == cadence_* ]]; then
    exit "$EXIT_CODE"
fi
