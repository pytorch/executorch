#!/usr/bin/env bash
# Temporary official ROCm 10.1 Int6 locator; not the full AOTI suite.
set -euo pipefail
ulimit -c 0
export HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0
export TORCHINDUCTOR_COMPILE_THREADS=1
export TORCHINDUCTOR_CACHE_DIR="${RUNNER_TEMP:?}/int6-preflight/inductor"
export TRITON_CACHE_DIR="${RUNNER_TEMP:?}/int6-preflight/triton"
# shellcheck source=/dev/null
source .ci/scripts/install-torch216-canary.sh
install_torch216_canary rocm
EXECUTORCH_BUILD_MINIMAL=1 python -m pip install --editable . --no-build-isolation
python .ci/scripts/verify-torch216-canary.py rocm
python .ci/scripts/probe-int6-rocm-canary.py
