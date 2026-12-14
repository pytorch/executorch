#!/usr/bin/env bash
# Branch-only paired CUDA control; not the CUDA system-timeout investigation.
set -euo pipefail

# shellcheck source=/dev/null
source .ci/scripts/install-torch216-canary.sh
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
export TORCHINDUCTOR_CACHE_DIR="$work/inductor"
export TORCHINDUCTOR_COMPILE_THREADS=1
export TRITON_CACHE_DIR="$work/triton"
export CUDA_VISIBLE_DEVICES=0

nvidia-smi --query-gpu=name,driver_version --format=csv
nvcc --version
install_torch216_canary cuda
EXECUTORCH_BUILD_MINIMAL=1 python -m pip install --editable . --no-build-isolation
python .ci/scripts/verify-torch216-canary.py cuda
cmake --workflow --preset llm-release-cuda
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${PWD}/cmake-out/lib:${LD_LIBRARY_PATH:-}"
export EXECUTORCH_EXECUTOR_RUNNER="${PWD}/cmake-out/executor_runner"
test -x "$EXECUTORCH_EXECUTOR_RUNNER"
python -m pytest -v -o 'addopts=' --junitxml="$work/cases.xml" \
  backends/cuda/tests/test_offgraph_kv.py \
  backends/cuda/tests/test_offgraph_kv_q4_gs32_zpf16.py \
  backends/cuda/tests/test_sdpa_varlen.py
python .ci/scripts/verify-torch216-canary.py junit "$work/cases.xml"
