#!/usr/bin/env bash
# Branch-only ROCm 10.1 RC4 coverage check. Not the full AOTI workflow.
set -euo pipefail

ci_tmp=$(mktemp -d "${RUNNER_TEMP:?}/offgraph-sdpa.XXXXXX")
trap 'rm -rf "$ci_tmp"' EXIT
export HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0
export TORCHINDUCTOR_COMPILE_THREADS=1
export TORCHINDUCTOR_CACHE_DIR="$ci_tmp/inductor" TRITON_CACHE_DIR="$ci_tmp/triton"
unset PYTEST_ADDOPTS

# shellcheck source=/dev/null
source .ci/scripts/install-torch216-canary.sh
install_torch216_canary rocm
python - <<'PY'
import json
import sys
from pathlib import Path

assert sys.version_info[:3] == (3, 11, 18), sys.version
meta = Path(sys.prefix) / "conda-meta"
for key, build in (
    ("python", "3.11.18-hd9cb797_0"),
    ("libstdcxx", "15.2.0-h39759b7_8"),
    ("libgcc", "15.2.0-h69a1729_8"),
    ("libstdcxx-ng", "15.2.0-hc03a8fd_8"),
):
    record = json.loads((meta / f"{key}-{build}.json").read_text())
    assert record["name"] == key and f"{record['version']}-{record['build']}" == build, record["name"]
    print(f"[offgraph-sdpa-canary] {key}={build}")
PY
EXECUTORCH_BUILD_MINIMAL=1 python -m pip install --editable . --no-build-isolation
python .ci/scripts/verify-torch216-canary.py rocm

CMAKE_PREFIX_PATH=$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')
export CMAKE_PREFIX_PATH
cmake --preset llm-release-rocm -DEXECUTORCH_BUILD_TESTS=ON
build=cmake-out-rocm-llm
verify_torch216_hip_cmake "$build/CMakeCache.txt"
cmake --build "$build" --target executor_runner test_cuda_allocator test_cuda_mutable_state \
  --parallel "$(nproc)"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${PWD}/$build/backends/cuda:${PWD}/$build/extension/cuda:${ROCM_PATH}/lib:${LD_LIBRARY_PATH:-}"

ctest --test-dir "$build" --no-tests=error -V -R '^test_cuda_(allocator|mutable_state)$' \
  | tee "$ci_tmp/native.log"
grep -Eq '\[ *OK *\] CudaAllocatorTest\.CopyRoundtrip ' "$ci_tmp/native.log"
grep -Eq '\[ *OK *\] CudaMutableStateTest\.CapturesClonesAndRebindsDeviceBuffer ' "$ci_tmp/native.log"

for binary in "$build/backends/cuda/libaoti_cuda_shims.so" "$build/executor_runner"; do
  links=$(ldd "$binary")
  printf '%s\n' "$links"
  if grep -Eq 'not found|libcudart' <<< "$links"; then
    echo "Unexpected runtime dependencies for $binary" >&2
    exit 1
  fi
  hip=$(awk '/libamdhip64\.so/ {print $3}' <<< "$links")
  [[ -f "$hip" && "$(realpath "$hip")" == "${CONDA_PREFIX}/"* ]]
done
grep -q '^EXECUTORCH_BUILD_CUDA:BOOL=OFF$' "$build/CMakeCache.txt"
grep -q '^EXECUTORCH_BUILD_ROCM:BOOL=ON$' "$build/CMakeCache.txt"
grep -q 'find_dependency(hip CONFIG)' "$build/executorch-backend-dependencies.cmake"
if grep -q 'find_dependency(CUDAToolkit)' "$build/executorch-backend-dependencies.cmake"; then
  exit 1
fi
export EXECUTORCH_EXECUTOR_RUNNER="$PWD/$build/executor_runner"

python -m pytest -v -o 'addopts=' -p no:rerunfailures --junitxml="$ci_tmp/results.xml" \
  backends/cuda/tests/test_offgraph_kv.py \
  backends/cuda/tests/test_offgraph_kv_q4_gs32_zpf16.py \
  backends/cuda/tests/test_sdpa_varlen.py
python .ci/scripts/verify-torch216-canary.py junit "$ci_tmp/results.xml"
python .ci/scripts/verify-offgraph-sdpa-canary.py "$ci_tmp/results.xml"
