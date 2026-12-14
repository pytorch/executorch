#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

set -euo pipefail

ROCM_VERSION="${ROCM_VERSION:-7.2}"
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
PYTORCH_ROCM_INDEX="${PYTORCH_ROCM_INDEX:-https://download.pytorch.org/whl/test/rocm${ROCM_VERSION}}"
TORCHAO_ROCM_WHEEL_BASE="${TORCHAO_ROCM_WHEEL_BASE:-https://download.pytorch.org/whl/nightly/rocm${ROCM_VERSION}}"
ROCM_CI_TMP_ROOT="${RUNNER_TEMP:-/tmp}"
mkdir -p "${ROCM_CI_TMP_ROOT}" 2>/dev/null || ROCM_CI_TMP_ROOT=/tmp
ROCM_CI_TMPDIR="$(mktemp -d "${ROCM_CI_TMP_ROOT}/executorch-rocm-ci.XXXXXX")"
trap 'rm -rf "${ROCM_CI_TMPDIR}"' EXIT

export ROCM_PATH
export HIP_VISIBLE_DEVICES=0
export CUDA_VISIBLE_DEVICES=0
export TORCHINDUCTOR_CACHE_DIR="${ROCM_CI_TMPDIR}/inductor-cache"
export TORCHINDUCTOR_COMPILE_THREADS=1

if [[ "${EXECUTORCH_TORCH216_CANARY:-0}" == 1 ]]; then
  export TRITON_CACHE_DIR="${ROCM_CI_TMPDIR}/triton-cache"
  # shellcheck source=/dev/null
  source .ci/scripts/install-torch216-canary.sh
  install_torch216_canary rocm
else
  read -r TORCH_VERSION TORCHAO_VERSION < <(
    python - <<'PY'
from install_requirements import ROCM_TORCH_VERSION, ROCM_TORCHAO_NIGHTLY_VERSION

print(ROCM_TORCH_VERSION, ROCM_TORCHAO_NIGHTLY_VERSION)
PY
  )
  # TorchAO ROCm wheels are not exposed by the per-version pip index.
  TORCHAO_WHEEL="${TORCHAO_ROCM_WHEEL_BASE}/torchao-${TORCHAO_VERSION}"
  TORCHAO_WHEEL+="%2Brocm${ROCM_VERSION}-cp310-abi3-manylinux_2_28_x86_64.whl"
  python -m pip install "torch==${TORCH_VERSION}" \
    --index-url "${PYTORCH_ROCM_INDEX}"
  python -m pip install -r requirements-dev.txt \
    "${TORCHAO_WHEEL}"
fi
EXECUTORCH_BUILD_MINIMAL=1 \
  python -m pip install --editable . --no-build-isolation

if [[ "${EXECUTORCH_TORCH216_CANARY:-0}" == 1 ]]; then
  python .ci/scripts/verify-torch216-canary.py rocm
else
  if ! command -v conda >/dev/null; then
    echo "The ROCm CI image must provide conda for its C++ runtime libraries"
    exit 1
  fi
  conda install -y -c conda-forge 'libstdcxx-ng>=12'
fi

python - <<'PY'
import torch
import torchao
import triton

assert torch.version.hip is not None, "PyTorch is not a ROCm build"
assert torch.version.cuda is None, "PyTorch unexpectedly reports a CUDA runtime"
assert torch.cuda.is_available(), "No AMD GPU is visible through PyTorch"
assert "+rocm" in torchao.__version__, "TorchAO is not a ROCm build"

device = torch.cuda.get_device_properties(0)
arch = device.gcnArchName.split(":", 1)[0]
assert arch == "gfx950", f"Expected gfx950, got {device.gcnArchName}"
assert device.warp_size == 64, f"Expected wave64, got {device.warp_size}"
assert arch in torch.cuda.get_arch_list(), (
    f"{arch} is not supported by this PyTorch build: {torch.cuda.get_arch_list()}"
)

print("PyTorch:", torch.__version__)
print("TorchAO:", torchao.__version__)
print("ROCm:", torch.version.hip)
print("Triton:", triton.__version__)
print("Device:", device.name, device.gcnArchName)
print("Architectures:", torch.cuda.get_arch_list())
PY

if command -v rocminfo >/dev/null; then
  rocminfo | sed -n '1,160p'
fi
if command -v rocm-smi >/dev/null; then
  rocm-smi --showproductname --showmeminfo vram --showuse --showtemp || true
elif command -v amd-smi >/dev/null; then
  amd-smi static --gpu all || true
fi

TORCH_CMAKE_PREFIX="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
export CMAKE_PREFIX_PATH="${TORCH_CMAKE_PREFIX}"

cmake --preset llm-release-rocm -DEXECUTORCH_BUILD_TESTS=ON
if [[ "${EXECUTORCH_TORCH216_CANARY:-0}" == 1 ]]; then
  verify_torch216_hip_cmake cmake-out-rocm-llm/CMakeCache.txt
fi
cmake --build cmake-out-rocm-llm \
  --target executor_runner test_cuda_allocator test_cuda_mutable_state \
  --parallel "$(nproc)"

PYTHON_PREFIX="$(python -c 'import sys; print(sys.prefix)')"
export LD_LIBRARY_PATH="${PYTHON_PREFIX}/lib:${PWD}/cmake-out-rocm-llm/backends/cuda:${PWD}/cmake-out-rocm-llm/extension/cuda:${ROCM_PATH}/lib:${LD_LIBRARY_PATH:-}"

if [[ "${EXECUTORCH_TORCH216_CANARY:-0}" == 1 ]]; then
  ctest --test-dir cmake-out-rocm-llm --no-tests=error -V \
    -R '^test_cuda_(allocator|mutable_state)$' | tee "${ROCM_CI_TMPDIR}/native.log"
  grep -Eq '\[ *OK *\] CudaAllocatorTest\.CopyRoundtrip ' "${ROCM_CI_TMPDIR}/native.log"
  grep -Eq '\[ *OK *\] CudaMutableStateTest\.CapturesClonesAndRebindsDeviceBuffer ' \
    "${ROCM_CI_TMPDIR}/native.log"
else
  ctest --test-dir cmake-out-rocm-llm \
    -R 'test_cuda_(allocator|mutable_state)' \
    -V
fi

# Targeted builds leave the shim in the build tree rather than install lib/.
for ROCM_CI_BINARY in \
  cmake-out-rocm-llm/backends/cuda/libaoti_cuda_shims.so \
  cmake-out-rocm-llm/executor_runner; do
  ROCM_CI_LINKS="$(ldd "${ROCM_CI_BINARY}")"
  printf '%s\n' "${ROCM_CI_LINKS}"
  if grep -q 'not found' <<<"${ROCM_CI_LINKS}"; then
    echo "Missing runtime dependency in ${ROCM_CI_BINARY}"
    exit 1
  fi
  if grep -q 'libcudart' <<<"${ROCM_CI_LINKS}"; then
    echo "Unexpected CUDA runtime dependency in ${ROCM_CI_BINARY}"
    exit 1
  fi
  HIP_LINK="$(awk '/libamdhip64\.so/ {print $3}' <<<"${ROCM_CI_LINKS}")"
  if [[ -z "$HIP_LINK" ]]; then
    echo "HIP runtime dependency missing from ${ROCM_CI_BINARY}"
    exit 1
  fi
  if [[ "${EXECUTORCH_TORCH216_CANARY:-0}" == 1 ]]; then
    [[ -f "$HIP_LINK" && "$(realpath "$HIP_LINK")" == "${CONDA_PREFIX}/"* ]]
  fi
done

if ! grep -q '^EXECUTORCH_BUILD_CUDA:BOOL=OFF$' \
  cmake-out-rocm-llm/CMakeCache.txt; then
  echo "ROCm CI unexpectedly enabled the CUDA build"
  exit 1
fi
if ! grep -q '^EXECUTORCH_BUILD_ROCM:BOOL=ON$' \
  cmake-out-rocm-llm/CMakeCache.txt; then
  echo "ROCm CI did not enable the ROCm build"
  exit 1
fi
if ! grep -q 'find_dependency(hip CONFIG)' \
  cmake-out-rocm-llm/executorch-backend-dependencies.cmake; then
  echo "ROCm package metadata does not declare its HIP dependency"
  exit 1
fi
if grep -q 'find_dependency(CUDAToolkit)' \
  cmake-out-rocm-llm/executorch-backend-dependencies.cmake; then
  echo "ROCm package metadata unexpectedly depends on CUDAToolkit"
  exit 1
fi

export EXECUTORCH_EXECUTOR_RUNNER="${PWD}/cmake-out-rocm-llm/executor_runner"
ROCM_EXCLUDED_TESTS=(
  # This focused job does not install the optional fla-core package.
  --ignore=backends/cuda/tests/test_chunk_gated_delta_rule.py
  # Defer specialized SDPA suites until their CI cost is measured.
  --ignore=backends/cuda/tests/test_tq4_sdpa.py
  --ignore=backends/cuda/tests/test_triton_sdpa.py
  --ignore=backends/cuda/tests/test_triton_sdpa_splitk.py
  # This test process core-dumps on ROCm instead of reporting a failure.
  --ignore=backends/cuda/tests/test_triton_sdpa_nan.py
  # CUDA-graph autotune timing is NVIDIA-only; the CUDA backend turns it off
  # on ROCm.
  --ignore=backends/cuda/tests/test_cuda_graph_timing.py
  # Flaky on gfx950: the compiled pick was 1.66x the best at live=4650 in 2 of
  # 13 main runs (#25397).
  --deselect=backends/cuda/tests/test_autotune_inputs.py::SdpaCellStepAutotuneTest::test_compiled_pick_is_fastest_at_live_extents
)
ROCM_JUNIT_ARGS=()
if [[ "${EXECUTORCH_TORCH216_CANARY:-0}" == 1 ]]; then
  ROCM_JUNIT_ARGS=(--junitxml="${ROCM_CI_TMPDIR}/aoti.xml")
fi
python -m pytest -v -o 'addopts=' \
  "${ROCM_JUNIT_ARGS[@]}" \
  "${ROCM_EXCLUDED_TESTS[@]}" \
  backends/cuda/tests \
  backends/cuda/passes/tests
if [[ "${EXECUTORCH_TORCH216_CANARY:-0}" == 1 ]]; then
  python .ci/scripts/verify-torch216-canary.py junit "${ROCM_CI_TMPDIR}/aoti.xml"
fi

ROCM_POINTWISE_DIR="${ROCM_CI_TMPDIR}/pointwise"
python -m examples.cuda.scripts.export_amd_pointwise \
  --output-dir "${ROCM_POINTWISE_DIR}"
