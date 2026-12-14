#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

set -euo pipefail

ROCM_VERSION="${ROCM_VERSION:-7.2}"
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
EXPECTED_ROCM_ARCH="${EXPECTED_ROCM_ARCH:-gfx950}"
EXPECTED_WARP_SIZE="${EXPECTED_WARP_SIZE:-64}"
PYTORCH_ROCM_INDEX="${PYTORCH_ROCM_INDEX:-https://download.pytorch.org/whl/test/rocm${ROCM_VERSION}}"
TORCHAO_ROCM_WHEEL_BASE="${TORCHAO_ROCM_WHEEL_BASE:-https://download.pytorch.org/whl/nightly/rocm${ROCM_VERSION}}"
VOXTRAL_CI_TMP_ROOT="${RUNNER_TEMP:-/tmp}"
if ! mkdir -p "${VOXTRAL_CI_TMP_ROOT}" 2>/dev/null ||
  [[ ! -w "${VOXTRAL_CI_TMP_ROOT}" ]]; then
  VOXTRAL_CI_TMP_ROOT=/tmp
fi
VOXTRAL_CI_TMPDIR="$(mktemp -d "${VOXTRAL_CI_TMP_ROOT}/executorch-rocm-voxtral.XXXXXX")"
trap 'rm -rf "${VOXTRAL_CI_TMPDIR}"' EXIT
VOXTRAL_START_SECONDS="${SECONDS}"

export ROCM_PATH
export EXPECTED_ROCM_ARCH
export EXPECTED_WARP_SIZE
export HIP_VISIBLE_DEVICES=0
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_DISABLE_XET=1
if [[ "${EXECUTORCH_TORCH216_CANARY:-0}" == 1 ]]; then
  export HF_HOME="${VOXTRAL_CI_TMPDIR}/hf-cache"
  export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
  unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
  export TRITON_CACHE_DIR="${VOXTRAL_CI_TMPDIR}/triton-cache"
  unset SKIP_BUILD SKIP_EXPORT
  # shellcheck source=/dev/null
  source .ci/scripts/install-torch216-canary.sh
  install_torch216_canary rocm
else
  export HF_HOME="${VOXTRAL_CI_TMP_ROOT}/hf-cache"
  HF_TOKEN="$(printf '%s' "${SECRET_EXECUTORCH_HF_TOKEN}" | tr -d '\r\n')"
  export HF_TOKEN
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
mkdir -p "${HF_HOME}"
# ExecuTorch requires torchao>=TORCHAO_NIGHTLY_VERSION, which has no ROCm build, so
# install its other dependencies separately to keep the ROCm TorchAO wheel in place.
if [[ "${EXECUTORCH_TORCH216_CANARY:-0}" == 1 ]]; then
  VOXTRAL_NATIVE_CXX=$(realpath -e "$(command -v "${CXX:-c++}")")
  [[ "$VOXTRAL_NATIVE_CXX" == /opt/rh/gcc-toolset-13/* ]]
  [[ "$("$VOXTRAL_NATIVE_CXX" -dumpfullversion)" == 13.3.1 ]]
  bash .ci/scripts/build-voxtral-coherent-pybind.sh
  [[ "$(realpath -e "$(command -v "${CXX:-c++}")")" == "$VOXTRAL_NATIVE_CXX" ]]
else
  python -m pip install --editable . --no-build-isolation --no-deps
fi
python - <<'PY' >"${VOXTRAL_CI_TMPDIR}/executorch-deps.txt"
from importlib.metadata import requires

from packaging.requirements import Requirement

for spec in requires("executorch") or []:
    req = Requirement(spec)
    if req.name == "torchao":
        continue
    if req.marker is None or req.marker.evaluate({"extra": ""}):
        print(spec)
PY
python -m pip install -r "${VOXTRAL_CI_TMPDIR}/executorch-deps.txt"

if [[ "${EXECUTORCH_TORCH216_CANARY:-0}" == 1 ]]; then
  python .ci/scripts/verify-torch216-canary.py rocm
  python -m pip check
else
  if ! command -v conda >/dev/null; then
    echo "The ROCm CI image must provide conda for its runtime libraries"
    exit 1
  fi
  conda install -y -c conda-forge 'libstdcxx-ng>=12'
fi

python -m pip install 'fsspec[http]<=2025.3.0'
python -m pip install datasets huggingface_hub mistral-common safetensors soundfile

python - <<'PY'
import os

import torch
import torchao

assert torch.version.hip is not None, "PyTorch is not a ROCm build"
assert torch.version.cuda is None, "PyTorch unexpectedly reports a CUDA runtime"
assert torch.cuda.is_available(), "No AMD GPU is visible through PyTorch"
assert "+rocm" in torchao.__version__, "TorchAO is not a ROCm build"

device = torch.cuda.get_device_properties(0)
arch = device.gcnArchName.split(":", 1)[0]
expected_arch = os.environ["EXPECTED_ROCM_ARCH"]
expected_warp_size = int(os.environ["EXPECTED_WARP_SIZE"])
assert arch == expected_arch, f"Expected {expected_arch}, got {device.gcnArchName}"
assert device.warp_size == expected_warp_size, (
    f"Expected wave{expected_warp_size}, got {device.warp_size}"
)
print(
    torch.__version__,
    torchao.__version__,
    torch.version.hip,
    device.name,
    device.gcnArchName,
)
PY

if [[ "${EXECUTORCH_TORCH216_CANARY:-0}" == 1 ]]; then
  python - <<'PY'
import sys
from importlib.machinery import ExtensionFileLoader
from pathlib import Path

import torch
from executorch.examples.models.voxtral_realtime.model import VoxtralRealtimeModel
from executorch.extension.llm.custom_ops import custom_ops
from executorch.extension.llm.runner import _llm_runner
from executorch.extension.pybindings import _C
from executorch.extension.training.pybindings import _training_lib

assert sys.version_info[:3] == (3, 11, 18), sys.version
for module in (_C, _llm_runner, _training_lib):
    assert isinstance(module.__spec__.loader, ExtensionFileLoader), module.__spec__
assert custom_ops._native_custom_ops_are_registered()
for op in ("llama::custom_sdpa", "llama::update_cache_with_indices"):
    assert torch._C._dispatch_has_kernel_for_dispatch_key(op, "CompositeExplicitAutograd"), op
runtime = (Path(sys.prefix) / "lib/libstdc++.so.6.0.34").resolve(strict=True)
loaded = {
    Path(line.split(maxsplit=5)[5]).resolve(strict=True)
    for line in Path("/proc/self/maps").read_text().splitlines()
    if "/libstdc++.so.6" in line
}
assert loaded == {runtime}, loaded
print(f"[voxtral-compiler] Python 3.11.18 native bindings and {VoxtralRealtimeModel.__name__} loaded with {runtime}")
PY
fi
python -m pytest -v -o 'addopts=' examples/models/voxtral_realtime/tests

VOXTRAL_MODEL_DIR="${VOXTRAL_CI_TMPDIR}/model"
VOXTRAL_AUDIO="${VOXTRAL_CI_TMPDIR}/test_audio.wav"
VOXTRAL_OUTPUT="${VOXTRAL_CI_TMPDIR}/output"
VOXTRAL_LOG="${VOXTRAL_CI_TMPDIR}/voxtral.log"

python - "${VOXTRAL_MODEL_DIR}" <<'PY'
import sys

from huggingface_hub import snapshot_download

snapshot_download(
    "mistralai/Voxtral-Mini-4B-Realtime-2602",
    local_dir=sys.argv[1],
    allow_patterns=["params.json", "tekken.json", "consolidated.safetensors"],
)
PY

python - "${VOXTRAL_AUDIO}" <<'PY'
import io
import sys

import soundfile as sf
from datasets import Audio, load_dataset

# The rows are WAV bytes, so soundfile decodes them without torchcodec or FFmpeg.
dataset = load_dataset("distil-whisper/librispeech_long", "clean", split="validation")
sample = dataset.cast_column("audio", Audio(decode=False))[0]["audio"]
array, sampling_rate = sf.read(io.BytesIO(sample["bytes"]))
sf.write(sys.argv[1], array[: sampling_rate * 30], sampling_rate)
PY

CMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
export CMAKE_PREFIX_PATH
VOXTRAL_PYTHON=python \
  bash examples/models/voxtral_realtime/run_rocm_e2e.sh \
    "${VOXTRAL_MODEL_DIR}" \
    "${VOXTRAL_AUDIO}" \
    w4-bf16 \
    streaming \
    "${VOXTRAL_OUTPUT}" 2>&1 | tee "${VOXTRAL_LOG}"

if [[ "${EXECUTORCH_TORCH216_CANARY:-0}" == 1 ]]; then
  if [[ "$(grep -Ec 'Packed [1-9][0-9]* linear weights for the AOTI Triton W4 path' "${VOXTRAL_LOG}")" -lt 2 ]]; then
    echo "Voxtral did not exercise both the encoder and decoder packed Triton W4 exports" >&2
    exit 1
  fi
  for cache in cmake-out-rocm-llm/CMakeCache.txt \
    cmake-out-rocm-llm/examples/models/voxtral_realtime/CMakeCache.txt; do
    verify_torch216_hip_cmake "$cache"
    cached_cxx="$(awk '/^CMAKE_CXX_COMPILER:[^=]+=/ {print substr($0, index($0, "=") + 1)}' "$cache")"
    [[ -n "$cached_cxx" && "$(realpath -e "$cached_cxx")" == "$VOXTRAL_NATIVE_CXX" ]]
    echo "[voxtral-compiler] Native $cache uses $cached_cxx (GCC 13.3.1)"
  done
  test -s "${VOXTRAL_OUTPUT}/w4-bf16/streaming/model.pte"
  test -s "${VOXTRAL_OUTPUT}/w4-bf16/streaming/aoti_cuda_blob.ptd"
  VOXTRAL_LINKS="$(LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${PWD}/cmake-out-rocm-llm/lib:${ROCM_PATH}/lib:${LD_LIBRARY_PATH:-}" \
    ldd cmake-out-rocm-llm/examples/models/voxtral_realtime/voxtral_realtime_runner)"
  VOXTRAL_HIP="$(awk '/libamdhip64\.so/ {print $3}' <<< "$VOXTRAL_LINKS")"
  VOXTRAL_STDCXX="$(awk '/libstdc\+\+\.so\.6/ {print $3}' <<< "$VOXTRAL_LINKS")"
  [[ -f "$VOXTRAL_HIP" && "$(realpath -e "$VOXTRAL_HIP")" == "${CONDA_PREFIX}/"* ]]
  [[ -f "$VOXTRAL_STDCXX" && "$(realpath -e "$VOXTRAL_STDCXX")" == "${CONDA_PREFIX}/lib/libstdc++.so.6.0.34" ]]
  printf '[voxtral-compiler] Native runner HIP=%s libstdc++=%s\n' "$VOXTRAL_HIP" "$VOXTRAL_STDCXX"
fi

if ! grep -qi 'Quilter' "${VOXTRAL_LOG}"; then
  echo "Voxtral transcript did not contain the expected word: Quilter"
  exit 1
fi
echo "Voxtral transcript contains the expected word: Quilter"

for VOXTRAL_METRIC in 'Voxtral export metrics:' 'Voxtral RTF:'; do
  if ! grep -q "${VOXTRAL_METRIC}" "${VOXTRAL_LOG}"; then
    echo "Voxtral CI did not report ${VOXTRAL_METRIC}"
    exit 1
  fi
done

du -sh "${VOXTRAL_MODEL_DIR}" "${VOXTRAL_OUTPUT}"
echo "Voxtral ROCm CI wall time: $((SECONDS - VOXTRAL_START_SECONDS)) seconds"
