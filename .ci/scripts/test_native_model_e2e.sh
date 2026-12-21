#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Runs the experimental upload of the batching example's base package through
# its runner on the native ggml engine and checks the answer, as
# test_model_e2e.sh does for the exported model. On a GPU the runner goes
# through ggml_gpu_only.py, so a graph node on the CPU fails it.
# NATIVE_MODEL_DIR names a directory that already holds the files below;
# otherwise they are downloaded at the pinned revision.

set -euo pipefail

device="${1:?Usage: test_native_model_e2e.sh <cuda|rocm|cpu> [cmake options]}"
shift
build_jobs="${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}"

model_repo="executorch-test/Muse-Glimmer-30B-ExecuTorch-PTN"
model_revision="e0f9bbade2509ae2dece9d00db322b626ea1597a"
model_ptn="muse-glimmer-k-quant-17G-128K-native/muse-glimmer-k-quant-17G-128K-native.ptn"
declare -A model_sha256=(
  ["${model_ptn}"]=1b8a8afe0849d99bc2e04dc91f52ac0b004163d7602d6b9ed4c1c25230e97836
  [tokenizer.json]=c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d
)

fail() {
  echo "test_native_model_e2e.sh: $*" >&2
  exit 1
}

require_free_gb() {
  local free_gb
  free_gb=$(($(df -Pk "$1" | awk 'NR == 2 { print $4 }') / 1048576))
  if ((free_gb < $2)); then
    fail "needs $2 GB free in $1, has ${free_gb} GB"
  fi
}

gpu_args=()
mg_args=()
native_device=gpu
case "${device}" in
  cuda)
    nvidia-smi -L 2>/dev/null | grep -q '^GPU ' ||
      fail "no CUDA GPU visible to nvidia-smi"
    [[ -n "${NATIVE_CUDA_ARCHITECTURES:-}" ]] ||
      fail "set NATIVE_CUDA_ARCHITECTURES, for example 80 for an A100"
    gpu_args+=(
      -DGGML_CUDA=ON
      -DCMAKE_CUDA_ARCHITECTURES="${NATIVE_CUDA_ARCHITECTURES}"
    )
    ;;
  rocm)
    grep -qs '^gfx_target_version [1-9]' \
      /sys/class/kfd/kfd/topology/nodes/*/properties ||
      fail "no ROCm GPU visible in the kernel driver's topology"
    rocm="${ROCM_PATH:-/opt/rocm}"
    rocm_llvm="${rocm}/lib/llvm/bin"
    # As in test-native.sh, ROCm's clang compiles the host code too.
    compilers=(
      -DCMAKE_C_COMPILER="${rocm_llvm}/clang"
      -DCMAKE_CXX_COMPILER="${rocm_llvm}/clang++"
    )
    gpu_args+=(
      -DGGML_HIP=ON
      -DGPU_TARGETS="${NATIVE_HIP_ARCHITECTURES:-gfx950}"
      -DCMAKE_HIP_COMPILER="${rocm_llvm}/clang++"
      "${compilers[@]}"
    )
    mg_args+=("${compilers[@]}" -DCMAKE_PREFIX_PATH="${PWD}/cmake-out;${rocm}")
    ;;
  cpu)
    native_device=cpu
    ;;
  *)
    fail "unknown device '${device}'; expected cuda, rocm or cpu"
    ;;
esac

require_free_gb . 15
if [[ -n "${NATIVE_MODEL_DIR:-}" ]]; then
  model_dir="${NATIVE_MODEL_DIR}"
else
  # huggingface_hub stores the files under HF_HUB_CACHE, else HF_HOME's hub.
  hub_cache="${HF_HUB_CACHE:-${HF_HOME:-${HOME}/.cache/huggingface}/hub}"
  mkdir -p "${hub_cache}"
  [[ -w "${hub_cache}" ]] ||
    fail "the Hugging Face cache ${hub_cache} is not writable; set HF_HUB_CACHE"
  require_free_gb "${hub_cache}" 20
  # As download_hf_hub.sh: Xet downloads can stall on CI runners.
  model_dir="$(HF_HUB_DISABLE_XET=1 python -c '
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1], revision=sys.argv[2], allow_patterns=sys.argv[3:]))
' "${model_repo}" "${model_revision}" "${!model_sha256[@]}")" ||
    fail "could not download ${model_repo} at ${model_revision}"
fi
for file in "${!model_sha256[@]}"; do
  [[ -f "${model_dir}/${file}" ]] || fail "${file} is missing from ${model_dir}"
  actual="$(sha256sum "${model_dir}/${file}" | cut -d ' ' -f 1)"
  if [[ "${actual}" != "${model_sha256[${file}]}" ]]; then
    fail "sha256 of ${file} is ${actual}, expected ${model_sha256[${file}]}"
  fi
done

# Built as `make muse-glimmer-batching-native` builds it, for the device.
set -x
cmake --preset llm-release -G Ninja -DEXECUTORCH_BUILD_NATIVE=ON \
  -DEXECUTORCH_BUILD_NATIVE_GGML=ON -DGGML_OPENMP=OFF "${gpu_args[@]}" "$@"
cmake --build cmake-out --parallel "${build_jobs}" --target install
mg_dir="${PWD}/cmake-out/examples/models/muse-glimmer-batching"
(
  cd examples/models/muse-glimmer
  cmake --preset muse-glimmer-native -G Ninja -B "${mg_dir}" "${mg_args[@]}"
)
cmake --build "${mg_dir}" --parallel "${build_jobs}" \
  --target muse_glimmer_batching_runner
set +x

runner="${mg_dir}/muse_glimmer_batching_runner"
if [[ "${native_device}" == "gpu" ]]; then
  export GGML_GPU_ONLY_RUNNER="${runner}"
  runner="${PWD}/.ci/scripts/ggml_gpu_only.py"
fi
prompt='<|start|>user<|message|>What is the capital of France?<|eot|><|start|>assistant'
start="${SECONDS}"
status=0
# The runner prints only the generated completion on stdout, its logs on stderr.
runner_log="$(mktemp)"
completion="$("${runner}" --backend=native --native_device="${native_device}" \
  --pte="${model_dir}/${model_ptn}" --tokenizer="${model_dir}/tokenizer.json" \
  --prompt="${prompt}" --max_new_tokens=512 --temperature=0 \
  --max_session_tokens=4096 2>"${runner_log}")" || status=$?
cat "${runner_log}" >&2
echo "${completion}"
echo "The runner took $((SECONDS - start)) s."
# ggml_gpu_only.py's PLACEMENT_FAILURE.
if [[ "${native_device}" == "gpu" && "${status}" -eq 3 ]]; then
  fail "ggml ran graph nodes on the CPU"
fi
[[ "${status}" -eq 0 ]] || fail "the runner failed with status ${status}"
grep -qiw "paris" <<<"${completion}" ||
  fail "the word 'Paris' is not in the generated completion"
