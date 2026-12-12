#!/usr/bin/env bash
# Only invoked by the branch-guarded diagnostic workflow on a disposable runner.
set +x
set -euo pipefail
umask 077
phase=credentials
trap 'printf "knorm: setup-failed phase=%s\n" "$phase" >&2' ERR
unset ALL_SECRETS GITHUB_TOKEN GH_TOKEN SECRET_GITHUB_TOKEN SECRET_ET_KNORM_DIAGNOSTIC_NO_SUCH_SECRET
unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN AWS_PROFILE
unset ACTIONS_ID_TOKEN_REQUEST_TOKEN ACTIONS_ID_TOKEN_REQUEST_URL

# Drop v2 checkout credentials from the ephemeral Git configs, not its host files.
strip_checkout_auth() {
  local key keys
  git config --local --unset-all http.https://github.com/.extraheader || [[ $? == 5 ]] || return 1
  keys="$(git config --local --no-includes --name-only --get-regexp '^includeif\.gitdir:.*\.path$')" || [[ $? == 1 ]] || return 1
  while IFS= read -r key; do
    [[ -n "$key" ]] || continue
    git config --local --unset-all "$key" '/git-credentials-[^/]+[.]config$' || [[ $? == 5 ]] || return 1
  done <<< "$keys"
}
for checkout in . /test-infra "${GITHUB_WORKSPACE:-/}/test-infra"; do
  [[ -e "$checkout/.git" ]] || continue
  (cd "$checkout" && strip_checkout_auth) || { echo 'knorm: checkout-auth-cleanup-failed' >&2; exit 1; }
done 2>/dev/null

phase=scratch
tmp="$(mktemp -d /tmp/et-gfx950-knorm.XXXXXX)"
trap 'rm -rf -- "$tmp"' EXIT
unset PYTHONHOME TORCH_LOGS TORCH_TRACE TORCH_COMPILE_DEBUG TRITON_KERNEL_DUMP TRITON_KERNEL_OVERRIDE
unset SCCACHE_BUCKET SCCACHE_MULTILEVEL_CHAIN SCCACHE_SERVER_PORT
export TMPDIR="$tmp" XDG_CACHE_HOME="$tmp/xdg" TRITON_CACHE_DIR="$tmp/triton"
export TORCHINDUCTOR_CACHE_DIR="$tmp/inductor" CUDA_CACHE_PATH="$tmp/cuda" HIP_CACHE_DIR="$tmp/hip"
export TRITON_DUMP_DIR="$tmp/triton-dump" TRITON_OVERRIDE_DIR="$tmp/triton-override"
export SCCACHE_DIR="$tmp/sccache" SCCACHE_CONF="$tmp/sccache.toml" CCACHE_DISABLE=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 CONDA_PKGS_DIRS="$tmp/conda-pkgs"
export AWS_EC2_METADATA_DISABLED=true TORCHINDUCTOR_COMPILE_THREADS=1
export TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE=0 TORCHINDUCTOR_AUTOTUNE_REMOTE_CACHE=0
export TORCHINDUCTOR_BUNDLED_AUTOTUNE_REMOTE_CACHE=0 TORCHINDUCTOR_AUTOGRAD_REMOTE_CACHE=0
export ROCM_PATH="${ROCM_PATH:-/opt/rocm}" HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0
: > "$SCCACHE_CONF"
mkdir "$tmp/bin"
# Bypass PATH-based sccache wrappers rather than contacting their daemon.
# shellcheck disable=SC2016 # These variables belong to the generated shim.
printf '%s\n' '#!/bin/sh' 'case "${1-}" in ""|-*) exit 2 ;; esac' 'exec "$@"' > "$tmp/bin/sccache"
chmod +x "$tmp/bin/sccache"

phase=conda
conda_hook="$(conda shell.bash hook 2>/dev/null)"
eval "$conda_hook" >/dev/null 2>&1
conda create --prefix "$tmp/conda" python=3.11.18 pip -y >/dev/null 2>&1
conda activate "$tmp/conda" >/dev/null 2>&1
[[ "${CONDA_PREFIX:?}" == "$tmp/conda" ]]
export PATH="$tmp/bin:$PATH" PYTHONPATH="$PWD/src"
phase=pins
pins="$(python -c 'from install_requirements import ROCM_TORCH_VERSION, ROCM_TORCHAO_NIGHTLY_VERSION; print(ROCM_TORCH_VERSION, ROCM_TORCHAO_NIGHTLY_VERSION)' 2>/dev/null)"
read -r torch_version torchao_version <<< "$pins"
phase=torch
python -m pip install "torch==${torch_version}" 'triton-rocm==3.8.0' \
  --index-url https://download.pytorch.org/whl/test/rocm7.2 >/dev/null 2>&1
phase=requirements
# This probe imports source directly; no editable install, CMake, or test builds.
wheel="torchao-${torchao_version}%2Brocm7.2-cp310-abi3-manylinux_2_28_x86_64.whl"
python -m pip install numpy==2.4.6 "https://download.pytorch.org/whl/nightly/rocm7.2/${wheel}" >/dev/null 2>&1
phase=libstdcxx
conda install -y -c conda-forge 'libstdcxx-ng=15.2.0' >/dev/null 2>&1
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

phase=probe
rc=0
# Only the probe's structured summaries are forwarded; neither compiler
# diagnostics nor a failed tool's arbitrary stderr are sent to job logs.
timeout --kill-after=15s 12m python -u .ci/scripts/diag_gfx950_knorm.py \
  --out "$tmp/probe.json" --repeats 3 2>/dev/null || rc=$?
printf 'knorm: probe-exit=%s\n' "$rc"
exit "$rc"
