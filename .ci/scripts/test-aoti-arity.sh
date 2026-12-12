#!/usr/bin/env bash
# Branch-only setup, matching the reviewed ROCm candidate Python setup.
set +x
set -euo pipefail
phase=credentials
trap 'echo "DIAG failed phase=$phase" >&2' ERR
unset ALL_SECRETS GITHUB_TOKEN GH_TOKEN SECRET_GITHUB_TOKEN SECRET_AOTI_ARITY_UNUSED_SECRET
unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
unset ACTIONS_ID_TOKEN_REQUEST_TOKEN ACTIONS_ID_TOKEN_REQUEST_URL
# v2 persists the runner's read-only checkout header in the mounted repos.
# Remove it from these ephemeral clones before running the diagnostic.
for checkout in . /test-infra; do
  [[ -d "$checkout/.git" ]] || continue
  git -C "$checkout" config --local --unset-all http.https://github.com/.extraheader || [[ $? == 5 ]]
  git -C "$checkout" submodule foreach --quiet --recursive \
    'git config --local --unset-all http.https://github.com/.extraheader || test "$?" -eq 5' >/dev/null
done

phase=scratch
tmp="$(mktemp -d /tmp/et-aoti-arity.XXXXXX)"
trap 'rm -rf -- "$tmp"' EXIT

unset SCCACHE_BUCKET SCCACHE_MULTILEVEL_CHAIN SCCACHE_SERVER_PORT
unset PYTEST_ADDOPTS PYTEST_PLUGINS
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$tmp" TORCHINDUCTOR_CACHE_DIR="$tmp/inductor" TRITON_CACHE_DIR="$tmp/triton"
export SCCACHE_DIR="$tmp/sccache" SCCACHE_CONF="$tmp/sccache.toml"
export TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE=0 TORCHINDUCTOR_AUTOTUNE_REMOTE_CACHE=0
export TORCHINDUCTOR_BUNDLED_AUTOTUNE_REMOTE_CACHE=0
export PIP_NO_CACHE_DIR=1 CONDA_PKGS_DIRS="$tmp/conda-pkgs"
: > "$SCCACHE_CONF"
export PYTHONPATH="$PWD/src"
export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
export HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0 TORCHINDUCTOR_COMPILE_THREADS=1

phase=conda
conda_hook="$(conda shell.bash hook 2>/dev/null)"
eval "$conda_hook" >/dev/null 2>&1
conda create -n executorch-rocm-ci python=3.11 -y >/dev/null 2>&1
conda activate executorch-rocm-ci >/dev/null 2>&1

phase=pins
read -r torch_version torchao_version < <(python -c \
  'from install_requirements import ROCM_TORCH_VERSION, ROCM_TORCHAO_NIGHTLY_VERSION; print(ROCM_TORCH_VERSION, ROCM_TORCHAO_NIGHTLY_VERSION)' 2>/dev/null)
phase=torch
python -m pip install "torch==${torch_version}" \
  --index-url https://download.pytorch.org/whl/test/rocm7.2 >/dev/null 2>&1
phase=requirements
wheel="torchao-${torchao_version}%2Brocm7.2-cp310-abi3-manylinux_2_28_x86_64.whl"
python -m pip install -r requirements-dev.txt \
  "https://download.pytorch.org/whl/nightly/rocm7.2/${wheel}" >/dev/null 2>&1
phase=editable
EXECUTORCH_BUILD_MINIMAL=1 python -m pip install --editable . --no-build-isolation >/dev/null 2>&1
phase=libstdcxx
conda install -y -c conda-forge 'libstdcxx-ng>=12' >/dev/null 2>&1
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${ROCM_PATH}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

phase=gfx950-preflight
python - >/dev/null 2>&1 <<'PY'
import torch
import torchao
from triton.backends import backends

assert torch.version.hip and torch.version.hip.startswith("7.2.")
assert torch.version.cuda is None and "+rocm" in torchao.__version__
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
device = torch.cuda.get_device_properties(0)
assert device.gcnArchName.split(":", 1)[0] == "gfx950" and device.warp_size == 64
assert "gfx950" in torch.cuda.get_arch_list() and "amd" in backends
PY
phase=pytest
timeout --kill-after=15s 35m python -u .ci/scripts/diag_aoti_arity.py
