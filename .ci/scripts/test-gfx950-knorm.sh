#!/usr/bin/env bash
# Only invoked by the branch-guarded diagnostic workflow on a disposable runner.
set +x
set -euo pipefail
umask 077
begin_phase() {
  phase="$1"
  printf 'knorm: phase=%s\n' "$phase"
}
trap 'printf "knorm: setup-failed phase=%s\n" "$phase" >&2' ERR
begin_phase credentials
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
export -f strip_checkout_auth
for checkout in . /test-infra "${GITHUB_WORKSPACE:-/}/test-infra"; do
  [[ -e "$checkout/.git" ]] || continue
  (
    cd "$checkout" && strip_checkout_auth &&
      git submodule foreach --quiet --recursive 'bash -c strip_checkout_auth' >/dev/null
  ) || { echo 'knorm: checkout-auth-cleanup-failed' >&2; exit 1; }
done 2>/dev/null
export -n -f strip_checkout_auth

begin_phase scratch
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

begin_phase conda
conda_hook="$(conda shell.bash hook 2>/dev/null)"
eval "$conda_hook" >/dev/null 2>&1
conda create --prefix "$tmp/conda" python=3.11.18 pip -y >/dev/null 2>&1
conda activate "$tmp/conda" >/dev/null 2>&1
[[ "${CONDA_PREFIX:-}" == "$tmp/conda" ]]
export PATH="$tmp/bin:$PATH" PYTHONPATH="$PWD/src"
begin_phase pins
pins="$(python -c 'from install_requirements import ROCM_TORCH_VERSION, ROCM_TORCHAO_NIGHTLY_VERSION; print(ROCM_TORCH_VERSION, ROCM_TORCHAO_NIGHTLY_VERSION)' 2>/dev/null)"
read -r torch_version torchao_version <<< "$pins"
begin_phase torch
python -m pip install "torch==${torch_version}" 'triton-rocm==3.8.0' \
  --index-url https://download.pytorch.org/whl/test/rocm7.2 >/dev/null 2>&1
begin_phase requirements
wheel="torchao-${torchao_version}%2Brocm7.2-cp310-abi3-manylinux_2_28_x86_64.whl"
# Standard ROCm AOTI Python setup; the minimal editable install supplies the
# declared ExecuTorch runtime dependencies (including ruamel.yaml/flatbuffers).
python -m pip install -r requirements-dev.txt numpy==2.4.6 \
  "https://download.pytorch.org/whl/nightly/rocm7.2/${wheel}" >/dev/null 2>&1
begin_phase editable
EXECUTORCH_BUILD_MINIMAL=1 python -m pip install --editable . --no-build-isolation >/dev/null 2>&1
begin_phase libstdcxx
conda install -y -c conda-forge 'libstdcxx-ng=15.2.0' >/dev/null 2>&1
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

begin_phase import-preflight
# Only fd 3 reaches the log; suppress Python and native import diagnostics.
python - 3>&1 >/dev/null 2>&1 <<'PY'
import os
import re
import runpy


def identifier(value):
    if (isinstance(value, str) and len(value) <= 128
            and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*", value)):
        return value
    return "unknown"


try:
    # Load top-level imports without invoking main or running any GPU work.
    runpy.run_path(".ci/scripts/diag_gfx950_knorm.py")
    # Mirror the probe's deferred imports, including the actual symbols it needs.
    import triton
    import torchao
    from executorch.backends.cuda.tests import offgraph_kv_test_utils
    from executorch.backends.cuda.tests.test_q4_gs32_zpf16_kv import EPS, FusedKNormTest, _stored
    from executorch.backends.cuda.triton.kernels import quant_kv
    from torch._inductor.codecache import PyCodeCache
    from torch._inductor.runtime import triton_heuristics
    from triton import language
    from triton.language.extra import libdevice
except Exception as exc:
    kind = identifier(type(exc).__name__)
    module = identifier(exc.name) if isinstance(exc, ImportError) else "unknown"
    with os.fdopen(3, "w") as log:
        print(f"knorm: import-preflight-failed type={kind} module={module}", file=log)
    raise SystemExit(1) from None
PY
printf 'knorm: import-preflight-ok\n'

begin_phase probe
rc=0
# Suppress both process streams from startup onward. Only the probe's
# deliberate, bounded JSON events are forwarded to the native Actions log.
timeout --kill-after=15s 12m python -u .ci/scripts/diag_gfx950_knorm.py \
  --out "$tmp/probe.json" --repeats 3 >/dev/null 2>&1 || rc=$?
if ! python - "$tmp/probe.json" <<'PY'
import json
import sys
from pathlib import Path

try:
    report = Path(sys.argv[1])
    if report.stat().st_size > 65536:
        raise ValueError
    data = json.loads(report.read_bytes())
    if not isinstance(data, list) or not data or not all(isinstance(e, dict) for e in data):
        raise ValueError
except (OSError, ValueError):
    sys.exit("knorm: probe-summary-unavailable")
for event in data:
    print("knorm:", json.dumps(event, separators=(",", ":"), ensure_ascii=True))
PY
then
  if (( rc == 0 )); then rc=1; fi
fi
printf 'knorm: probe-exit=%s\n' "$rc"
exit "$rc"
