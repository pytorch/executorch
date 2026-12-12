#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

set -euo pipefail

backend="${1:?expected rocm or cuda}"
case "$backend" in rocm|cuda) ;; *) echo "Unknown GPU backend: $backend" >&2; exit 2 ;; esac
# The v2 container may not mount the host's RUNNER_TEMP.
if ! tmp="$(mktemp -d "${RUNNER_TEMP:-/tmp}/et-aoti-backport.XXXXXX" 2>/dev/null)"; then
  tmp="$(mktemp -d /tmp/et-aoti-backport.XXXXXX)"
fi
stock_gate=NOT_RUN stock_projection=NOT_RUN patch_guard=NOT_RUN patched_projection=NOT_RUN patched_aba=NOT_RUN
runtime=NOT_RUN patch_identity=NOT_RUN
# shellcheck disable=SC2317  # Invoked by the EXIT trap.
finish() {
  local rc="$1"
  printf '\n[aoti-backport] backend=%s exit=%s stock_gate=%s stock_projection=%s patch_guard=%s patched_projection=%s patched_aba=%s\n' \
    "$backend" "$rc" "$stock_gate" "$stock_projection" "$patch_guard" "$patched_projection" "$patched_aba"
  printf '[aoti-backport] runtime: %s\n[aoti-backport] patch identity: %s\n' "$runtime" "$patch_identity"
  rm -rf -- "$tmp"
}
trap 'finish "$?"' EXIT

unset ALL_SECRETS GITHUB_TOKEN GH_TOKEN SECRET_GITHUB_TOKEN SECRET_AOTI_BACKPORT_UNUSED_SECRET
unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
unset ACTIONS_ID_TOKEN_REQUEST_TOKEN ACTIONS_ID_TOKEN_REQUEST_URL

# Drop checkout auth references, not the runner-managed credential file.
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
    cd "$checkout"
    strip_checkout_auth
    git submodule foreach --quiet --recursive 'bash -c strip_checkout_auth' >/dev/null
  )
done
export -n -f strip_checkout_auth

unset PYTHONHOME PYTEST_PLUGINS RUNNER_TEST_RUN_REPORTS_DIR AOTI_BACKPORT_EXPECTED_SHA256
unset CMAKE_C_COMPILER_LAUNCHER CMAKE_CXX_COMPILER_LAUNCHER
unset CMAKE_CUDA_COMPILER_LAUNCHER CMAKE_HIP_COMPILER_LAUNCHER
export AWS_EC2_METADATA_DISABLED=true PIP_NO_CACHE_DIR=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTEST_ADDOPTS='' PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TORCHINDUCTOR_COMPILE_THREADS=1
export TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE=0 TORCHINDUCTOR_AUTOTUNE_REMOTE_CACHE=0
export TORCHINDUCTOR_BUNDLED_AUTOTUNE_REMOTE_CACHE=0 TORCHINDUCTOR_AUTOGRAD_REMOTE_CACHE=0
export CONDA_PKGS_DIRS="$tmp/conda-pkgs" CCACHE_DISABLE=1 CCACHE_DIR="$tmp/ccache"
# Bypass PATH-based sccache launchers; never start or contact a shared daemon.
mkdir "$tmp/bin"
# shellcheck disable=SC2016  # Expand arguments when the shim runs.
printf '%s\n' '#!/bin/sh' 'case "${1-}" in ""|-*) exit 2 ;; esac' 'exec "$@"' > "$tmp/bin/sccache"
chmod +x "$tmp/bin/sccache"
export PATH="$tmp/bin:$PATH"
# The minimal editable package does not list all backend and example modules.
unset PYTHONPATH

phase_dirs() {
  local phase="$tmp/$1"
  mkdir -p "$phase"/{tmp,xdg,pycache,cuda} || return 1
  export TMPDIR="$phase/tmp" XDG_CACHE_HOME="$phase/xdg" PYTHONPYCACHEPREFIX="$phase/pycache"
  export TORCHINDUCTOR_CACHE_DIR="$phase/inductor" TRITON_CACHE_DIR="$phase/triton"
  export TRITON_DUMP_DIR="$phase/triton-dump" TRITON_OVERRIDE_DIR="$phase/triton-override"
  export CUDA_CACHE_PATH="$phase/cuda"
}
phase_dirs setup

eval "$(conda shell.bash hook)"
if [[ "$backend" == rocm ]]; then
  # The reference ROCm dayrun used 3.11.18.
  python_version=3.11.18
else
  # The CUDA candidate ran on the job image's default conda Python.
  python_version="$(python -c 'import platform; print(platform.python_version())')"
fi
conda create --prefix "$tmp/conda" "python=$python_version" pip -y
conda activate "$tmp/conda"
export PYTHONPATH="$PWD/src"
[[ "${CONDA_PREFIX:?}" == "$tmp/conda" ]]
python -c 'import os, sys; assert sys.prefix == os.environ["CONDA_PREFIX"], sys.executable'

if [[ "$backend" == rocm ]]; then
  : "${ROCM_VERSION:=7.2}"
  export ROCM_PATH="${ROCM_PATH:-/opt/rocm}" HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0
  read -r torch_version torchao_version < <(python -c \
    'from install_requirements import ROCM_TORCH_VERSION, ROCM_TORCHAO_NIGHTLY_VERSION; print(ROCM_TORCH_VERSION, ROCM_TORCHAO_NIGHTLY_VERSION)')
  torch_index="https://download.pytorch.org/whl/test/rocm${ROCM_VERSION}"
  torchao_wheel="https://download.pytorch.org/whl/nightly/rocm${ROCM_VERSION}/torchao-${torchao_version}%2Brocm${ROCM_VERSION}-cp310-abi3-manylinux_2_28_x86_64.whl"
  python -m pip install "torch==${torch_version}" --index-url "$torch_index"
  python -m pip install -r requirements-dev.txt "$torchao_wheel"
  EXECUTORCH_BUILD_MINIMAL=1 python -m pip install --editable . --no-build-isolation
  conda install -y -c conda-forge 'libstdcxx-ng=15.2.0'
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
else
  nvcc_version="$(nvcc --version)"
  printf '%s\n' "$nvcc_version"
  [[ "$nvcc_version" == *'release 13.2,'* ]] || { echo 'Expected the CUDA 13.2 toolkit' >&2; exit 1; }
  # Keep the candidate's toolkit-selected torch and torchao pins.
  EXECUTORCH_BUILD_MINIMAL=1 bash ./install_executorch.sh --minimal --editable
  conda install -y -c conda-forge 'libstdcxx-ng>=12'
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
conda list '^libstdcxx(-ng)?$'
"${CXX:-c++}" --version

runtime="$(python - "$backend" <<'PY'
import platform
import sys

import torch
import torchao
import triton
from triton.backends import backends

assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
device = torch.cuda.get_device_properties(0)
if sys.argv[1] == "rocm":
    assert torch.version.hip and torch.version.hip.startswith("7.2."), torch.version.hip
    assert torch.version.cuda is None and "+rocm7.2" in torchao.__version__
    arch = device.gcnArchName.split(":", 1)[0]
    assert arch == "gfx950" and device.warp_size == 64, device
    assert arch in torch.cuda.get_arch_list() and "amd" in backends
else:
    assert torch.version.hip is None and torch.version.cuda == "13.2", torch.__version__
    assert "A10G" in device.name and (device.major, device.minor) == (8, 6), device
    assert "nvidia" in backends
print(f"python={platform.python_version()} torch={torch.__version__} "
      f"torchao={torchao.__version__} triton={triton.__version__} "
      f"hip={torch.version.hip} cuda={torch.version.cuda} "
      f"device={device.name} Triton backends={sorted(backends)}")
PY
)"
printf '[aoti-backport] runtime: %s\n' "$runtime"

# Dependency setup is complete; neither the patch helper nor the tests install anything.
export PIP_NO_INDEX=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
helper=.ci/scripts/aoti-store-cubin-backport.py
stock_passes=0
run_tests() {
  local phase="$1" limit="$2" rc=0 report outcome
  shift 2
  local -a entry=(-m pytest)
  if [[ "$phase" == patched-projection ]]; then
    entry=("$helper" pytest)
  fi
  report="$tmp/$phase.xml"
  phase_dirs "$phase" || return 1
  printf '\n=== %s / %s (limit %s) ===\n' "$backend" "$phase" "$limit"
  timeout --kill-after=15s "$limit" python -u "${entry[@]}" \
    -v -ra --color=no --tb=short --durations=5 -p no:cacheprovider \
    -o addopts= -o xfail_strict=true --junitxml="$report" "$@" || rc=$?
  if ! outcome="$(python - "$backend" "$phase" "$rc" "$report" "$@" <<'PY'
import ast
import re
import sys
import xml.etree.ElementTree as ET
from importlib.metadata import distribution

backend, phase, rc, report, *nodes = sys.argv[1:]
expected = []
for node in nodes:
    path, cls, name = node.split("::")
    expected.append((path.removesuffix(".py").replace("/", ".") + "." + cls, name))
try:
    cases = ET.parse(report).findall(".//testcase")
except (OSError, ET.ParseError) as exc:
    sys.exit(f"No valid pytest report: {exc}")
seen = [(case.get("classname"), case.get("name")) for case in cases]
if seen != expected:
    sys.exit(f"Unexpected testcase list/order: expected {expected!r}; got {seen!r}")

projection = ("backends.cuda.tests.test_offgraph_kv_q4_gs32_zpf16.Q4Gs32Zpf16CompileTest",
              "test_fused_store_reads_the_projection_in_place")
arity = "AssertionError: expected len(def_args) == len(arg_types) - len(extra_launcher_args), got 7"
wrapped_arity = f"torch._inductor.exc.InductorError: {arity}"


def known_arity_failure(status):
    if status.get("message") not in {arity, wrapped_arity}:
        return False
    source_rel = "torch/_inductor/codegen/cpp_wrapper_gpu.py"
    source = distribution("torch").locate_file(source_rel)
    methods = [method for cls in ast.parse(source.read_bytes()).body
               if isinstance(cls, ast.ClassDef) and cls.name == "DeferredTritonCallWrapper"
               for method in cls.body
               if isinstance(method, ast.FunctionDef) and method.name == "generate"]
    if len(methods) != 1:
        return False
    method = methods[0]
    # Match the failing frame followed by the exception, not a mention elsewhere
    # in the traceback. Resolve its class from the installed release's source.
    frame = re.compile(
        rf"^(?:\S*/)?{re.escape(source_rel)}:(\d+): in generate\n"
        rf"(?:[ \t]+(?!E[ \t])[^\n]*\n)*E[ \t]+(?:{re.escape(arity)}|{re.escape(wrapped_arity)})[ \t]*$",
        re.MULTILINE,
    )
    return any(method.lineno <= int(match[1]) <= method.end_lineno
               for match in frame.finditer(status.text or ""))


known = False
unexpected = False
for key, case in zip(seen, cases):
    statuses = [child for child in case if child.tag in {"skipped", "failure", "error"}]
    if not statuses:
        continue
    # Runtime provenance above requires gfx950 for the ROCm leg.
    if (backend == "rocm" and phase == "stock-projection" and key == projection
            and len(statuses) == 1 and statuses[0].tag == "failure"
            and known_arity_failure(statuses[0])):
        print(f"KNOWN GFX950 STOCK FAILURE {key[0]}::{key[1]}: {arity}", file=sys.stderr)
        known = True
        continue
    print(f"UNEXPECTED test result for {key}: {[s.tag for s in statuses]}", file=sys.stderr)
    unexpected = True

if unexpected or rc != ("1" if known else "0"):
    sys.exit(f"{phase}: unexpected result (pytest exit {rc})")
print("KNOWN_ARITY_FAILURE" if known else "PASS")
PY
)"; then
    outcome=FAIL
  fi
  printf '[aoti-backport] %s=%s\n' "$phase" "$outcome"
  case "$phase" in
    stock-projection) stock_projection="$outcome" ;;
    patched-projection) patched_projection="$outcome" ;;
  esac
  if [[ "$outcome" == FAIL ]]; then
    return 1
  fi
  if [[ "$phase" == stock-* ]]; then
    stock_passes=$((stock_passes + $#))
    if [[ "$outcome" == KNOWN_ARITY_FAILURE ]]; then
      stock_passes=$((stock_passes - 1))
    fi
  fi
}

kv=backends/cuda/tests/test_offgraph_kv.py
q4=backends/cuda/tests/test_q4_gs32_zpf16_kv.py
q4_lower=backends/cuda/tests/test_offgraph_kv_q4_gs32_zpf16.py
# Replay the reference dayrun order in one pytest process. The report validates
# projection independently without moving it ahead of the compile warmup.
projection_group=(
  "$q4_lower::FusedKNormLoweringTest::test_store_takes_over_the_global_layers_k_norm"
  "$q4_lower::FusedKNormLoweringTest::test_k_norm_stays_in_the_graph_past_the_fused_norms_head_dim"
  "$q4_lower::FusedKNormLoweringTest::test_lowered_program_matches_the_unfused_lowering"
  "$q4_lower::Q4Gs32Zpf16CompileTest::test_fused_store_reads_the_projection_in_place"
  "$q4_lower::Q4Gs32Zpf16CompileTest::test_store_and_attention_use_the_storage_in_place"
)

stock_gate=PASS
run_tests stock-offgraph-kv 35m \
  "$kv::OffGraphKVCellCompileTest::test_decode_and_prefill_from_two_tokens_lower" \
  "$kv::OffGraphKVCompileMemoryTest::test_a_copy_of_the_storage_is_rejected" \
  "$kv::OffGraphKVCompileMemoryTest::test_compile_memory_does_not_grow_with_declared_capacity" \
  "$kv::BoundedAutotuneStorageCompatTest::test_installed_inductor_hooks_are_patched_and_restored" \
  "$kv::BoundedAutotuneStorageCompatTest::test_inductor_without_shared_autotune_storage" \
  "$kv::BoundedAutotuneStorageCompatTest::test_tensor_arg_node_resolution" || stock_gate=FAIL
run_tests stock-fused-k-norm 15m \
  "$q4::FusedKNormTest::test_store_matches_the_prefill_norm" \
  "$q4::FusedKNormTest::test_decode_tile_and_eager_differ_in_few_rows" \
  "$q4::FusedKNormTest::test_fused_store_follows_the_slot_rule" \
  "$q4::FusedKNormTest::test_rejects_eps_it_cannot_apply" \
  "$q4::FusedKNormCompileTest::test_compiles_for_rocm_gfx950" \
  "$q4::FusedKNormCompileTest::test_compiles_for_cuda_sm80" || stock_gate=FAIL
run_tests stock-projection 35m "${projection_group[@]}" || stock_gate=FAIL
if (( stock_passes < 16 )); then
  stock_gate=FAIL
fi
printf '[aoti-backport] stock passing selectors=%s/17 (16 mandatory)\n' "$stock_passes"
[[ "$stock_gate" == PASS ]]

phase_dirs patch-guard
# The guard logs the verified hunk identity and edits only the disposable wheel.
patch_guard=FAIL
patch_identity="$(timeout --kill-after=15s 5m python -u "$helper" patch)"
AOTI_BACKPORT_EXPECTED_SHA256="$(python -c '
import json
import re
import sys

value = json.load(sys.stdin).get("file_after_sha256")
if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
    sys.exit("Invalid patch file_after_sha256")
print(value)
' <<< "$patch_identity")"
export AOTI_BACKPORT_EXPECTED_SHA256
patch_guard=PASS
printf '[aoti-backport] patch applied: %s\n' "$patch_identity"
patched_rc=0
run_tests patched-projection 35m "${projection_group[@]}" || patched_rc=1
phase_dirs patched-aba
patched_aba=FAIL
if timeout --kill-after=15s 20m python -u "$helper" aba; then
  patched_aba=PASS
else
  patched_rc=1
fi
exit "$patched_rc"
