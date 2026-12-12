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
stock_gate=NOT_RUN stock_projection=NOT_RUN stock_red=NOT_RUN patch_guard=NOT_RUN patched_projection=NOT_RUN patched_aba=NOT_RUN
runtime=NOT_RUN patch_identity=NOT_RUN
# shellcheck disable=SC2317  # Invoked by the EXIT trap.
finish() {
  local rc="$1"
  printf '\n[aoti-backport] backend=%s exit=%s stock_gate=%s stock_projection=%s stock_red=%s patch_guard=%s patched_projection=%s patched_aba=%s\n' \
    "$backend" "$rc" "$stock_gate" "$stock_projection" "$stock_red" "$patch_guard" "$patched_projection" "$patched_aba"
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
run_tests() {
  local phase="$1" limit="$2" rc=0 report summary gate=FAIL projection=UNAVAILABLE red=UNKNOWN
  shift 2
  local -a entry=(-m pytest)
  if [[ "$phase" == patched-projection ]]; then
    entry=("$helper" pytest)
  fi
  report="$tmp/$phase.xml"
  if phase_dirs "$phase"; then
    printf '\n=== %s / %s (limit %s) ===\n' "$backend" "$phase" "$limit"
    timeout --kill-after=15s "$limit" python -u "${entry[@]}" \
      -v -ra --color=no --tb=short --durations=5 -p no:cacheprovider \
      -o addopts= -o xfail_strict=true --junitxml="$report" "$@" || rc=$?
    if summary="$(python - "$backend" "$phase" "$rc" "$report" "$@" <<'PY'
import ast
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from importlib.metadata import distribution

backend, phase, rc, report, *nodes = sys.argv[1:]
expected = []
for node in nodes:
    path, cls, name = node.split("::")
    expected.append((path.removesuffix(".py").replace("/", ".") + "." + cls, name))
try:
    root = ET.parse(report).getroot()
except (OSError, ET.ParseError) as exc:
    sys.exit(f"{phase}: no valid pytest report (exit {rc}): {exc}")
suites = [root] if root.tag == "testsuite" else root.findall("./testsuite")
cases = root.findall(".//testcase")
seen = [(case.get("classname"), case.get("name")) for case in cases]
order_ok = seen == expected
if not order_ok:
    print(f"{phase}: unexpected testcase list/order: expected {expected!r}; got {seen!r}", file=sys.stderr)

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


stock = phase == "stock-projection"
# Runtime provenance above requires exactly these devices for their respective legs.
stock_device = {"rocm": "gfx950", "cuda": "A10G"}.get(backend)
by_key = {}
counts = Counter()
status_counts = Counter()
other_red = []
for key, case in zip(seen, cases):
    statuses = [child for child in case if child.tag in {"skipped", "failure", "error"}]
    status_counts.update(status.tag for status in statuses)
    if not statuses:
        outcome = "PASS"
    elif len(statuses) != 1:
        outcome = "INVALID"
    else:
        status = statuses[0]
        outcome = status.tag.upper()
        if stock and stock_device and key == projection and outcome == "FAILURE":
            try:
                if known_arity_failure(status):
                    outcome = "KNOWN_ARITY_FAILURE"
            except (OSError, ImportError, SyntaxError, ValueError) as exc:
                print(f"{phase}: cannot verify arity originating frame: {exc}", file=sys.stderr)
    by_key.setdefault(key, []).append(outcome)
    counts[outcome] += 1
    if outcome != "PASS":
        label = f"{stock_device} " if outcome == "KNOWN_ARITY_FAILURE" else ""
        details = [(status.tag, status.get("message")) for status in statuses]
        print(f"{phase}: {label}{outcome} {key[0]}::{key[1]}: {details!r}", file=sys.stderr)
        if key in expected and key != projection:
            other_red.append(f"{key[0]}::{key[1]}={outcome}")

suite_counts = dict(tests=len(cases), failures=status_counts["failure"],
                    errors=status_counts["error"], skipped=status_counts["skipped"])
counts_ok = len(suites) == 1 and all(
    suites[0].get(name) == str(total) for name, total in suite_counts.items()
)
if not counts_ok:
    print(f"{phase}: inconsistent JUnit totals; expected {suite_counts!r} from testcases",
          file=sys.stderr)
report_valid = order_ok and counts_ok and not counts["INVALID"]
projection_results = by_key.get(projection, [])
projection_outcome = (projection_results[0] if len(projection_results) == 1
                      else "AMBIGUOUS" if projection_results else "MISSING")
unexpected = any(counts[kind] for kind in ("FAILURE", "ERROR", "SKIPPED", "INVALID"))
ok = report_valid and not unexpected and rc == ("1" if counts["KNOWN_ARITY_FAILURE"] else "0")
print(f"[aoti-backport] {phase}: pytest_exit={rc} report_valid={report_valid} "
      f"testcases={len(cases)}/{len(expected)} passed={counts['PASS']} "
      f"known_arity={counts['KNOWN_ARITY_FAILURE']} failed={counts['FAILURE']} "
      f"errors={counts['ERROR']} skipped={counts['SKIPPED']} invalid={counts['INVALID']}", file=sys.stderr)
if stock:
    print(f"[aoti-backport] stock_projection={projection_outcome} "
          f"stock_other_projection_red={','.join(other_red) or 'NONE_OBSERVED'}", file=sys.stderr)
red = "YES" if unexpected else "NO" if ok else "UNKNOWN"
print("PASS" if ok else "FAIL", projection_outcome, red)
PY
)"; then
      read -r gate projection red <<< "$summary"
    fi
  fi
  printf '[aoti-backport] %s=%s\n' "$phase" "$gate"
  case "$phase" in
    stock-projection) stock_projection="$projection"; stock_red="$red" ;;
    patched-projection) patched_projection="$gate" ;;
  esac
  [[ "$gate" == PASS ]]
}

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

printf '\n[aoti-backport] Prior run 48998877914: 12 non-projection stock selectors omitted from this retry (not rerun).\n'
if [[ "$backend" == rocm ]]; then
  printf '%s\n' '[aoti-backport] Prior gfx950 non-projection stock: 11 passed, 1 failed. D256 fused K-norm (test_store_matches_the_prefill_norm): 2 differing rows exceeded the 1.6384 budget. This was a real stock failure; it is unchanged and not waived.'
else
  printf '%s\n' '[aoti-backport] Prior A10G non-projection stock: 12 passed (historical only).'
fi
printf '%s\n' '[aoti-backport] The focused stock gate is not a green full-baseline claim; an accepted arity failure is still a stock test failure.'

stock_gate=PASS
run_tests stock-projection 35m "${projection_group[@]}" || stock_gate=FAIL

# Keep collecting patched evidence even when the stock result is red or invalid.
patch_guard=FAIL
phase_dirs patch-guard
# The guard logs the verified hunk identity and edits only the disposable wheel.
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
rc=0
[[ "$stock_gate" == PASS ]] || rc=1
run_tests patched-projection 35m "${projection_group[@]}" || rc=1
patched_aba=FAIL
if phase_dirs patched-aba && timeout --kill-after=15s 20m python -u "$helper" aba; then
  patched_aba=PASS
else
  rc=1
fi
exit "$rc"
