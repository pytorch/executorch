#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

set -euo pipefail
backend=${1:?expected rocm or cuda}
case "$backend" in rocm|cuda) ;; *) exit 2 ;; esac
shopt -u nocasematch
if [[ "$GITHUB_EVENT_NAME" != workflow_dispatch || "$GITHUB_REPOSITORY" != pytorch/executorch ||
      "$GITHUB_REF" != refs/heads/diagnostic/rocm-aoti-compat-txS3ST1S ||
      ! "$GITHUB_SHA" =~ ^[0-9a-f]{40}$ || "$(git rev-parse HEAD)" != "$GITHUB_SHA" ]]; then
  echo 'Unexpected diagnostic dispatch or checkout' >&2
  exit 1
fi

# v2's container need not mount the outer RUNNER_TEMP.
tmp=$(mktemp -d "${RUNNER_TEMP:-/tmp}/et-official-aoti.XXXXXX" 2>/dev/null) ||
  tmp=$(mktemp -d /tmp/et-official-aoti.XXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
unset ALL_SECRETS GITHUB_TOKEN GH_TOKEN SECRET_GITHUB_TOKEN SECRET_AOTI_COMPAT_UNUSED_SECRET
unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
unset ACTIONS_ID_TOKEN_REQUEST_TOKEN ACTIONS_ID_TOKEN_REQUEST_URL
# Reusable checkout can persist read-only GitHub auth. Remove only the auth
# settings from these ephemeral mounts, leaving runner-owned files untouched.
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
  ) || { echo 'Diagnostic checkout auth cleanup failed' >&2; exit 1; }
done 2>/dev/null
export -n -f strip_checkout_auth
unset PYTHONHOME PYTHONPATH PYTEST_PLUGINS PYTEST_XDIST_AUTO_NUM_WORKERS RUNNER_TEST_RUN_REPORTS_DIR
unset CMAKE_C_COMPILER_LAUNCHER CMAKE_CXX_COMPILER_LAUNCHER CMAKE_CUDA_COMPILER_LAUNCHER CMAKE_HIP_COMPILER_LAUNCHER
export AWS_EC2_METADATA_DISABLED=true PIP_NO_CACHE_DIR=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTEST_ADDOPTS='' PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CCACHE_DISABLE=1
export CONDA_PKGS_DIRS="$tmp/conda-pkgs"
export TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE=0 TORCHINDUCTOR_AUTOTUNE_REMOTE_CACHE=0
export TORCHINDUCTOR_BUNDLED_AUTOTUNE_REMOTE_CACHE=0 TORCHINDUCTOR_AUTOGRAD_REMOTE_CACHE=0
# Some CI images route compiler calls through sccache. Use no shared daemon or bucket.
mkdir "$tmp/bin"
# shellcheck disable=SC2016
printf '%s\n' '#!/bin/sh' 'case "${1-}" in ""|-*) exit 2 ;; esac' 'exec "$@"' > "$tmp/bin/sccache"
chmod +x "$tmp/bin/sccache"
export PATH="$tmp/bin:$PATH"

phase_dirs() {
  local dir="$tmp/$1"
  mkdir -p "$dir"/{tmp,xdg,cuda} || return 1
  export TMPDIR="$dir/tmp" XDG_CACHE_HOME="$dir/xdg" CUDA_CACHE_PATH="$dir/cuda"
  export TORCHINDUCTOR_CACHE_DIR="$dir/inductor" TRITON_CACHE_DIR="$dir/triton"
  export TRITON_DUMP_DIR="$dir/triton-dump" TRITON_OVERRIDE_DIR="$dir/triton-override"
}
phase_dirs setup

eval "$(conda shell.bash hook)"
if [[ "$backend" == rocm ]]; then
  # Official test-rocm-aoti.sh setup, without building the native runner.
  conda create --prefix "$tmp/conda" python=3.11 pip -y
  conda activate "$tmp/conda"
  export ROCM_PATH="${ROCM_PATH:-/opt/rocm}" HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0
  export TORCHINDUCTOR_COMPILE_THREADS=1
  read -r torch_version torchao_version < <(python -c \
    'from install_requirements import ROCM_TORCH_VERSION, ROCM_TORCHAO_NIGHTLY_VERSION; print(ROCM_TORCH_VERSION, ROCM_TORCHAO_NIGHTLY_VERSION)')
  torchao_wheel="https://download.pytorch.org/whl/nightly/rocm7.2/torchao-${torchao_version}%2Brocm7.2-cp310-abi3-manylinux_2_28_x86_64.whl"
  python -m pip install "torch==$torch_version" --index-url https://download.pytorch.org/whl/test/rocm7.2
  python -m pip install -r requirements-dev.txt "$torchao_wheel"
  EXECUTORCH_BUILD_MINIMAL=1 python -m pip install --editable . --no-build-isolation
  conda install -y -c conda-forge 'libstdcxx-ng>=12'
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
else
  # Use the CUDA shard's image Python, toolkit-selected pins, runtime and default compile threading.
  nvcc_version=$(nvcc --version)
  printf '%s\n' "$nvcc_version"
  [[ "$nvcc_version" == *'release 13.2,'* ]]
  conda install -y -n base -c conda-forge 'libstdcxx-ng=16.2.0' 'libgcc-ng=16.2.0'
  export LD_LIBRARY_PATH="/opt/conda/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  unset TORCHINDUCTOR_COMPILE_THREADS
  EXECUTORCH_BUILD_MINIMAL=1 bash ./install_executorch.sh --minimal --editable
fi
# Minimal editable install does not expose all backend and example modules on its own.
export PYTHONPATH="$PWD/src"
export PIP_NO_INDEX=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1

python - "$backend" <<'PY'
import os
import platform
import sys

import torch
import torchao
import triton
from triton.backends import backends
from install_requirements import (
    ROCM_TORCH_VERSION,
    ROCM_TORCHAO_NIGHTLY_VERSION,
    TORCHAO_NIGHTLY_VERSION,
    get_torch_version,
)

assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
device = torch.cuda.get_device_properties(0)
if sys.argv[1] == "rocm":
    assert torch.version.hip and torch.version.hip.startswith("7.2.")
    assert torch.version.cuda is None
    assert torch.__version__ == f"{ROCM_TORCH_VERSION}+rocm7.2", torch.__version__
    assert torchao.__version__ == f"{ROCM_TORCHAO_NIGHTLY_VERSION}+rocm7.2", torchao.__version__
    arch = device.gcnArchName.split(":", 1)[0]
    assert arch == "gfx950" and device.warp_size == 64, device
    assert arch in torch.cuda.get_arch_list()
else:
    assert torch.version.hip is None and torch.version.cuda == "13.2"
    assert torch.__version__ == get_torch_version("cu132") + "+cu132", torch.__version__
    assert torchao.__version__ == f"{TORCHAO_NIGHTLY_VERSION}+cu132", torchao.__version__
    assert "A10G" in device.name and (device.major, device.minor) == (8, 6), device
assert {"amd", "nvidia"} <= backends.keys(), sorted(backends)
print(f"[aoti-compat] SHA={os.environ['GITHUB_SHA']} Python={platform.python_version()} "
      f"torch={torch.__version__} torchao={torchao.__version__} Triton={triton.__version__} "
      f"hip={torch.version.hip} cuda={torch.version.cuda} {device!r} "
      f"Triton backends={sorted(backends)} "
      f"compile_threads_override={os.getenv('TORCHINDUCTOR_COMPILE_THREADS', 'unset')}")
PY

failed=0
run_phase() {
  local phase="$1" limit="$2" rc=0 report="$tmp/$1.xml"
  shift 2
  if ! phase_dirs "$phase"; then
    echo "[aoti-compat] Cannot create fresh caches for $phase" >&2
    failed=1
    return
  fi
  printf '\n=== %s / %s (%s selectors, limit %s) ===\n' "$backend" "$phase" "$#" "$limit"
  printf '  %s\n' "$@"
  # Keep unfiltered pytest output (including the actual projection traceback) in the job log.
  timeout --kill-after=15s "$limit" python -u -m pytest \
    -v -ra --color=no --tb=short --durations=5 -p no:cacheprovider \
    -o addopts= -o xfail_strict=true -o junit_family=xunit2 --junitxml="$report" "$@" || rc=$?
  if ! python - "$phase" "$rc" "$report" "$@" <<'PY'
import ast
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from importlib.metadata import distribution

phase, rc, report, *nodes = sys.argv[1:]
expected = []
for node in nodes:
    path, cls, name = node.split("::")
    expected.append((path.removesuffix(".py").replace("/", ".") + "." + cls, name))
try:
    root = ET.parse(report).getroot()
except (OSError, ET.ParseError) as exc:
    sys.exit(f"{phase}: no valid JUnit report (pytest exit {rc}): {exc}")


def known_projection_arity(failure):
    arity = "AssertionError: expected len(def_args) == len(arg_types) - len(extra_launcher_args), got 7"
    wrapped = f"torch._inductor.exc.InductorError: {arity}"
    if failure.get("message") not in {arity, wrapped}:
        return False
    rel = "torch/_inductor/codegen/cpp_wrapper_gpu.py"
    source = distribution("torch").locate_file(rel)
    methods = [fn for cls in ast.parse(source.read_bytes()).body
               if isinstance(cls, ast.ClassDef) and cls.name == "DeferredTritonCallWrapper"
               for fn in cls.body if isinstance(fn, ast.FunctionDef) and fn.name == "generate"]
    if len(methods) != 1:
        return False
    # Require the asserting frame next to the exact exception, not a mention elsewhere.
    frame = re.compile(
        rf"^(?:\S*/)?{re.escape(rel)}:(\d+): in generate\n"
        rf"(?:[ \t]+(?!E[ \t])[^\n]*\n)*E[ \t]+(?:{re.escape(arity)}|{re.escape(wrapped)})[ \t]*$",
        re.MULTILINE,
    )
    return any(methods[0].lineno <= int(m[1]) <= methods[0].end_lineno
               for m in frame.finditer(failure.text or ""))


suites = [root] if root.tag == "testsuite" else root.findall("./testsuite")
cases = root.findall(".//testcase")
seen = [(case.get("classname"), case.get("name")) for case in cases]
counts, raw = Counter(), Counter()
projection = ("backends.cuda.tests.test_offgraph_kv_q4_gs32_zpf16.Q4Gs32Zpf16CompileTest",
              "test_fused_store_reads_the_projection_in_place")
for key, case in zip(seen, cases):
    statuses = [child for child in case if child.tag in {"failure", "error", "skipped"}]
    raw.update(child.tag for child in statuses)
    outcome = "PASS" if not statuses else statuses[0].tag.upper() if len(statuses) == 1 else "INVALID"
    if phase == "projection" and seen == expected == [projection] and outcome == "FAILURE":
        if known_projection_arity(statuses[0]):
            outcome = "KNOWN_BASELINE_ARITY_FAILURE"
    counts[outcome] += 1
    print(f"[aoti-compat] {phase} {outcome} {key[0]}::{key[1]}")

expected_totals = dict(tests=len(expected), failures=raw["failure"], errors=raw["error"], skipped=raw["skipped"])
valid = (seen == expected and len(suites) == 1 and
         all(suites[0].get(k) == str(v) for k, v in expected_totals.items()))
known = counts["KNOWN_BASELINE_ARITY_FAILURE"]
print(f"[aoti-compat] {phase}: pytest_exit={rc} valid_junit={valid} tests={len(cases)}/{len(expected)} "
      f"passed={counts['PASS']} failures={raw['failure']} known_baseline_arity={known} "
      f"errors={raw['error']} skipped={raw['skipped']} invalid={counts['INVALID']}")
if not valid:
    print(f"Expected {expected!r} and totals {expected_totals}; got {seen!r} and "
          f"{[suite.attrib for suite in suites]!r}", file=sys.stderr)
ok = valid and counts["PASS"] + known == len(expected) and rc == ("1" if known else "0")
sys.exit(int(not ok))
PY
  then
    failed=1
    echo "[aoti-compat] $phase: unexpected result" >&2
  fi
}

kv=backends/cuda/tests/test_offgraph_kv.py
lower=backends/cuda/tests/test_offgraph_kv_q4_gs32_zpf16.py
norm=backends/cuda/tests/test_q4_gs32_zpf16_kv.py
run_phase cpu-controls-compat 10m \
  "$norm::SummationOrderNearTieTest::test_a_near_tie_move_is_explained" \
  "$norm::SummationOrderNearTieTest::test_other_differences_are_not_explained" \
  "$norm::FusedKNormChecksControlTest::test_wrong_eps_fails_the_exact_and_the_capped_checks" \
  "$kv::BoundedAutotuneStorageCompatTest::test_installed_inductor_hooks_are_patched_and_restored" \
  "$kv::BoundedAutotuneStorageCompatTest::test_inductor_without_shared_autotune_storage" \
  "$kv::BoundedAutotuneStorageCompatTest::test_tensor_arg_node_resolution"
run_phase compile-metadata 10m \
  "$norm::FusedKNormCompileTest::test_compiles_for_rocm_gfx950" \
  "$norm::FusedKNormCompileTest::test_compiles_for_cuda_sm80" \
  "$lower::FusedKNormLoweringTest::test_store_takes_over_the_global_layers_k_norm" \
  "$lower::FusedKNormLoweringTest::test_k_norm_stays_in_the_graph_past_the_fused_norms_head_dim"
run_phase offgraph-kv 25m \
  "$kv::OffGraphKVCellCompileTest::test_decode_and_prefill_from_two_tokens_lower" \
  "$kv::OffGraphKVCompileMemoryTest::test_a_copy_of_the_storage_is_rejected" \
  "$kv::OffGraphKVCompileMemoryTest::test_compile_memory_does_not_grow_with_declared_capacity" \
  "$lower::FusedKNormLoweringTest::test_lowered_program_matches_the_unfused_lowering" \
  "$lower::Q4Gs32Zpf16CompileTest::test_store_and_attention_use_the_storage_in_place"
run_phase fused-k-norm 12m \
  "$norm::FusedKNormTest::test_decode_tile_and_eager_differ_in_few_rows" \
  "$norm::FusedKNormTest::test_fused_store_follows_the_slot_rule" \
  "$norm::FusedKNormTest::test_store_is_the_fused_order_norm" \
  "$norm::FusedKNormTest::test_rejects_eps_it_cannot_apply"
rounds=1
if [[ "$backend" == rocm ]]; then rounds=3; fi
for ((i=1; i<=rounds; ++i)); do
  run_phase "rounding-$i" 12m "$norm::FusedKNormTest::test_store_matches_the_prefill_norm"
done
run_phase projection 20m "$lower::Q4Gs32Zpf16CompileTest::test_fused_store_reads_the_projection_in_place"

printf '\n[aoti-compat] %s aggregate_exit=%s (see projection phase for its raw result)\n' "$backend" "$failed"
exit "$failed"
