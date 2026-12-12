#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Run from the checkout root with the ROCm environment already installed.
set -euo pipefail
export PYTEST_ADDOPTS='' PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python_bin="${PYTHON:-python}"
tmp="$(mktemp -d "${ROCM_CI_TMPDIR:-/tmp}/sdpa-diagnostic.XXXXXX")"
trap 'rm -rf "${tmp}"' EXIT
prefix='[rocm-gfx950-sdpa]'
failed=0

run_phase() {
  local phase="$1" limit="$2" log rc=0
  shift 2
  log="${tmp}/${phase}.log"
  echo "${prefix} START phase=${phase} timeout=${limit}"
  timeout --kill-after=10s "${limit}" "$@" >"${log}" 2>&1 || rc=$?
  if (( rc != 0 )); then
    case "${rc}" in
      124|137) echo "${prefix} FAIL phase=${phase} exit=${rc} (timed out or killed)" ;;
      *) echo "${prefix} FAIL phase=${phase} exit=${rc}" ;;
    esac
    failed=1
  else
    echo "${prefix} COMPLETE phase=${phase}"
  fi
  if [[ "${phase}" == q4-repro ]]; then
    # Preserve the original assertion diagnostics, not every launch or tensor.
    awk '/^\[rocm-gfx950-sdpa\] FAIL/ && n++ < 12 { print substr($0, 1, 400) }' "${log}"
  fi
  if [[ "${phase}" == probe-* ]]; then
    awk '/^(CASE|RESULT|ERROR) / && n++ < 80 { print substr($0, 1, 400) }' "${log}"
  fi
  if (( rc != 0 )); then
    tail -n 24 "${log}" | cut -c1-400
  fi
}

run_tests() {
  local phase="$1" report node
  shift
  report="${tmp}/${phase}.xml"
  for node in "$@"; do
    echo "${prefix} phase=${phase} node=${node}"
  done
  run_phase "${phase}" 5m "${python_bin}" -u -m pytest \
    -q -s -rs --tb=short -p no:cacheprovider -o 'addopts=' -o 'junit_family=xunit2' \
    --junitxml="${report}" "$@"
  if ! "${python_bin}" - "${phase}" "${report}" "$@" <<'PY'
import sys
import xml.etree.ElementTree as ET
from collections import Counter

phase, report, *nodes = sys.argv[1:]
prefix = f"[rocm-gfx950-sdpa] phase={phase}"
expected = set()
for node in nodes:
    path, cls, name = node.split("::")
    expected.add((f"{path.removesuffix('.py').replace('/', '.')}.{cls}", name))
try:
    cases = ET.parse(report).findall(".//testcase")
except (OSError, ET.ParseError):
    sys.exit(f"{prefix} FAIL: no valid JUnit report (no verified test outcomes)")
seen = Counter()
failed = False
for case in cases:
    key = (case.get("classname"), case.get("name"))
    seen[key] += 1
    issue = next((c for c in case if c.tag in {"skipped", "error", "failure"}), None)
    if issue is None:
        status = "PASS"
    else:
        reason = " ".join(issue.get("message", "").split())[:200]
        status = f"{issue.tag.upper()}: {reason}"
        failed = True
    print(f"{prefix} {key[0]}::{key[1]} {status}")
if seen != Counter(expected):
    print(f"{prefix} FAIL: expected exactly the selected test IDs once each; "
          f"missing={sorted(expected - seen.keys())}, "
          f"unexpected_or_duplicate={[k for k, n in seen.items() if k not in expected or n != 1]}")
    failed = True
sys.exit(int(failed))
PY
  then
    failed=1
  fi
}

tests=backends/cuda/tests/test_sdpa_varlen.py
run_tests q4-repro "${tests}::Q4Gs32Zpf16SdpaVarlenTest::test_timing_reads_only_the_rows_it_holds"
run_tests d256-99kb \
  "${tests}::SdpaVarlenTest::test_head_dim_256_fits_99_kb" \
  "${tests}::SdpaVarlenTest::test_head_dim_256_decode_fits_99_kb" \
  "${tests}::Q4Gs32Zpf16SdpaVarlenTest::test_head_dim_256_fits_99_kb"

probe=.ci/scripts/probe_q4_sdpa.py
run_phase probe-sweep 8m "${python_bin}" -u "${probe}" \
  --sm 72 256 --choice 0 1 --stages 2 1 --repeat 3
# At SM=72 choice 0 is unsplit. SM=256 exercises its partial writer and merge.
run_phase probe-scratch 4m "${python_bin}" -u "${probe}" \
  --sm 256 --choice 0 --stages 2 --repeat 3 --scratch-poison

if (( failed )); then
  echo "${prefix} FAIL: one or more diagnostic phases failed or did not run their selected tests"
else
  echo "${prefix} PASS: all diagnostic phases passed"
fi
exit "${failed}"
