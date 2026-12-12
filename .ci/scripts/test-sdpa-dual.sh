#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

set -euo pipefail

backend="${1:?expected rocm or cuda}"
tested_source_sha="${SDPA_TESTED_SOURCE_SHA:?expected verified source SHA}"
[[ "${tested_source_sha}" =~ ^[0-9a-f]{40}$ ]]
# linux_job_v2 does not mount the host's RUNNER_TEMP into Docker.
if ! tmp="$(mktemp -d "${RUNNER_TEMP:-/tmp}/et-sdpa-dual.XXXXXX" 2>/dev/null)"; then
  tmp="$(mktemp -d /tmp/et-sdpa-dual.XXXXXX)"
fi
trap 'rm -rf "${tmp}"' EXIT

unset ALL_SECRETS GITHUB_TOKEN GH_TOKEN SECRET_GITHUB_TOKEN SECRET_SDPA_DUAL_UNUSED_SECRET
unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
unset ACTIONS_ID_TOKEN_REQUEST_TOKEN ACTIONS_ID_TOKEN_REQUEST_URL

# v2 mounts test-infra separately. v3 runs beside its checkout in the workspace.
# Drop checkout's old inline header and newer credential-file references, not
# the helper's credential file (the runner manages it for post-job cleanup).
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
  [[ -d "$checkout/.git" ]] || continue
  (
    cd "$checkout"
    strip_checkout_auth
    git submodule foreach --quiet --recursive 'bash -c strip_checkout_auth' >/dev/null
  )
done
export -n -f strip_checkout_auth
unset PYTEST_PLUGINS RUNNER_TEST_RUN_REPORTS_DIR
export PYTEST_ADDOPTS='' PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export TORCHINDUCTOR_CACHE_DIR="${tmp}/inductor" TRITON_CACHE_DIR="${tmp}/triton"
# The reusable CUDA job can authenticate to S3. Keep its compiler cache local.
unset SCCACHE_BUCKET SCCACHE_MULTILEVEL_CHAIN SCCACHE_SERVER_PORT
export TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE=0 TORCHINDUCTOR_AUTOTUNE_REMOTE_CACHE=0
export TORCHINDUCTOR_BUNDLED_AUTOTUNE_REMOTE_CACHE=0
export SCCACHE_DIR="${tmp}/sccache" SCCACHE_CONF="${tmp}/sccache.toml"
: > "${SCCACHE_CONF}"
# The editable minimal package does not list all backend and example modules.
export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"

case "${backend}" in
  rocm)
    # Match test-rocm-aoti.sh's Python setup, without its native runtime build.
    eval "$(conda shell.bash hook)"
    conda create -n executorch-rocm-ci python=3.11 -y
    conda activate executorch-rocm-ci
    : "${ROCM_VERSION:=7.2}"
    export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
    export HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0 TORCHINDUCTOR_COMPILE_THREADS=1
    read -r torch_version torchao_version < <(python -c \
      'from install_requirements import ROCM_TORCH_VERSION, ROCM_TORCHAO_NIGHTLY_VERSION; print(ROCM_TORCH_VERSION, ROCM_TORCHAO_NIGHTLY_VERSION)')
    torch_index="${PYTORCH_ROCM_INDEX:-https://download.pytorch.org/whl/test/rocm${ROCM_VERSION}}"
    torchao_base="${TORCHAO_ROCM_WHEEL_BASE:-https://download.pytorch.org/whl/nightly/rocm${ROCM_VERSION}}"
    torchao_wheel="${torchao_base}/torchao-${torchao_version}%2Brocm${ROCM_VERSION}-cp310-abi3-manylinux_2_28_x86_64.whl"
    python -m pip install "torch==${torch_version}" --index-url "${torch_index}"
    python -m pip install -r requirements-dev.txt "${torchao_wheel}"
    EXECUTORCH_BUILD_MINIMAL=1 python -m pip install --editable . --no-build-isolation
    conda install -y -c conda-forge 'libstdcxx-ng>=12'
    export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${ROCM_PATH}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    ;;
  cuda)
    # Use the system shard's toolkit-selected pins, but skip unrelated examples
    # and native CUDA runtime targets. These tests compile/launch via PyTorch.
    nvcc_version="$(nvcc --version)"
    printf '%s\n' "${nvcc_version}"
    if [[ "${nvcc_version}" != *'release 13.2,'* ]]; then
      echo 'Expected the CUDA 13.2 toolkit' >&2
      exit 1
    fi
    EXECUTORCH_BUILD_MINIMAL=1 bash ./install_executorch.sh --minimal --editable
    conda install -y -c conda-forge 'libstdcxx-ng>=12'
    export LD_LIBRARY_PATH="/opt/conda/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    ;;
  *) echo "Unknown GPU backend: ${backend}" >&2; exit 2 ;;
esac

python - "${backend}" <<'PY'
import sys
from pathlib import Path

import executorch.backends.cuda.triton.kernels.sdpa_varlen as sdpa
import torch
import torchao
import triton
from triton.backends import backends

assert Path(sdpa.__file__).resolve() == Path("backends/cuda/triton/kernels/sdpa_varlen.py").resolve(), "SDPA import did not resolve to the checkout"
assert torch.cuda.is_available(), "No GPU is visible through PyTorch"
assert torch.cuda.is_bf16_supported(), "BF16 support is required"
device = torch.cuda.get_device_properties(0)
target = triton.runtime.driver.active.get_current_target()
if sys.argv[1] == "rocm":
    assert torch.version.hip and torch.version.hip.startswith("7.2."), torch.version.hip
    assert torch.version.cuda is None and "+rocm" in torchao.__version__
    arch = device.gcnArchName.split(":", 1)[0]
    assert arch == "gfx950" and device.warp_size == 64, device
    assert arch in torch.cuda.get_arch_list(), torch.cuda.get_arch_list()
    assert "amd" in backends and (target.backend, target.arch) == ("hip", arch), target
else:
    assert torch.version.hip is None and torch.version.cuda == "13.2", torch.__version__
    assert "A10G" in device.name and (device.major, device.minor) == (8, 6), device
    assert "nvidia" in backends and (target.backend, target.arch) == ("cuda", 86), target
print(f"[sdpa-dual] GPU={device.name}; target={target}; "
      f"torch={torch.__version__}; HIP={torch.version.hip}; CUDA={torch.version.cuda}; "
      f"torchao={torchao.__version__}; triton={triton.__version__}")
PY

sdpa=backends/cuda/tests/test_sdpa_varlen.py
rc=0
# Record collection from the same invocation that runs the entire module.
timeout --kill-after=15s 90m python -u - "${sdpa}" "${tmp}" <<'PY' || rc=$?
import json
import sys
from pathlib import Path

import pytest

module, tmp = sys.argv[1:]
tmp = Path(tmp)


class Collection:
    def __init__(self):
        self.outcomes = {}

    def pytest_collection_finish(self, session):
        (tmp / "collected").write_text("\n".join(item.nodeid for item in session.items))

    def pytest_runtest_logreport(self, report):
        if report.failed:
            self.outcomes[report.nodeid] = "failure" if report.when == "call" else "error"
        elif report.skipped:
            self.outcomes.setdefault(report.nodeid, "skipped")
        elif report.when == "call":
            self.outcomes.setdefault(report.nodeid, "passed")

    def pytest_runtest_logfinish(self, nodeid):
        outcome = self.outcomes.pop(nodeid, None)
        if outcome is not None:
            with (tmp / "completed.jsonl").open("a") as journal:
                journal.write(json.dumps([nodeid, outcome]) + "\n")


sys.exit(pytest.main([
    "-v", "-ra", "--color=no", "--tb=short", "--durations=5", "-p", "no:cacheprovider",
    "-o", "addopts=", "-o", "xfail_strict=true", "-o", "junit_family=xunit2",
    f"--junitxml={tmp / 'raw.xml'}", module,
], plugins=[Collection()]))
PY
printf '[sdpa-dual] %s pytest exit=%d\n' "${backend}" "${rc}"

coverage_rc=0
python - "${backend}" "${sdpa}" "${tmp}" "${rc}" "${tested_source_sha}" <<'PY' || coverage_rc=$?
import ast
import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

backend, module, tmp, rc, tested_source_sha = sys.argv[1:]
tmp = Path(tmp)
qualified = module.removesuffix(".py").replace("/", ".")
bf16 = f"{qualified}.SdpaVarlenTest"
q4 = f"{qualified}.Q4Gs32Zpf16SdpaVarlenTest"
routing = f"{qualified}.SdpaVarlenTileRoutingTest"
expected = {
    (f"{qualified}.{cls.name}", method.name)
    for cls in ast.parse(Path(module).read_text()).body if isinstance(cls, ast.ClassDef)
    for method in cls.body if isinstance(method, ast.FunctionDef) and method.name.startswith("test_")
}
groups = {
    "timing-repro": {(q4, "test_timing_reads_only_the_rows_it_holds")},
    "generic-resource": {(bf16, "test_head_dim_256_generic_fits_device"), (q4, "test_head_dim_256_fits_99_kb")},
    "decode-resource": {(bf16, "test_head_dim_256_decode_fits_device")},
    "tile-routing": {(routing, "test_q4_generic_tiles"), (routing, "test_decode_tiles")},
    "q4-timing-and-tiles": {
        (q4, "test_every_candidate_tile"),
        (q4, "test_compile_times_the_candidate_tiles"), (q4, "test_compile_times_the_decode_tiles"),
    },
    "q4-gpu-class": {key for key in expected if key[0] == q4},
    "full-module": expected,
}
expected_nodes = Counter(f"{module}::{cls.rsplit('.', 1)[1]}::{name}" for cls, name in expected)
collected_path = tmp / "collected"
collected = Counter(collected_path.read_text().splitlines()) if collected_path.is_file() else Counter()
collected_keys = {key for key in expected if collected[f"{module}::{key[0].rsplit('.', 1)[1]}::{key[1]}"]}
raw = None
try:
    raw = ET.parse(tmp / "raw.xml")
except (OSError, ET.ParseError):
    print("[sdpa-dual] no complete pytest JUnit", file=sys.stderr)

# Only the verified SHA, known test IDs and status markers are summarized.
seen = Counter()
status = {}


def record(key, outcome):
    seen[key] += 1
    if key not in expected:
        return
    status[key] = outcome


if raw is not None:
    for case in raw.findall(".//testcase"):
        key = (case.get("classname"), case.get("name"))
        outcome = next((tag for tag in ("error", "failure", "skipped") if case.find(tag) is not None), "passed")
        record(key, outcome)
else:
    # Fallback for a timeout or crash before pytest finalizes JUnit.
    journal = tmp / "completed.jsonl"
    if journal.is_file():
        for line in journal.read_text().splitlines():
            try:
                node, outcome = json.loads(line)
                path, cls, name = node.split("::")
                if path == module and outcome in {"passed", "failure", "error", "skipped"}:
                    record((f"{qualified}.{cls}", name), outcome)
            except (ValueError, TypeError, AttributeError):
                continue  # A kill can truncate the last record.
inventory_ok = Counter(cls for cls, _ in expected) == {bf16: 42, q4: 20, routing: 2}
collection_ok = collected == expected_nodes
observed_ok = seen == Counter({key: 1 for key in expected})
coverage_ok = raw is not None and inventory_ok and collection_ok and observed_ok and all(
    keys <= expected and all(status.get(key) == "passed" for key in keys)
    for keys in groups.values()
)
lines = [f"report tested_source_sha={tested_source_sha} {backend} pytest exit={rc}"]
for label, keys in groups.items():
    counts = Counter(status.get(key, "missing") for key in keys)
    lines.append(
        f"{label}: expected={len(keys)} collected={len(keys & collected_keys)} "
        f"observed={len(keys & status.keys())} passed={counts['passed']} "
        f"failed={counts['failure']} errors={counts['error']} skipped={counts['skipped']} missing={counts['missing']}"
    )
lines.append(f"exact inventory={inventory_ok} collection={collection_ok} outcomes={observed_ok} coverage_pass={coverage_ok}")
print("\n".join(f"[sdpa-dual] {line}" for line in lines))
sys.exit(not coverage_ok)
PY

# Keep the report in the job log; no artifact staging directories are used.
if (( rc != 0 )); then
  exit "${rc}"
fi
exit "${coverage_rc}"
