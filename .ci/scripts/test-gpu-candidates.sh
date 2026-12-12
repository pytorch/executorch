#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

set -euo pipefail

backend="${1:?expected rocm or cuda}"
tmp_root="${RUNNER_TEMP:-/tmp}"
mkdir -p "${tmp_root}" 2>/dev/null || tmp_root=/tmp
tmp="$(mktemp -d "${tmp_root}/et-gpu-candidates.XXXXXX")"
trap 'rm -rf "${tmp}"' EXIT

export PYTEST_ADDOPTS='' PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export TORCHINDUCTOR_CACHE_DIR="${tmp}/inductor" TRITON_CACHE_DIR="${tmp}/triton"
# The reusable CUDA job can authenticate to S3. Keep its compiler cache local.
unset SCCACHE_BUCKET SCCACHE_MULTILEVEL_CHAIN
export SCCACHE_DIR="${tmp}/sccache" SCCACHE_CONF="${tmp}/sccache.toml"
: > "${SCCACHE_CONF}"
# The editable minimal package does not list all backend and example modules.
export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"

case "${backend}" in
  rocm)
    # Match test-rocm-aoti.sh's Python setup, without its native runtime build.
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

import torch
import torchao
import triton
from triton.backends import backends

assert torch.cuda.is_available(), "No GPU is visible through PyTorch"
assert torch.cuda.is_bf16_supported(), "BF16 support is required"
device = torch.cuda.get_device_properties(0)
if sys.argv[1] == "rocm":
    assert torch.version.hip and torch.version.hip.startswith("7.2."), torch.version.hip
    assert torch.version.cuda is None and "+rocm" in torchao.__version__
    arch = device.gcnArchName.split(":", 1)[0]
    assert arch == "gfx950" and device.warp_size == 64, device
    assert arch in torch.cuda.get_arch_list(), torch.cuda.get_arch_list()
    assert "amd" in backends, backends.keys()
else:
    assert torch.version.hip is None and torch.version.cuda == "13.2", torch.__version__
    assert "A10G" in device.name and (device.major, device.minor) == (8, 6), device
    assert "nvidia" in backends, backends.keys()
print(f"{device}; torch={torch.__version__}, torchao={torchao.__version__}, "
      f"triton={triton.__version__}, Triton backends={sorted(backends)}")
PY

failed=0
run_tests() {
  local group="$1" limit="$2" rc=0 report
  shift 2
  report="${tmp}/${group}.xml"
  printf '\n=== %s / %s (limit %s) ===\n' "${backend}" "${group}" "${limit}"
  timeout --kill-after=15s "${limit}" python -u -m pytest \
    -v -ra --color=no --tb=short --durations=5 -p no:cacheprovider \
    -o addopts= -o xfail_strict=true --junitxml="${report}" "$@" || rc=$?
  if ! python - "${backend}" "${report}" "$@" <<'PY'
import sys
import xml.etree.ElementTree as ET
from collections import Counter

backend, report, *nodes = sys.argv[1:]
expected = Counter()
for node in nodes:
    path, cls, name = node.split("::")
    expected[(path.removesuffix(".py").replace("/", ".") + "." + cls, name)] += 1
try:
    cases = ET.parse(report).findall(".//testcase")
except (OSError, ET.ParseError) as exc:
    sys.exit(f"No valid pytest report: {exc}")

# The opposite-target offline compile may legitimately skip only if its
# Triton compiler backend was not shipped. The native-target case must run.
other_backend, other_arch = ("nvidia", "cuda_sm80") if backend == "rocm" else ("amd", "rocm_gfx950")
optional = ("backends.cuda.tests.test_q4_gs32_zpf16_kv.FusedKNormCompileTest",
            f"test_compiles_for_{other_arch}")
seen = Counter()
unexpected = False
for case in cases:
    key = (case.get("classname"), case.get("name"))
    seen[key] += 1
    for skip in case.findall("skipped"):
        reason = skip.get("message")
        if key == optional and reason == f"Triton has no {other_backend} backend":
            from triton.backends import backends

            if other_backend not in backends:
                print(f"EXPECTED SKIP {key[0]}::{key[1]}: {reason}")
                continue
        print(f"UNEXPECTED SKIP {key[0]}::{key[1]}: {reason}", file=sys.stderr)
        unexpected = True
if seen != expected:
    print(f"Wrong test outcomes: missing={list((expected - seen).elements())}; "
          f"extra={list((seen - expected).elements())}", file=sys.stderr)
    unexpected = True
sys.exit(int(unexpected))
PY
  then
    failed=1
    echo "FAIL ${group}: test coverage check failed" >&2
  fi
  if (( rc != 0 )); then
    failed=1
    echo "FAIL ${group}: pytest exited ${rc}" >&2
  fi
}

kv=backends/cuda/tests/test_offgraph_kv.py
run_tests offgraph-kv 35m \
  "${kv}::OffGraphKVCellCompileTest::test_decode_and_prefill_from_two_tokens_lower" \
  "${kv}::OffGraphKVCompileMemoryTest::test_a_copy_of_the_storage_is_rejected" \
  "${kv}::OffGraphKVCompileMemoryTest::test_compile_memory_does_not_grow_with_declared_capacity" \
  "${kv}::BoundedAutotuneStorageCompatTest::test_installed_inductor_hooks_are_patched_and_restored" \
  "${kv}::BoundedAutotuneStorageCompatTest::test_inductor_without_shared_autotune_storage" \
  "${kv}::BoundedAutotuneStorageCompatTest::test_tensor_arg_node_resolution"

q4_lower=backends/cuda/tests/test_offgraph_kv_q4_gs32_zpf16.py
run_tests offgraph-q4 35m \
  "${q4_lower}::FusedKNormLoweringTest::test_store_takes_over_the_global_layers_k_norm" \
  "${q4_lower}::FusedKNormLoweringTest::test_k_norm_stays_in_the_graph_past_the_fused_norms_head_dim" \
  "${q4_lower}::FusedKNormLoweringTest::test_lowered_program_matches_the_unfused_lowering" \
  "${q4_lower}::Q4Gs32Zpf16CompileTest::test_fused_store_reads_the_projection_in_place" \
  "${q4_lower}::Q4Gs32Zpf16CompileTest::test_store_and_attention_use_the_storage_in_place"

q4=backends/cuda/tests/test_q4_gs32_zpf16_kv.py
run_tests fused-k-norm 15m \
  "${q4}::FusedKNormTest::test_store_matches_the_prefill_norm" \
  "${q4}::FusedKNormTest::test_decode_tile_and_eager_differ_in_few_rows" \
  "${q4}::FusedKNormTest::test_fused_store_follows_the_slot_rule" \
  "${q4}::FusedKNormTest::test_rejects_eps_it_cannot_apply" \
  "${q4}::FusedKNormCompileTest::test_compiles_for_rocm_gfx950" \
  "${q4}::FusedKNormCompileTest::test_compiles_for_cuda_sm80"

sdpa=backends/cuda/tests/test_sdpa_varlen.py
run_tests d256-resource-fit 10m \
  "${sdpa}::SdpaVarlenTest::test_head_dim_256_fits_99_kb" \
  "${sdpa}::SdpaVarlenTest::test_head_dim_256_decode_fits_99_kb" \
  "${sdpa}::Q4Gs32Zpf16SdpaVarlenTest::test_head_dim_256_fits_99_kb"

if (( failed )); then
  echo "FAIL ${backend}: one or more GPU candidate groups failed" >&2
else
  echo "PASS ${backend}: all GPU candidate groups passed"
fi
exit "${failed}"
