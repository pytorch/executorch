#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

set -euo pipefail

SCRIPT_DIR="$(realpath "$(dirname "${BASH_SOURCE[0]}")")"
EXECUTORCH_PROJ_ROOT="$(realpath "${SCRIPT_DIR}/../..")"
ZEPHYR_README="zephyr/README.md"
EXECUTORCH_README="zephyr/DEVELOPMENT.md"
SETUP_FROM=zephyr

ZEPHYR_SAMPLES_README_PATH="zephyr/samples/hello-executorch/README.md"
TARGETS_ARG="${TARGET_LIST:-}"
SKIP_ZEPHYR_SETUP=0
SETUP_ONLY=0
ZEPHYR_DEV_ROOT="${ZEPHYR_DEV_ROOT:-out/zephyr/workspaces/upstream}"

usage() {
  cat <<EOF
Usage: $0 [options]

Options:
  --setup-from <zephyr|executorch>     Workspace setup entry point (default: zephyr)
  --zephyr-samples-readme-path <path>  README containing test_<TARGET>* command blocks
  --targets <list>                    Comma-separated target list, e.g. ethos-u55,cortex-m55,ethos-u85
  --zephyr-dev-root <path>             Zephyr workspace directory (default: ${ZEPHYR_DEV_ROOT})
  --skip-zephyr-setup                  Reuse an existing Zephyr workspace
  --setup-only                         Set up Zephyr workspace and exit without running sample tests
  -h, --help                           Show this help
EOF
}

require_value() {
  if [[ -z "${2:-}" || "${2:-}" == -* ]]; then
    echo "ERROR: $1 requires a non-empty argument" >&2
    usage >&2
    exit 1
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --setup-from)
      require_value "$1" "${2:-}"
      SETUP_FROM="$2"
      shift 2
      ;;
    --zephyr-samples-readme-path)
      require_value "$1" "${2:-}"
      ZEPHYR_SAMPLES_README_PATH="$2"
      shift 2
      ;;
    --zephyr-dev-root)
      require_value "$1" "${2:-}"
      ZEPHYR_DEV_ROOT="$2"
      shift 2
      ;;
    --targets)
      require_value "$1" "${2:-}"
      TARGETS_ARG="$2"
      shift 2
      ;;
    --skip-zephyr-setup)
      SKIP_ZEPHYR_SETUP=1
      shift
      ;;
    --setup-only)
      SETUP_ONLY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ ${SETUP_FROM} != zephyr && ${SETUP_FROM} != executorch ]]; then
  echo "ERROR: --setup-from expects zephyr or executorch" >&2
  exit 1
fi

if [[ ${SKIP_ZEPHYR_SETUP} -eq 1 && ${SETUP_ONLY} -eq 1 ]]; then
  echo "ERROR: --skip-zephyr-setup and --setup-only cannot be used together" >&2
  usage >&2
  exit 1
fi

if [[ ${SETUP_ONLY} -eq 0 && -z "${TARGETS_ARG}" ]]; then
  echo "ERROR: --targets or TARGET_LIST must be set" >&2
  usage >&2
  exit 1
fi

IFS=',' read -r -a TARGETS <<< "${TARGETS_ARG}"

export EXECUTORCH_PROJ_ROOT

cd "${EXECUTORCH_PROJ_ROOT}"

# Source utility scripts.
. .ci/scripts/utils.sh
. .ci/scripts/zephyr-utils.sh

run_target_test_blocks_from_readme() {
  local readme_path="$1"
  local target="$2"
  local resolved_readme_path marker markers

  resolved_readme_path="$(_utils_path_from_root "${readme_path}")"
  markers="$(awk -v target="${target}" '
    {
      line = $0
      while (match(line, /<!--[[:space:]]*RUN[[:space:]]+[^>]*-->/)) {
        marker = substr(line, RSTART, RLENGTH)
        if (index(marker, "<!-- RUN test_" target) == 1) {
          print marker
        }
        line = substr(line, RSTART + RLENGTH)
      }
    }
  ' "${resolved_readme_path}")"

  if [[ -z "${markers}" ]]; then
    echo "ERROR: No test blocks matching <!-- RUN test_${target}* --> in ${readme_path}" >&2
    return 1
  fi

  while IFS= read -r marker; do
    echo "---- ${target} ${marker} ----"
    run_command_block_from_readme "${readme_path}" "${marker}"
  done <<< "${markers}"
}

run_setup_with_sdk_cache() (
  local guide="$1" marker="$2"

  west() {
    if [[ ${1:-} == sdk && ${2:-} == install && -n ${ZEPHYR_SDK_API_URL:-} ]]; then
      command west "$@" --api-url "${ZEPHYR_SDK_API_URL}"
    else
      command west "$@"
    fi
  }

  sdk_version="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["upstream"]["sdk"])' "${ET}/zephyr/workspaces.json")"
  proxy_cache_dir="${ZEPHYR_SDK_RELEASE_PROXY_CACHE_DIR:-/opt/zephyr-sdk-cache/v${sdk_version}}"
  if [[ -d "${proxy_cache_dir}" ]]; then
    proxy_port="${ZEPHYR_SDK_RELEASE_PROXY_PORT:-8765}"
    proxy_url="http://127.0.0.1:${proxy_port}/releases"
    python3 "${ET}/.ci/docker/common/zephyr_sdk_release_proxy.py" \
      --version "${sdk_version}" --cache-dir "${proxy_cache_dir}" \
      --port "${proxy_port}" &
    proxy_pid="$!"
    trap 'kill "${proxy_pid}" >/dev/null 2>&1 || true; wait "${proxy_pid}" 2>/dev/null || true' EXIT
    for _ in {1..30}; do
      if wget -qO- "${proxy_url}?page=1" >/dev/null 2>&1; then
        export ZEPHYR_SDK_API_URL="${proxy_url}"
        break
      fi
      sleep 1
    done
    if [[ "${ZEPHYR_SDK_API_URL:-}" != "${proxy_url}" ]]; then
      echo "SDK cache proxy unavailable; using direct SDK release metadata" >&2
    fi
  fi
  if run_command_block_from_readme "${guide}" "<!-- RUN ${marker} -->"; then
    return 0
  fi
  if [[ -z "${proxy_pid:-}" || "${ZEPHYR_SDK_API_URL:-}" != "${proxy_url}" ]]; then
    return 1
  fi
  echo "SDK proxy setup failed; retrying with direct release metadata" >&2
  kill "${proxy_pid}" >/dev/null 2>&1 || true
  wait "${proxy_pid}" 2>/dev/null || true
  trap - EXIT
  unset ZEPHYR_SDK_API_URL
  run_command_block_from_readme "${guide}" "<!-- RUN ${marker} -->"
)

setup_from_zephyr() (
  run_command_block_from_readme "${ZEPHYR_README}" "<!-- RUN install_reqs -->"
  cd "${ET_WORKSPACE}"
  if [[ ! -f .west/config ]]; then
    run_command_block_from_readme "${ZEPHYR_README}" "<!-- RUN west_init -->"
  fi
  export ZEPHYR_BASE="${ET_WORKSPACE}/zephyr"
  run_command_block_from_readme "${ZEPHYR_README}" "<!-- RUN west_update -->"
  run_setup_with_sdk_cache "${ZEPHYR_README}" west_sdk_install
)

setup_from_executorch() {
  local zephyr_env
  if [[ ${SKIP_ZEPHYR_SETUP} -eq 0 ]]; then
    run_setup_with_sdk_cache "${EXECUTORCH_README}" setup_workspace
  fi
  zephyr_env="$(python "${ET}/zephyr/setup_workspace.py" --profile upstream --workspace "${ET_WORKSPACE}" --check --shell)"
  eval "${zephyr_env}"
}

export ET="${EXECUTORCH_PROJ_ROOT}"
if [[ ${SKIP_ZEPHYR_SETUP} -eq 0 ]]; then
  verify_zephyr_readme
  mkdir -p "${ZEPHYR_DEV_ROOT}"
fi
ET_WORKSPACE="$(realpath "${ZEPHYR_DEV_ROOT}")"
export ET_WORKSPACE
if [[ ${SETUP_FROM} == executorch ]]; then
  setup_from_executorch
else
  if [[ ${SKIP_ZEPHYR_SETUP} -eq 0 ]]; then
    setup_from_zephyr
  fi
  export ZEPHYR_BASE="${ET_WORKSPACE}/zephyr"
  if [[ ! -f "${ZEPHYR_BASE}/west.yml" ]]; then
    echo "ERROR: No Zephyr workspace at ${ET_WORKSPACE}" >&2
    exit 1
  fi
  export PYTHONPATH="${ET}/src${PYTHONPATH:+:${PYTHONPATH}}"
  run_command_block_from_readme "${EXECUTORCH_README}" "<!-- RUN use_checkout -->"
fi
export ZEPHYR_PROJ_ROOT="${ET_WORKSPACE}"

if [[ ${SKIP_ZEPHYR_SETUP} -eq 0 ]]; then
  if ! python -c 'import executorch.kernels.quantized; import torch; torch.ops.quantized_decomposed.quantize_per_tensor.out; torch.ops.quantized_decomposed.dequantize_per_tensor.out' >/dev/null 2>&1 ||
    { [[ "$(dirname "${ZEPHYR_SAMPLES_README_PATH}")" == */mv2-ethosu ]] && ! python -c 'import torchvision' >/dev/null 2>&1; }; then
    run_command_block_from_readme "${ZEPHYR_README}" "<!-- RUN install_executorch -->"
  fi
fi
if [[ ${SKIP_ZEPHYR_SETUP} -eq 0 && -f "${ET}/examples/arm/arm-scratch/setup_path.sh" ]]; then
  . "${ET}/examples/arm/arm-scratch/setup_path.sh"
fi
if [[ ${SKIP_ZEPHYR_SETUP} -eq 0 ]] && ! {
  FVP_Corstone_SSE-300_Ethos-U55 --version &&
  FVP_Corstone_SSE-320 --version &&
  python -c 'import ethosu.vela.vela; import tosa_serializer'
} >/dev/null 2>&1; then
  run_command_block_from_readme "${ZEPHYR_README}" "<!-- RUN install_arm_tools -->"
fi
cd "${ET_WORKSPACE}"

if [[ ${SETUP_ONLY} -eq 1 ]]; then
  exit 0
fi

for TARGET in "${TARGETS[@]}"; do
  TARGET="$(echo "${TARGET}" | xargs)"

  echo "---- ${TARGET} ----"

  if [[ ${TARGET} == "ethos-u55" || ${TARGET} == "cortex-m55" ]]; then
    BOARD="corstone300"
  elif [[ ${TARGET} == "ethos-u85" ]]; then
    BOARD="corstone320"
  else
    echo "Fail unsupported target selection ${TARGET}"
    exit 1
  fi

  echo "---- ${TARGET} Board ${BOARD} FVP setup ----"
  run_command_block_from_readme "${ZEPHYR_SAMPLES_README_PATH}" "<!-- RUN setup_${BOARD} -->"

  # Run all blocks that match <!-- RUN test_${target}* -->
  run_target_test_blocks_from_readme "${ZEPHYR_SAMPLES_README_PATH}" "${TARGET}"
done
