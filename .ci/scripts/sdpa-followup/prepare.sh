#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

set -euo pipefail
shopt -u nocasematch
backend="${1:?expected cuda or rocm}"
[[ "$backend" == cuda || "$backend" == rocm ]]
if [[ "$GITHUB_EVENT_NAME" != workflow_dispatch ||
      "$GITHUB_REPOSITORY" != pytorch/executorch ||
      "$GITHUB_REF" != refs/heads/diagnostic/sdpa-followup-20261212 ||
      "$(git rev-parse HEAD)" != "${GITHUB_SHA:?}" ]]; then
  echo 'Expected exact dispatch and checkout' >&2
  exit 1
fi
source_sha=6cdd4fa6dda3f4a44074a6ab9a957a997ae6187c
source_tree=ba7c0af23ba97d5acc3d5aba02f0a9c5b7142da0
parents="$(git rev-list --parents -n 1 HEAD)"
[[ "$parents" == "$GITHUB_SHA $source_sha" ]]
changes="$(git diff --name-status --no-renames --no-ext-diff "$source_sha" HEAD)"
[[ "$changes" == $'A\t.ci/scripts/sdpa-followup/prepare.sh\nA\t.ci/scripts/sdpa-followup/probe_cuda_q4_forced_split.py\nA\t.ci/scripts/sdpa-followup/probe_rocm_bf16_decode.py\nA\t.ci/scripts/sdpa-followup/run.sh\nM\t.github/workflows/rocm.yml' ]]

scratch="$(mktemp -d /tmp/et-sdpa-followup.XXXXXX)"
container=''
cleanup() {
  if [[ -n "$container" ]]; then
    docker rm -f "$container" >/dev/null 2>&1 || true
  fi
  rm -rf -- "$scratch"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
git show HEAD:.ci/scripts/sdpa-followup/run.sh > "$scratch/run.sh"
if [[ "$backend" == cuda ]]; then
  probe=probe_cuda_q4_forced_split.py
else
  probe=probe_rocm_bf16_decode.py
fi
git show "HEAD:.ci/scripts/sdpa-followup/$probe" > "$scratch/$probe"
git -c core.hooksPath=/dev/null switch --detach --no-recurse-submodules "$source_sha"
actual_tree="$(git rev-parse 'HEAD^{tree}')"
dirty="$(git status --porcelain=v1 --untracked-files=all --ignore-submodules=none)"
[[ "$actual_tree" == "$source_tree" && -z "$dirty" ]]
printf 'tested_source_sha=%s tested_tree=%s\n' "$(git rev-parse HEAD)" "$actual_tree"

if [[ "$backend" == cuda ]]; then
  bash "$scratch/run.sh" cuda "$scratch"
  exit
fi

# Respect the gfx950 runner's pod assignment, as in CI's Setup ROCm action. Only
# render nodes and kfd are passed; do not pass credentials, /dev/mem or host IPC.
render_group="$(getent group render | cut -d: -f3)"
[[ "$render_group" =~ ^[0-9]+$ ]]
gpu=(--device=/dev/kfd --group-add=video --group-add="$render_group" --group-add=daemon --group-add=bin)
assignment=/etc/podinfo/gha-render-devices
if [[ -e "$assignment" ]]; then
  assigned="$(<"$assignment")"
  read -r -a args <<< "${assigned//$'\n'/ }"
  (( ${#args[@]} > 0 ))
  render_count=0
  for ((i=0; i<${#args[@]}; ++i)); do
    flag="${args[i]%%=*}"
    if [[ "${args[i]}" == *=* ]]; then
      value="${args[i]#*=}"
    else
      i=$((i + 1))
      value="${args[i]:?missing runner assignment value}"
    fi
    case "$flag" in
      --device)
        [[ "$value" =~ ^/dev/dri/renderD[0-9]+$ && -c "$value" ]]
        render_count=$((render_count + 1))
        ;;
      --group-add) [[ "$value" =~ ^[0-9]+$ ]] ;;
      --cpuset-cpus) [[ "$value" =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]] ;;
      *) echo 'Unexpected runner GPU assignment format' >&2; exit 1 ;;
    esac
    gpu+=("$flag=$value")
  done
  (( render_count == 1 ))
else
  # On a non-pod runner, require that the single-GPU label exposes one device.
  shopt -s nullglob
  devs=(/dev/dri/renderD*)
  [[ ${#devs[@]} == 1 && -c "${devs[0]}" ]]
  gpu+=("--device=${devs[0]}")
fi
[[ "${GITHUB_RUN_ID:?}" =~ ^[0-9]+$ && "${GITHUB_RUN_ATTEMPT:?}" =~ ^[0-9]+$ ]]
container="sdpa-followup-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
# This is the same public ROCm 7.2 image pulled by the prior combined run.
image=pytorch/manylinux2_28-builder:rocm7.2@sha256:b55e6d76d5e60040d270ef2d5012cb2eb0ce94a88c8ca74cc53de4c341abfc15
docker run --rm --name "$container" --shm-size=2g --ulimit core=0 \
  "${gpu[@]}" --mount "type=bind,src=$PWD,dst=/source/executorch" \
  --mount "type=bind,src=$scratch,dst=/probes,readonly" --workdir /source/executorch \
  --entrypoint /bin/bash "$image" /probes/run.sh rocm /probes
