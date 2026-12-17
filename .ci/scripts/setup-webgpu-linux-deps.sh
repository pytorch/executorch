#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Vendor Dawn (Tint) + SwiftShader for the WebGPU backend CI WITHOUT hosting a
# private prebuilt:
#   * Dawn  : Google's official nightly prebuilt, downloaded directly from
#             github.com/google/dawn/releases (pinned tag+rev+sha256) -- the same
#             "fetch a pinned upstream prebuilt" pattern used for other CI deps.
#   * SwiftShader : a cached prebuilt (gha-artifacts, keyed by rev) when present,
#             else built from source at a pinned rev compatible with the Dawn above
#             (the ossci prebuilt is from 2020, too old for current Dawn).
# Dawn (Chrome's WebGPU impl; its WGSL compiler Tint is the spec reference) on
# SwiftShader gives a headless, deterministic, spec-faithful CLI backend.
#
# Exports Dawn_DIR / VK_ICD_FILENAMES / LD_LIBRARY_PATH for the cmake build+run.
# Local/rig override: set DAWN_PREBUILT_DIR=<dir containing lib64/cmake/Dawn> to
# skip the Dawn download. A libstdc++ below DAWN_GLIBCXX_FLOOR then only warns,
# so a copy of the downloaded prebuilt there still needs that floor.
set -ex

source "$(dirname "${BASH_SOURCE[0]}")/utils.sh"

# --- pinned versions (bump tag+rev+sha+floor together when upgrading Dawn) ----
DAWN_TAG="${DAWN_TAG:-v20260423.175430}"
DAWN_REV="${DAWN_REV:-31e25af254ab572c77054edec4946d2244e184dd}"
DAWN_SHA256="${DAWN_SHA256:-ac76fac090162dc1ecea5ed0f28a557bb8f49efc47faab01886105ace82b7b64}"
# Newest libstdc++ symbol version the prebuilt above links against. The conda
# libstdcxx-ng pin below must provide it too.
DAWN_GLIBCXX_FLOOR="${DAWN_GLIBCXX_FLOOR:-GLIBCXX_3.4.32}"
# SwiftShader rev verified compatible with DAWN_REV (the old ossci prebuilt is
# from 2020 and is incompatible with current Dawn -> no adapter / zero compute).
SWIFTSHADER_REV="${SWIFTSHADER_REV:-9898204d91d6a60b6a08ad74fe4ac52a6913111b}"

_dawn_dir="${DAWN_PREBUILT_DIR:-/tmp/dawn-ci}"
_ss_dir=/tmp/swiftshader

# --- toolchain prereqs --------------------------------------------------------
# Dawn dlopens the system Vulkan loader at runtime (libvulkan1). And the
# ubuntu-latest prebuilt is built with a bleeding-edge GCC: it references
# libstdc++ symbols newer than ubuntu-22.04's default (e.g. _M_replace_cold,
# GCC 13+), so the static .a won't link against the stock runtime. Pull a current
# libstdc++ from the ubuntu-toolchain-r PPA when the symbol floor isn't met. All
# of this is scoped to the WebGPU CI job; newer libstdc++ is backward-compatible.
if command -v apt-get >/dev/null 2>&1; then
  _SUDO=""; command -v sudo >/dev/null 2>&1 && _SUDO="sudo"
  ${_SUDO} apt-get update -y || true
  ${_SUDO} apt-get install -y libvulkan1 software-properties-common || true
  _libstdcxx="/usr/lib/$(uname -m)-linux-gnu/libstdc++.so.6"
  # Only the downloaded x86_64 prebuilt needs the floor, so a miss elsewhere
  # only warns.
  _floor_level=WARNING
  if [[ ( -z "${DAWN_PREBUILT_DIR:-}" || ! -d "${_dawn_dir}/lib64/cmake/Dawn" ) \
      && "$(uname -m)" == "x86_64" ]]; then
    _floor_level=ERROR
  fi
  # grep the file itself: the CI callers source this with pipefail, under
  # which `strings | grep -q` reports a miss when grep exits early.
  if ! grep -qaF "${DAWN_GLIBCXX_FLOOR}" "${_libstdcxx}" 2>/dev/null; then
    # Launchpad's API sometimes answers HTTP 504 or stalls, so bound each try.
    for _attempt in 1 2 3 4; do
      ${_SUDO} timeout 120 add-apt-repository -y ppa:ubuntu-toolchain-r/test && break
      if [[ "${_attempt}" == "4" ]]; then
        echo "WARNING: could not add ppa:ubuntu-toolchain-r/test after 4 attempts" >&2
      else
        sleep $((_attempt * 15))
      fi
    done
    ${_SUDO} apt-get update -y || true
    ${_SUDO} apt-get install -y libstdc++6 || true  # newest GCC runtime
    if ! grep -qaF "${DAWN_GLIBCXX_FLOOR}" "${_libstdcxx}"; then
      if [[ "${_floor_level}" == "ERROR" ]]; then
        echo "ERROR: ${_libstdcxx} lacks ${DAWN_GLIBCXX_FLOOR}, which the downloaded" \
          "Dawn prebuilt needs. Install a newer libstdc++6, or set" \
          "DAWN_PREBUILT_DIR to a Dawn built for this host." >&2
        exit 1
      fi
      echo "WARNING: ${_libstdcxx} lacks ${DAWN_GLIBCXX_FLOOR}" >&2
    fi
  fi
fi

# The native binaries / pybind lib run INSIDE the CI conda env, whose libstdc++
# predates DAWN_GLIBCXX_FLOOR -- the same wall ssjia hit
# for the vulkan op tests. Upgrade the conda runtime libstdc++ so the loaded
# libstdc++.so.6 (conda's, not the system one) satisfies Dawn at run time.
if command -v conda >/dev/null 2>&1; then
  conda install -y -c conda-forge "libstdcxx-ng>=14" || true
fi

# --- Dawn: official prebuilt from GitHub (no S3) ------------------------------
mkdir -p "${_dawn_dir}"
if [[ ! -d "${_dawn_dir}/lib64/cmake/Dawn" ]]; then
  _dawn_tar="/tmp/Dawn-${DAWN_REV}-ubuntu-latest-Release.tar.gz"
  curl --silent --show-error --location --fail --retry 3 --retry-all-errors \
    --output "${_dawn_tar}" \
    "https://github.com/google/dawn/releases/download/${DAWN_TAG}/Dawn-${DAWN_REV}-ubuntu-latest-Release.tar.gz"
  echo "${DAWN_SHA256}  ${_dawn_tar}" | sha256sum -c -
  # archive top dir is Dawn-<rev>-ubuntu-latest-Release/{lib64,include,bin}
  tar -C "${_dawn_dir}" --strip-components=1 -xzf "${_dawn_tar}"
fi

# --- SwiftShader: build from source at a pinned rev (no S3) -------------------
# The old ossci prebuilt (swiftshader-abe07b943, 2020) is incompatible with the
# current Dawn; build a matching modern SwiftShader instead. Self-contained
# cmake build (vendored LLVM); the ICD lands under build/<OS>/.
if [[ ! -d "${_ss_dir}/build" ]]; then
  # Try a cached prebuilt (keyed by rev) before the expensive from-source build;
  # mirrors the gha-artifacts download-or-build pattern in .ci/scripts/utils.sh.
  _ss_key="swiftshader-${SWIFTSHADER_REV}-ubuntu-latest"
  _ss_cache_url="https://gha-artifacts.s3.us-east-1.amazonaws.com/cached_artifacts/pytorch/executorch/webgpu/${_ss_key}.tar.gz"
  if curl --silent --show-error --location --fail --retry 3 --retry-all-errors \
      --output "/tmp/${_ss_key}.tar.gz" "${_ss_cache_url}"; then
    # Cache hit: restore the prebuilt build/ tree (ICD + libs).
    mkdir -p "${_ss_dir}/build"
    tar -C "${_ss_dir}/build" -xzf "/tmp/${_ss_key}.tar.gz"
  else
    # Cache miss: build from source. After a rev bump, seed the key in S3
    # (tar -C build/ . -> the cache URL above) to skip this next run.
    if [[ ! -d "${_ss_dir}/.git" ]]; then
      git clone https://github.com/google/swiftshader "${_ss_dir}"
    fi
    git -C "${_ss_dir}" checkout "${SWIFTSHADER_REV}"
    # vk_swiftshader's deps are vendored in-tree; tolerate unreachable
    # disabled-feature submodules (angle, test-only) failing to fetch.
    git -C "${_ss_dir}" submodule update --init --recursive || true
    cmake -S "${_ss_dir}" -B "${_ss_dir}/build" -DCMAKE_BUILD_TYPE=Release \
      -DSWIFTSHADER_BUILD_TESTS=OFF -DSWIFTSHADER_BUILD_PVR=OFF \
      -DSWIFTSHADER_BUILD_BENCHMARKS=OFF
    cmake --build "${_ss_dir}/build" --parallel "$(nproc)" --target vk_swiftshader
  fi
fi
_ss_icd="$(find "${_ss_dir}/build" -name vk_swiftshader_icd.json 2>/dev/null | head -1)"
[[ -n "${_ss_icd}" ]] || { echo "ERROR: SwiftShader ICD not found after build" >&2; exit 1; }

_ss_libdir="$(dirname "${_ss_icd}")"
export Dawn_DIR="${_dawn_dir}/lib64/cmake/Dawn"
export VK_ICD_FILENAMES="${_ss_icd}"
export LD_LIBRARY_PATH="${_ss_libdir}:${LD_LIBRARY_PATH:-}"
export WEBGPU_USING_SWIFTSHADER=1
