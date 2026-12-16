#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Builds the desktop (host) JNI library, libexecutorch.{dylib,so}, from
# extension/jvm/cmake. Produces cmake-out-desktop-jni/libexecutorch.* plus
# the fbjni shared library it depends on.
#
# Usage: extension/jvm/scripts/build_desktop_native.sh [build-dir]
# Requires: cmake >= 3.24, ninja or make, and a JDK (JAVA_HOME or java on PATH).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
BUILD_DIR="${1:-${REPO_ROOT}/cmake-out-desktop-jni}"

# --- Toolchain -----------------------------------------------------------
CMAKE="${CMAKE:-cmake}"
if ! command -v "${CMAKE}" >/dev/null 2>&1; then
  for c in /opt/homebrew/bin/cmake /usr/local/bin/cmake; do
    [ -x "$c" ] && CMAKE="$c" && break
  done
fi
GENERATOR="Unix Makefiles"
if command -v ninja >/dev/null 2>&1; then
  GENERATOR="Ninja"
elif [ -x /opt/homebrew/bin/ninja ]; then
  GENERATOR="Ninja"
  export PATH="/opt/homebrew/bin:$PATH"
fi

# fbjni's CMake requires JAVA_HOME explicitly for non-Android builds.
if [ -z "${JAVA_HOME:-}" ]; then
  if command -v /usr/libexec/java_home >/dev/null 2>&1; then
    JAVA_HOME="$(/usr/libexec/java_home 2>/dev/null || true)"
  fi
  if [ -z "${JAVA_HOME:-}" ]; then
    # Fall back to any locally installed JDK (newest first).
    JAVA_HOME="$(ls -d "${HOME}"/Library/Java/JavaVirtualMachines/*/Contents/Home 2>/dev/null | sort -rV | head -n1 || true)"
  fi
  export JAVA_HOME
fi
if [ -z "${JAVA_HOME:-}" ] && command -v java >/dev/null 2>&1 && command -v realpath >/dev/null 2>&1; then
  JAVA_HOME="$(cd "$(dirname "$(realpath "$(command -v java)")")/.." && pwd)"
  export JAVA_HOME
fi

EXTRA_CMAKE_ARGS=()
# fbjni reads the CMake variable JAVA_HOME, not the environment.
[ -n "${JAVA_HOME:-}" ] && EXTRA_CMAKE_ARGS+=("-DJAVA_HOME=${JAVA_HOME}")
# Configure-time kernel codegen imports torchgen; point CMake at a Python
# that has torch installed, or codegen stalls (an empty torchgen path makes
# file(GLOB_RECURSE) sweep the filesystem).
if [ -n "${PYTHON_EXECUTABLE:-}" ]; then
  EXTRA_CMAKE_ARGS+=("-DPYTHON_EXECUTABLE=${PYTHON_EXECUTABLE}")
fi
# flatc is codegenned against the pinned third-party/flatbuffers source; pass
# a host-built binary to skip the ExternalProject host build entirely (it
# re-runs compiler detection with the system toolchain). Build one with:
#   cmake -S third-party/flatbuffers -B /tmp/flatc-host-build -G Ninja \
#     -DFLATBUFFERS_BUILD_FLATC=ON -DFLATBUFFERS_BUILD_TESTS=OFF && ninja -C /tmp/flatc-host-build
if [ -n "${FLATC_EXECUTABLE:-}" ]; then
  EXTRA_CMAKE_ARGS+=("-DFLATC_EXECUTABLE=${FLATC_EXECUTABLE}")
fi

# --- Configure ------------------------------------------------------------
# Minimal runtime surface needed by the shared Java/Kotlin API:
# Module/DataLoader/Tensor + runner utilities. No backends: portable kernels
# only, so the artifact stays small and backend-free (a backend is a separate
# classifier artifact later).
"${CMAKE}" -S "${REPO_ROOT}/extension/jvm/cmake" -B "${BUILD_DIR}" -G "${GENERATOR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DEXECUTORCH_BUILD_EXTENSION_DATA_LOADER=ON \
  -DEXECUTORCH_BUILD_EXTENSION_MODULE=ON \
  -DEXECUTORCH_BUILD_EXTENSION_NAMED_DATA_MAP=ON \
  -DEXECUTORCH_BUILD_EXTENSION_TENSOR=ON \
  -DEXECUTORCH_BUILD_EXTENSION_RUNNER_UTIL=ON \
  -DEXECUTORCH_BUILD_EXTENSION_FLAT_TENSOR=ON \
  -DEXECUTORCH_BUILD_XNNPACK=OFF \
  -DEXECUTORCH_BUILD_VULKAN=OFF \
  -DEXECUTORCH_BUILD_PYBIND=OFF \
  -DEXECUTORCH_BUILD_KERNELS_LLM=OFF \
  -DEXECUTORCH_BUILD_KERNELS_QUANTIZED=OFF \
  -DBUILD_TESTING=OFF \
  "${EXTRA_CMAKE_ARGS[@]}" \
  2>&1 | tee "${BUILD_DIR}.configure.log"

# --- Build ----------------------------------------------------------------
"${CMAKE}" --build "${BUILD_DIR}" --target executorch_jni -j"$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)" \
  2>&1 | tee "${BUILD_DIR}.build.log"

echo "==> Built:"
find "${BUILD_DIR}" -maxdepth 3 \( -name 'libexecutorch.*' -o -name 'libfbjni.*' -o -name 'executorch.dll' -o -name 'fbjni.dll' \) -print
