#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Packages the desktop JNI build into the classifier layout that
# DesktopNativeLoader expects: natives/<classifier>/<library> plus a
# sha256 sidecar per library. The output directory can be dropped onto the
# JVM classpath (or jarred as executorch-jvm-native-<classifier>) as-is.
#
# Usage: extension/jvm/scripts/package_desktop_natives.sh [build-dir] [out-dir]
# Defaults: build-dir=cmake-out-desktop-jni, out-dir=cmake-out-desktop-jni/natives-out

set -euo pipefail

# otool/install_name_tool are /usr/bin shims gated by the Xcode license when
# xcode-select points at Xcode.app; the CLT copies are not.
if [ "$(uname -s)" = "Darwin" ] && [ -d /Library/Developer/CommandLineTools/usr/bin ]; then
  export PATH="/Library/Developer/CommandLineTools/usr/bin:${PATH}"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
BUILD_DIR="${1:-${REPO_ROOT}/cmake-out-desktop-jni}"
OUT_DIR="${2:-${BUILD_DIR}/natives-out}"

# --- Classifier (mirrors DesktopNativeLoader.classifier()) ---------------
OS="$(uname -s)"
ARCH="$(uname -m)"
case "${OS}" in
  Linux) OS_PART=linux ;;
  Darwin) OS_PART=macos ;;
  MINGW*|MSYS*|CYGWIN*) OS_PART=windows ;;
  *) echo "Unsupported OS: ${OS}" >&2; exit 1 ;;
esac
case "${ARCH}" in
  x86_64|amd64) ARCH_PART=x86_64 ;;
  arm64|aarch64) ARCH_PART=aarch64 ;;
  *) echo "Unsupported arch: ${ARCH}" >&2; exit 1 ;;
esac
CLASSIFIER="${OS_PART}-${ARCH_PART}"

case "${OS_PART}" in
  macos) LIBEXEC="libexecutorch.dylib"; LIBFBJNI="libfbjni.dylib" ;;
  windows) LIBEXEC="executorch.dll"; LIBFBJNI="fbjni.dll" ;;
  *) LIBEXEC="libexecutorch.so"; LIBFBJNI="libfbjni.so" ;;
esac

DEST="${OUT_DIR}/natives/${CLASSIFIER}"
mkdir -p "${DEST}"

copy_lib() {
  local name="$1"
  local src
  src="$(find "${BUILD_DIR}" -path "${OUT_DIR}" -prune -o -name "${name}" -not -path '*/CMakeFiles/*' -print | head -n1)"
  if [ -z "${src}" ]; then
    echo "ERROR: ${name} not found under ${BUILD_DIR}; run build_desktop_native.sh first" >&2
    exit 1
  fi
  cp "${src}" "${DEST}/${name}"
  (cd "${DEST}" && shasum -a 256 "${name}" | awk '{print $1}' > "${name}.sha256")
  echo "packaged ${name} <- ${src}"
}

copy_lib "${LIBEXEC}"
copy_lib "${LIBFBJNI}"

# On macOS make libexecutorch find libfbjni next to itself wherever the
# loader extracted them (both live in the same per-process temp dir).
if [ "${OS_PART}" = "macos" ]; then
  FBJNI_ID="$(otool -D "${DEST}/${LIBFBJNI}" | tail -n1)"
  if [ "${FBJNI_ID}" != "@rpath/${LIBFBJNI}" ]; then
    install_name_tool -id "@rpath/${LIBFBJNI}" "${DEST}/${LIBFBJNI}"
  fi
  DEP="$(otool -L "${DEST}/${LIBEXEC}" | awk '/libfbjni/{print $1; exit}')"
  if [ -n "${DEP}" ] && [ "${DEP}" != "@rpath/${LIBFBJNI}" ]; then
    install_name_tool -change "${DEP}" "@rpath/${LIBFBJNI}" "${DEST}/${LIBEXEC}"
  fi
  # Refresh sidecar after install_name_tool rewrote the binary.
  (cd "${DEST}" && shasum -a 256 "${LIBFBJNI}" | awk '{print $1}' > "${LIBFBJNI}.sha256")
  (cd "${DEST}" && shasum -a 256 "${LIBEXEC}" | awk '{print $1}' > "${LIBEXEC}.sha256")
fi

echo "==> natives staged at ${DEST}"
ls -l "${DEST}"
