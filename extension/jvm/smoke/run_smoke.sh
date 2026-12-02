#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Compiles and runs the desktop JVM smoke test (DesktopSmoke.java) against the
# real shared extension/java sources and the packaged native library.
#
# Prerequisites (run once, in order):
#   extension/jvm/scripts/build_desktop_native.sh
#   extension/jvm/scripts/package_desktop_natives.sh
#
# Usage: extension/jvm/smoke/run_smoke.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
JVM_MODULE="${REPO_ROOT}/extension/jvm/executorch_jvm"
BUILD_DIR="${REPO_ROOT}/cmake-out-desktop-jni"
NATIVES_DIR="${BUILD_DIR}/natives-out"
PTE="${REPO_ROOT}/extension/android/executorch_android/src/androidTest/resources/ModuleAdd.pte"

[ -f "${PTE}" ] || { echo "ModuleAdd.pte not found at ${PTE}" >&2; exit 1; }
[ -d "${NATIVES_DIR}/natives" ] || {
  echo "natives not staged at ${NATIVES_DIR}; run package_desktop_natives.sh first" >&2
  exit 1
}

# --- 1. Compile the JVM module (shared extension/java sources + loader) ---
cd "${REPO_ROOT}"
if ! ./gradlew :extension:jvm:executorch_jvm:classes -q 2>/dev/null; then
  (cd "${REPO_ROOT}/extension/jvm" && ./gradlew :executorch_jvm:classes -q 2>/dev/null) || \
  (cd "${JVM_MODULE}" && ../../gradlew classes -q)
fi

CLASSES=""
for d in \
  "${JVM_MODULE}/build/classes/kotlin/main" \
  "${JVM_MODULE}/build/classes/java/main"; do
  [ -d "$d" ] && CLASSES="${CLASSES:+$CLASSES:}$d"
done
[ -n "${CLASSES}" ] || { echo "module classes not found under ${JVM_MODULE}/build" >&2; exit 1; }

# --- 2. Dependency jars from the Gradle cache ------------------------------
find_jar() { # name prefix, e.g. "nativeloader-0.10.5"
  find "${HOME}/.gradle/caches" -name "$1.jar" -not -name '*sources*' -not -name '*javadoc*' 2>/dev/null | head -n1
}
JARS=""
for pat in "nativeloader-*.jar" "fbjni-java-only-*.jar" "kotlin-stdlib-2*.jar" "kotlin-stdlib-jdk8-*.jar" "annotations-13.0.jar" "annotations-2*.jar"; do
  j="$(find "${HOME}/.gradle/caches" -name "${pat}" -not -name '*sources*' -not -name '*javadoc*' 2>/dev/null | head -n1 || true)"
  [ -n "${j}" ] && JARS="${JARS:+$JARS:}${j}"
done
[ -n "${JARS}" ] || { echo "dependency jars not found in ~/.gradle/caches" >&2; exit 1; }

CP="${CLASSES}:${NATIVES_DIR}:${JARS}"

# --- 3. Compile and run the smoke test -------------------------------------
JAVAC="${JAVA_HOME:+$JAVA_HOME/bin/}javac"
JAVA="${JAVA_HOME:+$JAVA_HOME/bin/}java"
OUT="${BUILD_DIR}/smoke-classes"
mkdir -p "${OUT}"
"${JAVAC}" -cp "${CP}" -d "${OUT}" "${SCRIPT_DIR}/DesktopSmoke.java"
"${JAVA}" -cp "${OUT}:${CP}" DesktopSmoke "${PTE}"
