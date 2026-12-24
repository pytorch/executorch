#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Runs DesktopSmoke against the built API jar, a jar of the staged native
# libraries, and the runtime classpath declared by the Gradle module.
#
# Prerequisites (run once, in order):
#   extension/jvm/scripts/build_desktop_native.sh [build-dir]
#   extension/jvm/scripts/package_desktop_natives.sh [build-dir]
#
# Usage: extension/jvm/smoke/run_smoke.sh [build-dir]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
JVM_ROOT="${REPO_ROOT}/extension/jvm"
JVM_MODULE="${JVM_ROOT}/executorch_jvm"
BUILD_DIR="${1:-${REPO_ROOT}/cmake-out-desktop-jni}"
mkdir -p "${BUILD_DIR}"
BUILD_DIR="$(cd "${BUILD_DIR}" && pwd)"
NATIVES_DIR="${BUILD_DIR}/natives-out"
PTE_DIR="${BUILD_DIR}/smoke-resources"
PTE="${PTE_DIR}/ModuleAdd.pte"
PYTHON_EXECUTABLE="${PYTHON_EXECUTABLE:-python3}"
SMOKE_TIMEOUT_SECONDS="${SMOKE_TIMEOUT_SECONDS:-120}"

if [ -z "${JAVA_HOME:-}" ] && command -v /usr/libexec/java_home >/dev/null 2>&1; then
  JAVA_HOME="$(/usr/libexec/java_home)"
  export JAVA_HOME
fi
JAVAC="${JAVA_HOME:+$JAVA_HOME/bin/}javac"
JAVA="${JAVA_HOME:+$JAVA_HOME/bin/}java"
JAR="${JAVA_HOME:+$JAVA_HOME/bin/}jar"

[ -d "${NATIVES_DIR}/natives" ] || {
  echo "natives not staged at ${NATIVES_DIR}; run package_desktop_natives.sh first" >&2
  exit 1
}

# Generate the same ModuleAdd model used by the Android smoke tests instead of
# checking a binary model into the repository.
mkdir -p "${PTE_DIR}"
(cd "${REPO_ROOT}" && "${PYTHON_EXECUTABLE}" -m test.models.export_program \
  --modules ModuleAdd --outdir "${PTE_DIR}")
[ -f "${PTE}" ] || { echo "ModuleAdd.pte was not generated at ${PTE}" >&2; exit 1; }

# Build the real artifacts and export the dependencies a consumer would get.
(cd "${JVM_ROOT}" && ./gradlew :executorch_jvm:jar :executorch_jvm:exportRuntimeClasspath -q)

JVM_JAR="${JVM_MODULE}/build/libs/executorch_jvm.jar"
RUNTIME_CP_FILE="${JVM_MODULE}/build/runtime-classpath.txt"
NATIVE_JAR="${BUILD_DIR}/executorch-jvm-natives-smoke.jar"
[ -f "${JVM_JAR}" ] || { echo "API jar not found at ${JVM_JAR}" >&2; exit 1; }
[ -f "${RUNTIME_CP_FILE}" ] || { echo "runtime classpath not exported" >&2; exit 1; }
(cd "${NATIVES_DIR}" && "${JAR}" cf "${NATIVE_JAR}" natives)

CP="${JVM_JAR}:${NATIVE_JAR}:$(cat "${RUNTIME_CP_FILE}")"
OUT="${BUILD_DIR}/smoke-classes"
LOG="${BUILD_DIR}/smoke-output.log"
READ_LOG_LOG="${BUILD_DIR}/smoke-read-log-output.log"
mkdir -p "${OUT}"
"${JAVAC}" --release 17 -cp "${CP}" -d "${OUT}" "${SCRIPT_DIR}/DesktopSmoke.java"

run_java_with_timeout() {
  local log="$1"
  local smoke_arg="$2"
  shift 2
  (cd "${OUT}" && exec env "$@" "${JAVA}" -cp "${OUT}:${CP}" DesktopSmoke "${smoke_arg}") >"${log}" 2>&1 &
  local java_pid=$!
  (
    sleep "${SMOKE_TIMEOUT_SECONDS}"
    echo "ERROR: desktop smoke exceeded ${SMOKE_TIMEOUT_SECONDS} seconds" >>"${log}"
    kill -TERM "${java_pid}" 2>/dev/null || true
  ) >/dev/null 2>&1 &
  local watchdog_pid=$!
  set +e
  wait "${java_pid}"
  local status=$?
  set -e
  kill "${watchdog_pid}" 2>/dev/null || true
  wait "${watchdog_pid}" 2>/dev/null || true
  if [ "${status}" -ne 0 ]; then
    cat "${log}"
    exit "${status}"
  fi
}

case "$(uname -s)" in
  Darwin)
    run_java_with_timeout "${LOG}" "${PTE}" DYLD_PRINT_LIBRARIES=1
    run_java_with_timeout "${READ_LOG_LOG}" --read-log DYLD_PRINT_LIBRARIES=1
    LIBRARIES=(libfbjni.dylib libexecutorch.dylib)
    ;;
  Linux)
    run_java_with_timeout "${LOG}" "${PTE}" LD_DEBUG=files
    run_java_with_timeout "${READ_LOG_LOG}" --read-log LD_DEBUG=files
    LIBRARIES=(libfbjni.so libexecutorch.so)
    ;;
  *)
    echo "Unsupported smoke-test host: $(uname -s)" >&2
    exit 1
    ;;
esac

for library in "${LIBRARIES[@]}"; do
  if ! grep -E "executorch-jvm-[0-9]+-[^/]*/${library}" "${LOG}" >/dev/null; then
    echo "ERROR: ${library} was not loaded from the staged artifact extraction directory" >&2
    cat "${LOG}"
    exit 1
  fi
done
if grep -F "${BUILD_DIR}" "${LOG}" | grep -E 'lib(fbjni|executorch)\.(dylib|so)' >/dev/null; then
  echo "ERROR: a native library was loaded from the CMake build tree" >&2
  cat "${LOG}"
  exit 1
fi

grep '^SMOKE OK:' "${LOG}"
grep '^SMOKE OK:' "${READ_LOG_LOG}"
echo "Native load proof:"
grep -E 'executorch-jvm-[0-9]+-[^/]*/lib(fbjni|executorch)\.(dylib|so)' "${LOG}"
