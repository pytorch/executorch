#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Regression tests for with_device.sh that need no phone. A fake `adb` runs the
# device scripts with the host shell against a fake /data/local/tmp, inside a
# private PID namespace when available so that host processes stay out of the
# wrapper's process scans.
#
# Usage: test_with_device.sh [test-name...]
# WITH_DEVICE overrides the wrapper under test.

set -uo pipefail

script_dir="$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)"
self="$script_dir/$(basename -- "$0")"
WITH_DEVICE=${WITH_DEVICE:-$script_dir/with_device.sh}

if [ -z "${WD_TEST_IN_NS:-}" ]; then
  if unshare -rpf --mount-proc true 2>/dev/null; then
    # unshare leaves SIGTERM ignored in the namespace, which children inherit.
    WD_TEST_IN_NS=1 exec unshare -rpf --mount-proc env --default-signal=TERM,INT,QUIT \
      "$BASH" "$self" "$@"
  fi
  echo "note: no private PID namespace; running against host /proc" >&2
fi

tmp_root="$(mktemp -d /tmp/etvk-with-device-test.XXXXXX)"
cleanup() {
  [ -n "${ticker:-}" ] && kill "$ticker" 2>/dev/null
  case "$tmp_root" in
    /tmp/etvk-with-device-test.*) rm -rf -- "$tmp_root" ;;
  esac
}
trap cleanup EXIT

SERIAL=FAKE0001
FAKE_ROOT="$tmp_root/dev"
FAKE_DEVBIN="$tmp_root/devbin"
# The fake device's /data/local/tmp. Its path must not contain
# "/data/local/tm", which the fake adb rewrites.
DLT="$FAKE_ROOT/dlt/tmp"
L="$DLT/device_access.lock"
G="$DLT/device_access.log"
LEDGER="$tmp_root/ledger.jsonl"
ERR="$tmp_root/stderr.log"
mkdir -p "$tmp_root/bin" "$FAKE_DEVBIN" "$DLT"
export FAKE_ROOT FAKE_DEVBIN
export PATH="$tmp_root/bin:$PATH"
export WITH_DEVICE_INTERVAL_S=1 DEVICE_LEDGER="$LEDGER"

# Fake `adb -s <serial> shell <script>`. The wrapper passes each call's reason
# in WITH_DEVICE_REASON. Each device call runs in its own session, as device
# processes are not in the host's process groups.
cat >"$tmp_root/bin/adb" <<'EOF'
#!/usr/bin/env bash
set -u
if [ "${1:-}" != -s ] || [ "${3:-}" != shell ]; then
  echo "fake adb: unsupported: $*" >&2
  exit 2
fi
shift 3
reason=${WITH_DEVICE_REASON:-}
printf '%s\n' "$reason" >>"$FAKE_ROOT/calls.log"
if [ -n "${FAKE_TIMEOUT_REASON:-}" ] && [[ $reason == "$FAKE_TIMEOUT_REASON"* ]] &&
  mkdir "$FAKE_ROOT/timed_out" 2>/dev/null; then
  exit 124
fi
script="$*"
script=${script//\/data\/local\/tm/$FAKE_ROOT\/dlt\/tm}
script=${script//\/proc\/stat/$FAKE_ROOT\/proc_stat}
script=${script//\/proc\/loadavg/$FAKE_ROOT\/proc_loadavg}
PATH="$FAKE_DEVBIN:$PATH" exec setsid -w sh -c "$script"
EOF

cat >"$FAKE_DEVBIN/dumpsys" <<'EOF'
#!/usr/bin/env bash
if [ "${1:-}" = thermalservice ]; then
  printf 'IsStatusOverride: false\nThermal Status: %s\nCached temperatures:\n' "${FAKE_THERMAL:-0}"
fi
EOF

# Appends the row in $FAKE_ROOT/hog_row, if any, to `ps -A` output.
cat >"$FAKE_DEVBIN/ps" <<EOF
#!/usr/bin/env bash
$(command -v ps) "\$@"
rc=\$?
case " \$* " in *" -A "*) [ -f "\$FAKE_ROOT/hog_row" ] && cat "\$FAKE_ROOT/hog_row" ;; esac
exit \$rc
EOF

# With \$FAKE_ROOT/tr_hang present, hangs reading a /proc cmdline like the
# toybox tr bug, as a process that a timeout can kill.
cat >"$FAKE_DEVBIN/tr" <<EOF
#!/usr/bin/env bash
if [ -e "\$FAKE_ROOT/tr_hang" ] && [ "\${1:-}" = '\\0' ] && [ "\${2:-}" = ' ' ] &&
  [[ \$(readlink /proc/self/fd/0) == /proc/[0-9]*/cmdline ]]; then
  exec sleep 987
fi
exec $(command -v tr) "\$@"
EOF
chmod +x "$tmp_root/bin/adb" "$FAKE_DEVBIN"/*

# The fake device's CPU counters advance with $FAKE_ROOT/busy_pct percent busy
# (default 5), so its busy reading is exact.
echo "0.42 0.40 0.38 1/100 1234" >"$FAKE_ROOT/proc_loadavg"
(
  u=0 i=0
  while :; do
    b=$(cat "$FAKE_ROOT/busy_pct" 2>/dev/null || echo 5)
    u=$((u + b)) i=$((i + 100 - b))
    printf 'cpu  %d 0 0 %d 0 0 0 0 0 0\n' "$u" "$i" >"$FAKE_ROOT/proc_stat.tmp"
    mv "$FAKE_ROOT/proc_stat.tmp" "$FAKE_ROOT/proc_stat"
    sleep 0.1
  done
) &
ticker=$!

fail() {
  echo "  $1" >&2
  echo "  --- stderr ---" >&2
  sed 's/^/  | /' "$ERR" >&2 2>/dev/null
  echo "  --- ledger events ---" >&2
  events >&2
  exit 1
}

reset_device() {
  pkill -9 -f "$DLT/stray" 2>/dev/null
  rm -rf "${DLT:?}" "$FAKE_ROOT/calls.log" "$FAKE_ROOT/hog_row" "$FAKE_ROOT/busy_pct" \
    "$FAKE_ROOT/tr_hang" "$FAKE_ROOT/timed_out" "$LEDGER" "$ERR" "$tmp_root"/out.*
  mkdir -p "$DLT"
  unset FAKE_THERMAL FAKE_TIMEOUT_REASON DEVICE_HEALTH_STRICT DEVICE_PAUSE_FILE WAIT_MAX_S
}

# wd <task> -- <command...>: runs the wrapper; stderr goes to $ERR.
wd() {
  local task=$1
  shift 2
  timeout 90 "$WITH_DEVICE" "$SERIAL" "$task" -- "$@" 2>>"$ERR"
}

# Prints "event | task | detail" for each line of the ledger, or of log $1.
events() {
  python3 -I -c 'import json, sys
for line in open(sys.argv[1]):
    o = json.loads(line)
    print(o.get("event"), "|", o.get("task"), "|", o.get("detail"))' "${1:-$LEDGER}" 2>/dev/null
}

event_seq() { events | cut -d' ' -f1 | paste -sd' ' -; }

wait_for() {
  local i
  for i in $(seq 1 "${2:-100}"); do
    eval "$1" && return 0
    sleep 0.1
  done
  return 1
}

start_stray() {
  mkdir -p "$DLT/stray"
  cp "$(command -v sleep)" "$DLT/stray/sleep"
  setsid "$DLT/stray/sleep" 120 &
  disown
}

test_acquire_run_release() {
  wd basic -- sh -c 'test -d "$1" && echo "$DEVICE_HEALTH" >"$2"' _ "$L" "$tmp_root/out.health"
  local rc=$?
  [ "$rc" -eq 0 ] || fail "rc=$rc, want 0"
  [ ! -e "$L" ] || fail "lock not released"
  [ "$(event_seq)" = "acquire health release" ] || fail "events: $(event_seq)"
  grep -qx 'ok; load1=0.42 busy_pct=5 thermal_status=0' "$tmp_root/out.health" ||
    fail "DEVICE_HEALTH: $(cat "$tmp_root/out.health")"
}

test_exit_code_propagates() {
  wd exitcode -- sh -c 'exit 7'
  local rc=$?
  [ "$rc" -eq 7 ] || fail "rc=$rc, want 7"
  [ ! -e "$L" ] || fail "lock not released"
}

test_pause_file() {
  : >"$tmp_root/pause"
  DEVICE_PAUSE_FILE="$tmp_root/pause" wd paused -- touch "$tmp_root/out.ran"
  local rc=$?
  [ "$rc" -eq 75 ] || fail "rc=$rc, want 75"
  [ ! -e "$tmp_root/out.ran" ] || fail "command ran while paused"
}

test_queue_is_fifo() {
  wd holder-a -- sleep 3 &
  local a=$!
  wait_for '[ -e "$L/owner.json" ]' || fail "holder-a never acquired"
  wd waiter-b -- true
  local rb=$?
  wait "$a"
  local ra=$?
  if [ "$ra" -ne 0 ] || [ "$rb" -ne 0 ]; then fail "rc a=$ra b=$rb"; fi
  # The device log is authoritative; the ledger mirrors it per call.
  local seq
  seq=$(events "$G" | grep -E '^(acquire|release|wait) ' | cut -d' ' -f1,3 | paste -sd' ' -)
  [ "$seq" = "acquire holder-a wait waiter-b release holder-a acquire waiter-b release waiter-b" ] ||
    fail "order: $seq"
}

# A heartbeat that misread its own parent released the lock after one interval.
test_heartbeat_keeps_lock() {
  wd long-hold -- sh -c 'sleep 4; grep -q "\"token\": *\"$DEVICE_LOCK_TOKEN\"" "$1/owner.json"' _ "$L"
  local rc=$?
  [ "$rc" -eq 0 ] || fail "lock lost during the hold (rc=$rc)"
  ! grep -q 'died; releasing' "$ERR" || fail "heartbeat released a live wrapper"
  [ "$(grep -c '^Heartbeat' "$FAKE_ROOT/calls.log")" -ge 2 ] || fail "fewer than 2 heartbeats"
}

test_sigkilled_wrapper_is_released() {
  "$WITH_DEVICE" "$SERIAL" killed -- sleep 60 2>>"$ERR" &
  local w=$!
  disown
  wait_for '[ -e "$L/owner.json" ]' || fail "never acquired"
  sleep 0.5
  kill -9 "$w"
  wait_for '[ ! -e "$L" ]' 100 || fail "lock not released after SIGKILL"
  grep -q 'died; releasing on its behalf' "$ERR" || fail "no release on behalf"
  wait_for '! pgrep -fx "sleep 60" >/dev/null' 50 || fail "command survived"
}

test_contamination_detected() {
  start_stray
  local stray=$!
  wd contam -- sleep 3
  kill -9 "$stray" 2>/dev/null
  grep -q "WARNING contamination on $SERIAL: pid=$stray tag=untagged" "$ERR" || fail "no warning"
  events | grep -q "^contamination | contam | pid=$stray tag=untagged" || fail "no contamination event"
  events | grep -Eq '^release .*contamination_sightings=[1-9]' || fail "no sightings on release"
}

# Toybox tr could spin forever reading the cmdline of a process that exits
# mid-read, which stalled the heartbeat and left the tr running on the device.
test_bounded_cmdline_read() {
  start_stray
  local stray=$!
  : >"$FAKE_ROOT/tr_hang"
  wd tr-hang -- sleep 12
  local rc=$?
  kill -9 "$stray" 2>/dev/null
  [ "$rc" -eq 0 ] || fail "rc=$rc"
  [ "$(grep -c '^Heartbeat' "$FAKE_ROOT/calls.log")" -ge 2 ] || fail "heartbeat stalled on a hung cmdline read"
  wait_for '! pgrep -fx "sleep 987" >/dev/null' 50 || fail "hung tr left running"
}

test_hot_phone_flagged() {
  FAKE_THERMAL=3 wd hot -- sh -c 'echo "$DEVICE_HEALTH" >"$1"' _ "$tmp_root/out.health"
  local rc=$?
  [ "$rc" -eq 0 ] || fail "rc=$rc, want 0"
  grep -q '^flagged: hot thermal_status=3; ' "$tmp_root/out.health" ||
    fail "DEVICE_HEALTH: $(cat "$tmp_root/out.health")"
  grep -q "WARNING $SERIAL health flagged: hot thermal_status=3" "$ERR" || fail "no warning"
  events | grep -q '^health | hot | flagged: hot thermal_status=3' || fail "no health event"
}

test_strict_refuses_flagged_phone() {
  FAKE_THERMAL=2 DEVICE_HEALTH_STRICT=1 wd strict -- touch "$tmp_root/out.ran"
  local rc=$?
  [ "$rc" -eq 75 ] || fail "rc=$rc, want 75"
  [ ! -e "$tmp_root/out.ran" ] || fail "command ran on a flagged phone"
  [ ! -e "$L" ] || fail "lock not released"
  [ "$(event_seq)" = "acquire health release" ] || fail "events: $(event_seq)"
}

test_busy_phone_flagged() {
  echo 60 >"$FAKE_ROOT/busy_pct"
  wd busy -- sh -c 'echo "$DEVICE_HEALTH" >"$1"' _ "$tmp_root/out.health"
  grep -qx 'flagged: busy busy_pct=60; load1=0.42 busy_pct=60 thermal_status=0' "$tmp_root/out.health" ||
    fail "DEVICE_HEALTH: $(cat "$tmp_root/out.health")"
}

test_hog_flagged_once() {
  echo " 999999     1 99.0       05:00 tr \\0  " >"$FAKE_ROOT/hog_row"
  wd hog -- sleep 3
  [ "$(events | grep -c 'hog pid=999999 ppid=1 pcpu=99.0 elapsed=05:00 tag=untagged')" -eq 1 ] ||
    fail "want exactly one hog finding"
  events | grep -q '^health | hog | flagged: hog pid=999999' || fail "acquire did not flag the hog"
}

test_hog_found_by_heartbeat() {
  wd late-hog -- sh -c 'sleep 1.5; echo " 999998 1 87.5 1:02:03 spinner --forever" >"$1"; sleep 4' \
    _ "$FAKE_ROOT/hog_row"
  local health
  health=$(events | grep '^health ')
  [ "$(grep -c . <<<"$health")" -eq 2 ] || fail "want 2 health events, got: $health"
  head -n 1 <<<"$health" | grep -q '| ok; ' || fail "acquire not ok"
  tail -n 1 <<<"$health" | grep -q 'flagged: hog pid=999998 ppid=1 pcpu=87.5 elapsed=1:02:03 tag=untagged cmd=spinner --forever' ||
    fail "heartbeat did not flag the hog"
}

test_young_or_light_processes_not_hogs() {
  printf '%s\n' " 999997 1 99.0 00:10 young" " 999996 1 12.0 3-00:00:00 light" >"$FAKE_ROOT/hog_row"
  wd no-hog -- sh -c 'echo "$DEVICE_HEALTH" >"$1"' _ "$tmp_root/out.health"
  grep -q '^ok; ' "$tmp_root/out.health" || fail "DEVICE_HEALTH: $(cat "$tmp_root/out.health")"
}

test_release_logs_killed_orphans() {
  wd orphan -- sh -c 'adb -s X shell "DEVICE_LOCK_TOKEN=$DEVICE_LOCK_TOKEN sleep 301 &"'
  local rc=$?
  [ "$rc" -eq 0 ] || fail "rc=$rc"
  events | grep -Eq '^kill \| orphan \| release of token=orphan-[0-9a-f]+: [0-9]+ [0-9]+ [0-9.]+ [0-9:]+ sleep 301' ||
    fail "no kill event with the orphan's row"
  grep -q 'killed on FAKE0001: .*sleep 301' "$ERR" || fail "no kill report on stderr"
  wait_for '! pgrep -fx "sleep 301" >/dev/null' 50 || fail "orphan survived release"
}

test_stale_break_logs_killed_orphans() {
  mkdir -p "$L"
  echo '{"proto": 2, "token": "deadtok", "owner": "ghost", "host": "h", "pid": 1, "task": "ghost", "acquired_epoch": 1}' >"$L/owner.json"
  touch -d '-700 seconds' "$L/owner.json" "$L"
  DEVICE_LOCK_TOKEN=deadtok setsid sleep 302 &
  wd breaker -- true
  local rc=$?
  [ "$rc" -eq 0 ] || fail "rc=$rc"
  grep -q 'broke stale lock' "$ERR" || fail "stale lock not broken"
  events | grep -Eq '^kill \| breaker \| stale-lock break of token=deadtok: [0-9]+ [0-9]+ [0-9.]+ [0-9:]+ sleep 302' ||
    fail "no kill event with the stale holder's orphan"
  wait_for '! pgrep -fx "sleep 302" >/dev/null' 50 || fail "stale holder's orphan survived"
}

test_timed_out_call_dumps_processes() {
  FAKE_TIMEOUT_REASON="Heartbeat device lock" wd dump -- sleep 3
  local rc=$?
  [ "$rc" -eq 0 ] || fail "rc=$rc"
  grep -q 'device call timed out (Heartbeat device lock' "$ERR" || fail "no timeout warning"
  events | grep -Eq '^dump \| dump \| after timed-out call \(Heartbeat device lock and scan for foreign workloads\): [0-9]+ [0-9]+ ' ||
    fail "no dump event with process rows"
  [ ! -e "$L" ] || fail "lock not released"
}

test_wait_timeout() {
  mkdir -p "$L"
  echo '{"proto": 2, "token": "livetok", "owner": "other", "host": "h", "pid": 1, "task": "other"}' >"$L/owner.json"
  WAIT_MAX_S=2 wd impatient -- touch "$tmp_root/out.ran"
  local rc=$?
  [ "$rc" -eq 75 ] || fail "rc=$rc, want 75"
  [ ! -e "$tmp_root/out.ran" ] || fail "command ran without the lock"
  grep -q '"token": "livetok"' "$L/owner.json" || fail "foreign lock disturbed"
  [ -z "$(ls "$DLT/device_access.queue")" ] || fail "ticket left in queue"
}

tests=("$@")
if [ ${#tests[@]} -eq 0 ]; then
  mapfile -t tests < <(declare -F | awk '{print $3}' | grep '^test_' | sed 's/^test_//')
fi
passed=0 failed=0
for t in "${tests[@]}"; do
  reset_device
  if (set +e; "test_$t"); then
    echo "PASS $t"
    passed=$((passed + 1))
  else
    echo "FAIL $t"
    failed=$((failed + 1))
  fi
done
echo "passed=$passed failed=$failed"
[ "$failed" -eq 0 ]
