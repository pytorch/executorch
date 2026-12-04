#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Runs a command while holding a shared lock on an Android device, so that
# several sessions or agents can share one phone without perturbing each
# other's measurements. All protocol state lives on the device under
# /data/local/tmp, so sessions on every host see the same lock,
# first-come-first-served queue, and event log. Device commands use
# `adb -s <serial>`; set ADB_SERVER_SOCKET or PATH to route adb elsewhere.
#
# Usage: with_device.sh <serial> <task> -- <command...>
#
# The command receives:
#   DEVICE_LOCK_TOKEN           Every adb shell command run under the hold must
#                               carry it: adb shell "DEVICE_LOCK_TOKEN=$DEVICE_LOCK_TOKEN ..."
#   DEVICE_HOLD_DEADLINE_EPOCH  Acquire time + 30 min, device clock. Multi-chunk
#                               commands exit between chunks once it has passed
#                               and the queue is non-empty.
#   DEVICE_HEALTH               "ok; <stats>" or "flagged: <findings>; <stats>"
#                               from the health check at acquire.
# Before changing a global device setting, append its undo command to
# /data/local/tmp/device_access.lock/restore.sh. Release runs it in reverse
# line order.
#
# Health: at acquire the wrapper checks the idle phone (CPU busy over 1 s,
# Android thermal status, foreign CPU hogs), and at each heartbeat it checks
# for foreign CPU hogs. Findings are warned on stderr and logged as "health"
# events. Processes killed by release or a stale-lock break, and the device's
# processes after a timed-out device call, are logged as "kill" and "dump"
# events, so strays are attributable.
#
# Optional host-side hooks:
#   DEVICE_PAUSE_FILE     If this file exists, exit 75 instead of acquiring.
#   DEVICE_LEDGER         Local JSONL file mirroring the device log events.
#   WAIT_MAX_S            Give up waiting after this many seconds (default 3 h).
#   DEVICE_HEALTH_STRICT  If 1, release and exit 75 when the acquire health
#                         check flags the phone instead of running the command.
#
# Exit codes: 64 usage; 75 paused, wait timeout, lock lost during the hold, or
# a flagged phone under DEVICE_HEALTH_STRICT=1; otherwise the command's exit
# code.
set -uo pipefail

# WITH_DEVICE_INTERVAL_S is a test hook.
INTERVAL_S=${WITH_DEVICE_INTERVAL_S:-30}
STALE_S=600
HOLD_CAP_S=1800
WAIT_MAX_S=${WAIT_MAX_S:-10800}
# Health thresholds. Busy and hot apply only to the idle phone at acquire.
# Toybox ps reports %CPU averaged over a process's lifetime, so a stray that
# has spun since it started reads near 100 while long-lived services read low.
BUSY_MAX_PCT=25
HOT_STATUS=2
HOG_PCPU=50
HOG_MIN_AGE_S=60

if [ $# -lt 4 ] || [ "$3" != "--" ]; then
  echo "usage: $0 <serial> <task> -- <command...>" >&2
  exit 64
fi
serial=$1 task=$2
shift 3

owner=${DEVICE_OWNER:-${CLAUDE_CODE_SESSION_ID:-$USER}}
host=$(hostname -f 2>/dev/null || hostname)
slug=$(printf %s "$task" | tr 'A-Z' 'a-z' | tr -cs 'a-z0-9' - | cut -c1-24 | sed 's/^-*//; s/-*$//')
token=${slug:-task}-$(python3 -I -c 'import uuid; print(uuid.uuid4().hex)')
state=$(mktemp -d)

# Shared prelude of every device script. Protocol scripts are recognized, and
# skipped by process scans, because their command lines name device_access.
DEV_LIB='
L=/data/local/tmp/device_access.lock
Q=/data/local/tmp/device_access.queue
S=/data/local/tmp/device_access.stale
G=/data/local/tmp/device_access.log
LEGACY=/data/local/tmp/etvk_device_access.lock
now=$(date +%s)
log() {
  [ "$(stat -c %s $G 2>/dev/null || echo 0)" -gt 1048576 ] && mv $G $G.1
  l="{\"epoch\": $(date +%s), $1"
  echo "$l" >> $G && echo "LOG $l"
}
# Toybox tr can spin forever reading the cmdline of a process that exits
# mid-read, so bound it.
cmdline() { timeout -k 1 2 tr "\0" " " < /proc/$1/cmdline 2>/dev/null; }
# A shell running "DEVICE_LOCK_TOKEN=... cmd" carries the tag only in its
# command line; cmd and its descendants carry it in their environment.
tagged() {
  for p in $( { grep -lzx "DEVICE_LOCK_TOKEN=$1" /proc/[0-9]*/environ
                grep -l "DEVICE_LOCK_TOKE[N]=$1" /proc/[0-9]*/cmdline; } 2>/dev/null |
              cut -d/ -f3 | sort -u); do
    case $(cmdline $p) in *device_access*) ;; *) echo $p ;; esac
  done
}
# Prints "PS pid ppid %cpu elapsed args" for each pid.
psrows() {
  for x; do
    r=$(ps -o pid,ppid,pcpu,etime,args -p $x 2>/dev/null | sed 1d | cut -c1-300)
    [ -n "$r" ] && echo "PS $r"
  done
}
kill_tagged() {
  p=$(tagged $1)
  [ -n "$p" ] || return 0
  psrows $p
  kill $p 2>/dev/null
  sleep 1
  p=$(tagged $1)
  [ -n "$p" ] && kill -9 $p 2>/dev/null
  echo "KILLED $1"
}
restore() { [ -f $1/restore.sh ] && tac $1/restore.sh | sh; }
owns() { grep -q "\"token\": *\"$1\"" $L/owner.json 2>/dev/null; }
# Prints the top CPU users that belong neither to the hold of token $1 nor to
# the protocol: "HOG pid ppid %cpu elapsed tag args".
hogs() {
  ps -A -o pid,ppid,pcpu,etime,args 2>/dev/null | sed 1d | sort -k3,3 -rn | head -n 8 |
  while read -r pid ppid pcpu etime args; do
    case $args in *device_access*|*"DEVICE_LOCK_TOKEN=$1"*) continue ;; esac
    grep -qzx "DEVICE_LOCK_TOKEN=$1" /proc/$pid/environ 2>/dev/null && continue
    t=$(grep -az "^DEVICE_LOCK_TOKEN=" /proc/$pid/environ 2>/dev/null | tr "\0" "\n" | head -n 1)
    t=${t#DEVICE_LOCK_TOKEN=}
    echo "HOG $pid $ppid $pcpu $etime ${t:-untagged} $(printf "%s" "$args" | cut -c1-200)"
  done
}
# Prints the idle-phone health of the hold of token $1: LOAD (1-min load
# average), BUSY (percent of CPU time busy over 1 s), THERMAL (Android thermal
# status), and HOG lines.
health() {
  h=$1
  echo "LOAD $(cut -d " " -f 1 /proc/loadavg)"
  set -- $(head -n 1 /proc/stat)
  shift
  a=0; for v; do a=$((a + v)); done; ai=$(($4 + $5))
  sleep 1
  set -- $(head -n 1 /proc/stat)
  shift
  b=0; for v; do b=$((b + v)); done; bi=$(($4 + $5))
  [ $((b - a)) -gt 0 ] && echo "BUSY $((100 - 100 * (bi - ai) / (b - a)))"
  echo "THERMAL $(dumpsys thermalservice 2>/dev/null | sed -n "s/^Thermal Status: *//p" | head -n 1)"
  hogs $h
}
'

# Refreshes (or creates) this waiter's ticket, drops stale tickets, reports
# each held lock, and takes the lock when this ticket is the oldest.
STEP='
if [ -n "$ticket" ] && [ -f $Q/$ticket ]; then
  touch $Q/$ticket
else
  mkdir -p $Q
  ticket=$(date +%s%3N)-$tok
  : > $Q/$ticket && echo "TICKET $ticket"
fi
for t in $Q/*; do
  [ -f "$t" ] && [ $((now - $(stat -c %Y "$t"))) -gt 600 ] && rm -f "$t"
done
echo "NOW $now"
for d in $L $LEGACY; do
  m=$(stat -c %Y $d/owner.json 2>/dev/null || stat -c %Y $d 2>/dev/null) || continue
  echo "HELD $d $((now - m)) $(tr -d "\n" < $d/owner.json 2>/dev/null)"
done
if [ "$(ls $Q | head -n 1)" = "$ticket" ] && [ ! -d $LEGACY ] && mkdir $L 2>/dev/null; then
  echo "$owner, \"acquired_epoch\": $now}" > $L/owner.json
  : > $L/restore.sh
  rm -f $Q/$ticket
  echo "ACQUIRED $now"
  log "$body"
else
  echo "POSITION $(ls $Q | grep -n -x "$ticket" | cut -d: -f1) $(ls $Q | wc -l)"
fi
'

# Moves a stale lock aside, re-checking staleness on the device so a lock that
# was refreshed, released, or re-created meanwhile is left alone.
BREAK='
m=$(stat -c %Y $d/owner.json 2>/dev/null || stat -c %Y $d 2>/dev/null) || exit 0
[ $((now - m)) -gt 600 ] || exit 0
[ -z "$deadline" ] || [ "$now" -gt "$deadline" ] || exit 0
[ -z "$stok" ] || grep -q "\"token\": *\"$stok\"" $d/owner.json || exit 0
mkdir -p $S
dst=$S/$now-${stok:-unknown}
mv $d $dst 2>/dev/null || exit 0
[ -n "$stok" ] && kill_tagged $stok
restore $dst
echo "BROKE $dst"
log "$body"
'

HEARTBEAT='
owns $tok && touch $L/owner.json || echo LOST
echo "NOW $now"
n=0
for t in $Q/*; do
  [ -f "$t" ] && [ $((now - $(stat -c %Y "$t"))) -le 600 ] && n=$((n + 1))
done
echo "WAITING $n"
for p in $( { ls -l /proc/[0-9]*/exe 2>/dev/null |
              sed -n "s#.* /proc/\([0-9]*\)/exe -> /data/local/tm[p]/.*#\1#p"
              grep -l /data/local/tm[p] /proc/[0-9]*/cmdline 2>/dev/null | cut -d/ -f3; } |
            sort -u); do
  c=$(cmdline $p)
  case $c in ""|*device_access*|*"DEVICE_LOCK_TOKEN=$tok"*) continue ;; esac
  grep -qzx "DEVICE_LOCK_TOKEN=$tok" /proc/$p/environ 2>/dev/null && continue
  t=$(grep -az "^DEVICE_LOCK_TOKEN=" /proc/$p/environ 2>/dev/null | tr "\0" "\n" | head -n 1)
  t=${t#DEVICE_LOCK_TOKEN=}
  echo "CONTAM $p ${t:-untagged} $c"
done
hogs $tok
'

RELEASE='
kill_tagged $tok
if owns $tok; then
  restore $L
  rm -rf $L && echo RELEASED
  log "$body"
else
  echo NOT_OWNER
  log "$lost_body"
fi
'

# Also drops the lock if a signal arrived just after this ticket acquired it.
LEAVE_QUEUE='rm -f $Q/$ticket; if owns $tok; then rm -rf $L; fi'

LOG_ONLY='log "$body"'

# Single-quotes $1 for the device shell.
q() { printf "'%s'" "${1//\'/\'\\\'\'}"; }

# devsh <reason> <script> [<name> <value>]...: runs DEV_LIB and the script on
# the device with the given shell variables set.
devsh() {
  local reason=$1 script=$2 vars="" err="$state/err.$BASHPID" arc
  shift 2
  while [ $# -ge 2 ]; do
    vars+="$1=$(q "$2"); "
    shift 2
  done
  # A hung adb call must not stall the heartbeat past the stale threshold.
  WITH_DEVICE_REASON=$reason timeout -k 10 120 adb -s "$serial" shell \
    "$vars$DEV_LIB$script" 2>"$err"
  arc=$?
  [ "$arc" -eq 0 ] && return 0
  echo "with_device: WARNING device command failed ($reason; exit $arc): $(tail -n 2 "$err")" >&2
  # The timeout stops only the host side; whatever the call started on the
  # device keeps running.
  case $arc in 124 | 137) [ -z "${dumping:-}" ] && dump_ps "$reason" >/dev/null ;; esac
  return 1
}

# Mirrors the log lines in device output $1 to DEVICE_LEDGER.
mirror() {
  [ -n "${DEVICE_LEDGER:-}" ] && sed -n 's/^LOG //p' <<<"$1" >>"$DEVICE_LEDGER"
  return 0
}

# Prints a log line body (the JSON object without its opening brace).
logbody() {
  python3 -I -c 'import json, sys
e, t, o, h, k, d = sys.argv[1:]
print(json.dumps({"event": e, "token": t, "owner": o, "host": h, "task": k, "detail": d})[1:])' \
    "$1" "$token" "$owner" "$host" "$task" "$2"
}

devlog() {
  local out
  out=$(devsh "Log device lock event" "$LOG_ONLY" body "$(logbody "$1" "$2")") && mirror "$out"
}

# Logs the device's top CPU users and every process under adbd after the call
# named $1 timed out, so whatever it left running is attributable.
dump_ps() {
  local dumping=1 out rows
  out=$(devsh "Dump device processes after a timed-out call" \
    'ps -A -o pid,ppid,pcpu,etime,args') || return 0
  rows=$(python3 -I -c 'import sys
procs = {}
for line in sys.stdin.read().splitlines()[1:]:
    f = line.split(None, 4)
    if len(f) == 5 and f[0].isdigit():
        procs[f[0]] = f
keep = set(sorted(procs, key=lambda p: -float(procs[p][2] or 0))[:5])
frontier = {p for p, f in procs.items() if f[4].split()[0].rsplit("/", 1)[-1] == "adbd"}
while frontier:
    keep |= frontier
    frontier = {p for p, f in procs.items() if f[1] in frontier} - keep
rows = [" ".join(procs[p][:4] + [procs[p][4][:160]]) for p in sorted(keep, key=int)]
print(" | ".join(rows[:30])[:4000])' <<<"$out")
  echo "with_device: WARNING device call timed out ($1); logged device processes" >&2
  devlog dump "after timed-out call ($1): $rows"
}

# Logs the processes that a device-side kill (described by $1) reported in
# device output $2.
log_kills() {
  local rows
  rows=$(sed -n 's/^PS *//p' <<<"$2" | tr -s ' ' | paste -sd '|' - | sed 's/|/ | /g' | cut -c1-4000)
  [ -n "$rows" ] || return 0
  echo "with_device: $1 killed on $serial: $rows" >&2
  devlog kill "$1: $rows"
}

# Prints the seconds in a ps elapsed time "[[dd-]hh:]mm:ss".
etime_s() {
  local e=$1 d=0 h=0 m s
  if [[ $e == *-* ]]; then d=${e%%-*} e=${e#*-}; fi
  IFS=: read -r -a f <<<"$e"
  case ${#f[@]} in
    3) h=${f[0]} m=${f[1]} s=${f[2]} ;;
    2) m=${f[0]} s=${f[1]} ;;
    *) echo 0; return ;;
  esac
  echo $(((((10#$d * 24) + 10#$h) * 60 + 10#$m) * 60 + 10#$s))
}

# Summarizes the health lines of device output $1 into health_summary, as
# "ok; <stats>" or "flagged: <findings>; <stats>", and the pids of flagged
# hogs into health_hogs. With $2 set, judges only hogs whose pids are not in
# the list $3, since a held phone is busy and warm from its own workload.
assess() {
  local hogs_only=${2:-} seen=${3:-} kind a b c d e f stats="" flags=()
  seen=" ${seen//$'\n'/ } "
  health_hogs=""
  while read -r kind a b c d e f; do
    case $kind in
      LOAD) stats+=" load1=$a" ;;
      BUSY)
        stats+=" busy_pct=$a"
        [ -z "$hogs_only" ] && [[ $a =~ ^[0-9]+$ ]] && [ "$a" -ge "$BUSY_MAX_PCT" ] &&
          flags+=("busy busy_pct=$a")
        ;;
      THERMAL)
        stats+=" thermal_status=${a:-unknown}"
        [ -z "$hogs_only" ] && [[ $a =~ ^[0-9]+$ ]] && [ "$a" -ge "$HOT_STATUS" ] &&
          flags+=("hot thermal_status=$a")
        ;;
      HOG)
        if [[ ${c%.*} =~ ^[0-9]+$ ]] && [ "${c%.*}" -ge "$HOG_PCPU" ] &&
          [ "$(etime_s "$d")" -ge "$HOG_MIN_AGE_S" ] && [[ $seen != *" $a "* ]]; then
          flags+=("hog pid=$a ppid=$b pcpu=$c elapsed=$d tag=$e cmd=$f")
          health_hogs+=" $a"
        fi
        ;;
    esac
  done <<<"$1"
  if [ ${#flags[@]} -gt 0 ]; then
    health_summary="flagged: $(printf '%s; ' "${flags[@]}")${stats# }"
  else
    health_summary="ok;$stats"
  fi
}

# Prints the first non-empty of fields $2... of JSON object $1, or nothing.
jfield() {
  python3 -I -c 'import json, sys
try:
    o = json.loads(sys.argv[1])
    print(next((o[k] for k in sys.argv[2:] if o.get(k)), ""))
except Exception: pass' "$@"
}

# Prints the epoch of a legacy lock's deadline, or nothing if it has none.
legacy_deadline() {
  python3 -I -c 'import datetime, json, sys
try:
    o = json.loads(sys.argv[1])
    e = o.get("deadline_epoch")
    if e is None:
        e = datetime.datetime.fromisoformat(o["deadline_utc"].replace("Z", "+00:00")).timestamp()
    print(int(float(e)))
except Exception: pass' "$1"
}

phase=waiting ticket="" child="" hb="" rc=0

cleanup() {
  trap - EXIT
  trap '' INT TERM
  if [ "$phase" = waiting ]; then
    [ -n "$ticket" ] && devsh "Leave device queue" "$LEAVE_QUEUE" ticket "$ticket" tok "$token" >/dev/null
  else
    [ -n "$hb" ] && kill "$hb" 2>/dev/null
    if [ -n "$child" ] && kill -TERM -- -"$child" 2>/dev/null; then
      sleep 1
      kill -KILL -- -"$child" 2>/dev/null
    fi
    local sightings out detail
    sightings=$(cat "$state/sightings" 2>/dev/null || echo 0)
    detail="contamination_sightings=$sightings"
    for _ in 1 2 3; do
      out=$(devsh "Release device lock" "$RELEASE" tok "$token" \
        body "$(logbody release "$detail")" \
        lost_body "$(logbody release "$detail; lock was no longer owned")") && break
      sleep 5
    done
    mirror "$out"
    if grep -q '^RELEASED' <<<"$out"; then
      echo "with_device: released $serial token=$token contamination_sightings=$sightings" >&2
    else
      echo "with_device: WARNING $serial lock not released by token=$token (not owned or device unreachable)" >&2
    fi
    log_kills "release of token=$token" "$out"
  fi
  rm -rf "$state"
  exit "$rc"
}
trap cleanup EXIT
trap 'rc=130; exit' INT
trap 'rc=143; exit' TERM

paused() {
  if [ -n "${DEVICE_PAUSE_FILE:-}" ] && [ -e "$DEVICE_PAUSE_FILE" ]; then
    echo "with_device: paused by $DEVICE_PAUSE_FILE; not acquiring $serial" >&2
    rc=75
    exit
  fi
}

paused
owner_prefix=$(python3 -I -c 'import json, sys
t, o, h, p, k = sys.argv[1:]
print(json.dumps({"proto": 2, "token": t, "owner": o, "host": h, "pid": int(p), "task": k})[:-1])' \
  "$token" "$owner" "$host" "$$" "$task")

pause_s() {
  sleep "$INTERVAL_S" &
  wait $!
  waited=$((waited + INTERVAL_S))
}

waited=0 last_status="" acquired_epoch=""
while true; do
  paused
  if ! out=$(devsh "Wait for device lock: $task" "$STEP" tok "$token" ticket "$ticket" \
    owner "$owner_prefix" body "$(logbody acquire "waited_s=$waited")"); then
    pause_s
    continue
  fi
  mirror "$out"
  now="" pos="" total="" held=() broke=""
  while read -r kind a b rest; do
    case $kind in
      TICKET) ticket=$a ;;
      NOW) now=$a ;;
      HELD) held+=("$a $b $rest") ;;
      ACQUIRED) acquired_epoch=$a ;;
      POSITION) pos=$a total=$b ;;
    esac
  done <<<"$out"
  [ -n "$acquired_epoch" ] && break

  holder=""
  for h in "${held[@]}"; do
    read -r path age json <<<"$h"
    stok=$(jfield "$json" token) deadline=""
    # Legacy holders never heartbeat, so their lock is stale only past its deadline.
    if [ "$path" = /data/local/tmp/etvk_device_access.lock ]; then
      deadline=$(legacy_deadline "$json")
      stale=$([ -n "$deadline" ] && [ "$now" -gt "$deadline" ] && [ "$age" -gt "$STALE_S" ] && echo 1)
    else
      stale=$([ "$age" -gt "$STALE_S" ] && echo 1)
    fi
    if [ -n "$stale" ]; then
      bout=$(devsh "Break stale device lock" "$BREAK" d "$path" stok "$stok" \
        deadline "$deadline" body "$(logbody break "$json")") && mirror "$bout"
      if grep -q '^BROKE' <<<"$bout"; then
        echo "with_device: broke stale lock $path on $serial (owner: $json)" >&2
        broke=1
        log_kills "stale-lock break of token=${stok:-unknown}" "$bout"
      fi
    fi
    holder+="${holder:+, }$(jfield "$json" owner pty) ($(jfield "$json" task); ${path##*/})"
  done
  [ -n "$broke" ] && continue

  status="holder: ${holder:-none}; queue position ${pos:-?} of ${total:-?}"
  if [ "$status" != "$last_status" ]; then
    echo "with_device: waiting for $serial; $status" >&2
    [ -z "$last_status" ] && devlog wait "$status"
    last_status=$status
  fi
  if [ "$waited" -ge "$WAIT_MAX_S" ]; then
    echo "with_device: gave up on $serial after ${waited}s; $status" >&2
    devlog wait "timeout after ${waited}s; $status"
    rc=75
    exit
  fi
  pause_s
done

phase=holding
deadline=$((acquired_epoch + HOLD_CAP_S))
echo "with_device: acquired $serial token=$token deadline_epoch=$deadline" >&2

heartbeat() {
  set +m
  # A closed stderr must not stop a release on the wrapper's behalf.
  trap '' PIPE
  # BASHPID inside a command substitution names the substitution's subshell.
  local self=$BASHPID
  local sightings=0 noticed="" out now waiting pid tag cmd
  while sleep "$INTERVAL_S"; do
    # The command may start after this process does.
    child=$(cat "$state/child" 2>/dev/null)
    # A wrapper killed with SIGKILL cannot release, so release on its behalf.
    # Its death reparents this process.
    if [ "$(ps -o ppid= -p "$self" | tr -d ' ')" != "$$" ]; then
      echo "with_device: wrapper for $serial died; releasing on its behalf" >&2
      cleanup
    fi
    out=$(devsh "Heartbeat device lock and scan for foreign workloads" "$HEARTBEAT" tok "$token") ||
      continue
    if grep -q '^LOST' <<<"$out"; then
      echo "with_device: lock on $serial is no longer owned by token=$token; stopping the command" >&2
      : >"$state/lost"
      kill -TERM -- -"$child" 2>/dev/null
      return
    fi
    now=$(sed -n 's/^NOW //p' <<<"$out")
    waiting=$(sed -n 's/^WAITING //p' <<<"$out")
    while read -r _ pid tag cmd; do
      sightings=$((sightings + 1))
      echo "$sightings" >"$state/sightings"
      echo "with_device: WARNING contamination on $serial: pid=$pid tag=$tag cmd=$cmd" >&2
      devlog contamination "pid=$pid tag=$tag cmd=$cmd"
    done < <(grep '^CONTAM ' <<<"$out")
    # Hogs already reported, including by the acquire check, are not repeated.
    if [ -e "$state/hogs" ]; then
      assess "$out" hogs_only "$(cat "$state/hogs")"
      if [ -n "$health_hogs" ]; then
        echo "$health_hogs" >>"$state/hogs"
        echo "with_device: WARNING $serial health $health_summary" >&2
        devlog health "$health_summary"
      fi
    fi
    if [ -z "$noticed" ] && [ "${waiting:-0}" -gt 0 ] && [ "${now:-0}" -gt "$deadline" ]; then
      echo "with_device: hold cap passed on $serial with $waiting waiting; exit after the current chunk" >&2
      noticed=1
    fi
  done
}
# In its own process group, the heartbeat outlives a group kill of the wrapper.
# It starts before the health check, so a wrapper killed during the check is
# still released.
set -m
heartbeat &
hb=$!
set +m

# Flag rather than refuse by default: a stray from another session or a warm
# room would make every session refuse the phone, and only a human can clear
# either.
if out=$(devsh "Check device health" 'health $tok' tok "$token"); then
  assess "$out"
else
  health_summary="unknown; health check failed" health_hogs=""
fi
echo "$health_hogs" >"$state/hogs"
if [[ $health_summary == flagged* ]]; then
  echo "with_device: WARNING $serial health $health_summary" >&2
else
  echo "with_device: $serial health $health_summary" >&2
fi
devlog health "$health_summary"
if [[ $health_summary == flagged* ]] && [ "${DEVICE_HEALTH_STRICT:-}" = 1 ]; then
  echo "with_device: not running the command on flagged $serial (DEVICE_HEALTH_STRICT=1)" >&2
  rc=75
  exit
fi
if [ -e "$state/lost" ]; then
  rc=75
  exit
fi

DEVICE_LOCK_TOKEN=$token DEVICE_HOLD_DEADLINE_EPOCH=$deadline DEVICE_HEALTH=$health_summary \
  setsid "$@" &
child=$!
echo "$child" >"$state/child"

wait "$child"
rc=$?
[ -e "$state/lost" ] && rc=75
exit "$rc"
