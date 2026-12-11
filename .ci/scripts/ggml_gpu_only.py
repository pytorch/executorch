#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Run the GGML runner named by GGML_GPU_ONLY_RUNNER with this script's
arguments, and exit with PLACEMENT_FAILURE, a status no test accepts from the
runner, if ggml scheduled any graph node on the CPU in a run that succeeded, or
that asked for the GPU (--device=gpu) and executed a graph before failing.
Tests that take a runner path can be given this script instead.

GGML_GPU_ONLY_TOP_K_CPU_OPS names ops (comma-separated) that may run on the
CPU in runs whose output reports a top-k above 1 or verifies draft samples;
each such node is printed with GGML_GPU_ONLY_TOP_K_CPU_OPS_NOTE, and appended
to GGML_GPU_ONLY_ALLOWED_LOG when set, since tests capture this script's
output. Every other CPU node still fails."""

import os
import re
import subprocess
import sys

PLACEMENT_FAILURE = 3

# GGML_SCHED_DEBUG=2 prints each graph split's backend and each node's op,
# name, size and backend in fixed widths; a name may hold spaces.
SCHED_SPLIT = re.compile(r"^## SPLIT #\d+: (\S+) ")
SCHED_NODE = re.compile(r"^node #\s*\d+ \((.{10})\): (.{20}) \(.{5}\) \[(.{5}) ")
SCHED_LINE = re.compile(r"^(## SPLIT #|node #)")
TOP_K = re.compile(r"\btop-k (\d+),")
DRAFT_SAMPLE = re.compile(r"^draft sample \d+: ", re.MULTILINE)


def check_gpu_placement(
    log: str, allowed_ops: frozenset[str] = frozenset(), note: str = ""
) -> list[str]:
    splits: list[tuple[str, list[tuple[str, str, str]]]] = []
    unsplit: list[tuple[str, str, str]] = []
    for line in log.splitlines():
        split = SCHED_SPLIT.match(line)
        if split:
            splits.append((split[1], []))
            continue
        if not line.startswith("node #"):
            continue
        node = SCHED_NODE.match(line)
        if node is None:
            raise AssertionError(f"Unparsed ggml scheduler line: {line!r}")
        nodes = splits[-1][1] if splits else unsplit
        nodes.append((node[1].strip(), node[2].strip(), node[3].strip()))
    if not splits:
        raise AssertionError("The runner printed no ggml scheduler splits")
    on_cpu, allowed = set(), set()
    for backend, nodes in splits + [("", unsplit)]:
        if backend == "CPU" and not nodes:
            on_cpu.add("a CPU split without graph nodes")
        for op, name, node_backend in nodes:
            if node_backend == "CPU":
                (allowed if op in allowed_ops else on_cpu).add(f"{op} {name}")
    lines = [f"allowed on the CPU: {node} ({note})" for node in sorted(allowed)]
    for line in lines:
        print(line)
    if on_cpu:
        raise AssertionError(f"ggml ran graph nodes on the CPU: {sorted(on_cpu)}")
    return lines


def main() -> int:
    result = subprocess.run(
        [os.environ["GGML_GPU_ONLY_RUNNER"], *sys.argv[1:]],
        env={**os.environ, "GGML_SCHED_DEBUG": "2"},
        capture_output=True,
        text=True,
        errors="replace",
    )
    for stream, text in ((sys.stdout, result.stdout), (sys.stderr, result.stderr)):
        stream.write(
            "".join(
                line for line in text.splitlines(True) if not SCHED_LINE.match(line)
            )
        )
    log = result.stdout + result.stderr
    args = sys.argv[1:]
    on_gpu = "--device=gpu" in args or ["--device", "gpu"] in (
        args[i : i + 2] for i in range(len(args))
    )
    ran_graph = any(SCHED_SPLIT.match(line) for line in log.splitlines())
    if result.returncode != 0 and not (on_gpu and ran_graph):
        return result.returncode
    top_k = max((int(k) for k in TOP_K.findall(result.stdout)), default=1)
    selects = top_k > 1 or DRAFT_SAMPLE.search(result.stdout) is not None
    ops = os.environ.get("GGML_GPU_ONLY_TOP_K_CPU_OPS", "")
    allowed_ops = frozenset(filter(None, ops.split(","))) if selects else frozenset()
    try:
        allowed = check_gpu_placement(
            log, allowed_ops, os.environ.get("GGML_GPU_ONLY_TOP_K_CPU_OPS_NOTE", "")
        )
    except AssertionError as error:
        print(f"ggml_gpu_only: {error}", file=sys.stderr)
        return PLACEMENT_FAILURE
    allowed_log = os.environ.get("GGML_GPU_ONLY_ALLOWED_LOG")
    if allowed and allowed_log:
        with open(allowed_log, "a") as f:
            f.write("".join(f"{line}\n" for line in allowed))
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
