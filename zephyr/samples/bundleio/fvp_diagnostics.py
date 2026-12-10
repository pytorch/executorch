# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Check diagnostics from the FVP used by the BundleIO sample."""

import re
from collections.abc import Iterable, Iterator
from itertools import pairwise
from pathlib import Path

_FAILURE = re.compile(
    r"^(?:[FE](?:[:\s]|$)|\[critical\]|Error|ERROR|Fatal|FATAL|Fail|"
    r"Info: Simulation is stopping\. Reason: CPU time has been exceeded\.)"
    r"|Hard fault|Assertion"
)
_FATAL = re.compile(
    r"\*{5} HARD FAULT \*{5}|>>> ZEPHYR FATAL ERROR|ASSERTION FAIL\b"
    r"|^ExecuTorch abort$"
)

# The Arm runner uses the same exception for dynamic BMM. The REDUCE_SUM
# exceptions below were verified on Ethos-U55 with the Zephyr sample.
_TSU = r"\[critical\]\[(u_dut\.u_npu(?:_simple)?\.u_npu_cc\.u_npu_cc_tsu\.proc)\]"
_BMM = re.compile(_TSU + r"\[[0-9]+ ns\] Op=4: Invalid data type, ifm=5 ofm=1")
_REDUCTION = r"Op=4: Invalid data type, ifm=[35] ofm=3"
_ACTIVATION = "If LUT is not used, activation and OFM type must match"
_REDUCTION_DIAGNOSTICS = re.compile(
    _TSU + rf"\[([0-9]+) ns\] ({_REDUCTION}|{_ACTIVATION})"
)


def _reduce_sum_warnings(
    block: list[str], matches: list[re.Match[str]]
) -> Iterator[str]:
    # Vela emits REDUCE_SUM with INT16 output although the U55 TRM specifies
    # INT32 output (table 4-127). All 25 affected tests passed on Ethos-U55.
    # Layer norm and variance emit two or one activation mismatches between
    # identical dtype errors. Only accept a complete consecutive sequence
    # from the same TSU; extra or standalone activation errors stay fatal.
    first, last = matches[0], matches[-1]
    times = [int(match[2]) for match in matches]
    allow_activation = (
        len(matches) in (3, 4)
        and first[3] != _ACTIVATION
        and first[1] == last[1]
        and first[3] == last[3]
        and all(
            match[1] == first[1] and match[3] == _ACTIVATION for match in matches[1:-1]
        )
        and all(a < b for a, b in pairwise(times))
    )
    for line, match in zip(block, matches, strict=True):
        if match[3] != _ACTIVATION or allow_activation:
            line = line.replace("[critical]", "[warning]", 1)
        yield line


def _downgrade_u55_diagnostics(lines: Iterable[str]) -> Iterator[str]:
    """Keep allowed diagnostics visible as warnings and preserve other errors."""
    block: list[str] = []
    matches: list[re.Match[str]] = []
    for line in lines:
        message = line.rstrip("\r\n")
        match = _REDUCTION_DIAGNOSTICS.fullmatch(message)
        # Consecutive dtype errors can end one sequence and start another.
        if block and (
            match is None or (match[3] != _ACTIVATION and matches[-1][3] != _ACTIVATION)
        ):
            yield from _reduce_sum_warnings(block, matches)
            block.clear()
            matches.clear()
        if match is not None:
            block.append(line)
            matches.append(match)
            continue
        # Dynamic BMM works on Ethos-U55 hardware despite this FVP diagnostic.
        if _BMM.fullmatch(message):
            line = line.replace("[critical]", "[warning]", 1)
        yield line
    if block:
        yield from _reduce_sum_warnings(block, matches)


def check_fatal_log(log) -> None:
    """Read new, complete lines while the simulator is running."""
    while True:
        offset = log.tell()
        line = log.readline()
        if not line.endswith("\n"):
            log.seek(offset)
            return
        if _FATAL.search(line):
            raise RuntimeError(f"FVP reported {line.strip()}; see {log.name}")


def find_diagnostic(path: Path, *, ethos_u55: bool) -> str | None:
    """Return the first unexpected diagnostic, preserving the raw log."""
    with path.open(encoding="utf-8", errors="replace") as log:
        lines = _downgrade_u55_diagnostics(log) if ethos_u55 else log
        for line in lines:
            if _FAILURE.search(line) or _FATAL.search(line):
                return line.strip()
    return None
