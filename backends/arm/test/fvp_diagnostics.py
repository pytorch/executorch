# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Classify known Corstone-300 Ethos-U55 FVP diagnostics."""

import re
import sys
from collections.abc import Iterable, Iterator
from itertools import pairwise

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


# Vela emits some command streams that use combinations outside the
# documented Ethos-U55 spec. These cases run correctly on the ASIC
# and in Corstone-300 FVP, but the FVP logs critical diagnostics for
# the spec violations. Downgrade only the specific messages below.
def downgrade_u55_diagnostics(lines: Iterable[str]) -> Iterator[str]:
    """Downgrade known false positives to warnings."""
    block: list[str] = []
    matches: list[re.Match[str]] = []
    for line in lines:
        message = line.rstrip("\r\n")
        if match := _REDUCTION_DIAGNOSTICS.fullmatch(message):
            block.append(line)
            matches.append(match)
            continue
        if block:
            yield from _reduce_sum_warnings(block, matches)
            block.clear()
            matches.clear()
        # Dynamic BMM works on Ethos-U55 hardware despite this FVP diagnostic.
        if _BMM.fullmatch(message):
            line = line.replace("[critical]", "[warning]", 1)
        yield line
    if block:
        yield from _reduce_sum_warnings(block, matches)


def filter_fvp_diagnostics(stream: str, target_board: str) -> str:
    """Downgrade known critical diagnostics in one FVP output stream."""
    if target_board == "corstone-300":
        return "".join(downgrade_u55_diagnostics(stream.splitlines(keepends=True)))
    return stream


if __name__ == "__main__":
    sys.stdout.writelines(downgrade_u55_diagnostics(sys.stdin))
