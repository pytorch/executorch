#!/usr/bin/env python3
"""Require every stock test in the three scoped modules to run and pass."""

import ast
import sys
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

MODULES = (
    "test_offgraph_kv",
    "test_offgraph_kv_q4_gs32_zpf16",
    "test_sdpa_varlen",
)


def expected_cases():
    cases = set()
    for module in MODULES:
        path = Path("backends/cuda/tests") / f"{module}.py"
        for item in ast.parse(path.read_text()).body:
            if isinstance(item, ast.ClassDef):
                for method in item.body:
                    if isinstance(method, ast.FunctionDef) and method.name.startswith("test_"):
                        cases.add((f"backends.cuda.tests.{module}.{item.name}", method.name))
            elif isinstance(item, ast.FunctionDef) and item.name.startswith("test_"):
                cases.add((f"backends.cuda.tests.{module}", item.name))
    return cases


def verify(path):
    cases = list(ET.parse(path).iter("testcase"))
    observed = Counter((case.get("classname"), case.get("name")) for case in cases)
    expected = Counter(expected_cases())
    expected_sdpa = sum(key[0].startswith("backends.cuda.tests.test_sdpa_varlen.") for key in expected)
    if expected_sdpa != 64:
        raise SystemExit(f"SDPA source coverage changed: expected 64, found {expected_sdpa}")
    if expected != observed:
        raise SystemExit(f"Incomplete or duplicate coverage: missing={expected - observed}; extra={observed - expected}")
    rejected = [
        (case.get("classname"), case.get("name"))
        for case in cases
        if any(case.find(tag) is not None for tag in ("failure", "error", "skipped"))
    ]
    if rejected:
        raise SystemExit(f"Non-pass cases, including skips/xfails: {rejected}")
    print(f"[offgraph-sdpa-canary] {len(cases)} distinct cases passed, no skips; SDPA={expected_sdpa}")


if __name__ == "__main__":
    verify(sys.argv[1])
