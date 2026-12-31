# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Lintrunner check for backend decisions in audio model code."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path


BACKENDS = {"native", "portable", "xnnpack", "webgpu", "vulkan", "cuda", "mlx"}
_BACKEND = BACKENDS | {"backend", "backends"}
_FORMAT = {"pte", "ptn"}
_PIPELINE = {
    "adapter.py",
    "backend_lint.py",
    "checkpoint.py",
    "export.py",
    "lowering.py",
    "package.py",
    "quantization.py",
    "recipe_scope.py",
    "source.py",
    "verification.py",
}
_STAGES = {"rewrites", "lowering", "package"}
_FORBIDDEN = {
    "spec": set(),
    "options": set(),
    "adapter": _BACKEND | _FORMAT,
    "rewrites": _FORMAT | {"runtime"},
    "lowering": set(),
    "package": _BACKEND,
}
_MODEL = _BACKEND | _FORMAT | {"runtime", "targetprofile"}


def _import_error(node: ast.Import | ast.ImportFrom, role: str) -> str | None:
    prefix = ""
    if isinstance(node, ast.ImportFrom):
        prefix = "." * node.level
        if node.module:
            prefix += node.module + "."
    for alias in node.names:
        name = prefix + alias.name
        if role in {"spec", "options"} and name.startswith("executorch.backends."):
            return "Declare backend names without importing backend implementations."
        if not name.startswith((".", "executorch.extension.audio.export.")):
            continue
        parts = set(name.split("."))
        if role != "adapter" and parts & (_STAGES - {role}):
            return f"Let the adapter call {name!r}."
        if role in {"spec", "options"} and parts & {
            "adapter",
            "model",
            "methods",
            "step",
            "config",
            "flow_net",
            "mimi",
            "mimi_step",
            "transformer",
            "transforms",
        }:
            return "Keep model loading and preparation out of declarations."
        if role == "package" and "transforms" in parts:
            return "Apply operator replacements in rewrites.py."
    return None


def _node_error(node: ast.AST, role: str) -> str | None:
    if isinstance(node, (ast.ImportFrom, ast.Import)):
        if error := _import_error(node, role):
            return error
    if isinstance(node, ast.arg) and node.arg == "target" and role not in _FORBIDDEN:
        return "Pass the target to rewrites from the adapter."
    if isinstance(node, ast.Attribute):
        if node.attr == "set_submodule" and role in {
            "spec",
            "options",
            "package",
            "adapter",
        }:
            return "Replace modules in rewrites.py."
        if node.attr in {"backend", "runtime"} and role in {"spec", "options"}:
            return "Declare supported backends and validate options without inspecting the target."

    forbidden = _FORBIDDEN.get(role, _MODEL)
    for _, value in ast.iter_fields(node):
        if not isinstance(value, str):
            continue
        name = value.lower()
        words = (
            [name]
            if isinstance(node, ast.Constant)
            else name.replace(".", "_").split("_")
        )
        if forbidden.intersection(words):
            if (_FORMAT | {"runtime"}).intersection(words):
                return f"Handle {value!r} in package.py or lowering.py."
            return f"Handle {value!r} in rewrites.py or lowering.py."
    return None


def violations(path: Path, source: str) -> dict[int, str]:
    """Check a Python source path relative to the audio export directory."""
    if (
        path.as_posix() in _PIPELINE
        or path.name.startswith("test_")
        or "tests" in path.parts
    ):
        return {}
    tree = ast.parse(source, filename=str(path))
    standalone = {node.value for node in ast.walk(tree) if isinstance(node, ast.Expr)}
    errors = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node in standalone:
            continue
        if error := _node_error(node, path.stem):
            errors.setdefault(node.lineno, error)
    return errors


def _report(path: Path, line: int, name: str, description: str) -> None:
    print(
        json.dumps(
            {
                "path": str(path),
                "line": line,
                "code": "AUDIOBACKEND",
                "severity": "error",
                "name": name,
                "description": description,
            }
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(fromfile_prefix_chars="@")
    parser.add_argument("paths", nargs="+", type=Path)
    root = Path(__file__).resolve().parent
    for path in parser.parse_args().paths:
        try:
            relative = path.resolve().relative_to(root)
        except ValueError:
            continue
        try:
            errors = violations(relative, path.read_text(encoding="utf-8"))
        except SyntaxError as exc:
            _report(path, exc.lineno or 1, "Python syntax error", exc.msg)
            continue
        except (OSError, UnicodeError) as exc:
            _report(path, 1, "Cannot read Python source", str(exc))
            continue
        for line, error in errors.items():
            _report(
                path,
                line,
                "Backend decision in audio model code",
                f"{error} See extension/audio/export/CONTRIBUTING.md.",
            )


if __name__ == "__main__":
    main()
