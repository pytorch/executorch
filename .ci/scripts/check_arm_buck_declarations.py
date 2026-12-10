#!/usr/bin/env python3
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Check regressions in Arm Python Buck declarations, without executing Buck.

This static lint models public OSS dependency declarations throughout backends/arm
and test registration in either runtime branch. Unsupported syntax is a warning
unless it makes Arm test registration uncertain. Arm dependency gaps and lost test
registrations fail; unrelated unresolved packages cannot mask an Arm dependency.
Existing findings are compared by identity and severity, not line number, after
loading the same reachable packages in both snapshots.
"""
from __future__ import annotations

import argparse
import ast
import fnmatch
import functools
import subprocess
import sys
import textwrap
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath

SCOPE = "backends/arm"
TEST_SCOPE = SCOPE + "/test"
PYTHON_TEST_KINDS = {"python_test", "python_pytest", "python_unittest"}


class Unsupported(ValueError):
    pass


@dataclass(frozen=True)
class UnsupportedValue:
    expression: str
    known_strings: tuple[str, ...] = ()


class Snapshot:
    def __init__(self, files: dict[str, str]):
        self.paths = set(files)
        self._files = files

    def read(self, path: str) -> str:
        return self._files[path]


class GitSnapshot(Snapshot):
    def __init__(self, repo: Path, revision: str | None):
        super().__init__({})
        self.repo = repo
        self.revision = revision
        self._files: dict[str, str] = {}
        if revision is None:
            command = ["ls-files", "--cached", "-z"]
        else:
            revision = self.git("rev-parse", "--verify", revision + "^{commit}").strip()
            self.revision = revision
            command = ["ls-tree", "-r", "--name-only", "-z", revision]
        self.paths = set(self.git(*command).split("\0")) - {""}
        if revision is None:
            self.paths = {p for p in self.paths if (repo / p).is_file()}

    def git(self, *args: str) -> str:
        return subprocess.check_output(["git", "-C", str(self.repo), *args], text=True)

    def read(self, path: str) -> str:
        if path not in self.paths:
            raise KeyError(path)
        if path not in self._files:
            self._files[path] = (
                self.git("show", f"{self.revision}:{path}")
                if self.revision
                else (self.repo / path).read_text(encoding="utf-8")
            )
        return self._files[path]


@functools.lru_cache(maxsize=None)
def glob_match(path: str, pattern: str) -> bool:
    """Buck-style path glob: '*' does not cross '/', '**' can."""
    parts, patterns = tuple(path.split("/")), tuple(pattern.split("/"))

    @functools.lru_cache(maxsize=None)
    def match(i: int, j: int) -> bool:
        if j == len(patterns):
            return i == len(parts)
        if patterns[j] == "**":
            return match(i, j + 1) or (i < len(parts) and match(i + 1, j))
        return (
            i < len(parts)
            and fnmatch.fnmatchcase(parts[i], patterns[j])
            and match(i + 1, j + 1)
        )

    return match(0, 0)


def dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return dotted(node.value) + "." + node.attr
    return ""


def label_for(package: str, name: str) -> str:
    return "//executorch/" + package + ":" + name


def is_scoped_label(label: str, scope: str = SCOPE) -> bool:
    return label.startswith((label_for(scope, ""), "//executorch/" + scope + "/"))


def normalize(label: str, package: str) -> str | None:
    if label.startswith(":"):
        return label_for(package, label[1:])
    if label.startswith("//executorch/"):
        return label
    # Dependencies outside the in-repo executorch namespace are out of scope.
    return None


@dataclass(frozen=True, order=True)
class Issue:
    # Messages may gain provider suggestions without creating a new violation.
    kind: str = field(compare=False)
    owner: str
    source: str
    detail: str = field(compare=False)
    subject: str = ""
    category: str = "declaration"
    severity: str = "error"

    def __str__(self) -> str:
        return f"{self.kind}: {self.owner}: {self.source}: {self.detail}"


def validation_severity(source: str) -> str:
    return (
        "error"
        if source == "backends/arm" or source.startswith("backends/arm/")
        else "warning"
    )


@dataclass
class Rule:
    label: str
    kind: str
    declaration_file: str
    sources: set[str] = field(default_factory=set)
    deps: set[str] = field(default_factory=set)
    errors: list[str] = field(default_factory=list)


class Declarations:
    def __init__(self, snapshot: Snapshot, is_oss: bool = False):
        self.snapshot = snapshot
        self.is_oss = is_oss
        self.rules: dict[str, Rule] = {}
        self.loaded: set[str] = set()
        self.package_errors: dict[str, list[tuple[str, str]]] = {}
        self.registration_errors: set[Issue] = set()

    def package_error(self, package: str, filename: str, error: str) -> None:
        self.package_errors.setdefault(package, []).append((filename, error))

    def registration_error(self, filename: str, error: str) -> None:
        self.registration_errors.add(
            Issue(
                "cannot validate",
                "Arm test registration",
                filename,
                error,
                error,
                "registration",
                validation_severity(filename),
            )
        )

    def load_scope(self) -> None:
        for filename in sorted(self.snapshot.paths):
            package, _, name = filename.rpartition("/")
            if name in {"BUCK", "TARGETS"} and (
                package == SCOPE or package.startswith(SCOPE + "/")
            ):
                self.load_package(package)

    def package_files(self, package: str) -> list[str]:
        prefix = package + "/" if package else ""
        result = []
        for path in self.snapshot.paths:
            if not path.startswith(prefix):
                continue
            relative = path[len(prefix) :]
            # A glob cannot reach into another Buck package.
            parents = list(PurePosixPath(relative).parents)[:-1]
            if any(
                prefix + str(p) + "/BUCK" in self.snapshot.paths
                or prefix + str(p) + "/TARGETS" in self.snapshot.paths
                for p in parents
            ):
                continue
            result.append(relative)
        return sorted(result)

    # Each branch corresponds to one explicitly supported AST form.
    # pylint: disable-next=too-many-return-statements
    def value(self, node: ast.AST, env: dict[str, object], package: str):  # noqa: C901
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, (ast.List, ast.Tuple)):
            return [self.value(x, env, package) for x in node.elts]
        if isinstance(node, ast.Name) and node.id in env:
            value = env[node.id]
            if isinstance(value, UnsupportedValue):
                raise Unsupported(value.expression)
            return value
        if dotted(node) == "runtime.is_oss":
            return env.get("__is_oss__", False)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not self.value(node.operand, env, package)
        if isinstance(node, ast.BoolOp):
            for operand in node.values:
                value = self.value(operand, env, package)
                if bool(value) == isinstance(node.op, ast.Or):
                    return value
            return value
        if isinstance(node, ast.IfExp):
            branch = node.body if self.value(node.test, env, package) else node.orelse
            return self.value(branch, env, package)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return self.value(node.left, env, package) + self.value(
                node.right, env, package
            )
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            if isinstance(node.ops[0], (ast.Eq, ast.NotEq, ast.In, ast.NotIn)):
                left = self.value(node.left, env, package)
                right = self.value(node.comparators[0], env, package)
                if isinstance(node.ops[0], (ast.In, ast.NotIn)):
                    result = left in right
                    return result if isinstance(node.ops[0], ast.In) else not result
                result = left == right
                return result if isinstance(node.ops[0], ast.Eq) else not result
        if isinstance(node, ast.Call) and not node.keywords:
            if dotted(node.func) == "paths.basename" and len(node.args) == 1:
                path = self.value(node.args[0], env, package)
                if isinstance(path, str):
                    return path.rsplit("/", 1)[-1]
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "replace"
                and len(node.args) == 2
            ):
                value = self.value(node.func.value, env, package)
                args = [self.value(arg, env, package) for arg in node.args]
                if isinstance(value, str) and all(isinstance(arg, str) for arg in args):
                    return value.replace(*args)
        if isinstance(node, ast.Call) and dotted(node.func) in {"glob", "native.glob"}:
            patterns = self.value(node.args[0], env, package)
            kwargs = {k.arg: self.value(k.value, env, package) for k in node.keywords}
            unknown = set(kwargs) - {"exclude", "exclude_directories"}
            if unknown:
                raise Unsupported(
                    "unsupported glob arguments: " + ", ".join(sorted(unknown))
                )
            excludes = kwargs.get("exclude", [])
            return [
                p
                for p in self.package_files(package)
                if any(glob_match(p, pattern) for pattern in patterns)
                and not any(glob_match(p, pattern) for pattern in excludes)
            ]
        raise Unsupported(ast.unparse(node))

    def expression(self, node: ast.AST, env: dict[str, object]) -> str:
        text = ast.unparse(node)
        bindings = []
        names = {
            child.id
            for child in ast.walk(node)
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)
        }
        for name in sorted(names & env.keys()):
            value = env[name]
            bindings.append(
                f"{name} = "
                + (
                    value.expression
                    if isinstance(value, UnsupportedValue)
                    else repr(value)
                )
            )
        return text + ("; bindings: " + "; ".join(bindings) if bindings else "")

    def strings(self, node: ast.AST, env: dict[str, object], package: str) -> list[str]:
        value = self.value(node, env, package)
        if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
            raise Unsupported("expected a static list of strings: " + ast.unparse(node))
        return value

    def partial_strings(
        self, node: ast.AST, env: dict[str, object], package: str
    ) -> list[str]:
        if isinstance(node, ast.Name) and isinstance(
            env.get(node.id), UnsupportedValue
        ):
            return list(env[node.id].known_strings)
        try:
            return self.strings(node, env, package)
        except (Unsupported, TypeError):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
                return self.partial_strings(
                    node.left, env, package
                ) + self.partial_strings(node.right, env, package)
            if isinstance(node, ast.IfExp):
                try:
                    branch = (
                        node.body
                        if self.value(node.test, env, package)
                        else node.orelse
                    )
                except (Unsupported, TypeError):
                    return []
                return self.partial_strings(branch, env, package)
            return []

    def parse_rule(  # noqa: C901
        self, call: ast.Call, env: dict[str, object], package: str, filename: str
    ) -> None:
        kwargs = {k.arg: k.value for k in call.keywords}
        function = dotted(call.func)
        if function == "non_fbcode_target":
            return
        kind = dotted(kwargs.get("_kind", call.func)).split(".")[-1]
        if kind not in {
            "python_library",
            "python_binary",
            "python_test",
            "python_pytest",
            "python_unittest",
            "cxx_library",
            "cxx_python_extension",
            "cxx_test",
            "export_file",
            "filegroup",
        }:
            if "name" in kwargs and "srcs" in kwargs:
                self.package_error(package, filename, "unsupported rule kind: " + kind)
            return
        try:
            name = self.value(kwargs["name"], env, package)
            if not isinstance(name, str):
                raise Unsupported("non-string target name")
        except (KeyError, Unsupported) as error:
            self.package_error(package, filename, f"target name: {error}")
            if kind in PYTHON_TEST_KINDS:
                self.registration_error(filename, f"target name: {error}")
            return
        rule = Rule(label_for(package, name), kind, filename)
        for attribute in ("srcs", "deps", "exported_deps", "fbcode_deps"):
            if attribute not in kwargs:
                continue
            expression = kwargs[attribute]
            try:
                values = self.strings(expression, env, package)
            except (Unsupported, TypeError) as error:
                reason = self.expression(expression, env)
                if str(error) not in reason:
                    reason += f" ({error})"
                rule.errors.append(f"{attribute}: {reason}")
                if kind in PYTHON_TEST_KINDS and attribute == "srcs":
                    self.registration_error(filename, f"{rule.label} srcs: {reason}")
                values = self.partial_strings(expression, env, package)
            if attribute == "srcs":
                for source in values:
                    if source.startswith((":", "//", "@")):
                        if kind in {"python_library", *PYTHON_TEST_KINDS}:
                            reason = "source target reference " + source
                            rule.errors.append(f"srcs: {reason}")
                            if kind in PYTHON_TEST_KINDS:
                                self.registration_error(
                                    filename, f"{rule.label} srcs: {reason}"
                                )
                    elif source.endswith(".py"):
                        rule.sources.add(package + "/" + source)
            else:
                rule.deps.update(
                    target
                    for value in values
                    if (target := normalize(value, package)) is not None
                )
        if rule.label in self.rules:
            rule.errors.append("multiple declarations for the same target")
        self.rules[rule.label] = rule

    def load_package(self, package: str) -> None:
        if package in self.loaded:
            return
        self.loaded.add(package)
        filename = next(
            (
                package + "/" + name
                for name in ("BUCK", "TARGETS")
                if package + "/" + name in self.snapshot.paths
            ),
            None,
        )
        if filename is None:
            self.package_error(package, package + "/BUCK", "no in-repo build file")
            return
        self.parse_file(filename, package, set())

    # Keep declaration traversal and its environment in a single scope.
    # pylint: disable-next=too-many-locals,too-many-statements
    def parse_file(  # noqa: C901
        self, filename: str, package: str, seen: set, selected: set[str] | None = None
    ) -> None:
        key = (filename, tuple(sorted(selected or [])))
        if key in seen:
            return
        seen.add(key)
        try:
            tree = ast.parse(self.snapshot.read(filename), filename=filename)
        except (KeyError, SyntaxError) as error:
            self.package_error(package, filename, f"cannot read {filename}: {error}")
            return
        env: dict[str, object] = {"__is_oss__": self.is_oss}
        functions = {
            node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
        }
        imports: dict[str, tuple[str, str]] = {}
        for node in tree.body:
            if (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Call)
                and dotted(node.value.func) == "load"
            ):
                args = node.value.args
                if (
                    args
                    and isinstance(args[0], ast.Constant)
                    and isinstance(args[0].value, str)
                ):
                    source = args[0].value
                    # Only local declaration helpers; never load external macros.
                    if source.startswith(":") or not source.startswith(("@", "//")):
                        helper = str(
                            PurePosixPath(filename).parent / source.lstrip(":")
                        )
                        if helper in self.snapshot.paths:
                            imports.update(
                                (arg.value, (helper, arg.value))
                                for arg in args[1:]
                                if isinstance(arg, ast.Constant)
                                and isinstance(arg.value, str)
                            )
                            imports.update(
                                (k.arg, (helper, k.value.value))
                                for k in node.value.keywords
                                if isinstance(k.value, ast.Constant)
                                and isinstance(k.value.value, str)
                            )

        called: set[str] = set()
        visiting: set[str] = set()

        def call_name(call: ast.Call) -> str:
            return dotted(
                next((k.value for k in call.keywords if k.arg == "_kind"), call.func)
            )

        def visit_helper(name: str) -> None:
            function = functions.get(name)
            if function is None:
                return
            args = function.args
            if (
                args.posonlyargs
                or args.args
                or args.kwonlyargs
                or args.vararg
                or args.kwarg
            ):
                reason = "parameterized declaration helper: " + name
                self.package_error(package, filename, reason)
                if declares_tests(function):
                    self.registration_error(filename, reason)
            elif name in visiting:
                reason = "recursive declaration helper: " + name
                self.package_error(package, filename, reason)
                if declares_tests(function):
                    self.registration_error(filename, reason)
            else:
                visiting.add(name)
                visit(function.body, dict(env))
                visiting.remove(name)

        def mutation_calls(node: ast.AST, local_env: dict[str, object]):
            if isinstance(node, ast.IfExp):
                yield from mutation_calls(node.test, local_env)
                try:
                    branch = (
                        node.body
                        if self.value(node.test, local_env, package)
                        else node.orelse
                    )
                except (Unsupported, TypeError):
                    yield from mutation_calls(node.body, local_env)
                    yield from mutation_calls(node.orelse, local_env)
                else:
                    yield from mutation_calls(branch, local_env)
            elif isinstance(node, ast.BoolOp):
                for operand in node.values:
                    yield from mutation_calls(operand, local_env)
                    try:
                        value = self.value(operand, local_env, package)
                    except (Unsupported, TypeError):
                        continue
                    if bool(value) == isinstance(node.op, ast.Or):
                        break
            else:
                if isinstance(node, ast.Call):
                    yield node
                for child in ast.iter_child_nodes(node):
                    yield from mutation_calls(child, local_env)

        def mutation_target(call: ast.Call, local_env: dict[str, object]):
            def mutable_receiver(target: ast.AST) -> bool:
                while isinstance(target, (ast.Attribute, ast.Subscript)):
                    target = target.value
                if isinstance(target, ast.IfExp):
                    try:
                        branch = (
                            target.body
                            if self.value(target.test, local_env, package)
                            else target.orelse
                        )
                    except (Unsupported, TypeError):
                        return mutable_receiver(target.body) or mutable_receiver(
                            target.orelse
                        )
                    return mutable_receiver(branch)
                return isinstance(target, ast.Name) and isinstance(
                    local_env.get(target.id), (list, UnsupportedValue)
                )

            if isinstance(call.func, ast.Attribute) and mutable_receiver(
                call.func.value
            ):
                return call.func.value
            return None

        def invalidate(target: ast.AST, local_env: dict[str, object], reason: str):
            while isinstance(target, (ast.Attribute, ast.Subscript)):
                target = target.value
            if isinstance(target, ast.IfExp):
                try:
                    branches = [
                        (
                            target.body
                            if self.value(target.test, local_env, package)
                            else target.orelse
                        )
                    ]
                except (Unsupported, TypeError):
                    branches = [target.body, target.orelse]
                for branch in branches:
                    invalidate(branch, local_env, reason)
                return
            if not isinstance(target, ast.Name):
                return
            old = local_env.get(target.id)
            if isinstance(old, UnsupportedValue) and old.expression not in reason:
                reason += "; previously " + old.expression
            aliases = [target.id]
            if isinstance(old, (list, UnsupportedValue)):
                aliases.extend(
                    name for name, value in local_env.items() if value is old
                )
            unsupported = UnsupportedValue(reason)
            for name in aliases:
                local_env[name] = unsupported

        def declares_tests(node: ast.AST, seen_helpers: set[str] | None = None) -> bool:
            seen_helpers = set() if seen_helpers is None else seen_helpers
            for child in ast.walk(node):
                if not isinstance(child, ast.Call):
                    continue
                name = call_name(child)
                if name.split(".")[-1] in PYTHON_TEST_KINDS:
                    return True
                if name in functions and name not in seen_helpers:
                    if declares_tests(functions[name], seen_helpers | {name}):
                        return True
                if name in imports and name not in seen_helpers:
                    helper, original = imports[name]
                    try:
                        tree = ast.parse(self.snapshot.read(helper))
                    except (KeyError, SyntaxError):
                        continue
                    for function in tree.body:
                        if (
                            isinstance(function, ast.FunctionDef)
                            and function.name == original
                        ):
                            if declares_tests(function, seen_helpers | {name}):
                                return True
            return False

        def invalidate_effects(
            node: ast.AST, local_env: dict[str, object], reason: str
        ):
            # An unevaluated block can create aliases before mutating a list.
            aliases = {
                name: {name}
                for name, value in local_env.items()
                if isinstance(value, (list, UnsupportedValue))
            }
            condition_env = dict(local_env)
            for child in ast.walk(node):
                if isinstance(child, ast.Name) and isinstance(
                    child.ctx, (ast.Store, ast.Del)
                ):
                    condition_env[child.id] = UnsupportedValue(reason)

            def possible_roots(target: ast.AST) -> set[str]:
                if isinstance(target, ast.Name):
                    return aliases.get(target.id, set())
                if isinstance(target, (ast.Attribute, ast.Subscript)):
                    return possible_roots(target.value)
                if isinstance(target, ast.IfExp):
                    try:
                        branch = (
                            target.body
                            if self.value(target.test, condition_env, package)
                            else target.orelse
                        )
                    except (Unsupported, TypeError):
                        return possible_roots(target.body) | possible_roots(
                            target.orelse
                        )
                    return possible_roots(branch)
                return set()

            def active_nodes(current: ast.AST):
                yield current
                if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    return
                if isinstance(current, (ast.If, ast.IfExp)):
                    yield from active_nodes(current.test)
                    try:
                        selected = (
                            current.body
                            if self.value(current.test, condition_env, package)
                            else current.orelse
                        )
                    except (Unsupported, TypeError):
                        selected = (
                            [current.body, current.orelse]
                            if isinstance(current, ast.IfExp)
                            else current.body + current.orelse
                        )
                    if isinstance(selected, ast.AST):
                        selected = [selected]
                    for child in selected:
                        yield from active_nodes(child)
                elif isinstance(current, ast.BoolOp):
                    for operand in current.values:
                        yield from active_nodes(operand)
                        try:
                            value = self.value(operand, condition_env, package)
                        except (Unsupported, TypeError):
                            continue
                        if bool(value) == isinstance(current.op, ast.Or):
                            break
                else:
                    for child in ast.iter_child_nodes(current):
                        yield from active_nodes(child)

            nodes = list(active_nodes(node))
            assignments = [
                child
                for child in nodes
                if isinstance(
                    child, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)
                )
            ]
            bindings = []
            for assignment in assignments:
                if (
                    isinstance(assignment, (ast.Assign, ast.AnnAssign))
                    and assignment.value is not None
                ):
                    targets = (
                        assignment.targets
                        if isinstance(assignment, ast.Assign)
                        else [assignment.target]
                    )
                    pending = [(target, assignment.value) for target in targets]
                    while pending:
                        target, value = pending.pop()
                        if isinstance(target, ast.Name):
                            bindings.append((target.id, value))
                        elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(
                            value, (ast.Tuple, ast.List)
                        ):
                            pending.extend(zip(target.elts, value.elts))
            changed = True
            while changed:
                changed = False
                for name, value in bindings:
                    roots = possible_roots(value)
                    old = aliases.setdefault(name, set())
                    if not roots <= old:
                        old.update(roots)
                        changed = True
            mutations = set()
            for child in nodes:
                if isinstance(child, ast.Call) and isinstance(
                    child.func, ast.Attribute
                ):
                    mutations.update(possible_roots(child.func.value))
            for assignment in assignments:
                targets = (
                    list(assignment.targets)
                    if isinstance(assignment, (ast.Assign, ast.Delete))
                    else [assignment.target]
                )
                while targets:
                    target = targets.pop()
                    if isinstance(target, (ast.Tuple, ast.List)):
                        targets.extend(target.elts)
                    elif isinstance(
                        target, (ast.Attribute, ast.Subscript)
                    ) or isinstance(assignment, ast.AugAssign):
                        mutations.update(possible_roots(target))
            list_mutations = any(
                isinstance(local_env.get(name), list) for name in mutations
            )
            for name in mutations:
                invalidate(ast.Name(id=name), local_env, reason)
            for assignment in assignments:
                targets = (
                    list(assignment.targets)
                    if isinstance(assignment, (ast.Assign, ast.Delete))
                    else [assignment.target]
                )
                while targets:
                    target = targets.pop()
                    if isinstance(target, ast.Name):
                        if isinstance(assignment, ast.AugAssign):
                            invalidate(target, local_env, reason)
                        else:
                            local_env[target.id] = UnsupportedValue(reason)
                    elif isinstance(target, (ast.Tuple, ast.List)):
                        targets.extend(target.elts)
            return bool(assignments or list_mutations)

        def visit(
            statements: list[ast.stmt],
            local_env: dict[str, object],
            registration_context: bool = False,
        ) -> str | None:
            registration_context = registration_context or any(
                declares_tests(node) for node in statements
            )
            for node in statements:
                if (
                    isinstance(node, ast.Assign)
                    and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                ):
                    try:
                        alias = (
                            local_env.get(node.value.id)
                            if isinstance(node.value, ast.Name)
                            else None
                        )
                        local_env[node.targets[0].id] = (
                            alias
                            if isinstance(alias, UnsupportedValue)
                            else self.value(node.value, local_env, package)
                        )
                    except (Unsupported, TypeError) as error:
                        expression = self.expression(node.value, local_env)
                        if str(error) not in expression:
                            expression += f" ({error})"
                        for call in mutation_calls(node.value, local_env):
                            target = mutation_target(call, local_env)
                            if target is not None:
                                invalidate(target, local_env, expression)
                        known = tuple(
                            self.partial_strings(node.value, local_env, package)
                        )
                        local_env[node.targets[0].id] = UnsupportedValue(
                            expression, known
                        )
                        if declares_tests(node.value):
                            self.registration_error(
                                filename,
                                "unsupported declaration expression: " + expression,
                            )
                elif isinstance(node, ast.AugAssign):
                    target = node.target
                    try:
                        if not isinstance(target, ast.Name):
                            raise Unsupported("non-name assignment target")
                        value = self.value(
                            ast.BinOp(left=target, op=node.op, right=node.value),
                            local_env,
                            package,
                        )
                        old = local_env[target.id]
                        if isinstance(old, list):
                            old[:] = value
                        else:
                            local_env[target.id] = value
                    except (Unsupported, TypeError) as error:
                        reason = f"{self.expression(node, local_env)} ({error})"
                        invalidate(target, local_env, reason)
                        self.package_error(
                            package,
                            filename,
                            "unsupported augmented assignment: " + reason,
                        )
                elif isinstance(node, ast.If):
                    try:
                        branch = (
                            node.body
                            if self.value(node.test, local_env, package)
                            else node.orelse
                        )
                    except (Unsupported, TypeError) as error:
                        reason = f"{self.expression(node, local_env)}; cannot evaluate {error}"
                        effects = invalidate_effects(node, local_env, reason)
                        transfers = any(
                            isinstance(child, (ast.Continue, ast.Break, ast.Return))
                            for child in ast.walk(node)
                        )
                        declarations = any(
                            isinstance(child, ast.Call)
                            and dotted(child.func) != "non_fbcode_target"
                            and (
                                call_name(child) in functions
                                or call_name(child) in imports
                                or call_name(child).split(".")[-1]
                                in {"python_library", *PYTHON_TEST_KINDS}
                            )
                            for child in ast.walk(node)
                        )
                        if effects or declarations or transfers:
                            self.package_error(
                                package, filename, "conditional declaration: " + reason
                            )
                        if declares_tests(node) or (transfers and registration_context):
                            self.registration_error(
                                filename, "conditional declaration: " + reason
                            )
                        if transfers:
                            return "unknown"
                    else:
                        flow = visit(branch, local_env, registration_context)
                        if flow:
                            return flow
                elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                    call = node.value
                    if dotted(call.func) == "non_fbcode_target":
                        continue
                    for nested in mutation_calls(call, local_env):
                        if nested is not call:
                            if declares_tests(nested):
                                self.registration_error(
                                    filename,
                                    "unsupported nested declaration: "
                                    + self.expression(call, local_env),
                                )
                            target = mutation_target(nested, local_env)
                            if target is not None:
                                invalidate(
                                    target,
                                    local_env,
                                    "unsupported nested mutation: "
                                    + self.expression(call, local_env),
                                )
                    target = mutation_target(call, local_env)
                    if target is not None:
                        try:
                            value = self.value(call.func.value, local_env, package)
                            if (
                                not isinstance(value, list)
                                or call.func.attr not in {"append", "extend"}
                                or len(call.args) != 1
                                or call.keywords
                            ):
                                raise Unsupported(ast.unparse(call))
                            argument = self.value(call.args[0], local_env, package)
                            if call.func.attr == "append":
                                value.append(argument)
                            elif isinstance(argument, list):
                                value.extend(argument)
                            else:
                                raise Unsupported("extend requires a static list")
                        except (Unsupported, TypeError) as error:
                            expression = self.expression(call, local_env)
                            if str(error) not in expression:
                                expression += f" ({error})"
                            invalidate(target, local_env, expression)
                        continue
                    name = call_name(call)
                    if name in functions or name in imports:
                        if call.args or any(k.arg != "_kind" for k in call.keywords):
                            reason = "parameterized declaration helper: " + name
                            self.package_error(package, filename, reason)
                            if declares_tests(call):
                                self.registration_error(filename, reason)
                        elif name in functions:
                            visit_helper(name)
                        else:
                            called.add(name)
                    else:
                        self.parse_rule(call, local_env, package, filename)
                elif isinstance(node, ast.For):
                    try:
                        if not isinstance(node.target, ast.Name):
                            raise Unsupported("non-name loop target")
                        items = self.strings(node.iter, local_env, package)
                    except (Unsupported, TypeError) as error:
                        reason = "unsupported declaration loop: " + self.expression(
                            node, local_env
                        )
                        if str(error) not in reason:
                            reason += f" ({error})"
                        self.package_error(package, filename, reason)
                        invalidate_effects(node, local_env, reason)
                        invalidate(node.target, local_env, reason)
                        if declares_tests(node):
                            self.registration_error(filename, reason)
                        if any(
                            isinstance(child, ast.Return) for child in ast.walk(node)
                        ):
                            if registration_context:
                                self.registration_error(filename, reason)
                            return "unknown"
                        continue
                    for item in items:
                        local_env[node.target.id] = item
                        flow = visit(node.body, local_env, registration_context)
                        if flow == "break":
                            break
                        if flow in {"return", "unknown"}:
                            return flow
                    else:
                        flow = visit(node.orelse, local_env, registration_context)
                        if flow:
                            return flow
                elif isinstance(node, (ast.Continue, ast.Break)):
                    return "continue" if isinstance(node, ast.Continue) else "break"
                elif isinstance(node, ast.Return):
                    if node.value is not None:
                        visit(
                            [ast.Expr(value=node.value)],
                            local_env,
                            registration_context,
                        )
                    return "return"
                elif isinstance(node, (ast.FunctionDef, ast.Pass)) or (
                    isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                ):
                    continue
                else:
                    if isinstance(node, ast.Expr):
                        try:
                            self.value(node.value, local_env, package)
                            continue
                        except (Unsupported, TypeError):
                            pass
                    reason = "unsupported statement: " + self.expression(
                        node, local_env
                    )
                    invalidate_effects(node, local_env, reason)
                    self.package_error(package, filename, reason)
                    if declares_tests(node):
                        self.registration_error(filename, reason)
            return None

        visit(tree.body, env)
        for name in sorted(selected or set()):
            visit_helper(name)
        needed: dict[str, set[str]] = {}
        for name in sorted(called):
            helper, original = imports[name]
            needed.setdefault(helper, set()).add(original)
        for helper, names in needed.items():
            self.parse_file(helper, package, seen, names)

    def get(self, label: str) -> Rule | None:
        package = label.removeprefix("//executorch/").split(":", 1)[0]
        self.load_package(package)
        return self.rules.get(label)

    def source_package(self, source: str) -> str | None:
        for parent in PurePosixPath(source).parents:
            package = str(parent)
            if package != "." and any(
                package + "/" + name in self.snapshot.paths
                for name in ("BUCK", "TARGETS")
            ):
                return package
        return None

    def uncertain_sources(self, source: str) -> bool:
        package = self.source_package(source)
        if package is None:
            return False
        self.load_package(package)
        return bool(self.package_errors.get(package)) or any(
            rule.label.startswith(label_for(package, ""))
            and any(error.startswith("srcs:") for error in rule.errors)
            for rule in self.rules.values()
        )

    def owners(self, source: str) -> set[str]:
        package = self.source_package(source)
        if package is None:
            return set()
        self.load_package(package)
        return {
            rule.label
            for rule in self.rules.values()
            if rule.kind == "python_library" and source in rule.sources
        }

    def reachable(self, start: Rule) -> tuple[set[str], set[Issue]]:
        visited, pending, errors = set(), [start.label], set()
        while pending:
            label = pending.pop()
            if label in visited:
                continue
            visited.add(label)
            rule = self.get(label)
            if rule is None:
                package = label.removeprefix("//executorch/").split(":", 1)[0]
                source = package + "/BUCK"
                errors.add(
                    Issue(
                        "cannot validate",
                        label,
                        source,
                        (
                            "unresolved scoped dependency: " + label
                            if is_scoped_label(label)
                            else "no supported declaration for " + label
                        ),
                        label,
                        severity=(
                            "warning"
                            if any(
                                error != "no in-repo build file"
                                for _, error in self.package_errors.get(package, [])
                            )
                            else validation_severity(source)
                        ),
                    )
                )
                continue
            if rule.kind not in {"python_library", *PYTHON_TEST_KINDS}:
                continue
            errors.update(
                Issue(
                    "cannot validate",
                    label,
                    rule.declaration_file,
                    error,
                    error,
                    severity="warning",
                )
                for error in rule.errors
            )
            pending.extend(rule.deps)
        return visited, errors


def python_imports(  # noqa: C901
    source: str, filename: str, snapshot: Snapshot
) -> set[tuple[str, str | None]]:
    results: set[tuple[str, str | None]] = set()

    def resolve(module: str) -> str | None:
        if not module.startswith("executorch."):
            return None
        path = module.removeprefix("executorch.").replace(".", "/")
        return next(
            (
                candidate
                for candidate in (path + ".py", path + "/__init__.py")
                if candidate in snapshot.paths
            ),
            None,
        )

    class Imports(ast.NodeVisitor):
        # ast.NodeVisitor dispatch requires these method names.
        # pylint: disable=invalid-name
        def visit_If(self, node: ast.If) -> None:
            if dotted(node.test) in {"TYPE_CHECKING", "typing.TYPE_CHECKING"}:
                for child in node.orelse:
                    self.visit(child)
            else:
                self.generic_visit(node)

        def visit_Import(self, node: ast.Import) -> None:
            for alias in node.names:
                if alias.name.startswith("executorch."):
                    results.add((alias.name, resolve(alias.name)))

        def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
            module = node.module or ""
            if node.level:
                package = ["executorch"] + list(PurePosixPath(filename).parent.parts)
                module = ".".join(
                    package[: len(package) - node.level + 1]
                    + ([module] if module else [])
                )
            if module != "executorch" and not module.startswith("executorch."):
                return
            for alias in node.names:
                child = module + "." + alias.name
                child_file = resolve(child)
                results.add(
                    (child, child_file) if child_file else (module, resolve(module))
                )

    Imports().visit(ast.parse(source, filename=filename))
    return results


def is_test_file(source: str, filename: str) -> bool:
    tree = ast.parse(source, filename=filename)
    function_types = (ast.FunctionDef, ast.AsyncFunctionDef)
    for node in tree.body:
        if isinstance(node, function_types) and node.name.startswith("test_"):
            if not any(
                dotted(d.func if isinstance(d, ast.Call) else d).endswith("fixture")
                for d in node.decorator_list
            ):
                return True
        if isinstance(node, ast.ClassDef) and (
            node.name.startswith("Test")
            or any(dotted(base).endswith("TestCase") for base in node.bases)
        ):
            if any(
                isinstance(child, function_types) and child.name.startswith("test")
                for child in node.body
            ):
                return True
    return False


def registered_tests(declarations: Declarations) -> tuple[set[str], set[Issue]]:
    alternate = Declarations(declarations.snapshot, is_oss=not declarations.is_oss)
    alternate.load_scope()
    registrations = {
        source
        for environment in (declarations, alternate)
        for rule in environment.rules.values()
        if rule.kind in PYTHON_TEST_KINDS and is_scoped_label(rule.label, TEST_SCOPE)
        for source in rule.sources
    }
    return (
        registrations,
        declarations.registration_errors | alternate.registration_errors,
    )


# pylint: disable-next=too-many-locals
def analyze(  # noqa: C901
    snapshot: Snapshot, declarations: Declarations | None = None
) -> set[Issue]:
    if declarations is None:
        declarations = Declarations(snapshot, is_oss=True)
    declarations.load_scope()
    issues: set[Issue] = set()
    libraries = [
        rule
        for rule in declarations.rules.values()
        if rule.kind in {"python_library", *PYTHON_TEST_KINDS}
        and is_scoped_label(rule.label)
    ]
    for library in libraries:
        reachable, incomplete = declarations.reachable(library)
        issues.update(incomplete)
        # Unknown local dependency expressions cannot prove a missing edge.
        if any(
            error.startswith(("deps:", "exported_deps:", "fbcode_deps:"))
            for error in library.errors
        ):
            continue
        for filename in sorted(library.sources):
            try:
                imports = python_imports(snapshot.read(filename), filename, snapshot)
            except (KeyError, SyntaxError) as error:
                issues.add(
                    Issue("cannot validate", library.label, filename, str(error))
                )
                continue
            for module, imported_file in imports:
                if imported_file in library.sources:
                    continue
                if imported_file is None:
                    issues.add(
                        Issue(
                            "cannot validate",
                            library.label,
                            filename,
                            "no in-repo source for " + module,
                            module,
                            "dependency",
                            validation_severity(
                                module.removeprefix("executorch.").replace(".", "/")
                            ),
                        )
                    )
                    continue
                owners = declarations.owners(imported_file)
                if owners & reachable:
                    continue
                if not owners:
                    issues.add(
                        Issue(
                            "cannot validate",
                            library.label,
                            filename,
                            "no supported python_library provider for " + module,
                            module,
                            "dependency",
                            (
                                "warning"
                                if declarations.uncertain_sources(imported_file)
                                else "error"
                            ),
                        )
                    )
                    continue
                detail = module + " requires " + " or ".join(sorted(owners))
                severity = "error"
                if incomplete:
                    detail += "; unresolved dependency declarations: " + ", ".join(
                        f"{issue.owner} ({issue.source}: {issue.detail})"
                        for issue in sorted(incomplete)
                    )
                    kind = "cannot validate"
                    severity = validation_severity(imported_file)
                else:
                    kind = "missing dependency"
                issues.add(
                    Issue(
                        kind,
                        library.label,
                        filename,
                        detail,
                        module,
                        "dependency",
                        severity,
                    )
                )
    registrations, registration_errors = registered_tests(declarations)
    issues.update(registration_errors)
    for filename in sorted(snapshot.paths):
        if filename.startswith(TEST_SCOPE + "/") and filename.endswith(".py"):
            try:
                actual_test = is_test_file(snapshot.read(filename), filename)
            except SyntaxError as error:
                issues.add(
                    Issue(
                        "cannot validate", "Arm test registration", filename, str(error)
                    )
                )
                continue
            if actual_test and filename not in registrations:
                issues.add(
                    Issue(
                        "unregistered test",
                        "Arm test registration",
                        filename,
                        "not emitted by a supported Python test target in either internal or OSS mode",
                        "",
                        "registration",
                        "warning",
                    )
                )
    # Dependency traversal and owner discovery load packages lazily.
    issues.update(
        Issue(
            "cannot validate",
            package,
            filename,
            error,
            error,
            severity="warning",
        )
        for package, errors in declarations.package_errors.items()
        for filename, error in errors
    )
    issues.update(
        Issue(
            "cannot validate",
            rule.label,
            rule.declaration_file,
            error,
            error,
            severity="warning",
        )
        for rule in declarations.rules.values()
        if rule.kind in {"python_library", *PYTHON_TEST_KINDS}
        for error in rule.errors
    )
    return issues


def compare(base: Snapshot, head: Snapshot) -> tuple[set[Issue], int]:  # noqa: C901
    previous = Declarations(base, is_oss=True)
    present = Declarations(head, is_oss=True)
    previous.load_scope()
    present.load_scope()
    while True:
        packages = previous.loaded | present.loaded
        for declarations in (previous, present):
            for package in sorted(packages):
                if any(
                    package + "/" + name in declarations.snapshot.paths
                    for name in ("BUCK", "TARGETS")
                ):
                    declarations.load_package(package)
        baseline, current = analyze(base, previous), analyze(head, present)
        if previous.loaded | present.loaded == packages:
            break
    previous_registrations, _ = registered_tests(previous)
    for issue in tuple(current):
        if (
            issue.kind != "unregistered test"
            or issue.source not in base.paths
            or issue.source not in previous_registrations
        ):
            continue
        try:
            if not is_test_file(base.read(issue.source), issue.source):
                continue
        except SyntaxError:
            continue
        current.remove(issue)
        current.add(
            replace(
                issue,
                detail="previously registered test is " + issue.detail,
                severity="error",
            )
        )
    for rule in previous.rules.values():
        if rule.kind != "python_library" or not is_scoped_label(rule.label):
            continue
        for source in rule.sources & head.paths:
            present.owners(source)
            if present.uncertain_sources(source):
                continue
            if not any(
                source in target.sources
                and target.kind
                in {"python_library", "python_test", "python_pytest", "python_unittest"}
                for target in present.rules.values()
            ):
                current.add(
                    Issue(
                        "cannot validate",
                        rule.label,
                        source,
                        "previously declared Python source has no supported owner in the head snapshot",
                        "source ownership",
                        "ownership",
                    )
                )
    # Resolving an opaque dependency must not turn an existing gap into a new
    # failure for an unrelated change. New imports/owners retain distinct keys.
    baseline.update(
        replace(issue, severity="error")
        for issue in tuple(baseline)
        if issue.category == "dependency" and issue.severity == "warning"
    )
    return current - baseline, len(current & baseline)


def print_report(regressions: set[Issue], unchanged: int) -> None:
    errors = sum(issue.severity == "error" for issue in regressions)
    status = "FAIL" if errors else "PASS"
    print(f"Arm Python Buck declaration check: {status}")
    print(f"  New errors: {errors}")
    print(f"  New warnings: {len(regressions) - errors}")
    print(f"  Existing issues unchanged: {unchanged}")
    wrapper = textwrap.TextWrapper(
        width=100, break_long_words=False, break_on_hyphens=False
    )
    for index, issue in enumerate(sorted(regressions), start=1):
        print(
            f"\n[{index}/{len(regressions)}] {issue.severity.upper()}: {issue.kind.capitalize()}"
        )
        print(f"  File: {issue.source}")
        owner_label = "Target" if issue.owner.startswith("//") else "Scope"
        print(f"  {owner_label}: {issue.owner}")
        detail, _, unresolved = issue.detail.partition(
            "; unresolved dependency declarations: "
        )
        wrapper.initial_indent = "  Detail: "
        wrapper.subsequent_indent = "          "
        print(wrapper.fill(detail))
        if unresolved:
            print("  Unresolved dependency declarations:")
            wrapper.initial_indent = "    "
            wrapper.subsequent_indent = "    "
            print(wrapper.fill(unresolved))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument(
        "--base", required=True, help="explicit pre-change Git revision"
    )
    parser.add_argument("--head", help="Git revision; omit to inspect the working tree")
    args = parser.parse_args(argv)
    try:
        regressions, unchanged = compare(
            GitSnapshot(args.repo.resolve(), args.base),
            GitSnapshot(args.repo.resolve(), args.head),
        )
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        print(f"Cannot validate Arm Python Buck declarations: {error}", file=sys.stderr)
        return 2
    print_report(regressions, unchanged)
    return 1 if any(issue.severity == "error" for issue in regressions) else 0


if __name__ == "__main__":
    raise SystemExit(main())
