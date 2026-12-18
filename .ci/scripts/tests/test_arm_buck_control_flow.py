# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import importlib.util
import sys
import unittest
from pathlib import Path


path = Path(__file__).resolve().parents[1] / "check_arm_buck_declarations.py"
spec = importlib.util.spec_from_file_location("arm_buck_control_checker", path)
assert spec is not None and spec.loader is not None
checker = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = checker
spec.loader.exec_module(checker)

PACKAGE = "backends/arm/test"
BUILD = PACKAGE + "/BUCK"
FIRST = "ops/test_first.py"
SECOND = "ops/test_second.py"


def snapshot(body):
    return checker.Snapshot(
        {
            BUILD: body,
            PACKAGE + "/" + FIRST: "def test_first(): pass\n",
            PACKAGE + "/" + SECOND: "def test_second(): pass\n",
        }
    )


def loop(guard="", kind="python_pytest", variable="test_file"):
    return (
        "def define_tests():\n"
        f"    test_files = [{FIRST!r}, {SECOND!r}]\n"
        f"    for {variable} in test_files:\n"
        + guard
        + f"        {kind}(name={variable}, srcs=[{variable}])\n"
        "define_tests()\n"
    )


def declarations(body):
    result = checker.Declarations(snapshot(body), is_oss=True)
    result.load_scope()
    return result


def emitted(result):
    return {
        source
        for rule in result.rules.values()
        if rule.kind in checker.PYTHON_TEST_KINDS
        for source in rule.sources
    }


class ControlFlowTests(unittest.TestCase):
    def test_continue_deregisters_skipped_test(self):
        for condition in (
            f"test_file == {FIRST!r}",
            f"test_file in [{FIRST!r}]",
            f"test_file not in [{SECOND!r}]",
        ):
            with self.subTest(condition=condition):
                body = loop(f"        if {condition}:\n            continue\n")
                self.assertEqual({PACKAGE + "/" + SECOND}, emitted(declarations(body)))
                issues, _ = checker.compare(snapshot(loop()), snapshot(body))
                self.assertTrue(
                    any(
                        issue.kind == "unregistered test"
                        and issue.source == PACKAGE + "/" + FIRST
                        and issue.severity == "error"
                        for issue in issues
                    )
                )

    def test_membership_in_named_skip_list(self):
        body = loop("        if test_file in _SKIP:\n            continue\n")
        body = f"_SKIP = [{FIRST!r}]\n" + body
        self.assertEqual({PACKAGE + "/" + SECOND}, emitted(declarations(body)))

    def test_break_stops_loop_and_skips_else(self):
        body = loop(f"        if test_file == {SECOND!r}:\n            break\n")
        body = body.replace(
            "define_tests()\n",
            "    else:\n"
            f"        python_pytest(name='else', srcs=[{SECOND!r}])\n"
            "define_tests()\n",
        )
        self.assertEqual({PACKAGE + "/" + FIRST}, emitted(declarations(body)))

    def test_return_stops_helper_but_not_caller(self):
        body = loop("        return\n")
        body += f"python_pytest(name='caller', srcs=[{SECOND!r}])\n"
        self.assertEqual({PACKAGE + "/" + SECOND}, emitted(declarations(body)))
        body = loop().replace("    test_files =", "    return\n    test_files =")
        self.assertEqual(set(), emitted(declarations(body)))

    def test_unknown_control_flow_is_registration_error(self):
        for transfer in ("continue", "break", "return"):
            with self.subTest(transfer=transfer):
                body = loop(
                    f"        if test_file in UNKNOWN:\n            {transfer}\n"
                )
                result = declarations(body)
                self.assertEqual(set(), emitted(result))
                self.assertTrue(
                    any(
                        issue.category == "registration"
                        and issue.severity == "error"
                        and transfer in issue.detail
                        and "UNKNOWN" in issue.detail
                        for issue in result.registration_errors
                    )
                )

    def test_unknown_guarded_helper_is_registration_error(self):
        body = (
            "def emit_test():\n"
            f"    python_unittest(name='one', srcs=[{FIRST!r}])\n"
            "if UNKNOWN:\n"
            "    emit_test()\n"
        )
        result = declarations(body)
        self.assertTrue(result.registration_errors)
        self.assertEqual(set(), emitted(result))

    def test_loop_name_and_rule_kind_do_not_change_registration(self):
        for kind in sorted(checker.PYTHON_TEST_KINDS):
            with self.subTest(kind=kind):
                result = declarations(loop(kind=kind, variable="source"))
                self.assertEqual(
                    {PACKAGE + "/" + FIRST, PACKAGE + "/" + SECOND}, emitted(result)
                )
                self.assertEqual({}, result.package_errors)

    def test_unknown_loop_invalidates_mutated_aliases(self):
        body = (
            "deps = [':old']\n"
            "alias = deps\n"
            "for dep in UNKNOWN:\n"
            "    alias.append(dep)\n"
            "python_library(name='lib', srcs=[], deps=deps)\n"
        )
        result = declarations(body)
        rule = result.rules[checker.label_for(PACKAGE, "lib")]
        self.assertEqual(set(), rule.deps)
        self.assertTrue(any("alias.append(dep)" in error for error in rule.errors))
        before = snapshot(body)
        after = snapshot(body.replace("alias.append(dep)", "alias.extend(dep)"))
        issues, _ = checker.compare(before, after)
        self.assertTrue(any("alias.extend(dep)" in issue.detail for issue in issues))

    def test_unknown_block_invalidates_aliases_created_in_body(self):
        for block in ("for dep in UNKNOWN:", "if UNKNOWN:"):
            for binding, mutation in (
                ("alias = deps", "alias.append(':new')"),
                ("alias = deps\n    second = alias", "second.append(':new')"),
                ("alias, unused = deps, []", "alias.append(':new')"),
                ("alias = deps", "alias[0] = ':new'"),
                ("alias = deps", "alias += [':new']"),
            ):
                with self.subTest(block=block, binding=binding, mutation=mutation):
                    body = (
                        "deps = [':old']\n"
                        f"{block}\n    {binding}\n    {mutation}\n"
                        "python_library(name='lib', srcs=[], deps=deps)\n"
                    )
                    result = declarations(body)
                    rule = result.rules[checker.label_for(PACKAGE, "lib")]
                    self.assertEqual(set(), rule.deps)
                    self.assertTrue(any(mutation in error for error in rule.errors))

    def test_unknown_loop_does_not_invalidate_inactive_alias_mutation(self):
        for condition in ("False", "runtime.is_oss == False"):
            with self.subTest(condition=condition):
                result = declarations(
                    "deps = [':old']\n"
                    "for dep in UNKNOWN:\n"
                    f"    if {condition}:\n"
                    "        alias = deps\n"
                    "        alias.append(dep)\n"
                    "python_library(name='lib', srcs=[], deps=deps)\n"
                )
                rule = result.rules[checker.label_for(PACKAGE, "lib")]
                self.assertEqual({checker.label_for(PACKAGE, "old")}, rule.deps)
                self.assertEqual([], rule.errors)

    def test_conditional_mutation_receivers_do_not_keep_stale_sources(self):
        for statement in (
            "(srcs if True else []).pop()",
            "(srcs if UNKNOWN else []).pop()",
            "(srcs if True else [])[0] = 'ops/test_second.py'",
            "(srcs if UNKNOWN else [])[0] = 'ops/test_second.py'",
        ):
            with self.subTest(statement=statement):
                result = declarations(
                    f"srcs = [{FIRST!r}]\n{statement}\n"
                    "python_test(name='test', srcs=srcs)\n"
                )
                self.assertEqual(set(), emitted(result))
                self.assertTrue(result.registration_errors)

    def test_unknown_conditional_receiver_invalidates_both_possible_lists(self):
        result = declarations(
            f"first = [{FIRST!r}]\nsecond = [{SECOND!r}]\n"
            "(first if UNKNOWN else second).pop()\n"
            "python_test(name='first', srcs=first)\n"
            "python_test(name='second', srcs=second)\n"
        )
        self.assertEqual(set(), emitted(result))
        self.assertEqual(2, len(result.registration_errors))

    def test_inactive_conditional_receiver_does_not_invalidate_sources(self):
        result = declarations(
            f"srcs = [{FIRST!r}]\n"
            "(srcs if False else []).append('unused')\n"
            "python_test(name='test', srcs=srcs)\n"
        )
        self.assertEqual({PACKAGE + "/" + FIRST}, emitted(result))
        self.assertEqual(set(), result.registration_errors)

    def test_unknown_loop_invalidates_assignments(self):
        result = declarations(
            "srcs = ['ops/test_first.py']\n"
            "for dep in UNKNOWN:\n"
            "    srcs = []\n"
            "python_test(name='test', srcs=srcs)\n"
        )
        self.assertEqual(set(), emitted(result))
        self.assertTrue(result.registration_errors)

    def test_unmodeled_assignment_cannot_retain_stale_sources(self):
        for statement in (
            "srcs[0] = 'ops/test_second.py'",
            "srcs, deps = [], []",
            "del srcs[0]",
            "[srcs.pop() for unused in ['one']]",
        ):
            with self.subTest(statement=statement):
                result = declarations(
                    f"srcs = [{FIRST!r}]\n{statement}\n"
                    "python_test(name='test', srcs=srcs)\n"
                )
                self.assertEqual(set(), emitted(result))
                self.assertTrue(result.registration_errors)
                self.assertTrue(
                    any(
                        "unsupported statement" in error
                        for errors in result.package_errors.values()
                        for _, error in errors
                    )
                )

    def test_expression_comprehension_is_not_silently_ignored(self):
        result = declarations(
            "[python_test(name=source, srcs=[source]) " f"for source in [{FIRST!r}]]\n"
        )
        self.assertTrue(result.registration_errors)
        self.assertEqual(set(), emitted(result))

    def test_partial_inline_dependencies_keep_static_operands(self):
        body = "python_library(name='lib', srcs=[], deps=[':one'] + select({'DEFAULT': []}))\n"
        result = declarations(body)
        rule = result.rules[checker.label_for(PACKAGE, "lib")]
        self.assertEqual({checker.label_for(PACKAGE, "one")}, rule.deps)
        self.assertTrue(any("[':one'] + select" in error for error in rule.errors))
        changed = declarations(body.replace(":one", ":two"))
        self.assertNotEqual(rule.errors, changed.rules[rule.label].errors)

    def test_partial_named_dependencies_keep_values_in_identity(self):
        body = (
            "_COMMON = [':one']\n"
            "deps = _COMMON + select({'DEFAULT': []})\n"
            "alias = deps\n"
            "python_library(name='lib', srcs=[], deps=alias)\n"
        )
        result = declarations(body)
        rule = result.rules[checker.label_for(PACKAGE, "lib")]
        self.assertEqual({checker.label_for(PACKAGE, "one")}, rule.deps)
        self.assertTrue(any("_COMMON = [':one']" in error for error in rule.errors))
        changed = declarations(body.replace(":one", ":two"))
        self.assertNotEqual(rule.errors, changed.rules[rule.label].errors)
        issues, _ = checker.compare(
            snapshot(body), snapshot(body.replace(":one", ":two"))
        )
        self.assertTrue(any("_COMMON = [':two']" in issue.detail for issue in issues))

    def test_unknown_mutation_does_not_retain_partial_alias_dependencies(self):
        result = declarations(
            "shared = [':old']\n"
            "deps = shared + unknown(shared.pop())\n"
            "python_library(name='lib', srcs=[], deps=deps)\n"
        )
        self.assertEqual(set(), result.rules[checker.label_for(PACKAGE, "lib")].deps)

    def test_irrelevant_helpers_and_metadata_are_not_errors(self):
        result = declarations(
            'load("@external//:defs.bzl", "runtime")\n'
            'oncall("executorch")\n'
            "def unused():\n    return UNKNOWN\n"
            'def define_targets():\n    "docstring"\n    pass\n'
            "define_targets()\n"
        )
        self.assertEqual({}, result.package_errors)
        self.assertEqual(set(), result.registration_errors)


if __name__ == "__main__":
    unittest.main()
