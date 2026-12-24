# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import importlib.util
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


def load_checker():
    path = Path(__file__).resolve().parents[1] / "check_arm_buck_declarations.py"
    spec = importlib.util.spec_from_file_location("check_arm_buck_declarations", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


checker = load_checker()
Declarations = checker.Declarations
Snapshot = checker.Snapshot
analyze = checker.analyze
compare = checker.compare
glob_match = checker.glob_match

SCOPE = "backends/arm/test"
TESTER = SCOPE + "/tester/runner.py"
BUCK = SCOPE + "/BUCK"
TARGETS = SCOPE + "/targets.bzl"
ARM_TEST_REGISTRATION = (
    'load(":targets.bzl", "define_arm_tests")\n'
    "fbcode_target(_kind=define_arm_tests)\n"
)
ARM_TEST_LOOP = (
    "    for test_file in test_files:\n"
    "        python_pytest(name=test_file, srcs=[test_file])\n"
)


def library(name, sources, deps="[]"):
    return f"fbcode_target(_kind=runtime.python_library, name={name!r}, srcs={sources}, deps={deps})\n"


def fixture():
    return {
        BUCK: library(
            "arm_tester_lib",
            'glob(["tester/*.py"], exclude=["tester/excluded.py"])',
            '["//executorch/exir:umbrella"]',
        )
        + ARM_TEST_REGISTRATION,
        TESTER: "from executorch.exir.schema import Tensor\n",
        TARGETS: 'def define_arm_tests():\n    test_files = []\n    test_files += native.glob(["passes/test_*.py"])\n'
        + ARM_TEST_LOOP,
        "exir/BUCK": library("umbrella", "[]", '[":schema"]')
        + library("schema", '["schema.py"]'),
        "exir/schema.py": "class Tensor: pass\n",
        "devtools/pte_tool/BUCK": library(
            "diff_pte_lib", '["diff_pte.py"]', '["//executorch/exir:schema"]'
        )
        + 'runtime.python_binary(name="diff_pte", srcs=["diff_pte.py"])\n',
        "devtools/pte_tool/diff_pte.py": "class PTEDiffResult: pass\n",
    }


def regressions(before, after):
    return compare(Snapshot(before), Snapshot(after))[0]


def generated_test_fixture():
    files = fixture()
    files[TARGETS] = (
        "def define_arm_tests():\n"
        '    test_files = ["misc/test_schema.py", "misc/test_diff.py"]\n'
        "    for test_file in test_files:\n"
        "        test_file_name = paths.basename(test_file)\n"
        '        test_name = test_file_name.replace("test_", "").replace(".py", "")\n'
        "        python_pytest(\n"
        "            name=test_name, srcs=[test_file],\n"
        '            deps=(["//executorch/exir:umbrella"]\n'
        '                  if test_file == "misc/test_schema.py" else\n'
        '                  ["//executorch/devtools/pte_tool:diff_pte_lib"]),\n'
        "        )\n"
    )
    files[SCOPE + "/misc/test_schema.py"] = (
        "from executorch.exir.schema import Tensor\n" "def test_schema():\n    pass\n"
    )
    files[SCOPE + "/misc/test_diff.py"] = (
        "from executorch.devtools.pte_tool.diff_pte import PTEDiffResult\n"
        "def test_diff():\n    pass\n"
    )
    return files


# Each test covers an independent declaration regression.
# pylint: disable-next=too-many-public-methods
class DeclarationTests(unittest.TestCase):
    def test_known_missing_import_and_registration_then_metadata_fix(self):
        before = fixture()
        after = dict(before)
        after[
            TESTER
        ] += "from executorch.devtools.pte_tool.diff_pte import PTEDiffResult\n"
        after[SCOPE + "/tester/pte_diff_utils.py"] = (
            "from executorch.devtools.pte_tool.diff_pte import PTEDiffResult\n"
            "from executorch.exir.schema import Tensor\n"
        )
        test = SCOPE + "/misc/test_diff_pte.py"
        after[test] = "def test_diff_pte():\n    assert True\n"
        issues = regressions(before, after)
        self.assertEqual(3, len(issues))
        self.assertEqual(2, sum(i.kind == "missing dependency" for i in issues))
        self.assertTrue(
            any(i.kind == "unregistered test" and i.source == test for i in issues)
        )
        self.assertTrue(
            all(
                "diff_pte_lib" in i.detail
                for i in issues
                if i.kind == "missing dependency"
            )
        )
        after[BUCK] = (
            library(
                "arm_tester_lib",
                'glob(["tester/*.py"], exclude=["tester/excluded.py"])',
                '["//executorch/exir:umbrella", "//executorch/devtools/pte_tool:diff_pte_lib"]',
            )
            + ARM_TEST_REGISTRATION
        )
        after[TARGETS] = after[TARGETS].replace(
            ARM_TEST_LOOP,
            '    test_files += ["misc/test_diff_pte.py"]\n' + ARM_TEST_LOOP,
        )
        self.assertEqual(set(), regressions(before, after))

    def test_transitive_dependency_and_cycle_are_valid(self):
        files = fixture()
        files["exir/BUCK"] += library("cycle", "[]", '[":umbrella"]')
        files["exir/BUCK"] = files["exir/BUCK"].replace(
            'deps=[":schema"]', 'deps=[":schema", ":cycle"]'
        )
        self.assertEqual(set(), analyze(Snapshot(files)))

    def test_dependency_deletion_without_python_change_fails(self):
        before = fixture()
        after = dict(before)
        after[BUCK] = library("arm_tester_lib", 'glob(["tester/*.py"])')
        issues = regressions(before, after)
        self.assertEqual(1, len(issues))
        self.assertIn("//executorch/exir:schema", next(iter(issues)).detail)

    def test_existing_gaps_do_not_mask_different_new_gap(self):
        before = fixture()
        before[BUCK] = library("arm_tester_lib", 'glob(["tester/*.py"])')
        after = dict(before)
        after[
            TESTER
        ] += "from executorch.devtools.pte_tool.diff_pte import PTEDiffResult\n"
        issues = regressions(before, after)
        self.assertEqual(1, len(issues))
        self.assertIn("diff_pte_lib", next(iter(issues)).detail)

    def test_python_binary_is_not_an_import_provider(self):
        files = fixture()
        files[TESTER] = (
            "from executorch.devtools.pte_tool.diff_pte import PTEDiffResult\n"
        )
        files["devtools/pte_tool/BUCK"] = (
            'runtime.python_binary(name="diff_pte", srcs=["diff_pte.py"])\n'
        )
        issues = analyze(Snapshot(files))
        self.assertTrue(
            any(
                i.kind == "cannot validate"
                and "no supported python_library provider" in i.detail
                for i in issues
            )
        )

    def test_oss_branch_is_not_union_of_incompatible_deps(self):
        files = fixture()
        files[BUCK] = library(
            "arm_tester_lib",
            'glob(["tester/*.py"])',
            '["//executorch/exir:umbrella"] if not runtime.is_oss else []',
        )
        issues = analyze(Snapshot(files))
        self.assertTrue(any(i.kind == "missing dependency" for i in issues))
        files[BUCK] = files[BUCK].replace(
            "if not runtime.is_oss else", "if runtime.is_oss else"
        )
        self.assertEqual(set(), analyze(Snapshot(files)))

    def test_unknown_deps_fail_instead_of_becoming_empty(self):
        before = fixture()
        after = dict(before)
        after[BUCK] = library(
            "arm_tester_lib", 'glob(["tester/*.py"])', "choose_dependencies()"
        )
        issues = regressions(before, after)
        self.assertTrue(
            any(
                i.kind == "cannot validate" and "choose_dependencies" in i.detail
                for i in issues
            )
        )

    def test_unknown_sources_fail_instead_of_disappearing(self):
        before = fixture()
        after = dict(before)
        after[BUCK] = library("arm_tester_lib", "choose_sources()")
        issues = regressions(before, after)
        self.assertTrue(
            any(
                i.kind == "cannot validate" and "choose_sources" in i.detail
                for i in issues
            )
        )

    def test_unknown_conditional_rule_fails(self):
        before = fixture()
        after = dict(before)
        after[BUCK] += (
            'if native.read_config("mode", "value"):\n'
            '    runtime.python_library(name="conditional", srcs=["extra.py"])\n'
        )
        issues = regressions(before, after)
        self.assertTrue(
            any(
                i.kind == "cannot validate" and "conditional declaration" in i.detail
                for i in issues
            )
        )

    def test_unknown_conditional_assignments_invalidate_sources_and_dependencies(self):
        for attribute, value in (
            ("srcs", '["tester/runner.py"]'),
            ("deps", '["//executorch/exir:umbrella"]'),
        ):
            for assignment in ("= []", "+= []"):
                with self.subTest(attribute=attribute, assignment=assignment):
                    files = fixture()
                    declaration = library(
                        "arm_tester_lib",
                        attribute if attribute == "srcs" else '["tester/runner.py"]',
                        (
                            attribute
                            if attribute == "deps"
                            else '["//executorch/exir:umbrella"]'
                        ),
                    )
                    files[BUCK] = (
                        f"{attribute} = {value}\n"
                        'if native.read_config("x", "y") == "1":\n'
                        f"    {attribute} {assignment}\n"
                        + declaration
                        + ARM_TEST_REGISTRATION
                    )
                    declarations = Declarations(Snapshot(files))
                    rule = declarations.get("//executorch/" + SCOPE + ":arm_tester_lib")
                    self.assertEqual(
                        set(), rule.sources if attribute == "srcs" else rule.deps
                    )
                    issues = analyze(Snapshot(files))
                    self.assertTrue(
                        any(
                            "conditional declaration" in issue.detail
                            for issue in issues
                        )
                    )
                    self.assertTrue(
                        any(
                            issue.detail.startswith(attribute + ":") for issue in issues
                        )
                    )
                    self.assertFalse(
                        any(issue.kind == "missing dependency" for issue in issues)
                    )

    def test_unknown_conditional_assignments_in_both_branches_are_invalidated(self):
        files = fixture()
        files[BUCK] = (
            'srcs = ["tester/runner.py"]\n'
            'deps = ["//executorch/exir:umbrella"]\n'
            "if configured():\n"
            '    srcs = ["extra.py"]\n'
            "else:\n"
            "    deps += []\n"
            + library("arm_tester_lib", "srcs", "deps")
            + ARM_TEST_REGISTRATION
        )
        declarations = Declarations(Snapshot(files))
        rule = declarations.get("//executorch/" + SCOPE + ":arm_tester_lib")
        self.assertEqual(set(), rule.sources)
        self.assertEqual(set(), rule.deps)
        self.assertTrue(any("srcs:" in error for error in rule.errors))
        self.assertTrue(any("deps:" in error for error in rule.errors))

    def test_helpers_are_not_registered_by_filename_alone(self):
        before = fixture()
        after = dict(before)
        after[SCOPE + "/misc/test_helpers.py"] = "def make_payload():\n    return b''\n"
        self.assertEqual(set(), regressions(before, after))
        after[
            SCOPE + "/misc/test_helpers.py"
        ] += "class TestPayload:\n    def test_payload(self):\n        pass\n"
        self.assertTrue(
            any(i.kind == "unregistered test" for i in regressions(before, after))
        )

    def test_unittest_class_and_glob_registered_pytest_function(self):
        files = fixture()
        files[SCOPE + "/passes/test_registered.py"] = (
            "def test_operation():\n    pass\n"
        )
        files[SCOPE + "/misc/unusual_name.py"] = (
            "import unittest\nclass Case(unittest.TestCase):\n    def test_stuff(self):\n        pass\n"
        )
        issues = analyze(Snapshot(files))
        self.assertEqual(1, len(issues))
        self.assertEqual(SCOPE + "/misc/unusual_name.py", next(iter(issues)).source)

    def test_type_checking_only_import_is_not_runtime_requirement(self):
        files = fixture()
        files[
            TESTER
        ] += "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from executorch.missing import Whatever\n"
        self.assertEqual(set(), analyze(Snapshot(files)))

    def test_glob_exclude_and_relative_intralibrary_import(self):
        files = fixture()
        files[TESTER] += "from .helper import answer\n"
        files[SCOPE + "/tester/helper.py"] = "answer = 42\n"
        files[SCOPE + "/tester/excluded.py"] = "from executorch.missing import Nope\n"
        self.assertEqual(set(), analyze(Snapshot(files)))
        self.assertFalse(glob_match("tester/sub/deep.py", "tester/*.py"))
        self.assertTrue(glob_match("tester/helper.py", "tester/**/*.py"))
        self.assertTrue(glob_match("tester/sub/deep.py", "tester/**/*.py"))

    def test_from_package_submodule_import(self):
        files = fixture()
        files[TESTER] = "from executorch.exir import schema\n"
        self.assertEqual(set(), analyze(Snapshot(files)))

    def test_only_called_local_declaration_helpers_create_providers(self):
        files = fixture()
        files["exir/BUCK"] = (
            'load(":targets.bzl", "define_common_targets")\ndefine_common_targets()\n'
        )
        files["exir/targets.bzl"] = (
            "def define_common_targets():\n    "
            + library("umbrella", "[]", '[":schema"]')
            + "    "
            + library("schema", '["schema.py"]')
            + "def define_unused():\n    "
            + library("ghost", '["ghost.py"]')
        )
        files["exir/ghost.py"] = "x = 1\n"
        declarations = Declarations(Snapshot(files))
        self.assertIsNone(declarations.get("//executorch/exir:ghost"))
        self.assertEqual(set(), analyze(Snapshot(files)))

    def test_boolean_expressions_short_circuit_and_preserve_operand_values(self):
        declarations = Declarations(Snapshot({}))
        for expression, expected in (
            ("runtime.is_oss and unsupported()", False),
            ("not runtime.is_oss or unsupported()", True),
            ('[] or ["schema.py"]', ["schema.py"]),
            ('["schema.py"] and []', []),
            ('[] or False or ["schema.py"]', ["schema.py"]),
        ):
            with self.subTest(expression=expression):
                self.assertEqual(
                    expected,
                    declarations.value(
                        checker.ast.parse(expression, mode="eval").body, {}, SCOPE
                    ),
                )
        for expression in ("False or unsupported()", "True and unsupported()"):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(checker.Unsupported, "unsupported"):
                    declarations.value(
                        checker.ast.parse(expression, mode="eval").body, {}, SCOPE
                    )

    def test_short_circuit_condition_does_not_reject_valid_declarations(self):
        files = fixture()
        files[BUCK] = (
            'if runtime.is_oss or native.read_config("mode", "value"):\n'
            + "    "
            + files[BUCK]
        )
        self.assertEqual(set(), analyze(Snapshot(files)))

    def test_only_active_local_or_imported_helpers_create_providers(self):
        for imported in (False, True):
            for condition, active in (
                ("runtime.is_oss", True),
                ("not runtime.is_oss", False),
            ):
                with self.subTest(imported=imported, condition=condition):
                    files = fixture()
                    helper = "def define_schema():\n    " + library(
                        "schema", '["schema.py"]'
                    )
                    if imported:
                        files["exir/BUCK"] = (
                            'load(":targets.bzl", declare="define_schema")\n'
                        )
                        files["exir/targets.bzl"] = helper
                        call = "declare()"
                    else:
                        files["exir/BUCK"] = helper
                        call = "define_schema()"
                    files["exir/BUCK"] += (
                        library("umbrella", "[]", '[":schema"]')
                        + f"if {condition}:\n    {call}\n"
                    )
                    declarations = Declarations(Snapshot(files), is_oss=True)
                    self.assertEqual(
                        active, declarations.get("//executorch/exir:schema") is not None
                    )
                    issues = analyze(Snapshot(files))
                    if active:
                        self.assertEqual(set(), issues)
                    else:
                        self.assertTrue(
                            any(
                                "no supported python_library provider" in issue.detail
                                for issue in issues
                            )
                        )

    def test_inactive_helpers_do_not_add_spurious_declaration_errors(self):
        for imported in (False, True):
            with self.subTest(imported=imported):
                files = fixture()
                helper = "def define_oss():\n    " + library(
                    "oss", "unsupported_sources()"
                )
                if imported:
                    files[BUCK] += 'load(":helpers.bzl", "define_oss")\n'
                    files[SCOPE + "/helpers.bzl"] = helper
                else:
                    files[BUCK] += helper
                files[BUCK] += "if not runtime.is_oss:\n    define_oss()\n"
                self.assertEqual(set(), analyze(Snapshot(files)))

    def test_nested_local_helper_calls_preserve_oss_branch(self):
        files = fixture()
        files["exir/BUCK"] = (
            "def define_schema():\n    "
            + library("schema", '["schema.py"]')
            + "def define_all():\n    "
            + library("umbrella", "[]", '[":schema"]')
            + "    if runtime.is_oss:\n        define_schema()\n"
            + "fbcode_target(_kind=define_all)\n"
        )
        self.assertEqual(set(), analyze(Snapshot(files)))

    def test_parameterized_helpers_warn_clearly_only_when_called(self):
        for imported in (False, True):
            for condition, active in (
                ("runtime.is_oss", True),
                ("not runtime.is_oss", False),
            ):
                with self.subTest(imported=imported, condition=condition):
                    before = fixture()
                    after = dict(before)
                    helper = (
                        "def declare(name, srcs):\n"
                        + "    runtime.python_library(name=name, srcs=srcs)\n"
                    )
                    if imported:
                        after[BUCK] += 'load(":helpers.bzl", "declare")\n'
                        after[SCOPE + "/helpers.bzl"] = helper
                    else:
                        after[BUCK] += helper
                    after[
                        BUCK
                    ] += f'if {condition}:\n    declare("extra", ["extra.py"])\n'
                    after[SCOPE + "/extra.py"] = (
                        "from executorch.missing import value\n"
                    )
                    issues = regressions(before, after)
                    if active:
                        self.assertTrue(
                            any(
                                issue.kind == "cannot validate"
                                and issue.severity == "warning"
                                and "parameterized declaration helper: declare"
                                in issue.detail
                                for issue in issues
                            )
                        )
                    else:
                        self.assertEqual(set(), issues)

    def test_internal_wrapper_selection_applies_to_helpers(self):
        for imported in (False, True):
            for wrapper, active in (
                ("fbcode_target", True),
                ("non_fbcode_target", False),
            ):
                with self.subTest(imported=imported, wrapper=wrapper):
                    files = fixture()
                    helper = "def define_extra():\n    " + library(
                        "extra", '["extra.py"]'
                    )
                    if imported:
                        files[BUCK] += 'load(":helpers.bzl", "define_extra")\n'
                        files[SCOPE + "/helpers.bzl"] = helper
                    else:
                        files[BUCK] += helper
                    files[BUCK] += f"{wrapper}(_kind=define_extra)\n"
                    declarations = Declarations(Snapshot(files))
                    self.assertEqual(
                        active,
                        declarations.get("//executorch/" + SCOPE + ":extra")
                        is not None,
                    )

    def test_parameterized_helper_definition_is_rejected_without_arguments(self):
        for imported in (False, True):
            for parameters in ('name="extra"', "*names", "**options"):
                with self.subTest(imported=imported, parameters=parameters):
                    files = fixture()
                    helper = f"def define_extra({parameters}):\n    " + library(
                        "extra", '["extra.py"]'
                    )
                    if imported:
                        files[BUCK] += 'load(":helpers.bzl", "define_extra")\n'
                        files[SCOPE + "/helpers.bzl"] = helper
                    else:
                        files[BUCK] += helper
                    files[BUCK] += "define_extra()\n"
                    self.assertTrue(
                        any(
                            issue.kind == "cannot validate"
                            and "parameterized declaration helper: define_extra"
                            in issue.detail
                            for issue in analyze(Snapshot(files))
                        )
                    )

    def test_recursive_helper_fails_clearly(self):
        files = fixture()
        files[BUCK] += "def define_extra():\n    define_extra()\ndefine_extra()\n"
        self.assertTrue(
            any(
                issue.kind == "cannot validate"
                and "recursive declaration helper: define_extra" in issue.detail
                for issue in analyze(Snapshot(files))
            )
        )

    def test_unknown_helper_condition_fails_instead_of_inventing_provider(self):
        files = fixture()
        files[BUCK] += (
            "def define_extra():\n    "
            + library("extra", '["extra.py"]')
            + 'if native.read_config("mode", "value"):\n    define_extra()\n'
        )
        issues = analyze(Snapshot(files))
        self.assertTrue(
            any(
                issue.kind == "cannot validate"
                and "conditional declaration" in issue.detail
                for issue in issues
            )
        )

    def test_unresolvable_new_inrepo_module_fails_clearly(self):
        before = fixture()
        after = dict(before)
        after[TESTER] += "from executorch.generated_unknown import value\n"
        issues = regressions(before, after)
        self.assertEqual(1, len(issues))
        self.assertEqual("cannot validate", next(iter(issues)).kind)

    def test_glob_does_not_cross_buck_package(self):
        files = fixture()
        files[BUCK] = library(
            "arm_tester_lib",
            'glob(["tester/**/*.py"])',
            '["//executorch/exir:umbrella"]',
        )
        files[SCOPE + "/tester/nested/BUCK"] = library("other", '["module.py"]')
        nested_source = SCOPE + "/tester/nested/module.py"
        files[nested_source] = "from executorch.missing import Nope\n"
        declarations = Declarations(Snapshot(files))
        root = declarations.get("//executorch/" + SCOPE + ":arm_tester_lib")
        self.assertNotIn(nested_source, root.sources)
        issues = analyze(Snapshot(files))
        self.assertEqual(1, len(issues))
        self.assertEqual(
            "//executorch/" + SCOPE + "/tester/nested:other", next(iter(issues)).owner
        )

    def test_standalone_nested_library_dependency_is_checked(self):
        for build_file in ("BUCK", "TARGETS"):
            with self.subTest(build_file=build_file):
                before = fixture()
                after = dict(before)
                package = SCOPE + "/standalone"
                source = package + "/module.py"
                after[package + "/" + build_file] = library("lib", '["module.py"]')
                after[source] = "from executorch.exir.schema import Tensor\n"
                issues = regressions(before, after)
                self.assertEqual(1, len(issues))
                issue = next(iter(issues))
                self.assertEqual("missing dependency", issue.kind)
                self.assertEqual("//executorch/" + package + ":lib", issue.owner)
                self.assertEqual(source, issue.source)
                after[package + "/" + build_file] = library(
                    "lib", '["module.py"]', '["//executorch/exir:schema"]'
                )
                self.assertEqual(set(), regressions(before, after))

    def test_nested_helper_libraries_keep_relative_package_dependencies(self):
        files = fixture()
        package = SCOPE + "/standalone/nested"
        files[package + "/BUCK"] = (
            'load(":targets.bzl", "define_libs")\ndefine_libs()\n'
        )
        files[package + "/targets.bzl"] = (
            "def define_libs():\n    "
            + library("lib", '["module.py"]', '[":schema"]')
            + "    "
            + library("schema", '["schema.py"]')
        )
        files[package + "/module.py"] = "from .schema import Tensor\n"
        files[package + "/schema.py"] = "class Tensor: pass\n"
        self.assertEqual(set(), analyze(Snapshot(files)))
        files[package + "/targets.bzl"] = files[package + "/targets.bzl"].replace(
            'deps=[":schema"]', "deps=[]"
        )
        issues = analyze(Snapshot(files))
        self.assertEqual(1, len(issues))
        self.assertIn("//executorch/" + package + ":schema", next(iter(issues)).detail)

    def test_nested_declaration_errors_identify_the_owning_file(self):
        declarations = (
            (library("lib", "choose_sources()"), "srcs: choose_sources"),
            (
                'def declare(name):\n    pass\ndeclare("lib")\n',
                "parameterized declaration helper",
            ),
            ("runtime.python_library(", "cannot read"),
        )
        for build_file in ("BUCK", "TARGETS"):
            for definition, expected in declarations:
                with self.subTest(build_file=build_file, expected=expected):
                    files = fixture()
                    filename = SCOPE + "/standalone/" + build_file
                    files[filename] = definition
                    issues = analyze(Snapshot(files))
                    relevant = [issue for issue in issues if expected in issue.detail]
                    self.assertTrue(relevant)
                    self.assertTrue(all(issue.source == filename for issue in relevant))

    def test_nested_helper_errors_identify_the_helper_file(self):
        files = fixture()
        package = SCOPE + "/standalone"
        files[package + "/TARGETS"] = (
            'load(":helpers.bzl", "define_libs")\ndefine_libs()\n'
        )
        helper = package + "/helpers.bzl"
        files[helper] = "def define_libs():\n    " + library("lib", "choose_sources()")
        issues = analyze(Snapshot(files))
        self.assertTrue(issues)
        self.assertTrue(all(issue.source == helper for issue in issues))
        files[helper] = "def define_libs():\n    declare(\n"
        issues = analyze(Snapshot(files))
        self.assertEqual(1, len(issues))
        self.assertEqual(helper, next(iter(issues)).source)

    def test_similar_sibling_package_is_outside_arm_scope(self):
        files = fixture()
        package = "backends/arm_other"
        files[package + "/BUCK"] = library("lib", "choose_sources()")
        files[package + "/module.py"] = "from executorch.missing import value\n"
        self.assertEqual(set(), analyze(Snapshot(files)))

    def test_nested_baseline_gap_does_not_hide_a_different_new_gap(self):
        before = fixture()
        package = SCOPE + "/standalone"
        before[package + "/BUCK"] = library("lib", '["module.py"]')
        before[package + "/module.py"] = "from executorch.exir.schema import Tensor\n"
        self.assertEqual((set(), 1), compare(Snapshot(before), Snapshot(before)))
        after = dict(before)
        after[
            package + "/module.py"
        ] += "from executorch.devtools.pte_tool.diff_pte import PTEDiffResult\n"
        issues, unchanged = compare(Snapshot(before), Snapshot(after))
        self.assertEqual(1, unchanged)
        self.assertEqual(1, len(issues))
        self.assertIn("diff_pte_lib", next(iter(issues)).detail)

    def test_deleted_nested_owner_with_retained_source_fails(self):
        before = fixture()
        package = SCOPE + "/standalone"
        source = package + "/module.py"
        before[package + "/TARGETS"] = library("lib", '["module.py"]')
        before[source] = "value = 42\n"
        after = dict(before)
        del after[package + "/TARGETS"]
        issues = regressions(before, after)
        self.assertEqual(1, len(issues))
        issue = next(iter(issues))
        self.assertEqual("ownership", issue.category)
        self.assertEqual(source, issue.source)
        del after[source]
        self.assertEqual(set(), regressions(before, after))

    def test_loop_generated_library_is_not_silently_ignored(self):
        before = fixture()
        after = dict(before)
        after[
            BUCK
        ] += 'for name in ["extra"]:\n    runtime.python_library(name=name, srcs=["extra.py"])\n'
        after[SCOPE + "/extra.py"] = "from executorch.missing import value\n"
        issues = regressions(before, after)
        self.assertTrue(
            any(
                i.kind == "cannot validate"
                and i.subject == "executorch.missing"
                and i.source == SCOPE + "/extra.py"
                for i in issues
            )
        )

    def test_known_pytest_generation_loop_is_handled_by_registration(self):
        files = fixture()
        files[SCOPE + "/passes/test_emitted.py"] = "def test_operation(): pass\n"
        self.assertEqual(set(), analyze(Snapshot(files)))

    def test_removing_test_generation_loop_fails_surviving_tests(self):
        before = generated_test_fixture()
        after = dict(before)
        after[TARGETS] = after[TARGETS].split("    for test_file in test_files:\n")[0]
        issues = regressions(before, after)
        self.assertEqual(
            {
                ("unregistered test", SCOPE + "/misc/test_schema.py", "error"),
                ("unregistered test", SCOPE + "/misc/test_diff.py", "error"),
            },
            {(issue.kind, issue.source, issue.severity) for issue in issues},
        )

    def test_unused_test_list_does_not_register_a_new_test(self):
        for keep_loop in (False, True):
            with self.subTest(keep_loop=keep_loop):
                before = fixture()
                after = dict(before)
                source = SCOPE + "/misc/test_unused.py"
                after[source] = "def test_operation(): pass\n"
                if not keep_loop:
                    after[TARGETS] = after[TARGETS].replace(ARM_TEST_LOOP, "")
                # A list entry added after the loop emits no target either.
                after[TARGETS] += '    test_files += ["misc/test_unused.py"]\n'
                issues = regressions(before, after)
                self.assertEqual(1, len(issues))
                issue = next(iter(issues))
                self.assertEqual(
                    ("unregistered test", source, "warning"),
                    (issue.kind, issue.source, issue.severity),
                )

    def test_inactive_test_rule_does_not_preserve_registration(self):
        before = fixture()
        source = SCOPE + "/passes/test_existing.py"
        before[source] = "def test_operation(): pass\n"
        after = dict(before)
        after[TARGETS] = after[TARGETS].replace(
            "        python_pytest(name=test_file, srcs=[test_file])\n",
            "        if False:\n            python_pytest(name=test_file, srcs=[test_file])\n",
        )
        issues = regressions(before, after)
        self.assertEqual(1, len(issues))
        issue = next(iter(issues))
        self.assertEqual(
            ("unregistered test", source, "error"),
            (issue.kind, issue.source, issue.severity),
        )

    def test_lost_oss_only_emitted_test_registration_fails(self):
        before = fixture()
        source = SCOPE + "/misc/test_oss.py"
        before[source] = "def test_operation(): pass\n"
        before[TARGETS] = before[TARGETS].replace(
            ARM_TEST_LOOP,
            '    if runtime.is_oss:\n        test_files += ["misc/test_oss.py"]\n'
            + ARM_TEST_LOOP,
        )
        self.assertEqual(set(), analyze(Snapshot(before)))
        after = dict(before)
        after[TARGETS] = after[TARGETS].replace(ARM_TEST_LOOP, "")
        issues = regressions(before, after)
        self.assertEqual(1, len(issues))
        issue = next(iter(issues))
        self.assertEqual(
            ("unregistered test", source, "error"),
            (issue.kind, issue.source, issue.severity),
        )

    def test_nested_oss_test_registration_also_checks_oss_dependencies(self):
        before = fixture()
        source = SCOPE + "/unit/test_oss.py"
        build_file = SCOPE + "/unit/BUCK"
        before[source] = (
            "from executorch.exir.schema import Tensor\ndef test_operation(): pass\n"
        )
        before[build_file] = (
            "if runtime.is_oss:\n"
            '    runtime.python_test(name="oss", srcs=["test_oss.py"], deps=choose_deps())\n'
        )
        baseline = analyze(Snapshot(before))
        self.assertEqual(1, len(baseline))
        issue = next(iter(baseline))
        self.assertEqual("warning", issue.severity)
        self.assertEqual(build_file, issue.source)
        self.assertIn("choose_deps()", issue.detail)
        after = dict(before)
        after[build_file] = ""
        issues = regressions(before, after)
        self.assertEqual(1, len(issues))
        self.assertEqual("error", next(iter(issues)).severity)

    def test_unsupported_oss_registration_keeps_the_original_cause(self):
        for declaration, cause in (
            (
                'runtime.python_test(name="oss", srcs=choose_sources())',
                "choose_sources()",
            ),
            (
                'runtime.python_test(name=choose_name(), srcs=["misc/test_oss.py"])',
                "choose_name()",
            ),
            (
                'if configured():\n        runtime.python_test(name="oss", srcs=["misc/test_oss.py"])',
                "configured()",
            ),
        ):
            with self.subTest(cause=cause):
                files = fixture()
                files[SCOPE + "/misc/test_oss.py"] = "def test_operation(): pass\n"
                files[BUCK] += "if runtime.is_oss:\n    " + declaration + "\n"
                issues = analyze(Snapshot(files))
                errors = [issue for issue in issues if issue.severity == "error"]
                self.assertEqual(1, len(errors), issues)
                self.assertEqual("cannot validate", errors[0].kind)
                self.assertEqual("registration", errors[0].category)
                self.assertIn(cause, errors[0].detail)

    def test_generated_pytest_dependencies_are_checked_per_target(self):
        before = generated_test_fixture()
        self.assertEqual(set(), analyze(Snapshot(before)))
        after = dict(before)
        after[TARGETS] = after[TARGETS].replace(
            '["//executorch/devtools/pte_tool:diff_pte_lib"]', "[]"
        )
        issues = regressions(before, after)
        self.assertEqual(1, len(issues))
        issue = next(iter(issues))
        self.assertEqual("missing dependency", issue.kind)
        self.assertEqual("//executorch/" + SCOPE + ":diff", issue.owner)
        self.assertEqual(SCOPE + "/misc/test_diff.py", issue.source)
        self.assertIn("diff_pte_lib", issue.detail)

    def test_generated_pytest_new_import_needs_its_own_dependency(self):
        before = generated_test_fixture()
        after = dict(before)
        source = SCOPE + "/misc/test_schema.py"
        after[
            source
        ] += "from executorch.devtools.pte_tool.diff_pte import PTEDiffResult\n"
        issues = regressions(before, after)
        self.assertEqual(1, len(issues))
        issue = next(iter(issues))
        self.assertEqual("missing dependency", issue.kind)
        self.assertEqual("//executorch/" + SCOPE + ":schema", issue.owner)
        self.assertEqual(source, issue.source)
        after[TARGETS] = after[TARGETS].replace(
            '["//executorch/exir:umbrella"]',
            '["//executorch/exir:umbrella", "//executorch/devtools/pte_tool:diff_pte_lib"]',
        )
        self.assertEqual(set(), regressions(before, after))

    def test_generated_pytest_unknown_dependencies_report_the_expression(self):
        files = generated_test_fixture()
        files[TARGETS] = files[TARGETS].replace(
            '["//executorch/devtools/pte_tool:diff_pte_lib"]', "select_deps()"
        )
        issues = analyze(Snapshot(files))
        self.assertTrue(
            any(
                issue.owner == "//executorch/" + SCOPE + ":diff"
                and "select_deps()" in issue.detail
                and issue.kind == "cannot validate"
                for issue in issues
            )
        )
        self.assertFalse(any(issue.owner.endswith(":schema") for issue in issues))

    def test_explicit_python_test_dependencies_are_checked(self):
        for kind in ("python_test", "python_pytest", "python_unittest"):
            with self.subTest(kind=kind):
                before = fixture()
                before[SCOPE + "/misc/test_schema.py"] = (
                    "from executorch.exir.schema import Tensor\n"
                    "def test_schema():\n    pass\n"
                )
                before[BUCK] += (
                    f'runtime.{kind}(name="test_schema", srcs=["misc/test_schema.py"], '
                    'deps=["//executorch/exir:umbrella"])\n'
                )
                self.assertEqual(set(), analyze(Snapshot(before)))
                after = dict(before)
                after[BUCK] = after[BUCK].replace(
                    'srcs=["misc/test_schema.py"], deps=["//executorch/exir:umbrella"]',
                    'srcs=["misc/test_schema.py"], deps=[]',
                )
                issues = regressions(before, after)
                self.assertEqual(1, len(issues))
                issue = next(iter(issues))
                self.assertEqual("missing dependency", issue.kind)
                self.assertEqual("//executorch/" + SCOPE + ":test_schema", issue.owner)

    def test_oss_only_test_registration_is_valid(self):
        before = fixture()
        after = dict(before)
        after[SCOPE + "/misc/test_oss.py"] = "def test_oss():\n    pass\n"
        after[TARGETS] = after[TARGETS].replace(
            ARM_TEST_LOOP,
            '    if runtime.is_oss:\n        test_files += ["misc/test_oss.py"]\n'
            + ARM_TEST_LOOP,
        )
        self.assertEqual(set(), regressions(before, after))

    def test_provider_suggestion_change_is_not_new_violation(self):
        before = fixture()
        before[BUCK] = library("arm_tester_lib", 'glob(["tester/*.py"])')
        after = dict(before)
        after["exir/BUCK"] += library("schema_alternative", '["schema.py"]')
        self.assertNotEqual(
            {i.detail for i in analyze(Snapshot(before))},
            {i.detail for i in analyze(Snapshot(after))},
        )
        self.assertEqual(set(), regressions(before, after))

    def test_diagnostic_category_change_only_adds_external_warnings(self):
        before = fixture()
        before[BUCK] = library("arm_tester_lib", 'glob(["tester/*.py"])')
        after = dict(before)
        after[BUCK] = library(
            "arm_tester_lib",
            'glob(["tester/*.py"])',
            '["//executorch/internal:unavailable"]',
        )
        issues = regressions(before, after)
        self.assertTrue(issues)
        self.assertTrue(all(i.severity == "warning" for i in issues))

    def test_lazy_external_package_errors_keep_the_original_cause(self):
        declarations = (
            (
                "for name in choose_names():\n"
                '    runtime.python_library(name=name, srcs=["schema.py"])\n',
                "unsupported declaration loop",
            ),
            (
                "def declare(name):\n"
                '    runtime.python_library(name=name, srcs=["schema.py"])\n'
                'declare("schema")\n',
                "parameterized",
            ),
            (
                "if configured():\n"
                '    runtime.python_library(name="schema", srcs=["schema.py"])\n',
                "conditional",
            ),
        )
        for declaration, cause in declarations:
            for through_dependency in (False, True):
                with self.subTest(cause=cause, through_dependency=through_dependency):
                    files = fixture()
                    files["exir/BUCK"] = declaration
                    files[BUCK] = library(
                        "arm_tester_lib",
                        '["tester/runner.py"]',
                        '["//executorch/exir:schema"]' if through_dependency else "[]",
                    )
                    issues = analyze(Snapshot(files))
                    self.assertTrue(all(i.severity == "warning" for i in issues))
                    self.assertTrue(
                        any(
                            i.source == "exir/BUCK" and cause in i.detail
                            for i in issues
                        ),
                        issues,
                    )

    def test_lazy_external_helper_error_names_helper_file(self):
        files = fixture()
        files["exir/BUCK"] = 'load(":rules.bzl", "declare")\ndeclare()\n'
        files["exir/rules.bzl"] = (
            "def declare():\n"
            "    if configured():\n"
            '        runtime.python_library(name="schema", srcs=["schema.py"])\n'
        )
        issues = analyze(Snapshot(files))
        self.assertTrue(
            any(
                i.source == "exir/rules.bzl"
                and "conditional" in i.detail
                and i.severity == "warning"
                for i in issues
            ),
            issues,
        )
        self.assertTrue(all(i.severity == "warning" for i in issues))

    def test_computed_external_sources_report_the_original_expression(self):
        for through_dependency in (False, True):
            with self.subTest(through_dependency=through_dependency):
                files = fixture()
                files["exir/BUCK"] = library("schema", "choose_sources()")
                files[BUCK] = library(
                    "arm_tester_lib",
                    '["tester/runner.py"]',
                    '["//executorch/exir:schema"]' if through_dependency else "[]",
                )
                issues = analyze(Snapshot(files))
                self.assertTrue(all(i.severity == "warning" for i in issues))
                self.assertTrue(
                    any(
                        i.source == "exir/BUCK" and "choose_sources()" in i.detail
                        for i in issues
                    ),
                    issues,
                )

    def test_computed_external_dependencies_do_not_cascade_to_errors(self):
        before = fixture()
        after = dict(before)
        after["exir/BUCK"] = library("umbrella", "[]", "choose_deps()") + library(
            "schema", '["schema.py"]'
        )
        issues = regressions(before, after)
        self.assertTrue(issues)
        self.assertTrue(all(i.severity == "warning" for i in issues))
        self.assertTrue(
            any(i.source == "exir/BUCK" and "choose_deps()" in i.detail for i in issues)
        )
        self.assertTrue(
            any(
                i.source == TESTER and "exir/BUCK: deps: choose_deps()" in i.detail
                for i in issues
            )
        )

    def test_known_missing_dependency_still_fails_with_external_package_warning(self):
        files = fixture()
        files[BUCK] = library("arm_tester_lib", '["tester/runner.py"]')
        files["exir/BUCK"] += (
            "for name in choose_names():\n"
            "    runtime.python_library(name=name, srcs=[])\n"
        )
        issues = analyze(Snapshot(files))
        self.assertTrue(
            any(
                i.kind == "missing dependency" and i.severity == "error" for i in issues
            )
        )
        self.assertTrue(
            any(i.source == "exir/BUCK" and i.severity == "warning" for i in issues)
        )

    def test_unsupported_arm_provider_outside_test_scope_warns(self):
        files = fixture()
        files[TESTER] = "from executorch.backends.arm.provider import value\n"
        files["backends/arm/BUCK"] = library("provider", "choose_sources()")
        files["backends/arm/provider.py"] = "value = 1\n"
        issues = analyze(Snapshot(files))
        self.assertTrue(
            any(
                i.source == "backends/arm/BUCK"
                and "choose_sources()" in i.detail
                and i.severity == "warning"
                for i in issues
            )
        )

    def test_unrelated_external_packages_are_not_reported(self):
        files = fixture()
        files["unrelated/BUCK"] = (
            'for name in ["other"]:\n'
            "    runtime.python_library(name=name, srcs=[])\n"
        )
        self.assertEqual(set(), analyze(Snapshot(files)))

    def test_unchanged_external_warnings_are_baselined(self):
        files = fixture()
        files["exir/BUCK"] = library("umbrella", "[]", "choose_deps()") + library(
            "schema", '["schema.py"]'
        )
        new, unchanged = compare(Snapshot(files), Snapshot(files))
        self.assertEqual(set(), new)
        self.assertGreater(unchanged, 0)

    def test_warning_becoming_proven_missing_dependency_stays_baselined(self):
        before = fixture()
        before["exir/BUCK"] = library("umbrella", "[]", "choose_deps()") + library(
            "schema", '["schema.py"]'
        )
        after = dict(before)
        after["exir/BUCK"] = library("umbrella", "[]") + library(
            "schema", '["schema.py"]'
        )
        issues = regressions(before, after)
        self.assertEqual(set(), issues)
        self.assertTrue(
            any(
                issue.kind == "missing dependency"
                and issue.severity == "error"
                and issue.subject == "executorch.exir.schema"
                for issue in analyze(Snapshot(after))
            )
        )

    def test_cli_reports_warnings_without_failing_and_still_fails_errors(self):
        before = fixture()
        before[SCOPE + "/passes/test_registered.py"] = "def test_registered(): pass\n"
        for add_arm_error in (False, True):
            with self.subTest(add_arm_error=add_arm_error):
                after = dict(before)
                after["exir/BUCK"] = library(
                    "umbrella", "[]", "choose_deps()"
                ) + library("schema", '["schema.py"]')
                if add_arm_error:
                    after[BUCK] = after[BUCK].replace(
                        "fbcode_target(_kind=define_arm_tests)\n", ""
                    )
                output = io.StringIO()
                with mock.patch.object(
                    checker,
                    "GitSnapshot",
                    side_effect=[Snapshot(before), Snapshot(after)],
                ), contextlib.redirect_stdout(output):
                    status = checker.main(["--repo", ".", "--base", "base"])
                self.assertEqual(1 if add_arm_error else 0, status)
                report = output.getvalue()
                self.assertIn("FAIL" if add_arm_error else "PASS", report)
                self.assertIn(
                    "New errors: 1" if add_arm_error else "New errors: 0", report
                )
                self.assertIn("New warnings: 2", report)
                self.assertIn("WARNING: Cannot validate", report)
                self.assertIn("File: exir/BUCK", report)
                self.assertIn("choose_deps()", report)
                if add_arm_error:
                    self.assertIn("ERROR: Unregistered test", report)

    def test_removing_macro_invocation_unregisters_existing_suite(self):
        before = fixture()
        test = SCOPE + "/passes/test_registered.py"
        before[test] = "def test_registered(): pass\n"
        self.assertEqual(set(), analyze(Snapshot(before)))
        after = dict(before)
        after[BUCK] = after[BUCK].replace("fbcode_target(_kind=define_arm_tests)\n", "")
        issues = regressions(before, after)
        self.assertEqual(1, len(issues))
        issue = next(iter(issues))
        self.assertEqual("unregistered test", issue.kind)
        self.assertEqual(test, issue.source)
        self.assertEqual("error", issue.severity)

    def test_inactive_registration_calls_do_not_register_tests(self):
        for invocation in (
            "",
            "if False:\n    define_arm_tests()\n",
            "def unused():\n    define_arm_tests()\n",
            "non_fbcode_target(_kind=define_arm_tests)\n",
        ):
            with self.subTest(invocation=invocation):
                files = fixture()
                files[SCOPE + "/passes/test_registered.py"] = (
                    "def test_registered(): pass\n"
                )
                files[BUCK] = files[BUCK].replace(
                    "fbcode_target(_kind=define_arm_tests)\n", invocation
                )
                self.assertTrue(
                    any(i.kind == "unregistered test" for i in analyze(Snapshot(files)))
                )

    def test_alias_and_called_wrappers_register_tests(self):
        for registration in (
            'load(":targets.bzl", register="define_arm_tests")\nregister()\n',
            'load(":targets.bzl", register="define_arm_tests")\nfbcode_target(_kind=register)\n',
            'load(":targets.bzl", "define_arm_tests")\n'
            "def wrapper():\n    define_arm_tests()\nwrapper()\n",
        ):
            with self.subTest(registration=registration):
                files = fixture()
                files[SCOPE + "/passes/test_registered.py"] = (
                    "def test_registered(): pass\n"
                )
                files[BUCK] = files[BUCK].replace(ARM_TEST_REGISTRATION, registration)
                self.assertEqual(set(), analyze(Snapshot(files)))

    def test_parameterized_registration_is_not_counted(self):
        for change_signature in (False, True):
            with self.subTest(change_signature=change_signature):
                files = fixture()
                files[SCOPE + "/passes/test_registered.py"] = (
                    "def test_registered(): pass\n"
                )
                if change_signature:
                    files[TARGETS] = files[TARGETS].replace(
                        "define_arm_tests()", "define_arm_tests(config)"
                    )
                else:
                    files[BUCK] = files[BUCK].replace(
                        "_kind=define_arm_tests)",
                        "_kind=define_arm_tests, config=True)",
                    )
                issues = analyze(Snapshot(files))
                self.assertTrue(any(i.kind == "unregistered test" for i in issues))
                self.assertTrue(
                    any(
                        i.kind == "cannot validate"
                        and "parameterized declaration helper" in i.detail
                        for i in issues
                    )
                )

    def test_dormant_registration_macro_is_not_evaluated(self):
        files = fixture()
        files[BUCK] = files[BUCK].replace("fbcode_target(_kind=define_arm_tests)\n", "")
        files[TARGETS] = "def define_arm_tests():\n    test_files = choose_tests()\n"
        self.assertEqual(set(), analyze(Snapshot(files)))

    def test_root_package_import_matches_dotted_import_dependencies(self):
        for source in (
            "import executorch.exir\n",
            "from executorch import exir\n",
            "from executorch import exir as export_ir\n",
        ):
            with self.subTest(source=source):
                files = fixture()
                files["exir/__init__.py"] = ""
                files["exir/BUCK"] += library("lib", '["__init__.py"]')
                files[TESTER] = source
                issues = analyze(Snapshot(files))
                self.assertEqual(1, len(issues))
                issue = next(iter(issues))
                self.assertEqual("missing dependency", issue.kind)
                self.assertEqual("executorch.exir", issue.subject)
                self.assertEqual("error", issue.severity)
                files[BUCK] = files[BUCK].replace(
                    '["//executorch/exir:umbrella"]',
                    '["//executorch/exir:umbrella", "//executorch/exir:lib"]',
                )
                self.assertEqual(set(), analyze(Snapshot(files)))

    def test_root_package_import_checks_each_alias_and_skips_type_only(self):
        files = fixture()
        files["exir/__init__.py"] = ""
        files["exir/BUCK"] += library("lib", '["__init__.py"]')
        files["devtools/__init__.py"] = ""
        files["devtools/BUCK"] = library("lib", '["__init__.py"]')
        files[TESTER] = "from executorch import exir, devtools as tools\n"
        issues = analyze(Snapshot(files))
        self.assertEqual(
            {"executorch.exir", "executorch.devtools"}, {i.subject for i in issues}
        )
        self.assertTrue(all(i.kind == "missing dependency" for i in issues))
        files[TESTER] = "if TYPE_CHECKING:\n    from executorch import exir, devtools\n"
        self.assertEqual(set(), analyze(Snapshot(files)))

    def test_augmented_sources_and_dependencies_are_evaluated(self):
        files = fixture()
        helper = SCOPE + "/tester/helper.py"
        files[helper] = (
            "from executorch.devtools.pte_tool.diff_pte import PTEDiffResult\n"
        )
        declarations = (
            'sources = ["tester/runner.py"]\n'
            'sources += ["tester/helper.py"]\n'
            'deps = ["//executorch/exir:umbrella"]\n'
        )
        files[BUCK] = declarations + library("arm_tester_lib", "sources", "deps")
        issues = analyze(Snapshot(files))
        self.assertTrue(
            any(i.kind == "missing dependency" and i.source == helper for i in issues)
        )
        files[BUCK] = (
            declarations
            + 'deps += ["//executorch/devtools/pte_tool:diff_pte_lib"]\n'
            + library("arm_tester_lib", "sources", "deps")
        )
        self.assertEqual(set(), analyze(Snapshot(files)))

    def test_unknown_augmented_values_invalidate_previous_declarations(self):
        for attribute, initial in (
            ("srcs", '["tester/runner.py"]'),
            ("deps", '["//executorch/exir:umbrella"]'),
        ):
            with self.subTest(attribute=attribute):
                files = fixture()
                values = {
                    "srcs": '["tester/runner.py"]',
                    "deps": '["//executorch/exir:umbrella"]',
                }
                values[attribute] = "values"
                files[BUCK] = (
                    f"values = {initial}\n"
                    "values += choose_values()\n"
                    + library("arm_tester_lib", values["srcs"], values["deps"])
                )
                declarations = Declarations(Snapshot(files))
                declarations.load_scope()
                rule = declarations.rules["//executorch/" + SCOPE + ":arm_tester_lib"]
                self.assertTrue(any(e.startswith(attribute + ":") for e in rule.errors))
                self.assertEqual(
                    set(), rule.sources if attribute == "srcs" else rule.deps
                )
                self.assertTrue(
                    any(
                        i.kind == "cannot validate"
                        and i.severity == "warning"
                        and i.source == BUCK
                        and "values += choose_values()" in i.detail
                        for i in analyze(Snapshot(files))
                    )
                )

    def test_unsupported_augmented_operator_invalidates_previous_dependencies(self):
        files = fixture()
        files[BUCK] = 'deps = ["//executorch/exir:umbrella"]\n' "deps *= 0\n" + library(
            "arm_tester_lib", '["tester/runner.py"]', "deps"
        )
        declarations = Declarations(Snapshot(files))
        declarations.load_scope()
        rule = declarations.rules["//executorch/" + SCOPE + ":arm_tester_lib"]
        self.assertEqual(set(), rule.deps)
        self.assertTrue(
            any(
                i.kind == "cannot validate"
                and i.source == BUCK
                and "deps *= 0" in i.detail
                for i in analyze(Snapshot(files))
            )
        )

    def test_augmented_subscript_and_incompatible_types_are_not_ignored(self):
        for mutation in ('deps[0] += ":other"', "deps += 1"):
            with self.subTest(mutation=mutation):
                files = fixture()
                files[BUCK] = (
                    'deps = ["//executorch/exir:umbrella"]\n'
                    + mutation
                    + "\n"
                    + library("arm_tester_lib", '["tester/runner.py"]', "deps")
                )
                declarations = Declarations(Snapshot(files))
                declarations.load_scope()
                rule = declarations.rules["//executorch/" + SCOPE + ":arm_tester_lib"]
                self.assertEqual(set(), rule.deps)
                self.assertTrue(
                    any(
                        i.kind == "cannot validate"
                        and i.source == BUCK
                        and "unsupported augmented assignment" in i.detail
                        for i in analyze(Snapshot(files))
                    )
                )

    def test_nested_explicit_python_test_registration_is_valid(self):
        for kind in ("python_test", "python_pytest", "python_unittest"):
            with self.subTest(kind=kind):
                before = fixture()
                after = dict(before)
                after[SCOPE + "/unit/test_unit.py"] = "def test_unit():\n    pass\n"
                after[SCOPE + "/unit/BUCK"] = (
                    f'runtime.{kind}(name="test_unit", srcs=["test_unit.py"], deps=[])\n'
                )
                self.assertEqual(set(), regressions(before, after))

    def test_deleted_owner_with_retained_source_fails(self):
        before = fixture()
        for retain_aggregator in (False, True):
            with self.subTest(retain_aggregator=retain_aggregator):
                after = dict(before)
                after[BUCK] = (
                    library("arm_tester", "[]", '[":arm_tester_lib"]')
                    if retain_aggregator
                    else ""
                )
                issues = regressions(before, after)
                self.assertTrue(
                    any(
                        i.category == "ownership" and i.source == TESTER for i in issues
                    )
                )
                if retain_aggregator:
                    self.assertTrue(
                        any("unresolved scoped dependency" in i.detail for i in issues)
                    )

    def test_deleted_owner_sources_and_edges_is_valid(self):
        before = fixture()
        before[BUCK] += library("arm_tester", "[]", '[":arm_tester_lib"]')
        after = dict(before)
        after[BUCK] = ""
        del after[TESTER]
        self.assertEqual(set(), regressions(before, after))

    def test_library_rename_with_retained_sources_is_valid(self):
        before = fixture()
        after = dict(before)
        after[BUCK] = after[BUCK].replace("arm_tester_lib", "renamed_lib")
        self.assertEqual(set(), regressions(before, after))

    def test_new_or_renamed_unregistered_test_is_only_a_warning(self):
        old_test = SCOPE + "/ops/test_old.py"
        new_test = SCOPE + "/ops/test_new.py"
        for renamed in (False, True):
            with self.subTest(renamed=renamed):
                before = fixture()
                if renamed:
                    before[old_test] = "def test_operation(): pass\n"
                after = dict(before)
                after[new_test] = after.pop(old_test, "def test_operation(): pass\n")
                issues = regressions(before, after)
                self.assertEqual(1, len(issues))
                issue = next(iter(issues))
                self.assertEqual("unregistered test", issue.kind)
                self.assertEqual(new_test, issue.source)
                self.assertEqual("warning", issue.severity)

    def test_existing_unregistered_test_remains_baselined(self):
        files = fixture()
        files[SCOPE + "/ops/test_existing.py"] = "def test_operation(): pass\n"
        self.assertEqual((set(), 1), compare(Snapshot(files), Snapshot(files)))

    def test_deleting_explicit_test_registration_fails(self):
        for kind in ("python_test", "python_pytest", "python_unittest"):
            with self.subTest(kind=kind):
                before = fixture()
                test = SCOPE + "/unit/test_existing.py"
                build_file = SCOPE + "/unit/BUCK"
                before[test] = "def test_operation(): pass\n"
                before[build_file] = (
                    f'runtime.{kind}(name="test_existing", srcs=["test_existing.py"])\n'
                )
                after = dict(before)
                after[build_file] = ""
                issues = regressions(before, after)
                self.assertEqual(1, len(issues))
                issue = next(iter(issues))
                self.assertEqual("unregistered test", issue.kind)
                self.assertEqual("error", issue.severity)
                self.assertIn("previously registered test", issue.detail)

    def test_deleting_registered_test_and_registration_is_valid(self):
        before = fixture()
        test = SCOPE + "/passes/test_registered.py"
        before[test] = "def test_registered(): pass\n"
        after = dict(before)
        del after[test]
        after[BUCK] = after[BUCK].replace("fbcode_target(_kind=define_arm_tests)\n", "")
        self.assertEqual(set(), regressions(before, after))

    def test_new_test_in_previously_registered_helper_is_only_a_warning(self):
        before = fixture()
        test = SCOPE + "/passes/test_helper.py"
        before[test] = "def helper(): pass\n"
        after = dict(before)
        after[test] += "def test_operation(): pass\n"
        after[BUCK] = after[BUCK].replace("fbcode_target(_kind=define_arm_tests)\n", "")
        issues = regressions(before, after)
        self.assertEqual(1, len(issues))
        self.assertEqual("warning", next(iter(issues)).severity)

    def test_different_unsupported_rule_expressions_are_not_baselined(self):
        for attribute in ("srcs", "deps"):
            with self.subTest(attribute=attribute):
                before = fixture()
                values = {"srcs": '["tester/runner.py"]', "deps": "[]"}
                values[attribute] = "choose_old()"
                before[BUCK] = library("arm_tester_lib", values["srcs"], values["deps"])
                after = dict(before)
                after[BUCK] = after[BUCK].replace("choose_old()", "choose_new()")
                issues = regressions(before, after)
                declarations = [
                    issue for issue in issues if issue.category == "declaration"
                ]
                self.assertEqual(1, len(declarations))
                issue = declarations[0]
                self.assertEqual("cannot validate", issue.kind)
                self.assertEqual("warning", issue.severity)
                self.assertEqual(attribute + ": choose_new()", issue.subject)

    def test_unsupported_expression_identity_ignores_lines_and_spacing(self):
        before = fixture()
        before[BUCK] = library("arm_tester_lib", "[]", 'choose_deps("value")')
        after = dict(before)
        after[BUCK] = "\n\n" + after[BUCK].replace(
            'choose_deps("value")', 'choose_deps( "value" )'
        )
        self.assertEqual(set(), regressions(before, after))

    def test_changed_unknown_conditional_body_is_not_baselined(self):
        for attribute, old_value, new_value in (
            ("deps", "choose_old()", "choose_new()"),
            ("srcs", '["tester/a.py"]', '["tester/b.py"]'),
        ):
            for operator in ("=", "+="):
                with self.subTest(attribute=attribute, operator=operator):
                    before = fixture()
                    before[BUCK] = (
                        f"{attribute} = []\n"
                        'if native.read_config("x", "y") == "1":\n'
                        f"    {attribute} {operator} {old_value}\n"
                        + library(
                            "arm_tester_lib",
                            "srcs" if attribute == "srcs" else '["tester/runner.py"]',
                            "deps" if attribute == "deps" else "[]",
                        )
                    )
                    after = dict(before)
                    after[BUCK] = after[BUCK].replace(old_value, new_value)
                    issues = {
                        issue
                        for issue in regressions(before, after)
                        if "conditional declaration" in issue.detail
                    }
                    self.assertEqual(1, len(issues))
                    issue = next(iter(issues))
                    self.assertEqual("cannot validate", issue.kind)
                    self.assertEqual("warning", issue.severity)
                    self.assertIn("conditional declaration", issue.detail)
                    self.assertIn(
                        f"{attribute} {operator} "
                        + checker.ast.unparse(
                            checker.ast.parse(new_value, mode="eval")
                        ),
                        issue.subject,
                    )
                    self.assertIn(
                        "cannot evaluate native.read_config('x', 'y')", issue.detail
                    )

    def test_unknown_conditional_identity_ignores_lines_spacing_and_comments(self):
        before = fixture()
        before[BUCK] = (
            "deps = []\n"
            "if configured():\n"
            "    deps += choose_deps()\n"
            + library("arm_tester_lib", '["tester/runner.py"]', "deps")
        )
        after = dict(before)
        after[BUCK] = "\n\n" + after[BUCK].replace(
            "if configured():\n    deps += choose_deps()",
            "if configured( ) :\n        deps += choose_deps( ) # explanation",
        )
        self.assertEqual(set(), regressions(before, after))


class GitSnapshotTests(unittest.TestCase):
    def setUp(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.repo = Path(temporary_directory.name)
        subprocess.run(["git", "init", "--quiet", str(self.repo)], check=True)
        self.before = fixture()
        for filename, source in self.before.items():
            self.write(filename, source)
        subprocess.run(["git", "-C", str(self.repo), "add", "."], check=True)

    def write(self, filename, source):
        path = self.repo / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")

    def test_local_snapshot_ignores_untracked_files(self):
        scratch = SCOPE + "/ops/test_scratch.py"
        helper = SCOPE + "/tester/scratch.py"
        self.write(scratch, "def test_scratch(): pass\n")
        self.write(
            helper, "from executorch.devtools.pte_tool.diff_pte import PTEDiffResult\n"
        )
        snapshot = checker.GitSnapshot(self.repo, None)
        self.assertNotIn(scratch, snapshot.paths)
        self.assertNotIn(helper, snapshot.paths)
        self.assertEqual(set(), compare(Snapshot(self.before), snapshot)[0])

    def test_local_snapshot_includes_staged_additions_and_unstaged_edits(self):
        staged_test = SCOPE + "/ops/test_staged.py"
        self.write(staged_test, "def test_staged(): pass\n")
        subprocess.run(["git", "-C", str(self.repo), "add", staged_test], check=True)
        self.write(
            TESTER,
            "from executorch.devtools.pte_tool.diff_pte import PTEDiffResult\n",
        )
        snapshot = checker.GitSnapshot(self.repo, None)
        self.assertIn(staged_test, snapshot.paths)
        self.assertIn("PTEDiffResult", snapshot.read(TESTER))
        issues = compare(Snapshot(self.before), snapshot)[0]
        self.assertEqual(
            {
                ("unregistered test", staged_test, "warning"),
                ("missing dependency", TESTER, "error"),
            },
            {(issue.kind, issue.source, issue.severity) for issue in issues},
        )


class MutationProvenanceTests(unittest.TestCase):
    def files(self, statements="", dependencies='["//executorch/exir:umbrella"]'):
        files = fixture()
        files[BUCK] = (
            'srcs = ["tester/runner.py"]\n'
            f"deps = {dependencies}\n"
            + statements
            + library("arm_tester_lib", "srcs", "deps")
            + ARM_TEST_REGISTRATION
        )
        return files

    def test_append_and_extend_sources_expose_missing_dependency(self):
        helper = SCOPE + "/tester/new_helper.py"
        for statement in (
            'srcs.append("tester/new_helper.py")\n',
            'srcs.extend(["tester/new_helper.py"])\n',
        ):
            with self.subTest(statement=statement):
                before = self.files()
                after = self.files(statement)
                after[helper] = (
                    "from executorch.devtools.pte_tool.diff_pte import PTEDiffResult\n"
                )
                issues = regressions(before, after)
                self.assertTrue(
                    any(
                        issue.kind == "missing dependency" and issue.source == helper
                        for issue in issues
                    )
                )
                after[BUCK] = after[BUCK].replace(
                    statement,
                    statement
                    + 'deps.extend(["//executorch/devtools/pte_tool:diff_pte_lib"])\n',
                )
                self.assertEqual(set(), regressions(before, after))

    def test_supported_list_mutations_update_aliases(self):
        for statement in (
            'sources_alias.append("tester/new_helper.py")\n',
            'sources_alias.extend(["tester/new_helper.py"])\n',
            'sources_alias += ["tester/new_helper.py"]\n',
        ):
            with self.subTest(statement=statement):
                files = self.files(
                    "sources_alias = srcs\n"
                    + statement
                    + "dependencies_alias = deps\n"
                    + 'dependencies_alias.append("//executorch/devtools/pte_tool:diff_pte_lib")\n'
                )
                helper = SCOPE + "/tester/new_helper.py"
                files[helper] = (
                    "from executorch.devtools.pte_tool.diff_pte import PTEDiffResult\n"
                )
                declarations = Declarations(Snapshot(files))
                declarations.load_scope()
                rule = declarations.rules[
                    "//executorch/backends/arm/test:arm_tester_lib"
                ]
                self.assertIn(helper, rule.sources)
                self.assertIn("//executorch/devtools/pte_tool:diff_pte_lib", rule.deps)
                self.assertEqual(set(), analyze(Snapshot(files)))

    def test_unsupported_mutations_invalidate_list_aliases(self):
        for statement in (
            'alias.remove("//executorch/exir:umbrella")',
            "alias.extend(choose_dependencies())",
            "removed = alias.pop()",
        ):
            with self.subTest(statement=statement):
                files = self.files("alias = deps\n" + statement + "\n")
                declarations = Declarations(Snapshot(files))
                declarations.load_scope()
                rule = declarations.rules[
                    "//executorch/backends/arm/test:arm_tester_lib"
                ]
                self.assertEqual(set(), rule.deps)
                self.assertTrue(any("alias." in error for error in rule.errors))
                self.assertTrue(
                    any(
                        issue.kind == "cannot validate" and "alias." in issue.detail
                        for issue in analyze(Snapshot(files))
                    )
                )

    def test_unknown_condition_cannot_hide_list_mutation(self):
        files = self.files(
            "alias = srcs\n"
            'if native.read_config("mode", "value"):\n'
            '    alias.append("tester/new_helper.py")\n'
        )
        declarations = Declarations(Snapshot(files))
        declarations.load_scope()
        rule = declarations.rules["//executorch/backends/arm/test:arm_tester_lib"]
        self.assertEqual(set(), rule.sources)
        self.assertTrue(any("alias.append" in error for error in rule.errors))
        self.assertTrue(
            any(
                "conditional declaration" in issue.detail
                and "alias.append" in issue.detail
                for issue in analyze(Snapshot(files))
            )
        )

    def test_outer_call_cannot_hide_nested_list_mutations(self):
        for statement in (
            'print(srcs.append("tester/new_helper.py"))',
            'print(srcs.extend(["tester/new_helper.py"]))',
        ):
            with self.subTest(statement=statement):
                before = self.files()
                after = self.files(statement + "\n")
                after[SCOPE + "/tester/new_helper.py"] = (
                    "from executorch.devtools.pte_tool.diff_pte import PTEDiffResult\n"
                )
                issues = regressions(before, after)
                self.assertTrue(
                    any(
                        issue.kind == "cannot validate"
                        and issue.severity == "warning"
                        and "unsupported nested mutation: print(srcs." in issue.detail
                        for issue in issues
                    )
                )

    def test_nested_mutation_in_list_argument_invalidates_both_lists(self):
        for statement in (
            'unused.append(alias.append("//executorch/devtools/pte_tool:diff_pte_lib"))',
            'unused.extend(alias.extend(["//executorch/devtools/pte_tool:diff_pte_lib"]))',
        ):
            with self.subTest(statement=statement):
                files = self.files("unused = []\nalias = deps\n" + statement + "\n")
                declarations = Declarations(Snapshot(files))
                declarations.load_scope()
                rule = declarations.rules[
                    "//executorch/backends/arm/test:arm_tester_lib"
                ]
                self.assertEqual(set(), rule.deps)
                self.assertTrue(
                    any("unsupported nested mutation" in error for error in rule.errors)
                )

    def test_named_unsupported_assignment_preserves_rhs_in_baseline(self):
        for alias in (False, True):
            with self.subTest(alias=alias):
                before = self.files(
                    "dependencies_alias = deps\n" if alias else "",
                    'select({"DEFAULT": ["//executorch/exir:umbrella"]})',
                )
                if alias:
                    before[BUCK] = before[BUCK].replace(
                        "deps=deps", "deps=dependencies_alias"
                    )
                after = dict(before)
                after[BUCK] = after[BUCK].replace(
                    '["//executorch/exir:umbrella"]', "[]"
                )
                issues = regressions(before, after)
                self.assertTrue(
                    any(
                        issue.kind == "cannot validate"
                        and issue.severity == "warning"
                        and "select({'DEFAULT': []})" in issue.subject
                        for issue in issues
                    )
                )

    def test_unsupported_assignment_formatting_stays_baselined(self):
        before = self.files(
            dependencies='select({"DEFAULT": ["//executorch/exir:umbrella"]})'
        )
        after = dict(before)
        after[BUCK] = "\n# unrelated comment\n" + after[BUCK].replace(
            'deps = select({"DEFAULT": ["//executorch/exir:umbrella"]})',
            'deps = select(\n    {"DEFAULT": ["//executorch/exir:umbrella"]}\n)\n',
        )
        self.assertEqual(set(), regressions(before, after))

    def test_unknown_conditions_preserve_referenced_assignment_provenance(self):
        for statement, dependency in (
            ("alias = deps", "alias"),
            ("deps += []", "deps"),
            ("deps.extend([])", "deps"),
        ):
            with self.subTest(statement=statement):
                before = self.files(
                    "if configured():\n    " + statement + "\n",
                    'select({"DEFAULT": ["//executorch/exir:umbrella"]})',
                )
                before[BUCK] = before[BUCK].replace("deps=deps", "deps=" + dependency)
                after = dict(before)
                after[BUCK] = after[BUCK].replace(
                    '["//executorch/exir:umbrella"]', "[]"
                )
                self.assertTrue(
                    any(
                        issue.kind == "cannot validate"
                        and issue.severity == "warning"
                        and "select({'DEFAULT': []})" in issue.subject
                        for issue in regressions(before, after)
                    )
                )

    def test_unsupported_direct_aliases_share_mutation_provenance(self):
        for statement in (
            'deps.append("//executorch/devtools/pte_tool:diff_pte_lib")',
            'deps.extend(["//executorch/devtools/pte_tool:diff_pte_lib"])',
            "deps.clear()",
        ):
            with self.subTest(statement=statement):
                before = self.files(
                    "alias = deps\n",
                    'select({"DEFAULT": ["//executorch/exir:umbrella"]})',
                )
                before[BUCK] = before[BUCK].replace("deps=deps", "deps=alias")
                after = dict(before)
                after[BUCK] = after[BUCK].replace(
                    "alias = deps\n", "alias = deps\n" + statement + "\n"
                )
                self.assertTrue(
                    any(
                        issue.kind == "cannot validate"
                        and issue.severity == "warning"
                        and statement.split("(")[0] in issue.subject
                        for issue in regressions(before, after)
                    )
                )

        before = self.files(
            "alias = deps + []\n",
            'select({"DEFAULT": ["//executorch/exir:umbrella"]})',
        )
        before[BUCK] = before[BUCK].replace("deps=deps", "deps=alias")
        after = dict(before)
        after[BUCK] = after[BUCK].replace(
            "alias = deps + []\n", "alias = deps + []\ndeps.clear()\n"
        )
        self.assertEqual(set(), regressions(before, after))

    def test_nested_mutation_retains_existing_unsupported_provenance(self):
        before = self.files(
            "alias = deps\nprint(deps.append(':empty'))\n",
            'select({"DEFAULT": ["//executorch/exir:umbrella"]})',
        )
        before[BUCK] = before[BUCK].replace("deps=deps", "deps=alias")
        after = dict(before)
        after[BUCK] = after[BUCK].replace('["//executorch/exir:umbrella"]', "[]")
        self.assertTrue(
            any(
                issue.kind == "cannot validate"
                and issue.severity == "warning"
                and "select({'DEFAULT': []})" in issue.subject
                for issue in regressions(before, after)
            )
        )

    def test_dead_mutation_branches_do_not_poison_rule_arguments(self):
        for expression in (
            'srcs if True else srcs.append("tester/b.py")',
            'srcs.append("tester/b.py") if False else srcs',
            'srcs or srcs.append("tester/b.py")',
            '(False and srcs.append("tester/b.py")) or srcs',
        ):
            with self.subTest(expression=expression):
                files = self.files()
                files[BUCK] = files[BUCK].replace("srcs=srcs", "srcs=" + expression)
                self.assertEqual(set(), analyze(Snapshot(files)))

    def test_dead_mutation_branches_do_not_poison_other_calls_or_assignments(self):
        for statement in (
            'print(False and srcs.append("tester/b.py"))\n',
            'print(True or srcs.append("tester/b.py"))\n',
            'unused = select({"DEFAULT": srcs if True else srcs.append("tester/b.py")})\n',
            'unused = opaque(False and srcs.append("tester/b.py"))\n',
            "srcs.extend([] if True else deps.clear())\n",
        ):
            with self.subTest(statement=statement):
                self.assertEqual(set(), analyze(Snapshot(self.files(statement))))

    def test_uncertain_expression_branches_keep_mutations_visible(self):
        for statement in (
            'print(srcs.append("tester/b.py") if configured() else None)\n',
            'print(configured() and srcs.append("tester/b.py"))\n',
        ):
            with self.subTest(statement=statement):
                self.assertTrue(
                    any(
                        issue.kind == "cannot validate"
                        and "unsupported nested mutation" in issue.detail
                        for issue in analyze(Snapshot(self.files(statement)))
                    )
                )

    def test_opaque_unused_values_do_not_create_declaration_errors(self):
        files = self.files(
            'test_env = {"PYTHONPATH": "some/path"}\n'
            'test_env.update({"OTHER": "value"})\n'
            "unused = []\n"
            "unused.unknown_mutation()\n"
        )
        files[BUCK] = files[BUCK].replace("deps=deps)", "deps=deps, env=test_env)")
        self.assertEqual(set(), analyze(Snapshot(files)))


if __name__ == "__main__":
    unittest.main()
