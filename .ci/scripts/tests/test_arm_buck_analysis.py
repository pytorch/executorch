# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

from test_arm_buck_declarations import (
    analyze,
    ARM_TEST_REGISTRATION,
    BUCK,
    fixture,
    library,
    regressions,
    SCOPE,
    Snapshot,
    TARGETS,
    TESTER,
)


class AnalysisTests(unittest.TestCase):
    def arm_provider(self, files):
        files["backends/arm/tosa/BUCK"] = library(
            "specification", '["specification.py"]'
        )
        files["backends/arm/tosa/specification.py"] = "value = 1\n"

    def test_unrelated_external_uncertainty_does_not_mask_arm_gap(self):
        before = fixture()
        self.arm_provider(before)
        before["exir/BUCK"] += library("uncertain", "[]", "select({})")
        before[BUCK] = before[BUCK].replace(
            '["//executorch/exir:umbrella"]',
            '["//executorch/exir:umbrella", "//executorch/exir:uncertain"]',
        )
        after = dict(before)
        after[TESTER] += "from executorch.backends.arm.tosa import specification\n"
        issues = regressions(before, after)
        gaps = [i for i in issues if i.source == TESTER]
        self.assertEqual(1, len(gaps))
        self.assertEqual("error", gaps[0].severity)
        self.assertEqual("executorch.backends.arm.tosa.specification", gaps[0].subject)

    def test_resolving_external_uncertainty_does_not_unmask_existing_arm_gap(self):
        before = fixture()
        self.arm_provider(before)
        before[TESTER] += "from executorch.backends.arm.tosa import specification\n"
        before["exir/BUCK"] += library("uncertain", "[]", "select({})")
        before[BUCK] = before[BUCK].replace(
            '["//executorch/exir:umbrella"]',
            '["//executorch/exir:umbrella", "//executorch/exir:uncertain"]',
        )
        after = dict(before)
        after["exir/BUCK"] = after["exir/BUCK"].replace("select({})", "[]")
        self.assertEqual(set(), regressions(before, after))

    def test_oss_tester_path_does_not_depend_on_incidental_internal_edge(self):
        files = fixture()
        files[BUCK] = (
            library("common", '["common.py"]')
            + library("arm_tester", "[]", '[":common"]')
            + library("incidental", "[]", '[":arm_tester"]')
            + ARM_TEST_REGISTRATION
        )
        files[SCOPE + "/common.py"] = "value = 1\n"
        files[SCOPE + "/test_case.py"] = (
            "from executorch.backends.arm.test.common import value\n"
            "def test_case(): pass\n"
        )
        files[TARGETS] = (
            "def define_arm_tests():\n"
            "    python_pytest(name='case', srcs=['test_case.py'],\n"
            "        deps=[':arm_tester' if runtime.is_oss else\n"
            "              '//executorch/backends/arm/test/tester/fb:arm_tester_fb', ':incidental'])\n"
        )
        after = dict(files)
        after[TARGETS] = after[TARGETS].replace(", ':incidental'", "")
        self.assertEqual(set(), analyze(Snapshot(after)))
        self.assertEqual(set(), regressions(files, after))

    def test_oss_only_test_dependencies_are_checked(self):
        before = fixture()
        self.arm_provider(before)
        before[SCOPE + "/test_oss.py"] = (
            "from executorch.backends.arm.tosa import specification\n"
            "def test_oss(): pass\n"
        )
        before[TARGETS] = (
            "def define_arm_tests():\n"
            "    if runtime.is_oss:\n"
            "        python_pytest(name='oss', srcs=['test_oss.py'],\n"
            "            deps=['//executorch/backends/arm/tosa:specification'])\n"
        )
        after = dict(before)
        after[TARGETS] = after[TARGETS].replace(
            "['//executorch/backends/arm/tosa:specification']", "[]"
        )
        issues = regressions(before, after)
        self.assertTrue(
            any(
                i.kind == "missing dependency" and i.severity == "error" for i in issues
            )
        )

    def test_libraries_outside_test_tree_detect_removed_non_arm_provider(self):
        before = fixture()
        before["backends/arm/_passes/BUCK"] = library(
            "passes", '["lower.py"]', '["//executorch/exir:schema"]'
        )
        before["backends/arm/_passes/lower.py"] = (
            "from executorch.exir.schema import Tensor\n"
        )
        after = dict(before)
        after["exir/BUCK"] = library("umbrella", "[]")
        issues = regressions(before, after)
        self.assertTrue(
            any(
                i.source == "backends/arm/_passes/lower.py" and i.severity == "error"
                for i in issues
            )
        )

    def test_newly_reached_package_preserves_old_diagnostics_as_baseline(self):
        before = fixture()
        before["unused/BUCK"] = (
            library("wrapper", "[]", "choose_deps()")
            + "def other(name):\n    pass\nother('value')\n"
        )
        after = dict(before)
        after[BUCK] = after[BUCK].replace(
            '["//executorch/exir:umbrella"]',
            '["//executorch/exir:umbrella", "//executorch/unused:wrapper"]',
        )
        self.assertEqual(set(), regressions(before, after))

    def test_changed_newly_reached_package_diagnostic_is_reported(self):
        before = fixture()
        before["unused/BUCK"] = library("wrapper", "[]", "old_deps()")
        after = dict(before)
        after[BUCK] = after[BUCK].replace(
            '["//executorch/exir:umbrella"]',
            '["//executorch/exir:umbrella", "//executorch/unused:wrapper"]',
        )
        after["unused/BUCK"] = library("wrapper", "[]", "new_deps()")
        issues = regressions(before, after)
        self.assertTrue(any("new_deps()" in i.detail for i in issues))
        self.assertTrue(all(i.severity == "warning" for i in issues))

    def test_unsupported_local_dependencies_warn_without_import_cascade(self):
        before = fixture()
        self.arm_provider(before)
        before[TESTER] += "from executorch.backends.arm.tosa import specification\n"
        after = dict(before)
        after[BUCK] = after[BUCK].replace(
            '["//executorch/exir:umbrella"]',
            '["//executorch/exir:umbrella"] + select({"DEFAULT": ["//executorch/backends/arm/tosa:specification"]})',
        )
        issues = regressions(before, after)
        self.assertTrue(issues)
        self.assertTrue(all(i.severity == "warning" for i in issues))
        self.assertFalse(any(i.source == TESTER for i in issues))

    def test_unsupported_library_sources_warn_without_false_ownership_loss(self):
        before = fixture()
        after = dict(before)
        after[BUCK] = after[BUCK].replace(
            'glob(["tester/*.py"], exclude=["tester/excluded.py"])', "choose_sources()"
        )
        issues = regressions(before, after)
        self.assertTrue(issues)
        self.assertTrue(all(i.severity == "warning" for i in issues))
        self.assertFalse(any(i.category == "ownership" for i in issues))

    def test_deleting_public_arm_build_file_is_not_unsupported_syntax(self):
        before = fixture()
        self.arm_provider(before)
        before[TESTER] += "from executorch.backends.arm.tosa import specification\n"
        before[BUCK] = before[BUCK].replace(
            '["//executorch/exir:umbrella"]',
            '["//executorch/exir:umbrella", "//executorch/backends/arm/tosa:specification"]',
        )
        after = dict(before)
        del after["backends/arm/tosa/BUCK"]
        issues = regressions(before, after)
        self.assertTrue(any(i.severity == "error" for i in issues))
        self.assertTrue(any(i.category == "ownership" for i in issues))

    def test_external_parser_cleanup_does_not_reintroduce_existing_gap(self):
        before = fixture()
        before["exir/BUCK"] = library("umbrella", "[]", "choose_deps()") + library(
            "schema", '["schema.py"]'
        )
        after = dict(before)
        after["exir/BUCK"] = after["exir/BUCK"].replace("choose_deps()", "[]")
        self.assertEqual(set(), regressions(before, after))

    def test_new_confirmed_external_dependency_gap_still_fails(self):
        before = fixture()
        after = dict(before)
        after[
            TESTER
        ] += "from executorch.devtools.pte_tool.diff_pte import PTEDiffResult\n"
        issues = regressions(before, after)
        self.assertTrue(
            any(
                i.kind == "missing dependency" and i.severity == "error" for i in issues
            )
        )
