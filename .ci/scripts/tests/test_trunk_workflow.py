# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from pathlib import Path

import yaml
from workflow_test_utils import evaluate_condition


ROOT = Path(__file__).resolve().parents[3]
JOBS = yaml.safe_load((ROOT / ".github/workflows/trunk.yml").read_text())["jobs"]
SAMPLED_JOBS = (
    "arm",
    "test-models-linux-aarch64",
    "test-demo-backend-delegation",
    "test-llama-runner-linux",
    "test-torchao-huggingface-checkpoints",
    "test-qnn-model",
    "test-qnn-optimum-model",
    "test-huggingface-transformers-xnnpack",
    "test-llama-runner-qnn-linux",
    "unittest-release",
    "test-samsung-quantmodels-linux",
    "test-samsung-models-linux",
)


class TrunkCoverageTest(unittest.TestCase):
    def selected(self, event, ref, paths, sampled=False, fork=False):
        return {
            name
            for name in SAMPLED_JOBS
            if evaluate_condition(JOBS[name]["if"], event, ref, paths, sampled, fork)
        }

    def test_release_runtime_changes_run_every_newly_sampled_suite(self):
        self.assertEqual(
            self.selected(
                "push", "refs/heads/release/1.6", "runtime/executor/method.cpp"
            ),
            set(SAMPLED_JOBS),
        )

    def test_unknown_and_truncated_diffs_require_full_coverage(self):
        for paths in ["*", "* docs/a.md"]:
            with self.subTest(paths=paths):
                self.assertEqual(
                    self.selected("push", "refs/heads/main", paths), set(SAMPLED_JOBS)
                )

    def test_main_sampling_keeps_unrelated_pushes_reduced(self):
        self.assertEqual(self.selected("push", "refs/heads/main", "docs/a.md"), set())
        self.assertEqual(
            self.selected("push", "refs/heads/main", "docs/a.md", sampled=True),
            set(SAMPLED_JOBS),
        )

    def test_trunk_prs_retain_fork_secret_restrictions(self):
        self.assertEqual(
            self.selected("pull_request", "refs/pull/1/merge", ".ci/scripts/utils.sh"),
            set(SAMPLED_JOBS),
        )
        self.assertEqual(
            self.selected(
                "pull_request", "refs/pull/1/merge", ".ci/scripts/utils.sh", fork=True
            ),
            set(SAMPLED_JOBS)
            - {
                "test-huggingface-transformers-xnnpack",
                "test-samsung-quantmodels-linux",
                "test-samsung-models-linux",
            },
        )

    def test_related_backend_paths_run_their_integration_suites(self):
        self.assertEqual(
            self.selected(
                "push", "refs/heads/main", "backends/samsung/removed.py docs/moved.py"
            ),
            {"test-samsung-quantmodels-linux", "test-samsung-models-linux"},
        )
        self.assertIn(
            "arm",
            self.selected(
                "push", "refs/heads/main", "backends/arm/old.py docs/moved.py"
            ),
        )
        self.assertTrue(
            {"test-qnn-model", "test-qnn-optimum-model", "test-llama-runner-qnn-linux"}
            <= self.selected(
                "push", "refs/heads/main", "backends/qualcomm/old.py docs/moved.py"
            )
        )
