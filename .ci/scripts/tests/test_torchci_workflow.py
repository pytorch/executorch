# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import shutil
import subprocess
import tempfile
import unittest
from itertools import product
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS = ROOT / ".github/workflows"
REUSABLE = "./.github/workflows/_unittest.yml"
REPORTING_UNITTESTS = {
    ("pull.yml", "unittest"),
    ("pull.yml", "unittest-editable"),
    ("trunk.yml", "unittest-release"),
}
BACKEND = "./.github/workflows/_test_backend.yml"
CLANG12 = "ci-image:executorch-ubuntu-22.04-clang12"
# Images whose torch carries the reporter (TORCHCI_REPORTS in .ci/docker/build.sh).
TORCHCI_IMAGES = {
    CLANG12,
    "ci-image:executorch-ubuntu-22.04-gcc11",
    "ci-image:executorch-ubuntu-22.04-arm-sdk",
    "ci-image:executorch-ubuntu-24.04-arm-sdk",
}


def load_workflow(name):
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


class TorchciWorkflowTest(unittest.TestCase):
    def test_reporting_is_off_by_default_and_linux_only(self):
        workflow = load_workflow("_unittest.yml")
        triggers = workflow.get("on", workflow.get(True))
        report_input = triggers["workflow_call"]["inputs"]["upload-test-run-reports"]
        self.assertEqual(report_input["type"], "boolean")
        self.assertIs(report_input["default"], False)
        jobs = workflow["jobs"]
        self.assertEqual(
            jobs["linux"]["with"]["upload-test-run-reports"],
            "${{ inputs.upload-test-run-reports && inputs.build-tool == 'cmake' }}",
        )
        for platform in ("macos", "windows"):
            self.assertNotIn("upload-test-run-reports", jobs[platform]["with"])

    def test_backend_reporting_is_off_by_default_and_linux_only(self):
        workflow = load_workflow("_test_backend.yml")
        triggers = workflow.get("on", workflow.get(True))
        report_input = triggers["workflow_call"]["inputs"]["upload-test-run-reports"]
        self.assertEqual(report_input["type"], "boolean")
        self.assertIs(report_input["default"], False)
        for name, job in workflow["jobs"].items():
            with self.subTest(job=name):
                if name == "test-backend-linux":
                    self.assertEqual(
                        job["with"]["upload-test-run-reports"],
                        "${{ inputs.upload-test-run-reports }}",
                    )
                else:
                    self.assertNotIn("upload-test-run-reports", job.get("with", {}))

    def test_only_backend_suites_on_torchci_images_opt_in(self):
        opted = {
            ("test-backend-cpu.yml", "test-cpu"),
            ("test-backend-arm.yml", "test-arm"),
            ("test-backend-arm.yml", "test-arm-vgf"),
            ("test-backend-cortex-m.yml", "test-cortex-m"),
            ("test-backend-xnnpack.yml", "test-xnnpack"),
            ("test-backend-vulkan.yml", "test-vulkan"),
            ("test-backend-webgpu.yml", "test-webgpu"),
            ("test-backend-qnn.yml", "test-qnn"),
            ("test-backend-openvino.yml", "test-openvino"),
            ("test-backend-nxp.yml", "test-nxp"),
        }
        callers = {}
        for path in WORKFLOWS.glob("*.yml"):
            for name, job in load_workflow(path.name).get("jobs", {}).items():
                if job.get("uses") == BACKEND:
                    callers[(path.name, name)] = job
        self.assertLessEqual(opted, set(callers))
        for key, job in callers.items():
            with self.subTest(caller=key):
                self.assertEqual(
                    job["with"].get("upload-test-run-reports", False), key in opted
                )
                if key in opted:
                    image = job["with"].get("docker-image", CLANG12)
                    self.assertIn(image, TORCHCI_IMAGES)
                    self.assertEqual(
                        job["permissions"], {"id-token": "write", "contents": "read"}
                    )

    def test_linux_does_not_lower_the_callers_actions_permission(self):
        workflow = load_workflow("_unittest.yml")
        self.assertNotIn("permissions", workflow)
        self.assertNotIn("permissions", workflow["jobs"]["linux"])
        self.assertEqual(
            workflow["jobs"]["linux"]["uses"],
            "pytorch/test-infra/.github/workflows/linux_job_v3.yml@release/2.16",
        )

    def test_all_four_callers_have_the_intended_opt_in_and_permission(self):
        callers = {}
        for path in WORKFLOWS.glob("*.yml"):
            for name, job in load_workflow(path.name).get("jobs", {}).items():
                if job.get("uses") == REUSABLE:
                    callers[(path.name, name)] = job
        self.assertEqual(
            set(callers), REPORTING_UNITTESTS | {("pull.yml", "unittest-buck")}
        )
        for key, job in callers.items():
            with self.subTest(caller=key):
                opted_in = key in REPORTING_UNITTESTS
                self.assertEqual(
                    job["with"].get("upload-test-run-reports", False), opted_in
                )
                permissions = {"id-token": "write", "contents": "read"}
                if opted_in:
                    if key != ("pull.yml", "unittest-editable"):
                        permissions["actions"] = "read"
                    self.assertEqual(job["with"]["build-tool"], "cmake")
                    self.assertEqual(job["with"]["docker-image"], CLANG12)
                    self.assertEqual(
                        str(job["with"].get("editable", "false")).lower(),
                        "true" if key == ("pull.yml", "unittest-editable") else "false",
                    )
                self.assertEqual(job["permissions"], permissions)

    def test_repository_permissions_for_unittest_callers(self):
        actions_read = {("pull.yml", "unittest"), ("trunk.yml", "unittest-release")}
        for name in ("pull.yml", "trunk.yml"):
            for key, job in load_workflow(name)["jobs"].items():
                if (name, key) in actions_read:
                    self.assertEqual(job["permissions"]["actions"], "read")
                else:
                    self.assertNotIn("actions", job.get("permissions", {}))

    def test_image_resolution_and_linux_entrypoint_are_preserved(self):
        jobs = load_workflow("_unittest.yml")["jobs"]
        self.assertEqual(jobs["linux"]["needs"], "docker-image")
        self.assertEqual(
            jobs["docker-image"]["uses"], "./.github/workflows/_docker-image.yml"
        )
        script = jobs["linux"]["with"]["script"]
        self.assertIn('.ci/scripts/unittest-linux.sh --build-tool "', script)
        self.assertIn(' --build-mode "${{ inputs.build-mode }}"', script)
        self.assertIn(' --editable "${{ inputs.editable }}"', script)

    @unittest.skipUnless(
        os.name != "nt" and shutil.which("bash"), "requires POSIX Bash"
    )
    def test_only_reporting_editable_jobs_set_the_test_config(self):
        script = load_workflow("_unittest.yml")["jobs"]["linux"]["with"]["script"]
        guard = (
            "${{ inputs.upload-test-run-reports && inputs.build-tool == 'cmake' "
            "&& inputs.editable == 'true' }}"
        )
        self.assertIn(guard, script)
        with tempfile.TemporaryDirectory() as directory:
            stub = Path(directory) / ".ci/scripts/unittest-linux.sh"
            stub.parent.mkdir(parents=True)
            stub.write_text(
                '#!/bin/bash\nprintf "%s\\n%s\\n" "${TEST_CONFIG-unset}" "$*"\nexit 7\n',
                encoding="utf-8",
            )
            stub.chmod(0o755)
            env = dict(os.environ)
            env.pop("TEST_CONFIG", None)
            for enabled, tool, editable in product(
                (False, True), ("cmake", "buck2"), ("true", "false")
            ):
                with self.subTest(enabled=enabled, tool=tool, editable=editable):
                    tagged = enabled and tool == "cmake" and editable == "true"
                    rendered = (
                        script.replace(guard, str(tagged).lower())
                        .replace("${{ inputs.build-tool }}", tool)
                        .replace("${{ inputs.build-mode }}", "Debug")
                        .replace("${{ inputs.editable }}", editable)
                    )
                    result = subprocess.run(
                        ["bash", "-c", rendered],
                        cwd=directory,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                    self.assertEqual(result.returncode, 7, result.stderr)
                    self.assertEqual(
                        result.stdout.splitlines(),
                        [
                            "editable" if tagged else "unset",
                            f"--build-tool {tool} --build-mode Debug --editable {editable}",
                        ],
                    )
