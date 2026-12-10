# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from pathlib import Path

import yaml


WORKFLOWS = Path(__file__).resolve().parents[3] / ".github/workflows"
REPORTER_IMAGE = "ci-image:executorch-ubuntu-22.04-clang12"


class LLMServerReportWorkflowTest(unittest.TestCase):
    def test_only_the_reporter_capable_image_enables_uploads(self):
        workflow = yaml.safe_load(
            (WORKFLOWS / "_llm_server.yml").read_text(encoding="utf-8")
        )
        triggers = workflow.get("on", workflow.get(True))
        self.assertEqual(
            triggers["workflow_call"]["inputs"]["docker-image"]["default"],
            REPORTER_IMAGE,
        )
        linux = workflow["jobs"]["linux"]
        self.assertEqual(
            linux["uses"],
            "pytorch/test-infra/.github/workflows/linux_job_v3.yml@release/2.16",
        )
        self.assertEqual(
            linux["with"]["upload-test-run-reports"],
            f"${{{{ inputs.docker-image == '{REPORTER_IMAGE}' }}}}",
        )
        self.assertEqual(
            linux["permissions"], {"id-token": "write", "contents": "read"}
        )
