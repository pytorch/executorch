# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[3]


def load_updater():
    path = ROOT / ".github/scripts/update_pytorch_pin.py"
    spec = importlib.util.spec_from_file_location("update_pytorch_pin", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestUpdatePytorchPin(unittest.TestCase):
    def test_torchao_channels_follow_installed_wheel_variants(self):
        updater = load_updater()
        utils = updater.runpy.run_path(str(ROOT / "install_utils.py"))
        utils["CUDA_DEPENDENCY_OVERRIDES"] = {"cu134": {"torchao_channel": "cpu"}}
        with patch.object(updater.runpy, "run_path", return_value=utils):
            channels = updater.get_supported_torchao_channels()
        self.assertEqual(channels, ["cpu", "cu132", "cu135"])

    def test_torchao_pin_covers_supported_nightly_channels(self):
        updater = load_updater()
        older = "0.19.0.dev20261031"
        newer = "0.19.0.dev20261101"
        versions = {
            "cpu": {older, newer},
            "cu130": {older},
            "cu132": {older, newer},
            "cu134": {older, newer},
        }

        with (
            patch.object(
                updater, "get_supported_torchao_channels", return_value=list(versions)
            ),
            patch.object(
                updater, "get_torchao_versions", side_effect=versions.__getitem__
            ),
        ):
            self.assertEqual(
                updater.get_latest_torchao_nightly("20261101"),
                older,
            )

    def test_torchao_commit_prefers_success_over_newer_failure_and_cancelled(self):
        updater = load_updater()
        runs = [
            {"head_sha": "cancelled", "status": "completed", "conclusion": "cancelled"},
            {"head_sha": "failed", "status": "completed", "conclusion": "failure"},
            {"head_sha": "successful", "status": "completed", "conclusion": "success"},
        ]

        with patch.object(updater, "get_json", return_value={"workflow_runs": runs}):
            self.assertEqual(
                updater.get_torchao_commit_hash("0.19.0.dev20261101"),
                "successful",
            )

    def test_torchao_commit_accepts_completed_failure_without_success(self):
        updater = load_updater()
        runs = [
            {"head_sha": "queued", "status": "queued", "conclusion": None},
            {"head_sha": "cancelled", "status": "completed", "conclusion": "cancelled"},
            {"head_sha": "failed", "status": "completed", "conclusion": "failure"},
        ]
        with patch.object(updater, "get_json", return_value={"workflow_runs": runs}):
            self.assertEqual(
                updater.get_torchao_commit_hash("0.19.0.dev20261101"),
                "failed",
            )


if __name__ == "__main__":
    unittest.main()
