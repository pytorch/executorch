# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = yaml.safe_load(
    (ROOT / ".github/workflows/_get-changed-files.yml").read_text()
)["jobs"]["get-changed-files"]["steps"][0]["run"]
BASH = shutil.which("bash")
if sys.platform == "win32":
    git_bash = (
        Path(os.environ.get("ProgramFiles", "C:/Program Files"))
        / "Git/usr/bin/bash.exe"
    )
    if git_bash.is_file():
        BASH = str(git_bash)


@unittest.skipUnless(
    BASH and shutil.which("jq"), "Workflow-script checks require bash and jq"
)
class ChangedFilesTest(unittest.TestCase):
    def run_workflow(
        self, response, event="push", fail=False, before="a" * 40, complete=True
    ):
        with tempfile.TemporaryDirectory(prefix="CI fixture ") as directory:
            root = Path(directory)
            fixture = root / "response.json"
            fixture.write_text(json.dumps(response))
            gh = root / "gh.py"
            gh.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, subprocess, sys\n"
                'if os.environ.get("FAIL_API") == "true": sys.exit(1)\n'
                "if '--slurp' in sys.argv and '--jq' in sys.argv: sys.exit(2)\n"
                'with open(os.environ["API_RESPONSE"]) as response:\n'
                "    data = json.load(response)\n"
                "if '--slurp' in sys.argv: data = [data]\n"
                "if '--jq' in sys.argv:\n"
                '    query = sys.argv[sys.argv.index("--jq") + 1]\n'
                '    sys.exit(subprocess.run(["jq", "-r", query], input=json.dumps(data), text=True).returncode)\n'
                "print(json.dumps(data))\n"
                "if os.environ.get('FAIL_API') == 'after': sys.exit(1)\n"
            )
            output = root / "output"
            # Invoke the fixture with this interpreter rather than relying on
            # Unix executable bits, shebangs, or PATH syntax on Windows.
            script = 'gh() { "$TEST_PYTHON" "$TEST_GH" "$@"; }\n' + SCRIPT
            for expression, value in {
                "${{ github.event_name }}": event,
                "${{ github.repository }}": "pytorch/executorch",
                "${{ github.event.number }}": "1",
                "${{ github.event.before }}": before,
                "${{ github.sha }}": "b" * 40,
            }.items():
                script = script.replace(expression, value)
            subprocess.run(
                [BASH, "-c", script],
                env={
                    **os.environ,
                    "TEST_PYTHON": Path(sys.executable).as_posix(),
                    "TEST_GH": gh.as_posix(),
                    "API_RESPONSE": fixture.as_posix(),
                    "FAIL_API": str(fail).lower(),
                    "INCLUDE_PUSH_DIFF": "true",
                    "INCLUDE_REMOVED_PATHS": str(complete).lower(),
                    "GITHUB_OUTPUT": output.as_posix(),
                },
                check=True,
                capture_output=True,
                text=True,
            )
            return output.read_text().strip().removeprefix("changed-files=")

    def test_removed_and_both_renamed_paths_are_reported(self):
        files = [
            {"filename": "backends/samsung/removed.py", "status": "removed"},
            {
                "filename": "docs/moved.py",
                "previous_filename": "backends/qualcomm/old.py",
                "status": "renamed",
            },
        ]
        for event, response in [("push", {"files": files}), ("pull_request", files)]:
            with self.subTest(event=event):
                paths = self.run_workflow(response, event).split()
                self.assertEqual(
                    set(paths),
                    {f["filename"] for f in files} | {"backends/qualcomm/old.py"},
                )

    def test_compare_file_limit_forces_full_coverage(self):
        files = [{"filename": f"docs/{index}.md"} for index in range(300)]
        paths = self.run_workflow({"files": files}).split()
        self.assertEqual(paths[0], "*")
        self.assertEqual(set(paths[1:]), {f["filename"] for f in files})
        self.assertNotIn("*", self.run_workflow({"files": files[:299]}).split())

    def test_large_pr_file_list_is_not_truncated(self):
        files = [{"filename": f"docs/{index}.md"} for index in range(310)]
        self.assertEqual(len(self.run_workflow(files, "pull_request").split()), 310)

    def test_pr_file_limit_marks_unknown_without_hiding_returned_paths(self):
        files = [{"filename": f"docs/{index}.md"} for index in range(3000)]
        paths = self.run_workflow(files, "pull_request").split()
        self.assertEqual(paths[0], "*")
        self.assertEqual(len(paths), 3001)

    def test_unknown_comparison_and_new_branch_force_full_coverage(self):
        self.assertEqual(self.run_workflow({"files": []}), "*")
        self.assertEqual(self.run_workflow({}, fail=True), "*")
        self.assertEqual(self.run_workflow({}, before="0" * 40), "*")

    def test_partial_api_results_and_invalid_file_data_force_full_coverage(self):
        files = [{"filename": "docs/a.md", "status": "modified"}]
        for event, response in [("push", {"files": files}), ("pull_request", files)]:
            with self.subTest(event=event):
                self.assertEqual(self.run_workflow(response, event, fail="after"), "*")
        self.assertEqual(
            self.run_workflow([*files, "invalid file record"], "pull_request"), "*"
        )

    def test_default_explicit_file_consumers_only_receive_current_paths(self):
        files = [
            {"filename": "removed.py", "status": "removed"},
            {
                "filename": "renamed.py",
                "previous_filename": "old.py",
                "status": "renamed",
            },
            {"filename": "present.py", "status": "modified"},
        ]
        for event, response in [("push", {"files": files}), ("pull_request", files)]:
            with self.subTest(event=event):
                self.assertEqual(
                    self.run_workflow(response, event, complete=False).split(),
                    ["renamed.py", "present.py"],
                )

    def test_default_consumers_do_not_receive_compound_unknown_markers(self):
        files = [
            {"filename": f"docs/{index}.md", "status": "modified"}
            for index in range(300)
        ]
        paths = self.run_workflow({"files": files}, complete=False).split()
        self.assertNotIn("*", paths)
        self.assertEqual(len(paths), 300)


if __name__ == "__main__":
    unittest.main()
