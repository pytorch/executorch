# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


class ZephyrWorkspaceTest(unittest.TestCase):
    def test_sdk_install_retries_directly_after_proxy_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            checkout = base / "review-checkout"
            for relative in (
                ".ci/scripts/test_zephyr.sh",
                ".ci/scripts/utils.sh",
                ".ci/scripts/zephyr-utils.sh",
                "zephyr/README.md",
                "zephyr/DEVELOPMENT.md",
                "zephyr/workspaces.json",
                "zephyr/executorch.yaml",
            ):
                destination = checkout / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / relative, destination)

            manifest = checkout / "zephyr/executorch.yaml"
            manifest.write_bytes(manifest.read_text().replace("\n", "\r\n").encode())

            workspace = base / "workspace"
            (workspace / ".west").mkdir(parents=True)
            (workspace / ".west/config").touch()
            (workspace / "zephyr").mkdir()
            (workspace / "zephyr/west.yml").touch()
            cache = base / "sdk-cache"
            cache.mkdir()
            commands = base / "commands"
            commands.mkdir()
            for name in (
                "python",
                "FVP_Corstone_SSE-300_Ethos-U55",
                "FVP_Corstone_SSE-320",
            ):
                (commands / name).write_text("#!/bin/bash\nexit 0\n")
            (commands / "python3").write_text(
                "#!/bin/bash\n"
                'if [[ "$1" == -c ]]; then echo 1.0.1; exit; fi\n'
                "trap 'echo stopped >> \"$TEST_LOG\"; exit' TERM\n"
                'touch "$PROXY_READY"\n'
                "while :; do sleep 0.05; done\n"
            )
            (commands / "wget").write_text(
                "#!/bin/bash\n"
                'for _ in {1..100}; do [[ -f "$PROXY_READY" ]] && exit 0; sleep 0.01; done\n'
                "exit 1\n"
            )
            (commands / "west").write_text(
                "#!/bin/bash\n"
                'if [[ "$1" == sdk && "$2" == install ]]; then\n'
                '  if [[ "$*" == *--api-url* && -n "$ZEPHYR_SDK_API_URL" ]]; then\n'
                '    echo proxy >> "$TEST_LOG"; exit 31\n'
                "  fi\n"
                '  [[ -z "$ZEPHYR_SDK_API_URL" && "$*" != *--api-url* ]] || exit 1\n'
                '  echo direct >> "$TEST_LOG"\n'
                "fi\n"
            )
            for command in commands.iterdir():
                command.chmod(0o755)
            log = base / "commands.log"
            result = subprocess.run(
                [
                    "bash",
                    str(checkout / ".ci/scripts/test_zephyr.sh"),
                    "--setup-only",
                    "--zephyr-dev-root",
                    str(workspace),
                ],
                env={
                    **os.environ,
                    "PATH": f"{commands}{os.pathsep}{os.environ['PATH']}",
                    "TEST_LOG": str(log),
                    "PROXY_READY": str(base / "ready"),
                    "ZEPHYR_SDK_API_URL": "",
                    "ZEPHYR_SDK_RELEASE_PROXY_CACHE_DIR": str(cache),
                },
                text=True,
                capture_output=True,
                timeout=10,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(
                log.read_text().splitlines(), ["proxy", "stopped", "direct"]
            )

    def test_reuse_keeps_workspace_and_uses_current_checkout(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            workspace = base / "existing workspace"
            (workspace / "zephyr").mkdir(parents=True)
            (workspace / "zephyr/west.yml").touch()
            sentinel = workspace / "build" / "user-data"
            sentinel.parent.mkdir(parents=True)
            sentinel.write_text("keep")
            commands = base / "commands"
            commands.mkdir()
            log = base / "commands.log"
            python = commands / "python"
            python.write_text(
                "#!/bin/bash\n"
                '[[ "$1" == -m ]] || exit 1\n'
                'printf "python %s\\n" "$*" >> "$TEST_LOG"\n'
            )
            west = commands / "west"
            west.write_text(
                "#!/bin/bash\n"
                '[[ "$1" == build && "$ZEPHYR_BASE" == "$ET_WORKSPACE/zephyr" ]] || exit 1\n'
                '[[ "$PYTHONPATH" == "${ET}/src" ]] || exit 1\n'
                '[[ "$ZEPHYR_EXTRA_MODULES" == "/extra/module;$ET" ]] || exit 1\n'
                'printf "west %s module=%s\\n" "$*" "$ZEPHYR_EXTRA_MODULES" >> "$TEST_LOG"\n'
            )
            python.chmod(0o755)
            west.chmod(0o755)
            result = subprocess.run(
                [
                    "bash",
                    str(ROOT / ".ci/scripts/test_zephyr.sh"),
                    "--skip-zephyr-setup",
                    "--zephyr-dev-root",
                    str(workspace),
                    "--targets",
                    "ethos-u55",
                ],
                env={
                    **os.environ,
                    "PATH": f"{commands}{os.pathsep}{os.environ['PATH']}",
                    "PYTHONPATH": "",
                    "TEST_LOG": str(log),
                    "ZEPHYR_EXTRA_MODULES": "/extra/module",
                },
                text=True,
                capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(sentinel.read_text(), "keep")
            calls = log.read_text()
            self.assertEqual(calls.count("west build"), 1)
            module = calls.split("module=/extra/module;", 1)[1].strip()
            self.assertEqual(Path(module), ROOT)


if __name__ == "__main__":
    unittest.main()
