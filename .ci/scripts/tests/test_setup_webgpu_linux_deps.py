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

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / ".ci/scripts/setup-webgpu-linux-deps.sh"
# Not the script's default, so the tests check the override and survive a floor bump.
FLOOR = "GLIBCXX_3.4.99"
TOOLS = (
    "sudo",
    "timeout",
    "uname",
    "grep",
    "add-apt-repository",
    "apt-get",
    "sleep",
    "conda",
    "curl",
    "git",
)

# Stand-ins exercise the libstdc++ upgrade without touching apt or the network.
TOOL = r"""#!/usr/bin/env python3
import json, os, pathlib, re, subprocess, sys, time
name = pathlib.Path(sys.argv[0]).name
args = sys.argv[1:]
root = pathlib.Path(os.environ['TEST_ROOT'])
with (root / 'commands').open('a') as out:
    out.write(json.dumps([name, *args]) + '\n')
if name == 'sudo':
    os.execvp(args[0], args)
elif name == 'timeout':
    os.execv(os.environ['TEST_TIMEOUT'], ['timeout', '5', *args[1:]])
elif name == 'uname':
    print(os.environ['TEST_ARCH'] if args == ['-m'] else 'Linux')
elif name == 'grep':
    args = [str(root / 'libstdc++.so.6') if re.fullmatch(r'/usr/lib/.*/libstdc\+\+\.so\.6', a) else a for a in args]
    os.execv(os.environ['TEST_GREP'], ['grep', *args])
elif name == 'add-apt-repository':
    calls = [json.loads(line)[0] for line in (root / 'commands').open()]
    plan = os.environ['TEST_PPA'].split(',')
    action = plan[min(calls.count(name), len(plan)) - 1]
    if action == 'hang':
        time.sleep(300)
    if action != 'ok':
        sys.exit(1)
    (root / 'ppa').touch()
    # The real tool refreshes the package index unless -n is given, and ignores the result.
    if '-n' not in args:
        subprocess.run(['apt-get', 'update'])
elif name == 'apt-get':
    if args[0] == 'update' and (root / 'ppa').exists():
        if os.environ['TEST_FAIL_FIRST_REFRESH'] and not (root / 'refresh-failed').exists():
            (root / 'refresh-failed').touch()
            sys.exit(100)
        (root / 'refreshed').touch()
    elif 'libstdc++6' in args and (root / 'refreshed').exists():
        (root / 'libstdc++.so.6').write_text(os.environ['DAWN_GLIBCXX_FLOOR'] + '\n')
elif name in ('curl', 'git'):
    # Fail every download, so nothing is fetched; only the toolchain step is under test.
    sys.exit(1)
"""


@unittest.skipUnless(sys.platform == "linux", "The script sets up Linux CI hosts")
class TestSetupWebgpuLinuxDeps(unittest.TestCase):
    def run_setup(
        self,
        ppa,
        arch="x86_64",
        fail_first_refresh=False,
        dawn="missing",
        at_floor=False,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bin").mkdir()
            for name in TOOLS:
                tool = root / "bin" / name
                tool.write_text(TOOL)
                tool.chmod(0o755)
            (root / "libstdc++.so.6").write_text(
                (FLOOR if at_floor else "GLIBCXX_3.4.30") + "\n"
            )
            # Shell functions and startup files would run before the stand-ins on PATH.
            env = {
                key: value
                for key, value in os.environ.items()
                if not key.startswith(("DAWN_", "SWIFTSHADER_", "BASH_FUNC_"))
                and key not in ("BASH_ENV", "ENV")
            }
            env.update(
                {
                    "PATH": f"{root}/bin:" + os.environ["PATH"],
                    "DAWN_GLIBCXX_FLOOR": FLOOR,
                    "TEST_ROOT": str(root),
                    "TEST_GREP": shutil.which("grep"),
                    "TEST_TIMEOUT": shutil.which("timeout"),
                    "TEST_ARCH": arch,
                    "TEST_PPA": ppa,
                    "TEST_FAIL_FIRST_REFRESH": "1" if fail_first_refresh else "",
                }
            )
            # On a noexec temp folder, bash would skip these and run the real sudo.
            for name in TOOLS:
                if shutil.which(name, path=env["PATH"]) != str(root / "bin" / name):
                    self.skipTest(f"cannot run the stand-ins in {root}")
            if dawn != "unset":
                # A private folder without Dawn still takes the download path,
                # and keeps the script out of the shared /tmp/dawn-ci.
                env["DAWN_PREBUILT_DIR"] = str(root / "dawn")
            if dawn == "local":
                (root / "dawn/lib64/cmake/Dawn").mkdir(parents=True)
            result = subprocess.run(
                ["bash", "-c", 'set -euo pipefail; source "$0"', str(SCRIPT)],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            commands = [
                json.loads(line)
                for line in (root / "commands").read_text().splitlines()
            ]
            upgraded = FLOOR in (root / "libstdc++.so.6").read_text()
        names = [command[0] for command in commands]
        return {
            "returncode": result.returncode,
            "stderr": result.stderr,
            "ppa_tries": names.count("add-apt-repository"),
            "timeouts": [c[1] for c in commands if c[0] == "timeout"],
            "sleeps": [c[1] for c in commands if c[0] == "sleep"],
            "upgraded": upgraded,
            # conda runs right after the toolchain step on every path that goes on.
            "continued": "conda" in names,
        }

    def test_skips_the_ppa_when_libstdcxx_meets_the_floor(self):
        run = self.run_setup("fail", at_floor=True)
        self.assertEqual(run["ppa_tries"], 0)
        self.assertTrue(run["continued"], run["stderr"])

    def test_adds_the_ppa_on_the_first_try(self):
        run = self.run_setup("ok")
        self.assertEqual(run["ppa_tries"], 1)
        self.assertEqual(run["sleeps"], [])
        self.assertTrue(run["upgraded"])
        self.assertTrue(run["continued"], run["stderr"])

    def test_retries_until_the_ppa_is_added(self):
        run = self.run_setup("fail,fail,ok")
        self.assertEqual(run["ppa_tries"], 3)
        self.assertEqual(run["sleeps"], ["15", "30"])
        self.assertTrue(run["upgraded"])
        self.assertTrue(run["continued"], run["stderr"])

    def test_gives_up_after_four_tries_and_warns(self):
        run = self.run_setup("fail", arch="aarch64")
        self.assertEqual(run["ppa_tries"], 4)
        self.assertEqual(run["sleeps"], ["15", "30", "45"])
        self.assertIn("WARNING: could not add", run["stderr"])
        self.assertIn(
            "WARNING: /usr/lib/aarch64-linux-gnu/libstdc++.so.6 lacks", run["stderr"]
        )
        self.assertTrue(run["continued"], run["stderr"])

    def test_times_out_a_stalled_try(self):
        run = self.run_setup("hang,ok")
        self.assertEqual(run["timeouts"], ["120", "120"])
        self.assertEqual(run["ppa_tries"], 2)
        self.assertTrue(run["upgraded"])
        self.assertTrue(run["continued"], run["stderr"])

    def test_stops_before_the_download_when_libstdcxx_is_too_old(self):
        for dawn in ("unset", "missing"):
            with self.subTest(dawn=dawn):
                run = self.run_setup("fail", dawn=dawn)
                self.assertEqual(run["returncode"], 1)
                self.assertIn(
                    f"ERROR: /usr/lib/x86_64-linux-gnu/libstdc++.so.6 lacks {FLOOR}",
                    run["stderr"],
                )
                self.assertFalse(run["continued"])

    def test_only_warns_when_dawn_is_local(self):
        run = self.run_setup("fail", dawn="local")
        self.assertIn(
            f"WARNING: /usr/lib/x86_64-linux-gnu/libstdc++.so.6 lacks {FLOOR}\n",
            run["stderr"],
        )
        self.assertTrue(run["continued"], run["stderr"])

    def test_recovers_from_one_failed_index_refresh(self):
        run = self.run_setup("ok", fail_first_refresh=True)
        self.assertTrue(run["upgraded"])
        self.assertTrue(run["continued"], run["stderr"])


if __name__ == "__main__":
    unittest.main()
