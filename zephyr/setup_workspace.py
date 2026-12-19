# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Optionally prepare a Zephyr workspace for ExecuTorch development."""

import argparse
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILES = json.loads(Path(__file__).with_name("workspaces.json").read_text())
CMAKE_REQUIREMENT = "cmake>=3.28,<4"


def read_cache(path):
    """Read CMake settings saved by an existing build."""
    result = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            if not line.startswith(("#", "//")) and ":" in line and "=" in line:
                key, value = line.split("=", 1)
                result[key.split(":", 1)[0]] = value
    return result


def sdk_has_toolchain(sdk, toolchain):
    """Accept the SDK 0.x and 1.x GNU toolchain layouts."""
    return any(
        (Path(sdk) / prefix / toolchain / "bin" / f"{toolchain}-gcc").is_file()
        for prefix in ("", "gnu")
    )


def cmake_supported():
    """Return whether the active CMake meets ExecuTorch's version constraint."""
    cmake = shutil.which("cmake")
    if not cmake:
        return False
    result = subprocess.run(
        [cmake, "--version"], capture_output=True, text=True, timeout=10
    )
    version = re.search(r"^cmake version (\d+)\.(\d+)\.", result.stdout)
    return (
        result.returncode == 0
        and version is not None
        and (int(version[1]) == 3 and int(version[2]) >= 28)
    )


class Environment:
    """Resolve one workspace without changing an existing installation."""

    def __init__(self, profile="upstream", workspace=None, output=None):
        self.profile = profile
        self.board = None
        self.definition = PROFILES[profile]
        self.workspace = Path(workspace).expanduser().resolve() if workspace else None
        self.output = Path(output or ROOT / "out/zephyr").resolve()
        self.settings = self.output / "settings" / f"{profile}.json"
        self.saved = (
            json.loads(self.settings.read_text()) if self.settings.exists() else {}
        )
        self.base = None

    @classmethod
    def for_board(cls, board, workspace=None, output=None):
        """Use shared dependencies; Zephyr resolves the board when building."""
        env = cls(workspace=workspace, output=output)
        env.board = board
        return env

    def compatible(self, root):
        return (root / ".west").is_dir() and (root / "zephyr/west.yml").is_file()

    def locate(self):
        """Prefer explicit settings, the enclosing workspace, then saved setup."""
        if self.workspace is not None:
            return (
                self.workspace.parent
                if (self.workspace / "west.yml").is_file()
                and (self.workspace.parent / ".west").is_dir()
                else self.workspace
            )
        if os.environ.get("ZEPHYR_BASE"):
            return Path(os.environ["ZEPHYR_BASE"]).resolve().parent
        for parent in (ROOT, *ROOT.parents):
            if (parent / ".west").is_dir():
                return parent
        if self.saved.get("workspace"):
            return Path(self.saved["workspace"])
        managed = self.output / "workspaces" / self.profile
        if managed.exists():
            return managed
        # Reuse the workspace associated with a previous BundleIO build.
        candidates = set()
        for builds in (
            ROOT / "arm_test/zephyr-bundleio",
            self.output / "builds/bundleio",
        ):
            for path in builds.glob("*/*/CMakeCache.txt"):
                base = read_cache(path).get("ZEPHYR_BASE")
                if base and self.compatible(Path(base).parent):
                    candidates.add(Path(base).parent)
        if len(candidates) > 1:
            raise ValueError(
                f"Multiple {self.profile} workspaces found; select one with --workspace"
            )
        return next(iter(candidates), managed)

    def command(self, args, cwd=None, env=None):
        """Run setup visibly while keeping --shell output sourceable."""
        print("+ " + shlex.join(map(str, args)), file=sys.stderr)
        subprocess.run(
            list(map(str, args)),
            cwd=cwd,
            env=env,
            check=True,
            stdout=sys.stderr,
            stderr=sys.stderr,
            timeout=1800,
        )

    def find_registered_sdk(self, toolchain, exact=False):
        """Find a registered SDK that includes the requested compiler."""
        # Let CMake use its SDK package registry and normal search rules.
        probe = self.output / "tools/sdk-probe"
        probe.mkdir(parents=True, exist_ok=True)
        script = probe / "find.cmake"
        version = self.definition["sdk"] + (" EXACT" if exact else "")
        script.write_text(
            f'find_package(Zephyr-sdk {version} QUIET CONFIG)\nif(Zephyr-sdk_FOUND)\n  message("SDK=${{ZEPHYR_SDK_INSTALL_DIR}}")\nendif()\n'
        )
        found = subprocess.run(
            ["cmake", "-P", str(script)],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        return next(
            (
                candidate
                for candidate in re.findall(r"SDK=(.+)", found.stderr)
                if sdk_has_toolchain(candidate, toolchain)
            ),
            None,
        )

    def resolve_sdk(self, install, env, caches):
        """Find or install an SDK with the required toolchain."""
        toolchain = self.definition["toolchain"]
        sdk = env.get("ZEPHYR_SDK_INSTALL_DIR")
        if sdk and not sdk_has_toolchain(sdk, toolchain):
            raise ValueError(f"SDK lacks {toolchain}: {sdk}")
        if not sdk:
            sdk = next(
                (
                    candidate
                    for candidate in (
                        self.saved.get("sdk"),
                        *(cache.get("ZEPHYR_SDK_INSTALL_DIR") for cache in caches),
                    )
                    if candidate and sdk_has_toolchain(candidate, toolchain)
                ),
                None,
            )
        if not sdk:
            sdk = self.find_registered_sdk(toolchain)
        if not sdk:
            if not install:
                raise ValueError(
                    "Zephyr SDK not found; run zephyr/setup_workspace.py without --check"
                )
            sdk = str(self.output / "tools" / f"zephyr-sdk-{self.definition['sdk']}")
            help_text = subprocess.run(
                [sys.executable, "-m", "west", "sdk", "install", "--help"],
                cwd=self.base.parent,
                env=env,
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            ).stdout
            toolchains = (
                "--gnu-toolchains"
                if "--gnu-toolchains" in help_text
                else "--toolchains"
            )
            api_args = (
                ["--api-url", env["ZEPHYR_SDK_API_URL"]]
                if env.get("ZEPHYR_SDK_API_URL")
                else []
            )
            self.command(
                [
                    sys.executable,
                    "-m",
                    "west",
                    "sdk",
                    "install",
                    "--version",
                    self.definition["sdk"],
                    "--install-dir",
                    sdk,
                    *api_args,
                    toolchains,
                    toolchain,
                ],
                cwd=self.base.parent,
                env=env,
            )
            # West may install the compiler into an already registered SDK.
            if not sdk_has_toolchain(sdk, toolchain):
                sdk = self.find_registered_sdk(toolchain, exact=True)
            if not sdk:
                raise ValueError(f"Zephyr SDK installed without finding {toolchain}")
        return str(sdk)

    def tools(self, install):
        """Resolve the Zephyr SDK and optional J-Link executable."""
        env = dict(os.environ)
        env["ZEPHYR_BASE"] = str(self.base)
        env.setdefault("CMAKE_BUILD_PARALLEL_LEVEL", "2")
        caches = [
            read_cache(path)
            for folder in (
                ROOT / "arm_test/zephyr-bundleio",
                self.output / "builds/bundleio",
            )
            for path in folder.glob("*/*/CMakeCache.txt")
            if read_cache(path).get("ZEPHYR_BASE") == str(self.base)
        ]
        sdk = self.resolve_sdk(install, env, caches)
        env["ZEPHYR_SDK_INSTALL_DIR"] = sdk
        jlink = (
            env.get("JLINK_EXE")
            or shutil.which("JLinkExe")
            or shutil.which(self.saved.get("jlink") or "")
            or shutil.which("/opt/SEGGER/JLink/JLinkExe")
        )
        if jlink:
            env["JLINK_EXE"] = str(jlink)
        self.saved.update(sdk=str(sdk), jlink=jlink)
        return env

    def validate_workspace(self, root, incomplete):
        """Reject unrelated directories before installing dependencies."""
        if root.exists() and not root.is_dir():
            raise ValueError(f"Workspace must be a directory: {root}")
        if not (root / ".west").is_dir():
            if root.exists() and any(root.iterdir()):
                raise ValueError(
                    f"Workspace must be empty or initialized by west: {root}"
                )
        elif not incomplete and not self.compatible(root):
            raise ValueError(f"Invalid Zephyr workspace: {root}")

    def _prepare_host_tools(self, install):
        cmake_ready = cmake_supported()
        missing = []
        if install:
            missing = [
                package
                for module, package in (
                    ("west", "west"),
                    ("elftools", "pyelftools"),
                    ("pykwalify", "pykwalify"),
                    ("jsonschema", "jsonschema"),
                )
                if importlib.util.find_spec(module) is None
            ]
            if not cmake_ready:
                missing.append(CMAKE_REQUIREMENT)
            if shutil.which("ninja") is None:
                missing.append("ninja")
            if missing:
                self.command([sys.executable, "-m", "pip", "install", *missing])
                cmake_ready = cmake_supported()
        if not cmake_ready:
            raise ValueError(
                "Use CMake >=3.28 and <4 on PATH, "
                f'e.g. python -m pip install "{CMAKE_REQUIREMENT}" in your active environment'
            )
        if importlib.util.find_spec("west") is None:
            raise ValueError("Install west in the active Python environment.")
        return bool(missing)

    def prepare(self, install=False):
        """Resolve dependencies; provision only when explicitly requested."""
        root = self.locate()
        managed = (root / ".west/executorch-managed").is_file()
        ready = root / ".west/executorch-ready"
        incomplete = managed and not ready.exists()
        self.validate_workspace(root, incomplete)
        new_workspace = not (root / ".west").is_dir()
        if new_workspace and not install:
            raise ValueError(
                f"No Zephyr workspace found. Run: python {ROOT / 'zephyr/setup_workspace.py'} "
                + (
                    f"--board {self.board}"
                    if self.board
                    else f"--profile {self.profile}"
                )
            )
        installed_host_tools = self._prepare_host_tools(
            install and (managed or new_workspace)
        )
        if new_workspace:
            root.mkdir(parents=True, exist_ok=True)
            init_env = {
                key: value for key, value in os.environ.items() if key != "ZEPHYR_BASE"
            }
            # Publish only a successful checkout, using a same-filesystem rename.
            with tempfile.TemporaryDirectory(
                prefix="executorch-west-init-", dir=root.parent
            ) as cwd:
                staged = Path(cwd) / "workspace"
                self.command(
                    [
                        sys.executable,
                        "-m",
                        "west",
                        "init",
                        "-m",
                        self.definition["url"],
                        "--mr",
                        self.definition["revision"],
                        staged,
                    ],
                    cwd=cwd,
                    env=init_env,
                )
                (staged / ".west/executorch-managed").touch()
                root.rmdir()
                staged.rename(root)
        incomplete = (
            root / ".west/executorch-managed"
        ).is_file() and not ready.exists()
        if incomplete:
            if not install:
                raise ValueError(
                    "Zephyr workspace setup is incomplete; rerun zephyr/setup_workspace.py"
                )
            self.command(
                [
                    sys.executable,
                    "-m",
                    "west",
                    "config",
                    "manifest.project-filter",
                    "--",
                    "-.*,+zephyr,+cmsis,+cmsis_6,+cmsis-nn,+hal_ethos_u,+hal_alif",
                ],
                cwd=root,
            )
            self.command([sys.executable, "-m", "west", "update"], cwd=root)
        if not self.compatible(root):
            raise ValueError(f"Invalid Zephyr workspace: {root}")
        self.base = root / "zephyr"
        if install and (incomplete or installed_host_tools):
            self.command(
                [sys.executable, "-m", "west", "packages", "pip", "--install"],
                cwd=root,
                env={**os.environ, "ZEPHYR_BASE": str(self.base)},
            )
            ready.touch()
        env = self.tools(install)
        env.update(ZEPHYR_BASE=str(self.base), ET_WORKSPACE=str(root), ET=str(ROOT))
        modules = [p for p in env.get("ZEPHYR_EXTRA_MODULES", "").split(";") if p]
        if str(ROOT) not in modules:
            modules.append(str(ROOT))
        env["ZEPHYR_EXTRA_MODULES"] = ";".join(modules)
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, (str(ROOT / "src"), env.get("PYTHONPATH")))
        )
        self.saved["workspace"] = str(root)
        self.settings.parent.mkdir(parents=True, exist_ok=True)
        self.settings.write_text(json.dumps(self.saved, indent=2) + "\n")
        return env


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples (from the ExecuTorch checkout, with its Python environment active):
  FVP simulators (no development board or debug probe required):
    python zephyr/setup_workspace.py --board mps3/corstone300/fvp
    python zephyr/setup_workspace.py --board mps4/corstone320/fvp
    python zephyr/setup_workspace.py --board mps4/corstone320/fvp --check
    python zephyr/setup_workspace.py --board mps4/corstone320/fvp --workspace /path/to/workspace

  Physical hardware (for example the Ensemble E8 DevKit):
    python zephyr/setup_workspace.py --board ensemble_e8_dk

Setup and BundleIO execution support Corstone-300 FVP, Corstone-320 FVP,
and the Ensemble E8 DevKit. FVP executables are installed separately.

All boards share the upstream workspace and dependencies. Zephyr validates
board targets when building. Setup reuses the current ExecuTorch checkout.
Generated workspaces, tools, settings and firmware builds use out/zephyr/.

Existing west workspaces keep their repositories and Python dependencies.
Follow Zephyr's normal setup for those; this helper is optional for manual west
builds. Newly created workspaces use west to install Zephyr dependencies.

Setup prepares host dependencies. The sample or pytest later builds firmware
and runs it on FVP or flashes a physical board. No manual tool-path exports are needed for those managed runs.
""",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--board",
        metavar="BOARD",
        help="Zephyr board name or full target (uses the shared upstream workspace)",
    )
    selection.add_argument(
        "--profile",
        choices=PROFILES,
        help="Workspace profile for shared setup or CI (default: upstream)",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        help="Workspace location; an existing workspace is reused and the selection is remembered",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Resolve installed dependencies without downloading",
    )
    parser.add_argument(
        "--shell",
        action="store_true",
        help="Print shell exports for the resolved setup",
    )
    args = parser.parse_args()
    try:
        selected = (
            Environment.for_board(args.board, args.workspace)
            if args.board
            else Environment(args.profile or "upstream", args.workspace)
        )
        env = selected.prepare(install=not args.check)
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Zephyr setup: {error}\n")
    if args.shell:
        for name in (
            "ZEPHYR_BASE",
            "ZEPHYR_EXTRA_MODULES",
            "ZEPHYR_SDK_INSTALL_DIR",
            "JLINK_EXE",
            "PATH",
            "ET_WORKSPACE",
            "ET",
            "PYTHONPATH",
        ):
            if env.get(name):
                print(f"export {name}={shlex.quote(env[name])}")
    else:
        if selected.board:
            print(f"Board: {selected.board}")
        print(f"Zephyr ready: {env['ZEPHYR_BASE']}\nExecuTorch: {ROOT}")


if __name__ == "__main__":
    main()
