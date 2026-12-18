# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
import importlib.util
import json
import sys
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "zephyr_setup_tests", Path(__file__).parents[1] / "setup_workspace.py"
)
setup = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = setup
spec.loader.exec_module(setup)


@pytest.fixture(autouse=True)
def mock_west(monkeypatch):
    # The tests simulate west commands, so the host need not have west installed.
    west = importlib.util.spec_from_loader("west", loader=None)
    monkeypatch.setitem(sys.modules, "west", importlib.util.module_from_spec(west))


def workspace(path):
    (path / ".west").mkdir(parents=True)
    base = path / "zephyr"
    base.mkdir(parents=True)
    (base / "west.yml").write_text("manifest: {}\n")
    return path


@pytest.mark.parametrize("explicit", [True, False])
def test_reuse_workspace_without_updates(tmp_path, monkeypatch, explicit):
    root = workspace(tmp_path / "existing")
    monkeypatch.delenv("ZEPHYR_BASE", raising=False)
    monkeypatch.setattr(setup, "ROOT", root / "modules/lib/executorch")
    env = setup.Environment("upstream", root if explicit else None, tmp_path / "out")
    calls = []
    monkeypatch.setattr(env, "command", lambda args, **kwargs: calls.append(args))
    monkeypatch.setattr(env, "tools", lambda install: {})
    result = env.prepare(install=True)
    assert result["ZEPHYR_BASE"] == str(root / "zephyr")
    assert result["PYTHONPATH"] == str(setup.ROOT / "src")
    assert not calls
    assert json.loads(env.settings.read_text())["workspace"] == str(root)


def test_discover_saved_workspace_without_shell_exports(tmp_path, monkeypatch):
    monkeypatch.delenv("ZEPHYR_BASE", raising=False)
    root = workspace(tmp_path / "existing")
    env = setup.Environment("upstream", output=tmp_path / "out")
    env.settings.parent.mkdir(parents=True)
    env.settings.write_text(json.dumps({"workspace": str(root)}))
    assert setup.Environment("upstream", output=tmp_path / "out").locate() == root


def test_reject_wrong_workspace_without_mutation(tmp_path, monkeypatch):
    root = tmp_path / "existing"
    (root / ".west").mkdir(parents=True)
    env = setup.Environment("upstream", root, tmp_path / "out")
    monkeypatch.setattr(
        env, "command", lambda *args, **kwargs: pytest.fail("Unexpected mutation")
    )
    with pytest.raises(ValueError, match="workspace"):
        env.prepare(install=True)


@pytest.mark.parametrize("kind", ["nonempty", "file", "missing-manifest"])
def test_invalid_workspace_is_preserved_before_pip(tmp_path, monkeypatch, kind):
    root = tmp_path / "mine"
    if kind == "file":
        root.write_text("keep")
    elif kind == "missing-manifest":
        (root / ".west").mkdir(parents=True)
        (root / ".west/executorch-managed").touch()
        (root / ".west/executorch-ready").touch()
    else:
        root.mkdir()
        (root / "important.txt").write_text("keep")
    env = setup.Environment("upstream", root, tmp_path / "out")
    monkeypatch.setattr(setup.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(
        env, "command", lambda *args, **kwargs: pytest.fail("Unexpected mutation")
    )
    with pytest.raises(ValueError, match="directory|empty|workspace"):
        env.prepare(install=True)
    if kind == "file":
        assert root.read_text() == "keep"
    elif kind == "nonempty":
        assert (root / "important.txt").read_text() == "keep"


def test_new_workspace_fetches_dependencies_without_executorch(tmp_path, monkeypatch):
    monkeypatch.delenv("ZEPHYR_BASE", raising=False)
    root = tmp_path / "fresh"
    env = setup.Environment("upstream", root, tmp_path / "out")
    calls = []

    def command(args, **kwargs):
        calls.append([str(arg) for arg in args])
        if "init" in args:
            workspace(Path(args[-1]))

    monkeypatch.setattr(env, "command", command)
    monkeypatch.setattr(env, "tools", lambda install: {})
    env.prepare(install=True)
    assert any("update" in args for args in calls)
    assert not any("install_executorch" in " ".join(args) for args in calls)
    assert not (root / "modules/lib/executorch").exists()
    calls.clear()
    monkeypatch.setattr(setup.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(setup.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(setup, "cmake_supported", lambda: True)
    env.prepare(install=True)
    assert not calls


@pytest.mark.parametrize("partial_west", [False, True])
def test_failed_west_init_can_be_retried(tmp_path, monkeypatch, partial_west):
    root = tmp_path / "workspace"
    attempts = []

    def command(self, args, **kwargs):
        if "init" in args:
            destination = Path(args[-1])
            attempts.append(destination)
            if len(attempts) == 1:
                partial = destination / (".west" if partial_west else "partial-clone")
                partial.mkdir(parents=True)
                raise setup.subprocess.CalledProcessError(1, args)
            workspace(destination)

    monkeypatch.setattr(setup.Environment, "tools", lambda self, install: {})
    monkeypatch.setattr(setup.Environment, "command", command)
    with pytest.raises(setup.subprocess.CalledProcessError):
        setup.Environment(workspace=root, output=tmp_path / "out").prepare(install=True)
    assert not root.exists() or not any(root.iterdir())
    assert not list(tmp_path.glob("executorch-west-init-*"))
    setup.Environment(workspace=root, output=tmp_path / "out").prepare(install=True)
    assert len(attempts) == 2
    assert (root / ".west/executorch-ready").is_file()


def test_existing_workspace_does_not_install_python_packages(tmp_path, monkeypatch):
    root = workspace(tmp_path / "selected")
    monkeypatch.setenv("ZEPHYR_BASE", str(tmp_path / "other/zephyr"))
    env = setup.Environment("upstream", root, tmp_path / "out")
    selected = []
    monkeypatch.setattr(
        setup.importlib.util,
        "find_spec",
        lambda name: object() if name == "west" else None,
    )
    monkeypatch.setattr(env, "tools", lambda install: {})
    monkeypatch.setattr(
        env,
        "command",
        lambda args, **kwargs: selected.append(kwargs["env"]["ZEPHYR_BASE"]),
    )
    env.prepare(install=True)
    assert selected == []
    assert env.base == root / "zephyr"


def test_workspace_can_itself_be_named_zephyr(tmp_path):
    root = workspace(tmp_path / "zephyr")
    assert setup.Environment("upstream", root, tmp_path / "out").locate() == root


@pytest.mark.parametrize(
    "hint,destination,layout",
    [
        pytest.param("saved", None, "gnu", id="reuse-registered"),
        pytest.param("cache", "requested", "gnu", id="install-sdk"),
        pytest.param("saved", "registered", "", id="extend-registered-legacy-sdk"),
    ],
)
def test_stale_sdk_hint_recovers(tmp_path, monkeypatch, hint, destination, layout):
    install = destination is not None
    monkeypatch.delenv("ZEPHYR_SDK_INSTALL_DIR", raising=False)
    monkeypatch.delenv("JLINK_EXE", raising=False)
    path = str(tmp_path / "bin")
    monkeypatch.setenv("PATH", path)
    monkeypatch.setattr(setup, "ROOT", tmp_path / "checkout")
    env = setup.Environment(output=tmp_path / "out")
    env.base = workspace(tmp_path / "workspace") / "zephyr"
    env.saved["jlink"] = str(tmp_path / "deleted-jlink")
    stale = str(tmp_path / "deleted-sdk")
    if hint == "saved":
        env.saved["sdk"] = stale
    else:
        cache = env.output / "builds/bundleio/board/target/CMakeCache.txt"
        cache.parent.mkdir(parents=True)
        cache.write_text(
            f"ZEPHYR_BASE:PATH={env.base}\nZEPHYR_SDK_INSTALL_DIR:PATH={stale}\n"
        )
    sdk = (
        env.output / "tools" / f"zephyr-sdk-{env.definition['sdk']}"
        if destination == "requested"
        else tmp_path / "registered-sdk"
    )
    compiler = (
        sdk / layout / env.definition["toolchain"] / "bin" / "arm-zephyr-eabi-gcc"
    )
    if not install:
        compiler.parent.mkdir(parents=True)
        compiler.touch()
    monkeypatch.setattr(
        setup.shutil,
        "which",
        lambda name: name if name == "/opt/SEGGER/JLink/JLinkExe" else None,
    )
    calls = []

    def run(args, **kwargs):
        return setup.subprocess.CompletedProcess(
            args,
            0,
            stdout="",
            stderr=f"SDK={sdk}\n" if destination != "requested" else "",
        )

    def command(args, **kwargs):
        calls.append(args)
        compiler.parent.mkdir(parents=True, exist_ok=True)
        compiler.touch()

    monkeypatch.setattr(setup.subprocess, "run", run)
    monkeypatch.setattr(env, "command", command)
    resolved = env.tools(install)
    assert resolved["ZEPHYR_SDK_INSTALL_DIR"] == str(sdk)
    assert resolved["JLINK_EXE"] == "/opt/SEGGER/JLink/JLinkExe"
    assert resolved["PATH"] == path
    assert len(calls) == int(install)
    if install:
        assert calls[0][2:5] == ["west", "sdk", "install"]
        assert env.tools(False)["ZEPHYR_SDK_INSTALL_DIR"] == str(sdk)


@pytest.mark.parametrize("version", ["3.27.9", "4.0.0"])
def test_reject_unsupported_cmake(tmp_path, monkeypatch, version):
    root = workspace(tmp_path / "existing")
    env = setup.Environment(workspace=root, output=tmp_path / "out")
    monkeypatch.setattr(setup.shutil, "which", lambda name: "/usr/bin/cmake")
    monkeypatch.setattr(
        setup.subprocess,
        "run",
        lambda args, **kwargs: setup.subprocess.CompletedProcess(
            args, 0, stdout=f"cmake version {version}\n"
        ),
    )
    with pytest.raises(ValueError, match="Use CMake >=3.28 and <4 on PATH"):
        env.prepare()


@pytest.mark.parametrize("version", [None, "3.27.9", "4.0.0"])
def test_new_workspace_provisions_supported_cmake(tmp_path, monkeypatch, version):
    env = setup.Environment(workspace=tmp_path / "new", output=tmp_path / "out")
    monkeypatch.setattr(setup.shutil, "which", lambda name: name if version else None)
    monkeypatch.setattr(
        setup.subprocess,
        "run",
        lambda args, **kwargs: setup.subprocess.CompletedProcess(
            args, 0, stdout=f"cmake version {version}\n"
        ),
    )

    def command(args, **kwargs):
        nonlocal version
        if args[1:4] == ["-m", "pip", "install"]:
            assert setup.CMAKE_REQUIREMENT in args
            version = "3.28.0"
        elif "init" in args:
            assert version == "3.28.0"
            workspace(Path(args[-1]))

    monkeypatch.setattr(env, "command", command)
    monkeypatch.setattr(env, "tools", lambda install: {})
    env.prepare(install=True)


def test_explicit_missing_sdk_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("ZEPHYR_SDK_INSTALL_DIR", str(tmp_path / "missing-sdk"))
    env = setup.Environment(output=tmp_path / "out")
    env.base = tmp_path
    with pytest.raises(ValueError, match="SDK lacks arm-zephyr-eabi"):
        env.tools(install=True)


def test_incomplete_workspace_retries_dependency_install(tmp_path, monkeypatch):
    root = tmp_path / "partial"
    (root / ".west").mkdir(parents=True)
    (root / ".west/executorch-managed").touch()
    env = setup.Environment("upstream", root, tmp_path / "out")
    monkeypatch.setattr(env, "tools", lambda install: {})
    failed = False

    def command(args, **kwargs):
        nonlocal failed
        if "update" in args:
            base = root / "zephyr"
            base.mkdir(parents=True, exist_ok=True)
            (base / "west.yml").write_text("manifest: {}\n")
        if "packages" in args and not failed:
            failed = True
            raise setup.subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(env, "command", command)
    with pytest.raises(setup.subprocess.CalledProcessError):
        env.prepare(install=True)
    assert not (root / ".west/executorch-ready").exists()
    env.prepare(install=True)
    assert (root / ".west/executorch-ready").is_file()


def test_newer_registered_sdk_is_reused(tmp_path, monkeypatch):
    monkeypatch.delenv("ZEPHYR_SDK_INSTALL_DIR", raising=False)
    env = setup.Environment(output=tmp_path / "out")
    env.base = tmp_path / "zephyr"
    sdk = tmp_path / "sdk"
    compiler = sdk / "gnu/arm-zephyr-eabi/bin/arm-zephyr-eabi-gcc"
    compiler.parent.mkdir(parents=True)
    compiler.touch()
    (sdk / "Zephyr-sdkConfigVersion.cmake").write_text(
        'set(PACKAGE_VERSION "1.1.0")\n'
        "if(NOT PACKAGE_VERSION VERSION_LESS PACKAGE_FIND_VERSION)\n"
        "  set(PACKAGE_VERSION_COMPATIBLE TRUE)\n"
        "endif()\n"
    )
    (sdk / "Zephyr-sdkConfig.cmake").write_text(
        f'set(ZEPHYR_SDK_INSTALL_DIR "{sdk}")\n'
    )
    monkeypatch.setenv("CMAKE_PREFIX_PATH", str(sdk))
    assert env.tools(False)["ZEPHYR_SDK_INSTALL_DIR"] == str(sdk)


def test_reused_managed_workspace_installs_missing_host_dependencies(
    tmp_path, monkeypatch
):
    root = workspace(tmp_path / "managed")
    (root / ".west/executorch-managed").touch()
    (root / ".west/executorch-ready").touch()
    env = setup.Environment(workspace=root, output=tmp_path / "out")
    commands = []
    west_missing = True

    def find_spec(module):
        return None if module == "west" and west_missing else object()

    def command(args, **kwargs):
        nonlocal west_missing
        commands.append(args[1:])
        if args[1:3] == ["-m", "pip"]:
            west_missing = False

    monkeypatch.setattr(setup.importlib.util, "find_spec", find_spec)
    monkeypatch.setattr(env, "command", command)
    monkeypatch.setattr(env, "tools", lambda install: {})
    with pytest.raises(ValueError, match="west.*active Python"):
        env.prepare()
    assert not commands
    env.prepare(install=True)
    assert commands == [
        ["-m", "pip", "install", "west"],
        ["-m", "west", "packages", "pip", "--install"],
    ]
