# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location(
    "bundleio_session_tests", Path(__file__).parents[1] / "run.py"
)
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner
spec.loader.exec_module(runner)


@pytest.fixture(autouse=True)
def resolved_workspace(tmp_path, monkeypatch):
    env = {
        "ET_WORKSPACE": str(tmp_path),
        "ZEPHYR_BASE": str(tmp_path / "zephyr"),
        "ZEPHYR_EXTRA_MODULES": f"/extra/module;{runner.REPO_ROOT}",
    }
    setup = {
        "Environment": SimpleNamespace(
            for_board=lambda board: SimpleNamespace(prepare=lambda: env)
        )
    }
    monkeypatch.setattr(runner.runpy, "run_path", lambda path: setup)
    return env


@pytest.mark.parametrize(
    "board", ["ensemble_e8_dk", "ensemble_e8_dk/ae822fa0e5597ls0/rtss_hp"]
)
def test_board_and_runtime_identity(tmp_path, board):
    session = runner.Session(board, build_root=tmp_path)
    assert session.board == "ensemble_e8_dk/ae822fa0e5597ls0/rtss_hp"
    assert session.default_target("ethos-u55") == "ethos-u55-256"
    assert session.default_target("ethos-u85") == "ethos-u85-256"
    fvp = runner.Session("mps4/corstone320/fvp", build_root=tmp_path)
    assert fvp.default_target("ethos-u55") is None
    assert fvp.default_target("ethos-u85") == "ethos-u85-256"
    u55 = runner.Session("mps3/corstone300/fvp", build_root=tmp_path)
    assert u55.default_target("ethos-u55") == "ethos-u55-128"
    with pytest.raises(ValueError, match="supported"):
        runner.Session("missing_board", build_root=tmp_path)


def test_ambiguous_board_requires_full_target(tmp_path, monkeypatch):
    (tmp_path / "boards.yaml").write_text("kit/core_a: {}\nkit/core_b: {}\n")
    monkeypatch.setattr(runner, "SAMPLE_DIR", tmp_path)
    with pytest.raises(ValueError, match="Ambiguous"):
        runner.Session("kit", build_root=tmp_path)


def test_cached_builds_and_npu_switch(tmp_path, monkeypatch):
    session = runner.Session(
        "ensemble_e8_dk/ae822fa0e5597ls0/rtss_hp", build_root=tmp_path
    )
    calls = []

    def command(args, label, timeout):
        calls.append((args, label))
        if "build" in args:
            path = Path(args[args.index("-d") + 1]) / "zephyr"
            path.mkdir(parents=True, exist_ok=True)
            (path / "zephyr.elf").touch()
            (path / ".config").write_text(
                f'CONFIG_ARM_ETHOS_U_NPU_NAME="{path.parent.name}"\n'
            )

    monkeypatch.setattr(session, "command", command)
    session.prepare("ethos-u55-256")
    session.prepare("ethos-u55-256")
    session.prepare("ethos-u85-256")
    session.prepare("ethos-u55-256")
    assert [label for _, label in calls] == [
        "build-ethos-u55-256",
        "flash-ethos-u55-256",
        "build-ethos-u85-256",
        "flash-ethos-u85-256",
        "flash-ethos-u55-256",
    ]
    assert all(
        "--no-rebuild" in args for args, label in calls if label.startswith("flash")
    )
    assert all("-v" in args for args, label in calls if label.startswith("flash"))
    calls.clear()
    again = runner.Session(session.board, build_root=tmp_path)
    monkeypatch.setattr(again, "command", command)
    again.prepare("ethos-u55-256")
    assert "-b" not in calls[0][0]
    assert "-DEXTRA_CONF_FILE=" in calls[0][0]
    assert "-DEXTRA_DTC_OVERLAY_FILE=" in calls[0][0]


def test_preparation_failure_is_cached(tmp_path, monkeypatch):
    session = runner.Session("mps4/corstone320/fvp", build_root=tmp_path)
    calls = []

    def command(*args):
        calls.append(args)
        raise RuntimeError("Build failed")

    monkeypatch.setattr(session, "command", command)
    for _ in range(2):
        with pytest.raises(RuntimeError):
            session.prepare("ethos-u85-256")
    assert len(calls) == 1


def test_incomplete_build_reconfigures(tmp_path, monkeypatch):
    session = runner.Session("mps3/corstone300/fvp", build_root=tmp_path)
    build = tmp_path / "mps3_corstone300_fvp/ethos-u55-128"
    (build / "zephyr").mkdir(parents=True)
    (build / "CMakeCache.txt").write_text("CMAKE_GENERATOR:INTERNAL=Ninja\n")
    (build / "zephyr/.config").write_text('CONFIG_ETHOS_U_NPU_NAME="ethos-u55-128"\n')
    calls = []
    monkeypatch.setattr(session, "command", lambda args, *rest: calls.append(args))
    session.build("ethos-u55-128")
    assert "-c" in calls[0]


def test_reject_incompatible_target_before_build(tmp_path, monkeypatch):
    session = runner.Session("mps4/corstone320/fvp", build_root=tmp_path)
    monkeypatch.setattr(
        session, "command", lambda *args: pytest.fail("Unexpected build")
    )
    with pytest.raises(ValueError, match="ethos-u55-128"):
        session.prepare("ethos-u55-128")


@pytest.mark.parametrize("etdump", [False, True])
def test_unchanged_cache_skips_cmake_but_profile_changes_reconfigure(
    tmp_path, monkeypatch, resolved_workspace, etdump
):
    session = runner.Session(
        "ensemble_e8_dk/ae822fa0e5597ls0/rtss_hp", build_root=tmp_path, etdump=etdump
    )
    target = "ethos-u55-256"
    build = session.build_root / session.board.replace("/", "_") / target
    (build / "zephyr").mkdir(parents=True)
    (build / "zephyr/zephyr.elf").touch()
    (build / "zephyr/.config").write_text(f'CONFIG_ARM_ETHOS_U_NPU_NAME="{target}"\n')
    modules = resolved_workspace["ZEPHYR_EXTRA_MODULES"]
    cache = (
        f"ZEPHYR_EXTRA_MODULES:STRING={modules}\n"
        "EXTRA_CONF_FILE:STRING=\nEXTRA_DTC_OVERLAY_FILE:STRING=\n"
        f"USER_CACHE_DIR:PATH={session.build_root / 'cache'}\n"
    )
    if etdump:
        cache += "CLI_CONFIG_SAMPLE_BUNDLE_ETDUMP:INTERNAL=y\n"
    (build / "CMakeCache.txt").write_text(cache)
    calls = []
    monkeypatch.setattr(session, "command", lambda args, *rest: calls.append(args))
    session.build(target)
    assert "--" not in calls[-1]
    session.profile["targets"][target]["conf"] = "changed.conf"
    session.build(target)
    assert "-DEXTRA_CONF_FILE=changed.conf" in calls[-1]
    assert f"-DZEPHYR_EXTRA_MODULES={modules}" in calls[-1]


def test_west_runs_in_selected_workspace(tmp_path, monkeypatch):
    session = runner.Session("mps3/corstone300/fvp", build_root=tmp_path)
    selected = tmp_path / "selected"
    session.environment = {"ET_WORKSPACE": str(selected)}
    calls = []

    def run(args, *, cwd=None, **kwargs):
        calls.append(cwd)

    monkeypatch.setattr(runner.subprocess, "run", run)
    session.command(["west", "build"], "build", 60)
    assert calls == [str(selected)]


def test_rejects_cached_firmware_for_different_workspace(tmp_path, monkeypatch):
    session = runner.Session("mps3/corstone300/fvp", build_root=tmp_path)
    target = "ethos-u55-128"
    build = tmp_path / "mps3_corstone300_fvp" / target
    build.mkdir(parents=True)
    (build / "CMakeCache.txt").write_text("ZEPHYR_BASE:PATH=/old/workspace/zephyr\n")
    monkeypatch.setattr(
        session, "command", lambda *args: pytest.fail("Unexpected build")
    )
    with pytest.raises(ValueError, match="another build root"):
        session.build(target)
