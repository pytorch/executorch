# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Any

import executorch.backends.arm.vgf.check_env as check_env
import executorch.backends.arm.vgf.model_converter as model_converter

import pytest
from executorch.backends.arm.test import conftest as arm_conftest
from executorch.backends.arm.vgf import backend as vgf_backend
from executorch.backends.arm.vgf.compile_spec import VgfCompileSpec


@pytest.fixture
def scripts_only_model_converter(monkeypatch):
    monkeypatch.setattr(
        model_converter, "_bundled_model_converter_binary", lambda: None
    )


def _make_executable(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _pass(name: str = "ok") -> check_env.VgfEnvironmentCheck:
    return check_env.VgfEnvironmentCheck(name, check_env.STATUS_OK, "ok")


def _fail(name: str = "bad") -> check_env.VgfEnvironmentCheck:
    return check_env.VgfEnvironmentCheck(name, check_env.STATUS_FAIL, "bad", "fix it")


def test_aot_environment_uses_only_aot_checks(monkeypatch):
    monkeypatch.setattr(check_env, "_check_python_version", lambda: _pass("python"))
    monkeypatch.setattr(check_env, "_check_tosa_serializer", lambda: _pass("tosa"))
    monkeypatch.setattr(check_env, "_check_model_converter", lambda: _pass("converter"))
    monkeypatch.setattr(
        check_env, "_check_model_converter_lib_dir", lambda: _pass("lib-dir")
    )

    report = check_env.check_vgf_aot_environment()

    assert report.mode == "aot"
    assert report.ok
    assert [check.name for check in report.checks] == [
        "python",
        "tosa",
        "converter",
        "lib-dir",
    ]


def test_runtime_environment_uses_runtime_check(monkeypatch):
    monkeypatch.setattr(
        check_env, "_check_runtime_vgf_backend", lambda: _pass("runtime")
    )

    report = check_env.check_vgf_runtime_environment()

    assert report.mode == "runtime"
    assert report.ok
    assert [check.name for check in report.checks] == ["runtime"]


def test_host_emulator_environment_checks_runtime_vulkan_and_vkml(monkeypatch):
    monkeypatch.setattr(
        check_env, "_check_runtime_vgf_backend", lambda: _pass("runtime")
    )
    monkeypatch.setattr(check_env, "_check_vulkan_sdk", lambda: _pass("vulkan"))
    monkeypatch.setattr(check_env, "_check_emulation_layer", lambda: _pass("emulation"))

    report = check_env.check_vgf_host_emulator_environment()

    assert report.mode == "host-emulator"
    assert report.ok
    assert [check.name for check in report.checks] == [
        "runtime",
        "vulkan",
        "emulation",
    ]


def test_source_build_environment_checks_vgf_lib_and_cmake(monkeypatch):
    captured = {}

    def fake_cmake(build_dir, require_runtime_build):
        captured["build_dir"] = build_dir
        captured["require_runtime_build"] = require_runtime_build
        return _pass("cmake")

    monkeypatch.setattr(check_env, "_check_vgf_library_path", lambda: _pass("libvgf"))
    monkeypatch.setattr(check_env, "_check_cmake_build_flags", fake_cmake)

    report = check_env.check_vgf_source_build_environment(build_dir="cmake-out-vkml")

    assert report.mode == "source-build"
    assert report.ok
    assert [check.name for check in report.checks] == ["libvgf", "cmake"]
    assert captured == {
        "build_dir": "cmake-out-vkml",
        "require_runtime_build": True,
    }


def test_is_vgf_aot_available(monkeypatch):
    monkeypatch.setattr(
        check_env,
        "check_vgf_aot_environment",
        lambda: check_env.VgfEnvironmentReport([_pass()], mode="aot"),
    )

    assert check_env.is_vgf_aot_available()


def test_is_vgf_runtime_available(monkeypatch):
    monkeypatch.setattr(
        check_env,
        "check_vgf_runtime_environment",
        lambda: check_env.VgfEnvironmentReport([_pass()], mode="runtime"),
    )

    assert check_env.is_vgf_runtime_available()


def test_python_version_check_passes_for_3_12():
    result = check_env._check_python_version((3, 12))

    assert result.status == check_env.STATUS_OK
    assert "3.12" in result.detail


def test_python_version_check_warns_below_3_12():
    result = check_env._check_python_version((3, 10))

    assert result.status == check_env.STATUS_WARN
    assert "3.10" in result.detail
    assert result.action is not None
    assert "3.12" in result.action


def test_model_converter_check_fails_when_missing(monkeypatch):
    monkeypatch.setattr(model_converter, "find_model_converter_binary", lambda: None)

    result = check_env._check_model_converter()

    assert result.status == check_env.STATUS_FAIL
    assert model_converter.MODEL_CONVERTER_BINARY in result.detail
    assert result.action is not None


def test_model_converter_check_reports_version(monkeypatch, tmp_path):
    converter = _make_executable(
        tmp_path / "model-converter",
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "if '--version' in sys.argv:\n"
        "    print('model-converter 0.11.0')\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(1)\n",
    )
    monkeypatch.setattr(
        model_converter, "find_model_converter_binary", lambda: str(converter)
    )

    result = check_env._check_model_converter()

    assert result.status == check_env.STATUS_OK
    assert str(converter) in result.detail
    assert "0.11.0" in result.detail


def test_model_converter_check_fails_below_minimum(monkeypatch, tmp_path):
    converter = _make_executable(
        tmp_path / "model-converter",
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "if '--version' in sys.argv:\n"
        "    print('model-converter 0.10.0')\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(1)\n",
    )
    monkeypatch.setattr(
        model_converter, "find_model_converter_binary", lambda: str(converter)
    )

    result = check_env._check_model_converter()

    assert result.status == check_env.STATUS_FAIL
    assert "0.10.0" in result.detail
    assert "0.11.0" in result.detail
    assert result.action is not None


def test_model_converter_check_fails_when_version_is_unparseable(monkeypatch, tmp_path):
    converter = _make_executable(
        tmp_path / "model-converter",
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "if '--version' in sys.argv:\n"
        "    print('model-converter unknown-build-deadbee')\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(1)\n",
    )
    monkeypatch.setattr(
        model_converter, "find_model_converter_binary", lambda: str(converter)
    )

    result = check_env._check_model_converter()

    assert result.status == check_env.STATUS_FAIL
    assert "could not be parsed" in result.detail
    assert result.action is not None
    assert "0.11.0" in result.action


def test_get_model_converter_version_text(monkeypatch, tmp_path):
    converter = _make_executable(
        tmp_path / "model-converter",
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "if '--version' in sys.argv:\n"
        "    print('model-converter d8c1b8e')\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(1)\n",
    )
    monkeypatch.setattr(
        model_converter, "find_model_converter_binary", lambda: str(converter)
    )

    assert model_converter.get_model_converter_version_text() == (
        "model-converter d8c1b8e"
    )


def test_parse_model_converter_version_uses_known_build_alias(monkeypatch, tmp_path):
    converter = _make_executable(
        tmp_path / "model-converter",
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "if '--version' in sys.argv:\n"
        "    print('model-converter d8c1b8e')\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(1)\n",
    )
    monkeypatch.setattr(
        model_converter, "find_model_converter_binary", lambda: str(converter)
    )

    version_text = model_converter.get_model_converter_version_text()

    assert version_text is not None
    assert model_converter.parse_model_converter_version(version_text) == (
        model_converter.Version("0.9.0")
    )


def test_below_minimum_model_converter_reason(monkeypatch, tmp_path):
    converter = _make_executable(
        tmp_path / "model-converter",
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "if '--version' in sys.argv:\n"
        "    print('model-converter d8c1b8e')\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(1)\n",
    )
    monkeypatch.setattr(
        model_converter, "find_model_converter_binary", lambda: str(converter)
    )

    version_text = model_converter.get_model_converter_version_text()

    assert version_text is not None
    assert model_converter.get_model_converter_minimum_version_failure_reason(
        version_text,
        model_converter.MIN_MODEL_CONVERTER_VERSION_FOR_VGF_TESTS,
        requirement_name="the copied RIFE VGF quant tests",
    ) == (
        "model-converter d8c1b8e is below the minimum supported version "
        "0.11.0 required for the copied RIFE VGF quant tests"
    )


def test_mark_rife_vgf_xfails_marks_only_rife_vgf_quant():
    class DummyItem:
        def __init__(self, nodeid: str):
            self.nodeid = nodeid
            self.markers: list[Any] = []

        def add_marker(self, marker: Any) -> None:
            self.markers.append(marker)

    matching = DummyItem("backends/arm/test/models/test_RIFE.py::test_vgf_quant")
    non_matching = DummyItem("backends/arm/test/models/test_RIFE.py::test_tosa")

    arm_conftest._mark_rife_vgf_xfails_for_model_converter_below_minimum_version(
        [matching, non_matching], "below minimum version"
    )

    assert len(matching.markers) == 1
    assert matching.markers[0].name == "xfail"
    assert not non_matching.markers


def test_has_rife_vgf_quant_tests_matches_only_rife_vgf_quant():
    class DummyItem:
        __slots__ = ("nodeid",)

        def __init__(self, nodeid: str):
            self.nodeid = nodeid

    assert arm_conftest._has_rife_vgf_quant_tests(
        [
            DummyItem("backends/arm/test/models/test_RIFE.py::test_tosa"),
            DummyItem("backends/arm/test/models/test_RIFE.py::test_vgf_quant"),
        ]
    )
    assert not arm_conftest._has_rife_vgf_quant_tests(
        [
            DummyItem("backends/arm/test/models/test_RIFE.py::test_tosa"),
            DummyItem("backends/arm/test/ops/test_add.py::test_basic"),
        ]
    )


def test_collection_hook_skips_converter_probe_when_no_rife_vgf_quant(monkeypatch):
    class DummyItem:
        __slots__ = ("nodeid",)

        def __init__(self, nodeid: str):
            self.nodeid = nodeid

    def fail_probe():
        raise AssertionError("converter probe should not run")

    monkeypatch.setattr(model_converter, "get_model_converter_version_text", fail_probe)

    arm_conftest.pytest_collection_modifyitems(
        None,
        [
            DummyItem("backends/arm/test/models/test_RIFE.py::test_tosa"),
            DummyItem("backends/arm/test/ops/test_add.py::test_basic"),
        ],
    )


def test_model_converter_lib_dir_fails_when_invalid(monkeypatch, tmp_path):
    missing = tmp_path / "missing"
    monkeypatch.setenv("MODEL_CONVERTER_LIB_DIR", str(missing))

    result = check_env._check_model_converter_lib_dir()

    assert result.status == check_env.STATUS_FAIL
    assert str(missing) in result.detail


def test_find_existing_lib_finds_libvgf(tmp_path):
    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    libvgf = lib_dir / "libvgf.a"
    libvgf.write_bytes(b"fake")

    found = check_env._find_existing_lib([lib_dir], ("libvgf.a",))

    assert found == [libvgf]


def test_runtime_backend_check_passes_when_vgf_registered(monkeypatch):
    class BackendRegistry:
        registered_backend_names = [vgf_backend.VGF_BACKEND_NAME]

        def is_available(self, backend_name):
            return backend_name == vgf_backend.VGF_BACKEND_NAME

    class Runtime:
        backend_registry = BackendRegistry()

    monkeypatch.setattr(vgf_backend, "_load_runtime", lambda: Runtime())

    result = check_env._check_runtime_vgf_backend()

    assert result.status == check_env.STATUS_OK
    assert vgf_backend.VGF_BACKEND_NAME in result.detail


def test_runtime_backend_check_fails_when_vgf_not_registered(monkeypatch):
    class BackendRegistry:
        registered_backend_names = ["XnnpackBackend"]

        def is_available(self, backend_name):
            return False

    class Runtime:
        backend_registry = BackendRegistry()

    monkeypatch.setattr(vgf_backend, "_load_runtime", lambda: Runtime())

    result = check_env._check_runtime_vgf_backend()

    assert result.status == check_env.STATUS_FAIL
    assert vgf_backend.VGF_BACKEND_NAME in result.detail
    assert "XnnpackBackend" in result.detail


def test_cmake_build_flags_pass(tmp_path):
    (tmp_path / "CMakeCache.txt").write_text(
        "EXECUTORCH_BUILD_VGF:BOOL=ON\n" "EXECUTORCH_BUILD_VULKAN:BOOL=TRUE\n",
        encoding="utf-8",
    )

    result = check_env._check_cmake_build_flags(
        build_dir=tmp_path,
        require_runtime_build=True,
    )

    assert result.status == check_env.STATUS_OK
    assert "EXECUTORCH_BUILD_VGF=ON" in result.detail
    assert "EXECUTORCH_BUILD_VULKAN=TRUE" in result.detail


def test_cmake_build_flags_pass_when_vulkan_disabled(tmp_path):
    (tmp_path / "CMakeCache.txt").write_text(
        "EXECUTORCH_BUILD_VGF:BOOL=ON\n" "EXECUTORCH_BUILD_VULKAN:BOOL=OFF\n",
        encoding="utf-8",
    )

    result = check_env._check_cmake_build_flags(
        build_dir=tmp_path,
        require_runtime_build=True,
    )

    assert result.status == check_env.STATUS_OK
    assert "EXECUTORCH_BUILD_VGF=ON" in result.detail
    assert "EXECUTORCH_BUILD_VULKAN=OFF" in result.detail


def test_cmake_build_flags_fail_when_vgf_disabled(tmp_path):
    (tmp_path / "CMakeCache.txt").write_text(
        "EXECUTORCH_BUILD_VGF:BOOL=OFF\n" "EXECUTORCH_BUILD_VULKAN:BOOL=ON\n",
        encoding="utf-8",
    )

    result = check_env._check_cmake_build_flags(
        build_dir=tmp_path,
        require_runtime_build=True,
    )

    assert result.status == check_env.STATUS_FAIL
    assert "EXECUTORCH_BUILD_VGF" in result.detail
    assert result.action is not None
    assert "-DEXECUTORCH_BUILD_VGF=ON" in result.action


def test_cmake_build_flags_warn_when_runtime_build_not_required(tmp_path):
    result = check_env._check_cmake_build_flags(
        build_dir=None,
        require_runtime_build=False,
        search_roots=[tmp_path],
    )

    assert result.status == check_env.STATUS_WARN


def test_report_raise_for_errors():
    report = check_env.VgfEnvironmentReport([_fail()])

    with pytest.raises(RuntimeError, match="bad"):
        report.raise_for_errors()


def test_compile_spec_validate_environment_delegates_to_aot(monkeypatch):
    class DummyReport:
        def __init__(self):
            self.raise_called = False

        def raise_for_errors(self):
            self.raise_called = True

    report = DummyReport()
    monkeypatch.setattr(check_env, "check_vgf_aot_environment", lambda: report)

    result = VgfCompileSpec().validate_environment()

    assert result is report
    assert report.raise_called


def test_compile_spec_validate_environment_can_run_source_build(monkeypatch):
    class DummyReport:
        def __init__(self):
            self.raise_called = False

        def raise_for_errors(self):
            self.raise_called = True

    captured = {}
    report = DummyReport()

    def fake_source_build(build_dir):
        captured["build_dir"] = build_dir
        return report

    monkeypatch.setattr(
        check_env, "check_vgf_source_build_environment", fake_source_build
    )

    result = VgfCompileSpec().validate_environment(
        build_dir="cmake-out-vkml",
        require_runtime_build=True,
    )

    assert result is report
    assert report.raise_called
    assert captured == {"build_dir": "cmake-out-vkml"}


def test_main_defaults_to_aot(monkeypatch, capsys):
    monkeypatch.setattr(
        check_env,
        "check_vgf_aot_environment",
        lambda: check_env.VgfEnvironmentReport([_pass("aot")], mode="aot"),
    )

    assert check_env.main([]) == 0
    assert "aot" in capsys.readouterr().out


def test_main_runtime_mode(monkeypatch, capsys):
    monkeypatch.setattr(
        check_env,
        "check_vgf_runtime_environment",
        lambda: check_env.VgfEnvironmentReport([_pass("runtime")], mode="runtime"),
    )

    assert check_env.main(["--runtime"]) == 0
    assert "runtime" in capsys.readouterr().out


def test_main_source_build_mode(monkeypatch, capsys):
    monkeypatch.setattr(
        check_env,
        "check_vgf_source_build_environment",
        lambda build_dir: check_env.VgfEnvironmentReport(
            [_pass(str(build_dir))], mode="source-build"
        ),
    )

    assert check_env.main(["--source-build", "--build-dir", "cmake-out-vkml"]) == 0
    assert "source-build" in capsys.readouterr().out


def test_main_rejects_build_dir_without_source_build():
    with pytest.raises(SystemExit):
        check_env.main(["--build-dir", "cmake-out-vkml"])


def test_check_env_model_converter_probe_delegates_to_model_converter_module(
    monkeypatch,
):
    monkeypatch.setattr(
        model_converter,
        "check_model_converter_environment",
        lambda: model_converter.ModelConverterEnvironmentCheck(
            "converter", model_converter.STATUS_OK, "from-owner"
        ),
    )

    result = check_env._check_model_converter()

    assert result.status == check_env.STATUS_OK
    assert result.detail == "from-owner"


def test_check_env_model_converter_lib_dir_probe_delegates_to_model_converter_module(
    monkeypatch,
):
    monkeypatch.setattr(
        model_converter,
        "check_model_converter_lib_dir_environment",
        lambda: model_converter.ModelConverterEnvironmentCheck(
            "lib-dir", model_converter.STATUS_OK, "from-owner"
        ),
    )

    result = check_env._check_model_converter_lib_dir()

    assert result.status == check_env.STATUS_OK
    assert result.detail == "from-owner"


def test_check_env_runtime_probe_delegates_to_backend_module(monkeypatch):
    monkeypatch.setattr(
        vgf_backend,
        "check_vgf_runtime_backend_environment",
        lambda: vgf_backend.VgfRuntimeEnvironmentCheck(
            "runtime", vgf_backend.STATUS_OK, "from-owner"
        ),
    )

    result = check_env._check_runtime_vgf_backend()

    assert result.status == check_env.STATUS_OK
    assert result.detail == "from-owner"


@pytest.mark.usefixtures("scripts_only_model_converter")
def test_model_converter_preflight_and_vgf_compile_share_executable_resolution(
    monkeypatch,
    tmp_path,
):
    minimum_version = model_converter.MIN_MODEL_CONVERTER_VERSION

    converter = _make_executable(
        tmp_path / model_converter.MODEL_CONVERTER_BINARY,
        "#!/usr/bin/env python3\n"
        "from pathlib import Path\n"
        "import sys\n"
        "\n"
        "if '--version' in sys.argv:\n"
        f"    print('model-converter {minimum_version}')\n"
        "    raise SystemExit(0)\n"
        "\n"
        "out_index = sys.argv.index('-o') + 1\n"
        "Path(sys.argv[out_index]).write_bytes(b'compiled-vgf')\n"
        "raise SystemExit(0)\n",
    )

    monkeypatch.setattr(
        model_converter,
        "_model_converter_scripts_dir",
        lambda: tmp_path,
    )

    preflight = check_env._check_model_converter()
    compiled = vgf_backend.vgf_compile(
        tosa_flatbuffer=b"fake-tosa-flatbuffer",
        compile_flags=[],
    )

    assert preflight.status == check_env.STATUS_OK
    assert str(converter) in preflight.detail
    assert compiled == b"compiled-vgf"


@pytest.mark.usefixtures("scripts_only_model_converter")
def test_model_converter_resolution_ignores_path_and_environment(
    monkeypatch,
    tmp_path,
):
    trusted_scripts = tmp_path / "trusted-scripts"
    trusted_scripts.mkdir()

    trusted_converter = _make_executable(
        trusted_scripts / model_converter.MODEL_CONVERTER_BINARY,
        "#!/bin/sh\nexit 0\n",
    )

    attacker_dir = tmp_path / "attacker"
    attacker_dir.mkdir()

    attacker_converter = _make_executable(
        attacker_dir / model_converter.MODEL_CONVERTER_BINARY,
        "#!/bin/sh\nexit 99\n",
    )

    # Both mechanisms are at an attacker-controlled
    # executable. Neither is allowed to participate in executable selection.
    monkeypatch.setenv("PATH", str(attacker_dir))
    monkeypatch.setenv("MODEL_CONVERTER_PATH", str(attacker_converter))

    monkeypatch.setattr(
        model_converter,
        "_model_converter_scripts_dir",
        lambda: trusted_scripts,
    )

    resolved = model_converter.find_model_converter_binary()

    assert resolved == str(trusted_converter.resolve())
    assert resolved != str(attacker_converter.resolve())


@pytest.mark.usefixtures("scripts_only_model_converter")
def test_model_converter_resolution_does_not_fall_back_to_path(
    monkeypatch,
    tmp_path,
):
    trusted_scripts = tmp_path / "trusted-scripts"
    trusted_scripts.mkdir()

    attacker_dir = tmp_path / "attacker"
    attacker_dir.mkdir()

    attacker_converter = _make_executable(
        attacker_dir / model_converter.MODEL_CONVERTER_BINARY,
        "#!/bin/sh\nexit 0\n",
    )

    monkeypatch.setenv("PATH", str(attacker_dir))
    monkeypatch.setenv("MODEL_CONVERTER_PATH", str(attacker_converter))

    monkeypatch.setattr(
        model_converter,
        "_model_converter_scripts_dir",
        lambda: trusted_scripts,
    )

    assert model_converter.find_model_converter_binary() is None


def test_model_converter_resolver_rejects_bare_command_name():
    assert model_converter.resolve_model_converter_executable("model-converter") is None
    assert model_converter.resolve_model_converter_executable("model_converter") is None


@pytest.mark.usefixtures("scripts_only_model_converter")
def test_model_converter_resolution_rejects_symlink(
    monkeypatch,
    tmp_path,
):
    trusted_scripts = tmp_path / "trusted-scripts"
    trusted_scripts.mkdir()

    attacker_dir = tmp_path / "attacker"
    attacker_dir.mkdir()

    attacker_converter = _make_executable(
        attacker_dir / model_converter.MODEL_CONVERTER_BINARY,
        "#!/bin/sh\nexit 0\n",
    )

    trusted_name = trusted_scripts / model_converter.MODEL_CONVERTER_BINARY

    try:
        trusted_name.symlink_to(attacker_converter)
    except OSError:
        pytest.skip("symlinks are not supported in this environment")

    monkeypatch.setattr(
        model_converter,
        "_model_converter_scripts_dir",
        lambda: trusted_scripts,
    )

    assert model_converter.find_model_converter_binary() is None


def test_bundled_model_converter_resolves_buck_resource_symlink(monkeypatch, tmp_path):
    package_dir = tmp_path / "package"
    package_dir.mkdir()
    converter = _make_executable(
        tmp_path / "model-converter.real",
        "#!/bin/sh\nexit 0\n",
    )
    resource = package_dir / "_model_converter_binary"
    resource.symlink_to(converter)
    monkeypatch.setattr(
        model_converter, "__file__", str(package_dir / "model_converter.py")
    )

    executable = model_converter.require_model_converter_executable()

    assert executable == converter.resolve()
    assert not executable.is_symlink()


@pytest.mark.parametrize("resource_kind", ["missing", "not_executable", "symlink_loop"])
def test_unavailable_bundled_model_converter_preserves_probes_and_fallback(
    monkeypatch, tmp_path, resource_kind
):
    package_dir = tmp_path / "package"
    package_dir.mkdir()
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    resource = package_dir / "_model_converter_binary"
    if resource_kind == "not_executable":
        resource.write_text("#!/bin/sh\nexit 0\n")
        resource.chmod(0o600)
    elif resource_kind == "symlink_loop":
        resource.symlink_to(resource)
    monkeypatch.setattr(
        model_converter, "__file__", str(package_dir / "model_converter.py")
    )
    monkeypatch.setattr(
        model_converter, "_model_converter_scripts_dir", lambda: scripts_dir
    )

    assert model_converter.find_model_converter_binary() is None
    assert model_converter.get_model_converter_version_text() is None
    assert check_env._check_model_converter().status == check_env.STATUS_FAIL

    converter = _make_executable(
        scripts_dir / model_converter.MODEL_CONVERTER_BINARY,
        f"#!/bin/sh\necho model-converter {model_converter.MIN_MODEL_CONVERTER_VERSION}\n",
    )

    assert model_converter.require_model_converter_executable() == converter
    assert check_env._check_model_converter().status == check_env.STATUS_OK


@pytest.mark.skipif(
    os.environ.get("TEST_RUNTIME_IS_NOT_OSS") != "1"
    or "MODEL_CONVERTER_LIB_DIR" not in os.environ,
    reason="requires the internal Buck VGF dependency bundle",
)
def test_buck_model_converter_ignores_environment(monkeypatch, tmp_path):
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    monkeypatch.setattr(
        model_converter, "_model_converter_scripts_dir", lambda: scripts_dir
    )
    attacker = _make_executable(
        tmp_path / model_converter.MODEL_CONVERTER_BINARY,
        "#!/bin/sh\nexit 99\n",
    )
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("MODEL_CONVERTER_PATH", str(attacker))

    result = check_env._check_model_converter()

    assert result.status == check_env.STATUS_OK, result
    resource = Path(model_converter.__file__).with_name("_model_converter_binary")
    assert str(resource.resolve(strict=True)) in result.detail
