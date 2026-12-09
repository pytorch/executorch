# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Host-only tests for model formats, tensor captures, and debugger handling.

Run with: python -m pytest zephyr/samples/bundleio/tests/test_run.py
No board or J-Link probe is needed; debugger commands are mocked.
"""

import importlib.util
import struct
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

spec = importlib.util.spec_from_file_location(
    "bundle_runner", Path(__file__).parents[1] / "run.py"
)
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner
spec.loader.exec_module(runner)


@pytest.mark.parametrize(
    "ethos_u55,extra,status,expect_diagnostic",
    [
        (True, "", 4, False),
        (False, "", 4, True),
        (True, "ERROR: simulator failure\n", 4, True),
        (True, "I: Assertion failed\n", 4, True),
        (True, "E [executorch:bundle.cpp] Output mismatch\n", 5, True),
        (True, "[00:00:00.000] <err> os: ***** HARD FAULT *****\n", None, True),
    ],
)
def test_fvp_checks_diagnostics_after_capture(
    tmp_path, monkeypatch, ethos_u55, extra, status, expect_diagnostic
):
    bundle = tmp_path / "model.bpte"
    bundle.write_bytes(bytes(4) + b"BP08")
    output = tmp_path / "capture"
    tsu = "[critical][u_dut.u_npu.u_npu_cc.u_npu_cc_tsu.proc]"
    dtype = "Op=4: Invalid data type, ifm=5 ofm=3"
    activation = "If LUT is not used, activation and OFM type must match"
    messages = "".join(
        f"{tsu}[{t} ns] {dtype}\n{tsu}[{t + 1} ns] {activation}\n{tsu}[{t + 2} ns] {dtype}\n"
        for t in (10, 20)
    )
    monkeypatch.setattr(
        runner, "_read_firmware", lambda _: ({}, (0x4000, 100), (0, 0, 0))
    )
    (tmp_path / "CMakeCache.txt").write_text("CMAKE_MAKE_PROGRAM=ninja\nARMFVP=FVP\n")
    monkeypatch.setattr(
        runner.subprocess, "run", lambda *a, **kw: MagicMock(stdout="FVP")
    )
    firmware = tmp_path / "zephyr" / "zephyr.elf"
    firmware.parent.mkdir()
    firmware.touch()
    monkeypatch.setattr(runner.time, "sleep", lambda _: pytest.fail("Waited for FVP"))

    def launch(args, cwd, stdout, stderr):
        stdout.write(messages + extra)
        stdout.flush()
        if status is not None:
            error = 0x12 if status == 5 else 0
            (cwd / "bundle_outputs.bin").write_bytes(
                struct.pack("<20I", 1, 0, 1, 0, *([0] * 16))
            )
            (cwd / "bundle_output_data.bin").write_bytes(b"\x03")
            (cwd / "bundle_control.bin").write_bytes(
                struct.pack("<8I", 1, status, error, 8, 0, 1, 1, 1)
            )
        process = MagicMock()
        process.__enter__.return_value.poll.return_value = None
        return process

    monkeypatch.setattr(runner.subprocess, "Popen", launch)
    if status is None:
        with pytest.raises(RuntimeError, match=r"HARD FAULT.*fvp\.log"):
            runner.run_fvp(tmp_path, bundle, output, ethos_u55=ethos_u55)
    else:
        result = runner.run_fvp(tmp_path, bundle, output, ethos_u55=ethos_u55)
        assert result["success"] is (status == 4 and not expect_diagnostic)
        assert result["error"] == (0x12 if status == 5 else 0)
        assert ("diagnostic" in result) is expect_diagnostic
        assert (output / "result.json").is_file()
        assert (output / "output-0.bin").read_bytes() == b"\x03"
    assert (output / "fvp.log").read_text() == messages + extra


def test_decode_multiple_outputs():
    """Keep tensor and scalar-shaped tensor descriptors distinct."""
    metadata = struct.pack("<20I", 6, 2, 24, 0, 2, 3, *([0] * 6), 0, 1, *([0] * 6))
    metadata += struct.pack("<20I", 3, 0, 4, 24, *([0] * 16))
    outputs = runner.decode_outputs(metadata, bytes(28), 2)
    assert outputs[0] == {
        "scalar_type": 6,
        "shape": [2, 3],
        "dim_order": [0, 1],
        "offset": 0,
        "nbytes": 24,
    }
    assert outputs[1]["shape"] == []


@pytest.mark.parametrize("rank,nbytes", [(9, 4), (1, 100)])
def test_reject_invalid_capture(rank, nbytes):
    """Reject descriptors extending beyond rank or capture bounds."""
    metadata = struct.pack("<20I", 6, rank, nbytes, 0, *([0] * 16))
    with pytest.raises(ValueError):
        runner.decode_outputs(metadata, bytes(4), 1)


@pytest.mark.parametrize("identifier,expected", [(b"ET12", "pte"), (b"BP08", "bpte")])
def test_model_format(identifier, expected):
    """Detect model content independently of its filename."""
    assert runner.model_format(bytes(4) + identifier) == expected


@pytest.mark.parametrize(
    "header", [b"", bytes(7), bytes(4) + b"NOPE", bytes(4) + b"ETxx"]
)
def test_reject_unknown_model_format(header):
    """Reject truncated or unrelated input before contacting hardware."""
    with pytest.raises(ValueError):
        runner.model_format(header)


@pytest.mark.parametrize("status,expected", [(1, {1}), (4, {4, 5}), (5, {4, 5})])
def test_wait_status_returns_requested_states(tmp_path, status, expected):
    """Return execution failures for capture, but accept ready only when requested."""
    control_path = tmp_path / "control.bin"
    control = (1, status, 18 if status == 5 else 0, 0, 0, 0, 0, 1)

    def capture(lines, timeout):
        assert lines == ["halt", "capture", "g"]
        assert 0 < timeout <= 1
        control_path.write_bytes(struct.pack("<8I", *control))

    assert runner._wait_status(capture, "capture", control_path, expected, 1) == control


@pytest.mark.parametrize(
    "version,status,error",
    [(2, 1, "Unsupported debugger ABI"), (1, 5, "Firmware error")],
)
def test_wait_status_rejects_failed_startup(tmp_path, version, status, error):
    """Reject incompatible firmware and a board that fails before becoming ready."""
    control_path = tmp_path / "control.bin"

    def capture(lines, timeout):
        control_path.write_bytes(struct.pack("<8I", version, status, 18, 0, 0, 0, 0, 1))

    with pytest.raises(RuntimeError, match=error):
        runner._wait_status(capture, "capture", control_path, {1}, 1)


def test_wait_status_stops_at_deadline(tmp_path, monkeypatch):
    """Do not issue another debugger command once the deadline has expired."""
    times = iter([0, 2])
    monkeypatch.setattr(runner.time, "monotonic", lambda: next(times))

    def capture(lines, timeout):
        pytest.fail("Debugger command issued after the deadline")

    with pytest.raises(TimeoutError):
        runner._wait_status(capture, "capture", tmp_path / "control.bin", {4, 5}, 1)


@pytest.mark.parametrize("used", [0, 4, 9])
@pytest.mark.parametrize("profile", [False, True])
def test_capture_reads_only_used_bytes_within_buffer(
    tmp_path, monkeypatch, used, profile
):
    bundle = tmp_path / "model.bpte"
    bundle.write_bytes(bytes(4) + b"BP08")
    output = tmp_path / "capture"
    commands = []
    locations = {
        "bundle_control": (0x1000, 32),
        "bundle_outputs": (0x2000, 1280),
        "bundle_output_data": (0x3000, 8),
    }
    if profile:
        locations["bundle_etdump"] = (0x6000, 8)
        (tmp_path / "zephyr").mkdir()
        (tmp_path / "zephyr/.config").write_text(
            "CONFIG_SAMPLE_BUNDLE_ETDUMP_SIZE=262144\n"
        )
    monkeypatch.setattr(
        runner, "_read_firmware", lambda _: (locations, (0x4000, 100), (0x5000, 0, 0))
    )
    monkeypatch.setattr(
        runner, "_wait_status", lambda *args: (1, 4, 0, 0, 0, 1, used, 0)
    )
    monkeypatch.setattr(runner, "read_capture", lambda *args: {})

    def command(args, **kwargs):
        script = Path(args[-1]).read_text()
        commands.append(script)
        (output / "staged.bin").write_bytes(bundle.read_bytes())
        if f'"{output / "bundle_etdump.bin"}"' in script:
            (output / "bundle_etdump.bin").write_bytes(struct.pack("<II", 0x7000, 3))
        if f'"{output / "etdump.bin"}"' in script:
            (output / "etdump.bin").write_bytes(b"abc")

    monkeypatch.setattr(runner.subprocess, "run", command)
    if used > 8:
        with pytest.raises(ValueError, match="invalid output size"):
            runner.run_bundle(tmp_path, bundle, output, "device")
        assert not any("0x3000" in command for command in commands)
    else:
        runner.run_bundle(tmp_path, bundle, output, "device")
        assert any(f'" 0x3000 0x{max(1, used):x}\n' in script for script in commands)
        if profile:
            assert '" 0x7000 0x3\n' in commands[-1]
            assert (output / "etdump.bin").read_bytes() == b"abc"


def test_jlink_rejects_trace_larger_than_configured_buffer(tmp_path):
    (tmp_path / "zephyr").mkdir()
    (tmp_path / "zephyr/.config").write_text(
        "CONFIG_SAMPLE_BUNDLE_ETDUMP_SIZE=262144\n"
    )
    (tmp_path / "bundle_etdump.bin").write_bytes(struct.pack("<II", 0x7000, 262145))
    with pytest.raises(ValueError, match="invalid ETDump size"):
        runner._read_jlink_etdump(
            lambda _: pytest.fail("Read oversized ETDump"), tmp_path, tmp_path
        )


@pytest.mark.parametrize("etdump", [False, True])
def test_capture_publishes_model_explorer_trace(tmp_path, etdump):
    firmware = tmp_path / "zephyr" / "zephyr.elf"
    firmware.parent.mkdir()
    firmware.write_bytes(b"ELF")
    bundle = tmp_path / "model.bpte"
    bundle.write_bytes(bytes(4) + b"BP08")
    (tmp_path / "bundle_control.bin").write_bytes(
        struct.pack("<8I", 1, 4, 0, 8, 0, 0, 0, 1)
    )
    (tmp_path / "bundle_outputs.bin").touch()
    (tmp_path / "bundle_output_data.bin").touch()
    legacy_trace = tmp_path / "etdump.bin"
    if etdump:
        legacy_trace.write_bytes(b"trace")

    result = runner.read_capture(tmp_path, bundle, tmp_path, verify=True)

    assert result["verified"]
    if etdump:
        assert result["etdump"] == "run.etdump"
        assert (tmp_path / result["etdump"]).read_bytes() == legacy_trace.read_bytes()
    else:
        assert "etdump" not in result
        assert not (tmp_path / "run.etdump").exists()


@pytest.mark.parametrize("changed", ["mtime", "size"])
def test_firmware_metadata_cache_tracks_file_changes(tmp_path, monkeypatch, changed):
    import os
    from unittest.mock import MagicMock

    pytest.importorskip("elftools")
    from elftools.elf import elffile
    from elftools.elf.sections import Symbol

    firmware = tmp_path / "zephyr.elf"
    firmware.write_bytes(b"ELF")
    names = (
        "bundle_control",
        "bundle_address",
        "bundle_capacity",
        "bundle_outputs",
        "bundle_output_data",
    )
    symbols = [
        Symbol({"st_value": i * 4, "st_size": 4, "st_shndx": 1}, name)
        for i, name in enumerate(names)
    ]
    elf = MagicMock()
    symtab = MagicMock()
    symtab.iter_symbols.side_effect = lambda: iter(symbols)
    vector = MagicMock()
    vector.__getitem__.return_value = 0x8000
    vector.data.return_value = struct.pack("<II", 0x2000, 0x8001)
    elf.get_section_by_name.side_effect = {".symtab": symtab, "rom_start": vector}.get
    elf.get_section.return_value.__getitem__.return_value = 0
    elf.get_section.return_value.data.return_value = struct.pack(
        "<5I", 0, 0x4000, 100, 0, 0
    )
    parse = MagicMock(return_value=elf)
    monkeypatch.setattr(elffile, "ELFFile", parse)

    first = runner._read_firmware(firmware)
    assert runner._read_firmware(firmware) == first
    assert parse.call_count == 1
    stat = firmware.stat()
    if changed == "size":
        firmware.write_bytes(b"larger ELF")
    os.utime(firmware, ns=(stat.st_atime_ns, stat.st_mtime_ns + (changed == "mtime")))
    assert runner._read_firmware(firmware) == first
    assert runner._read_firmware(firmware) == first
    assert parse.call_count == 2
