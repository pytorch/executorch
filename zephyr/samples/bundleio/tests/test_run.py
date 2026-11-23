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

import pytest

spec = importlib.util.spec_from_file_location(
    "bundle_runner", Path(__file__).parents[1] / "run.py"
)
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner
spec.loader.exec_module(runner)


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
def test_capture_reads_only_used_bytes_within_buffer(tmp_path, monkeypatch, used):
    bundle = tmp_path / "model.bpte"
    bundle.write_bytes(bytes(4) + b"BP08")
    output = tmp_path / "capture"
    commands = []
    locations = {
        "bundle_control": (0x1000, 32),
        "bundle_outputs": (0x2000, 1280),
        "bundle_output_data": (0x3000, 8),
    }
    monkeypatch.setattr(
        runner, "_read_firmware", lambda _: (locations, (0x4000, 100), (0x5000, 0, 0))
    )
    monkeypatch.setattr(
        runner, "_wait_status", lambda *args: (1, 4, 0, 0, 0, 1, used, 0)
    )
    monkeypatch.setattr(runner, "read_capture", lambda *args: {})

    def command(args, **kwargs):
        commands.append(Path(args[-1]).read_text())
        (output / "staged.bin").write_bytes(bundle.read_bytes())

    monkeypatch.setattr(runner.subprocess, "run", command)
    if used > 8:
        with pytest.raises(ValueError, match="invalid output size"):
            runner.run_bundle(tmp_path, bundle, output, "device")
        assert not any("0x3000" in command for command in commands)
    else:
        runner.run_bundle(tmp_path, bundle, output, "device")
        assert f'" 0x3000 0x{max(1, used):x}\n' in commands[-1]


@pytest.mark.parametrize("changed", ["mtime", "size"])
def test_firmware_metadata_cache_tracks_file_changes(tmp_path, monkeypatch, changed):
    import os
    from unittest.mock import MagicMock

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
