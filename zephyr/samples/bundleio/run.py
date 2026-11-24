# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Build firmware and run PTE/BPTE models through the Zephyr BundleIO sample.

Use --board and --target to build a cached runtime, flash hardware if needed,
and capture outputs. Use --build-dir to transfer a model to an already-flashed
J-Link target. Each run writes result.json, tensor binaries, and transport logs
to a new --output directory. BPTE files can also verify bundled references.
"""

import argparse
import hashlib
import json
import os
import re
import runpy
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

SAMPLE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SAMPLE_DIR.parents[2]


def model_format(header):
    """Identify a PTE or BPTE from its FlatBuffer identifier."""
    identifier = header[4:8]
    if len(identifier) == 4 and identifier[2:].isdigit():
        if identifier[:2] == b"ET":
            return "pte"
        if identifier[:2] == b"BP":
            return "bpte"
    raise ValueError("Expected an ExecuTorch PTE or BundleIO BPTE header")


def decode_outputs(metadata, data, count):
    """Decode the fixed debugger descriptors, preserving physical dimension order."""
    if not 0 <= count <= 16 or len(metadata) < count * 80:
        raise ValueError("Invalid output descriptor count")
    outputs = []
    for index in range(count):
        dtype, rank, size, offset, *dimensions = struct.unpack_from(
            "<20I", metadata, index * 80
        )
        if rank > 8 or offset + size > len(data):
            raise ValueError("Output exceeds capture limits")
        shape = dimensions[:rank]
        order = dimensions[8 : 8 + rank]
        if sorted(order) != list(range(rank)):
            raise ValueError("Invalid output dimension order")
        outputs.append(
            {
                "scalar_type": dtype,
                "shape": shape,
                "dim_order": order,
                "offset": offset,
                "nbytes": size,
            }
        )
    return outputs


def _read_firmware(firmware):
    """Read symbol locations, (address, capacity), and (VTOR, MSP, PC)."""
    stat = firmware.stat()
    return _read_firmware_cached(firmware, stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=8)
def _read_firmware_cached(firmware, _mtime_ns, _size):
    from elftools.elf.elffile import ELFFile

    with firmware.open("rb") as stream:
        elf = ELFFile(stream)
        symbols = {s.name: s for s in elf.get_section_by_name(".symtab").iter_symbols()}
        required = (
            "bundle_control",
            "bundle_address",
            "bundle_capacity",
            "bundle_outputs",
            "bundle_output_data",
        )
        if any(name not in symbols for name in required):
            raise ValueError("ELF is missing the sample's staging/capture symbols")

        def initial_word(name):
            symbol = symbols[name]
            section = elf.get_section(symbol["st_shndx"])
            return struct.unpack_from(
                "<I", section.data(), symbol["st_value"] - section["sh_addr"]
            )[0]

        address, capacity = initial_word("bundle_address"), initial_word(
            "bundle_capacity"
        )
        locations = {
            name: (symbols[name]["st_value"], symbols[name]["st_size"])
            for name in required
        }
        if "bundle_etdump" in symbols:
            trace = symbols["bundle_etdump"]
            locations["bundle_etdump"] = (trace["st_value"], trace["st_size"])
        vector = elf.get_section_by_name("rom_start")
        if vector is None:
            raise ValueError(
                "This helper currently requires a Cortex-M rom_start vector table"
            )
        vector_address = vector["sh_addr"]
        msp, pc = struct.unpack_from("<II", vector.data())
    return locations, (address, capacity), (vector_address, msp, pc)


def _wait_status(command, capture_command, control_path, expected, timeout):
    """Poll the firmware until completion, error, or timeout."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        command(
            ["halt", capture_command, "g"],
            max(0.1, deadline - time.monotonic()),
        )
        control = struct.unpack("<8I", control_path.read_bytes())
        if control[0] != 1:
            raise RuntimeError("Unsupported debugger ABI")
        if control[1] in expected:
            return control
        if control[1] == 5:
            raise RuntimeError(
                f"Firmware error 0x{control[2]:x}; see {control_path.parent}"
            )
        time.sleep(0.1)
    raise TimeoutError(
        f"Board did not reach status {expected}; see {control_path.parent}"
    )


def _read_jlink_etdump(command, build_dir, output):
    trace_start, trace_size = struct.unpack(
        "<II", (output / "bundle_etdump.bin").read_bytes()
    )
    if not trace_size:
        return
    capacity = re.search(
        r"^CONFIG_SAMPLE_BUNDLE_ETDUMP_SIZE=(\d+)$",
        (build_dir / "zephyr/.config").read_text(),
        re.MULTILINE,
    )
    if capacity is None or trace_size > int(capacity[1]):
        raise ValueError("Firmware reported an invalid ETDump size")
    trace_path = output / "etdump.bin"
    command(["halt", f'SaveBin "{trace_path}" 0x{trace_start:x} 0x{trace_size:x}', "g"])
    if trace_path.stat().st_size != trace_size:
        raise ValueError("Incomplete ETDump capture")


def run_bundle(
    build_dir,
    bundle,
    output,
    device,
    jlink="JLinkExe",
    timeout=30,
    testset=0,
    verify=True,
    dry_run=False,
    interface="JTAG",
    speed="1000",
    probe_args=None,
):
    """Restart flashed firmware, stage a trusted bundle, and return captured results."""
    build_dir, bundle, output = (Path(p).resolve() for p in (build_dir, bundle, output))
    if timeout <= 0 or testset < 0:
        raise ValueError("Timeout must be positive and testset nonnegative")
    firmware = build_dir / "zephyr/zephyr.elf"
    locations, staging, boot = _read_firmware(firmware)
    address, capacity = staging
    vector_address, msp, pc = boot
    size = bundle.stat().st_size
    if not 8 <= size <= capacity:
        raise ValueError(f"Expected a model of 8 to {capacity} bytes")
    with bundle.open("rb") as stream:
        file_format = model_format(stream.read(8))
    verify = verify and file_format == "bpte"
    if output.exists():
        raise FileExistsError(f"Use a fresh capture directory: {output}")
    if dry_run:
        return {
            "success": True,
            "dry_run": True,
            "bundle_bytes": size,
            "capacity": capacity,
        }
    output.mkdir(parents=True, exist_ok=False)
    # J-Link chooses a file parser from the suffix.
    staged = output / "bundle.bin"
    shutil.copyfile(bundle, staged)
    control_address = locations["bundle_control"][0]
    sequence = 0

    def command(lines, timeout_s=timeout):
        nonlocal sequence
        script = output / f"{sequence:03d}.jlink"
        sequence += 1
        script.write_text("ExitOnError 1\n" + "\n".join(lines) + "\nexit\n")
        with script.with_suffix(".log").open("w") as log:
            subprocess.run(
                [
                    jlink,
                    "-device",
                    device,
                    "-if",
                    interface,
                    *(probe_args if probe_args is not None else ["-JTAGConf", "-1,-1"]),
                    "-speed",
                    str(speed),
                    "-autoconnect",
                    "1",
                    "-CommandFile",
                    str(script),
                ],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout_s,
            )

    def save(name, size=None):
        addr, capacity = locations[name]
        # J-Link requires a nonempty read, including for an empty result.
        length = capacity if size is None else max(1, size)
        if length > capacity:
            raise ValueError("Firmware reported an invalid output size")
        return f'SaveBin "{output / (name + ".bin")}" 0x{addr:x} 0x{length:x}'

    # Firmware is flashed with west flash. Start it from its linked vector table.
    command(
        [
            "halt",
            "r",
            "halt",
            f"w4 0xE000ED08 0x{vector_address:x}",
            f"WReg MSP 0x{msp:x}",
            f'WReg "R15 (PC)" 0x{pc:x}',
            "g",
        ]
    )
    _wait_status(
        command, save("bundle_control"), output / "bundle_control.bin", {1}, timeout
    )
    readback = output / "staged.bin"
    command(
        [
            "halt",
            f'LoadFile "{staged}" 0x{address:x} noreset',
            f'SaveBin "{readback}" 0x{address:x} 0x{size:x}',
            "g",
        ]
    )
    if readback.read_bytes() != staged.read_bytes():
        raise RuntimeError("Bundle staging readback differs")
    command(
        [
            "halt",
            f"w4 0x{control_address + 12:x} 0x{size:x}",
            f"w4 0x{control_address + 16:x} 0x{testset:x}",
            f"w4 0x{control_address + 28:x} {int(verify)}",
            f"w4 0x{control_address + 4:x} 2",
            "g",
        ]
    )
    control = _wait_status(
        command, save("bundle_control"), output / "bundle_control.bin", {4, 5}, timeout
    )
    reads = [save("bundle_outputs"), save("bundle_output_data", control[6])]
    if "bundle_etdump" in locations:
        reads.append(save("bundle_etdump"))
    command(["halt", *reads, "g"])
    if "bundle_etdump" in locations:
        _read_jlink_etdump(command, build_dir, output)
    return read_capture(build_dir, bundle, output, verify)


def read_capture(build_dir, bundle, output, verify, *, diagnostic=None):
    """Decode the common result files produced by either transport."""
    firmware = build_dir / "zephyr/zephyr.elf"
    control = struct.unpack("<8I", (output / "bundle_control.bin").read_bytes())
    if control[0] != 1:
        raise RuntimeError("Unsupported debugger ABI")
    data = (output / "bundle_output_data.bin").read_bytes()
    if control[6] > len(data):
        raise ValueError("Firmware reported an invalid output size")
    outputs = decode_outputs(
        (output / "bundle_outputs.bin").read_bytes(), data[: control[6]], control[5]
    )
    for index, descriptor in enumerate(outputs):
        offset, size = descriptor["offset"], descriptor["nbytes"]
        (output / f"output-{index}.bin").write_bytes(data[offset : offset + size])
    firmware_passed = control[1] == 4 and control[2] == 0
    result = {
        "success": firmware_passed and diagnostic is None,
        "error": control[2],
        "verification_requested": verify,
        "verified": verify and firmware_passed,
        "outputs": outputs,
        "firmware": str(firmware),
        "firmware_sha256": hashlib.sha256(firmware.read_bytes()).hexdigest(),
        "bundle_sha256": hashlib.sha256(bundle.read_bytes()).hexdigest(),
        "bundle": str(bundle),
    }
    if diagnostic is not None:
        result["diagnostic"] = diagnostic
    trace = output / "etdump.bin"
    if trace.is_file():
        # Keep the transport file for callers that read it by name.
        explorer_trace = output / "run.etdump"
        shutil.copyfile(trace, explorer_trace)
        result["etdump"] = explorer_trace.name
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def cmake_cache(build_dir):
    """Read saved Zephyr tool locations without duplicating board setup."""
    cache = {}
    for line in (build_dir / "CMakeCache.txt").read_text().splitlines():
        if line and not line.startswith(("#", "//")) and "=" in line:
            key, value = line.split("=", 1)
            cache[key.split(":", 1)[0]] = value
    return cache


def jlink_options(build_dir):
    """Use the J-Link device and connection settings generated by Zephyr."""
    import yaml

    metadata = yaml.safe_load((build_dir / "zephyr/runners.yaml").read_text())
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--device", required=True)
    parser.add_argument("--iface", default="swd")
    parser.add_argument("--speed", default="4000")
    parser.add_argument("--tool-opt", action="append", default=[])
    options, _ = parser.parse_known_args(metadata["args"]["jlink"])
    return {
        "device": options.device,
        "interface": options.iface.upper(),
        "speed": options.speed,
        "probe_args": [
            part for option in options.tool_opt for part in shlex.split(option)
        ],
    }


def run_fvp(
    build_dir,
    bundle,
    output,
    timeout=30,
    testset=0,
    verify=True,
    fvp_args=(),
    *,
    ethos_u55=False,
):
    """Load a bundle separately and read semihosted output files from FVP."""
    if timeout <= 0 or testset < 0:
        raise ValueError("Timeout must be positive and testset nonnegative")
    _, (address, capacity), _ = _read_firmware(build_dir / "zephyr/zephyr.elf")
    if not 8 <= bundle.stat().st_size <= capacity:
        raise ValueError(f"Model exceeds the {capacity}-byte bundle window")
    with bundle.open("rb") as stream:
        verify = verify and model_format(stream.read(8)) == "bpte"
    cache = cmake_cache(build_dir)
    # Ask the generated build for Zephyr's actual launcher and board arguments.
    commands = subprocess.run(
        [cache["CMAKE_MAKE_PROGRAM"], "-C", str(build_dir), "-t", "commands", "run"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    launch = shlex.split(commands.stdout.splitlines()[-1])
    if "&&" in launch:
        launch = launch[launch.index("&&") + 1 :]
    if not launch or Path(launch[0]).name != Path(cache["ARMFVP"]).name:
        raise ValueError("Expected a Ninja-generated FVP run command")
    output.mkdir(parents=True, exist_ok=False)
    (output / "options.bin").write_bytes(struct.pack("<II", testset, int(verify)))
    launch += ["--data", f"{bundle}@0x{address:x}", *fvp_args]
    deadline = time.monotonic() + timeout
    log_path = output / "fvp.log"
    diagnostics = runpy.run_path(str(SAMPLE_DIR / "fvp_diagnostics.py"))
    with log_path.open("w") as log, log_path.open(
        encoding="utf-8", errors="replace"
    ) as console:
        with subprocess.Popen(
            launch, cwd=output, stdout=log, stderr=subprocess.STDOUT
        ) as process:
            try:
                control = output / "bundle_control.bin"
                while not control.exists() or control.stat().st_size < 32:
                    diagnostics["check_fatal_log"](console)
                    if process.poll() is not None:
                        raise RuntimeError(
                            f"FVP exited before capturing results; see {log.name}"
                        )
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"FVP timed out; see {log.name}")
                    time.sleep(0.05)
            finally:
                if process.poll() is None:
                    process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
    diagnostic = diagnostics["find_diagnostic"](log_path, ethos_u55=ethos_u55)
    return read_capture(build_dir, bundle, output, verify, diagnostic=diagnostic)


@dataclass
class Session:
    """Share board setup and firmware caches across independent model runs."""

    board: str
    build_root: Path | None = None
    etdump: bool = False
    prepared: dict = field(default_factory=dict, init=False)
    active_target: str | None = field(default=None, init=False)
    failure: Exception | None = field(default=None, init=False)
    environment: dict | None = field(default=None, init=False)

    def __post_init__(self):
        import yaml

        boards = yaml.safe_load((SAMPLE_DIR / "boards.yaml").read_text())
        if self.board not in boards:
            matches = [name for name in boards if name.startswith(self.board + "/")]
            if not matches:
                raise ValueError(
                    f"Board {self.board} is not supported; choose one of {list(boards)}"
                )
            if len(matches) != 1:
                raise ValueError(f"Ambiguous board {self.board}; use one of {matches}")
            self.board = matches[0]
        self.profile = boards[self.board]
        self.build_root = Path(
            self.build_root or REPO_ROOT / "out/zephyr/builds/bundleio"
        ).resolve()
        if self.etdump:
            self.build_root /= "etdump"

    def default_target(self, prefix):
        """Resolve a backend family to the board's supported runtime variant."""
        return next(
            (
                target
                for target in self.profile["targets"]
                if target == prefix or target.startswith(prefix + "-")
            ),
            None,
        )

    def command(self, args, label, timeout):
        """Run a bounded setup command with a retained log and limited jobs."""
        logs = self.build_root / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        env = dict(self.environment)
        env.setdefault("CMAKE_BUILD_PARALLEL_LEVEL", "2")
        with tempfile.NamedTemporaryFile(
            mode="w", prefix=label + "-", suffix=".log", dir=logs, delete=False
        ) as log:
            try:
                subprocess.run(
                    args,
                    check=True,
                    cwd=env["ET_WORKSPACE"],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=timeout,
                    env=env,
                )
            except (OSError, subprocess.SubprocessError) as error:
                raise RuntimeError(f"Sample {label} failed; see {log.name}") from error

    def build(self, target):
        """Incrementally build the selected board and runtime variant."""
        if self.environment is None:
            setup = runpy.run_path(str(REPO_ROOT / "zephyr/setup_workspace.py"))
            self.environment = setup["Environment"].for_board(self.board).prepare()
        variant = self.profile["targets"][target]
        build_dir = self.build_root / self.board.replace("/", "_") / target
        args = [sys.executable, "-m", "west", "build", "-d", str(build_dir)]
        if not (build_dir / "zephyr/zephyr.elf").is_file():
            args += [
                "-b",
                self.board,
                str(SAMPLE_DIR),
            ]
        desired = {
            "ZEPHYR_EXTRA_MODULES": self.environment["ZEPHYR_EXTRA_MODULES"],
            "EXTRA_CONF_FILE": variant.get("conf", ""),
            "EXTRA_DTC_OVERLAY_FILE": variant.get("overlay", ""),
            "USER_CACHE_DIR": str(self.build_root / "cache"),
        }
        if self.etdump:
            desired["CONFIG_SAMPLE_BUNDLE_ETDUMP"] = "y"
        cache = (
            cmake_cache(build_dir) if (build_dir / "CMakeCache.txt").is_file() else {}
        )
        cached_base = cache.get("ZEPHYR_BASE")
        if (
            cached_base
            and Path(cached_base).resolve()
            != Path(self.environment["ZEPHYR_BASE"]).resolve()
        ):
            raise ValueError(
                f"{build_dir} was configured for {cached_base}. "
                "Use another build root for the selected Zephyr workspace."
            )
        if cache and not (build_dir / "zephyr/zephyr.elf").is_file():
            args.append("-c")
        if any(
            cache.get(f"CLI_{key}" if key.startswith("CONFIG_") else key) != value
            for key, value in desired.items()
        ):
            args += ["--", *(f"-D{key}={value}" for key, value in desired.items())]
        self.command(args, f"build-{target}", 600)
        config = (build_dir / "zephyr/.config").read_text()
        found = re.search(r'^CONFIG_(?:ARM_)?ETHOS_U_NPU_NAME="([^"]+)"$', config, re.M)
        if found is not None and found[1] != target:
            raise ValueError(
                f"Build target {found[1]} does not match {target}; use a pristine build"
            )
        return build_dir

    def prepare(self, target):
        """Build once per variant and deploy when the hardware variant changes."""
        if target not in self.profile["targets"]:
            raise ValueError(
                f"Board {self.board} does not support runtime target {target}"
            )
        if self.failure is not None:
            raise RuntimeError(
                "Sample setup failed earlier in this session"
            ) from self.failure
        try:
            if target not in self.prepared:
                self.prepared[target] = self.build(target)
            build_dir = self.prepared[target]
            if self.profile["transport"] == "jlink" and self.active_target != target:
                self.command(
                    [
                        sys.executable,
                        "-m",
                        "west",
                        "-v",
                        "flash",
                        "-d",
                        str(build_dir),
                        "--no-rebuild",
                        "-r",
                        self.profile["runner"],
                        "--",
                        "--commander",
                        (self.environment or os.environ).get("JLINK_EXE", "JLinkExe"),
                    ],
                    f"flash-{target}",
                    120,
                )
                self.active_target = target
            return build_dir
        except Exception as error:
            self.failure = error
            raise

    def run(self, bundle, target, output, timeout=30, testset=0, verify=True):
        """Run a PTE/BPTE with the same interface for hardware and simulation."""
        build_dir = self.prepare(target)
        bundle, output = Path(bundle).resolve(), Path(output).resolve()
        if self.profile["transport"] == "fvp":
            return run_fvp(
                build_dir,
                bundle,
                output,
                timeout,
                testset,
                verify,
                self.profile["fvp_args"],
                ethos_u55=target.startswith("ethos-u55-"),
            )
        return run_bundle(
            build_dir,
            bundle,
            output,
            timeout=timeout,
            testset=testset,
            verify=verify,
            jlink=(self.environment or os.environ).get("JLINK_EXE", "JLinkExe"),
            **jlink_options(build_dir),
        )


def main():
    """Run the command-line interface."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=r"""Examples (from the ExecuTorch checkout):
  # Build and run on Corstone-320 FVP:
  python zephyr/samples/bundleio/run.py \
    --board mps4/corstone320/fvp --target ethos-u85-256 \
    --model /tmp/model.bpte --output results/fvp

  # Transfer to an already-flashed Alif Ensemble E8 U55 runtime:
  python zephyr/samples/bundleio/run.py \
    --build-dir build-bundle-u55 --device AE822FA0E5597LS0_M55_HP \
    --model /tmp/model.bpte --output results/e8

For firmware loading modes and model export, see
zephyr/samples/bundleio/README.md.
""",
    )
    parser.add_argument(
        "--board", help="Zephyr board target or unambiguous short name from boards.yaml"
    )
    parser.add_argument("--target", help="Runtime variant, for example ethos-u55-256")
    parser.add_argument("--build-root", type=Path, help="Persistent firmware cache")
    parser.add_argument(
        "--build-dir", type=Path, help="Use an already-flashed J-Link build"
    )
    parser.add_argument(
        "--model",
        "--bundle",
        dest="bundle",
        required=True,
        type=Path,
        help="PTE or BundleIO BPTE file to execute",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="New directory for results and logs"
    )
    parser.add_argument("--device", help="SEGGER Cortex-M device name for --build-dir")
    parser.add_argument(
        "--jlink",
        default="JLinkExe",
        help="J-Link executable for --build-dir; managed mode uses JLINK_EXE",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30,
        help="Execution/transfer timeout in seconds (default: 30)",
    )
    parser.add_argument(
        "--testset", type=int, default=0, help="Bundled test-case index (default: 0)"
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Capture outputs without bundled reference verification",
    )
    parser.add_argument(
        "--etdump", action="store_true", help="Build and capture an ETDump trace"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Check files without accessing hardware"
    )
    args = parser.parse_args()
    if args.board:
        if not args.target:
            parser.error("--board requires --target")
        if args.dry_run:
            parser.error("Use --build-dir for a J-Link file preflight")
        result = Session(args.board, args.build_root, etdump=args.etdump).run(
            args.bundle,
            args.target,
            args.output,
            args.timeout,
            args.testset,
            not args.no_verify,
        )
        print(json.dumps(result, indent=2))
        return 0 if result["success"] else 1
    if not args.build_dir or not args.device:
        parser.error("Select --board and --target, or --build-dir and --device")
    if args.etdump:
        parser.error(
            "--etdump requires --board. For --build-dir, configure ETDump in west."
        )
    result = run_bundle(
        args.build_dir,
        args.bundle,
        args.output,
        args.device,
        args.jlink,
        args.timeout,
        args.testset,
        not args.no_verify,
        args.dry_run,
    )
    print(json.dumps(result, indent=2))
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
