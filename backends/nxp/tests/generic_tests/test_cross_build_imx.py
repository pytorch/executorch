# Copyright 2026 NXP
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import importlib.util
import subprocess
from pathlib import Path

import pytest

BUILD_SCRIPT = (
    Path(__file__).parents[4]
    / "examples"
    / "nxp"
    / "executor_runner"
    / "cross_build_imx.sh"
)
# Value of e_machine in the ELF header for AArch64 (EM_AARCH64).
ELF_MACHINE_AARCH64 = 183


def _board_driver(target: str) -> Path | None:
    """Return the board Neutron Driver from eiq_neutron_sdk, or None if missing."""
    # Find the package without importing it.
    spec = importlib.util.find_spec("eiq_neutron_sdk")
    if spec is None or not spec.submodule_search_locations:
        return None
    sdk = Path(next(iter(spec.submodule_search_locations)))
    driver = sdk / "target" / target / target / "libNeutronDriver.a"
    return driver if driver.is_file() else None


@pytest.mark.neutron_s_multi
@pytest.mark.neutron_s_single
def test_cross_build_runner(target):
    # The build links the board driver, so skip where it is not installed.
    if _board_driver(target) is None:
        pytest.skip(f"The board Neutron Driver for {target} is not installed.")

    # Run the real cross-build (the toolchain is downloaded on the first run).
    result = subprocess.run(
        [str(BUILD_SCRIPT), f"--target={target}"],
        capture_output=True,
        text=True,
    )

    # On failure, show the end of the build log.
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]

    # Where cross_build_imx.sh puts the runner.
    runner = (
        BUILD_SCRIPT.parents[3]
        / "cmake-out-imx"
        / f"build-{target}-linux"
        / f"nxp_executor_runner_{target}"
    )
    assert runner.is_file(), f"Runner not found: {runner}"

    # ELF header: magic, then e_machine (2 bytes, little endian) at offset 18.
    header = runner.read_bytes()[:20]
    assert header[:4] == b"\x7fELF"
    assert int.from_bytes(header[18:20], "little") == ELF_MACHINE_AARCH64
