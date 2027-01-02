# Copyright 2026 NXP
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
import re
import subprocess

from executorch.backends.nxp.backend.compile_spec_defaults import DEFAULT_TARGET
from executorch.devtools.etdump.serialize import deserialize_from_etdump_flatcc

logger = logging.getLogger(__name__)


# NPU frequency used when the profiling dump metadata does not contain it.
# Default value for the i.MXRT700 SoC is 324 MHz.
DEFAULT_NPU_FREQUENCY_MHZ = 324


def _get_profiling_dump_metadata(etdump_path: str) -> bytes:
    """
    Return the metadata of the last Neutron delegate event of an ETDump file.

    This event is emitted when the profiling dump is generated. Its metadata is
    a little-endian sequence of 16-bit values:
    - Neutron Driver version: 4 bits major, 4 bits minor, 4 bits patch and
      4 bits reserved.
    - NPU frequency in MHz. It is missing in ETDump files from older runtimes.

    :param etdump_path: Path to the ETDump binary file.
    :return: The metadata bytes, or empty bytes if they cannot be read. Errors
    are logged instead of raised.
    """

    try:
        with open(etdump_path, "rb") as f:
            data = f.read()
        etdump = deserialize_from_etdump_flatcc(data)
    except Exception as e:
        logger.exception("Failed to load ETDump: %s", e)
        return b""

    events = []
    try:
        for run in etdump.run_data:
            for event in run.events:
                profile_event = getattr(event, "profile_event", None)
                if (
                    profile_event is not None
                    and getattr(profile_event, "delegate_debug_id_int", 0) > 0
                ):
                    events.append(event)
        return bytes(events[-1].profile_event.delegate_debug_metadata or b"")
    except Exception as e:
        logger.exception("Failed while processing events: %s", e)
        return b""


def get_neutron_driver_version(etdump_path: str) -> str:
    """
    Extract the Neutron Driver version from an ETDump file.

    The version is stored in the first 2 bytes of the metadata of the last
    Neutron delegate event, see `_get_profiling_dump_metadata`.

    :param etdump_path: Path to the ETDump binary file.
    :return: Neutron Driver version string (e.g. "1.2.3") if successfully decoded,
    otherwise empty string. Errors are logged instead of raised.
    """

    metadata = _get_profiling_dump_metadata(etdump_path)
    if len(metadata) < 2:
        logger.error("Invalid delegate_debug_metadata")
        return ""

    version = int.from_bytes(metadata[:2], "little")
    major, minor, patch = [(version >> shift) & 0xF for shift in (8, 4, 0)]
    return f"{major}.{minor}.{patch}"


def get_neutron_npu_frequency_mhz(etdump_path: str) -> int:
    """
    Extract the NPU frequency in MHz from an ETDump file.

    The frequency is stored in bytes 2 and 3 of the metadata of the last Neutron
    delegate event, see `_get_profiling_dump_metadata`.

    :param etdump_path: Path to the ETDump binary file.
    :return: The NPU frequency in MHz, or `DEFAULT_NPU_FREQUENCY_MHZ` if the
    metadata does not contain it.
    """

    metadata = _get_profiling_dump_metadata(etdump_path)
    if len(metadata) < 4:
        return DEFAULT_NPU_FREQUENCY_MHZ

    return int.from_bytes(metadata[2:4], "little") or DEFAULT_NPU_FREQUENCY_MHZ


def parse_delegate_metadata(
    delegate_metadatas: list[bytes], kernel_kinds: dict[int, str]
) -> list[str]:
    """Metadata parser for Neutron Backend metadata.

    Deserializes the delegate metadata and converts kernel IDs into kernel names
    when available. The result is added back to the corresponding event in the
    event block for user consumption.

    :param delegate_metadatas: Raw metadata of the delegate events.
    :param kernel_kinds: Mapping of Neutron kernel IDs to kernel names.
    :return: One description string per metadata entry.
    """

    def parse(metadata: bytes) -> str:
        if len(metadata) == 1 and metadata[0] != 0:
            return kernel_kinds.get(metadata[0], f"Neutron kernel {metadata[0]}")
        if len(metadata) in (1, 2, 4):
            return "Profiling dump"
        return "Invalid metadata size"

    return [parse(metadata) for metadata in delegate_metadatas]


def get_neutron_compiler_version() -> str:
    """
    Get the Neutron Compiler version reported by the neutron_compiler tool.

    Executes `neutron_compiler --version` and returns the version as
    {major}.{minor}.{patch} string.

    :return: The version string returned by neutron_compiler, or empty string if
    the command fails, times out, or the executable is not available.
    Errors are logged instead of being raised.
    """

    try:
        # Use neutron_compiler because neutron_converter executable is unavailable since NS 3.2.1.
        proc = subprocess.Popen(
            ["neutron_compiler", "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        stdout, stderr = proc.communicate(timeout=10)
        if proc.returncode != 0:
            logger.error(
                "Failed to get compiler version: %s",
                stderr.strip(),
            )
            return ""
        version_match = re.search(r"version\s(\d+\.\d+\.\d+)", stdout)
        if version_match:
            return version_match.group(1)
        else:
            logger.exception("Unexpected error while getting neutron compiler version")
            return ""
    except Exception:
        logger.exception("Error while getting neutron compiler version")
        return ""


def get_neutron_kernel_kinds(
    target: str = DEFAULT_TARGET,
) -> dict[int, str]:
    """
    Retrieve kernel kinds supported by neutron_compiler for the specified target.

    Executes the neutron_compiler command with the --show-kernel-kinds option,
    parses its output, and returns a dictionary mapping kernel IDs to kernel
    names.

    :param target: Target platform for which kernel kinds should be queried.
    :return: Returns empty dict if neutron_compiler exits with an error.
    Otherwise, a dictionary where:
            - key: kernel ID (int)
            - value: kernel name (str)
    """

    # Use neutron_compiler because neutron_converter executable is unavailable since NS 3.2.1.
    proc = subprocess.Popen(
        ["neutron_compiler", "--target", target, "--show-kernel-kinds"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    stdout, stderr = proc.communicate(timeout=10)
    if proc.returncode != 0:
        logger.error(
            "Failed to get kernrl kinds from neutron_compiler: %s",
            stderr.strip(),
        )
        return {}
    return {
        int(op_id): name
        for op_id, name in re.findall(r"\[\s*(\d+)\s*\]\s+(.+)", stdout)
    }
