# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The oldest glibc that can load a compiled program's shared library.

A library takes on the glibc of the machine, or of the sysroot, it is linked
against: linked on Ubuntu 24.04 (glibc 2.39), it can need ``GLIBC_2.38`` and then
does not load on Ubuntu 22.04 (glibc 2.35).
"""

import re
import struct
from typing import Iterator, Optional, Tuple


GlibcVersion = Tuple[int, ...]

MIN_GLIBC_VERSION_COMPILE_SPEC = "min_glibc_version"

_ELF64_LITTLE_ENDIAN = b"\x7fELF\x02\x01"
_SHT_GNU_VERNEED = 0x6FFFFFFE
_VER_FLG_WEAK = 2
# A library with packed relative relocations needs a loader that applies them.
_NAMED_VERSIONS = {"GLIBC_ABI_DT_RELR": (2, 36)}


def parse_glibc_version(text: str) -> GlibcVersion:
    if re.fullmatch(r"\d+\.\d+", text) is None:
        raise ValueError(f"Invalid glibc version {text!r}. Expected, e.g., '2.34'.")
    return tuple(int(part) for part in text.split("."))


def format_glibc_version(version: Optional[GlibcVersion]) -> str:
    return "none" if version is None else ".".join(str(part) for part in version)


def _needed_symbol_versions(library: bytes) -> Iterator[str]:
    """The symbol versions an ELF library requires from the ones it links."""
    (table,) = struct.unpack_from("<Q", library, 40)
    size, count = struct.unpack_from("<HH", library, 58)
    sections = [
        struct.unpack_from("<IIQQQQIIQQ", library, table + index * size)
        for index in range(count)
    ]
    for _, kind, _, _, need, _, strings, libraries, _, _ in sections:
        if kind != _SHT_GNU_VERNEED:
            continue
        names = sections[strings][4]
        for _ in range(libraries):
            _, versions, _, version, next_need = struct.unpack_from(
                "<HHIII", library, need
            )
            version += need
            for _ in range(versions):
                _, flags, _, name, next_version = struct.unpack_from(
                    "<IHHII", library, version
                )
                # The loader only warns about a missing weak version.
                if not flags & _VER_FLG_WEAK:
                    start = names + name
                    yield library[start : library.index(b"\0", start)].decode()
                version += next_version
            need += next_need


def required_glibc_version(library: bytes) -> Optional[GlibcVersion]:
    """The oldest glibc that can load ``library``, or None if that is unknown: it
    names no version, as a Windows DLL does, or needs a feature that no version
    number stands for, such as ``GLIBC_ABI_GNU2_TLS``."""
    if not library.startswith(_ELF64_LITTLE_ENDIAN):
        return None
    versions = []
    for name in _needed_symbol_versions(library):
        if name in _NAMED_VERSIONS:
            versions.append(_NAMED_VERSIONS[name])
        elif re.fullmatch(r"GLIBC_\d+(\.\d+)+", name):
            versions.append(tuple(int(part) for part in name[6:].split(".")))
        elif name.startswith("GLIBC_"):
            return None
    return max(versions, default=None)
