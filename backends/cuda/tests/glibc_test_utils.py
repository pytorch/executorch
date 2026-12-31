# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import struct


def library_needing(
    libraries: dict[str, list[str]], weak: tuple[str, ...] = ()
) -> bytes:
    """A minimal ELF library that needs these symbol versions of these libraries:
    a header, ``.dynstr``, ``.gnu.version_r`` and the section table."""
    names = b"\0"
    needs = b""
    for index, (library, versions) in enumerate(libraries.items()):
        record_size = 16 + 16 * len(versions)
        is_last = index == len(libraries) - 1
        needs += struct.pack(
            "<HHIII", 1, len(versions), len(names), 16, 0 if is_last else record_size
        )
        names += library.encode() + b"\0"
        for version_index, version in enumerate(versions):
            flags = 2 if version in weak else 0
            next_version = 0 if version_index == len(versions) - 1 else 16
            needs += struct.pack("<IHHII", 0, flags, 0, len(names), next_version)
            names += version.encode() + b"\0"
    names_offset = 64
    needs_offset = names_offset + len(names)
    table_offset = needs_offset + len(needs)
    header = b"\x7fELF\x02\x01\x01".ljust(16, b"\0") + struct.pack(
        "<HHIQQQIHHHHHH", 3, 62, 1, 0, 0, table_offset, 0, 64, 0, 0, 64, 3, 0
    )

    def section(kind, offset, size, link=0, info=0):
        return struct.pack("<IIQQQQIIQQ", 0, kind, 0, 0, offset, size, link, info, 1, 0)

    return (
        header
        + names
        + needs
        + section(0, 0, 0)
        + section(3, names_offset, len(names))
        + section(0x6FFFFFFE, needs_offset, len(needs), 1, len(libraries))
    )
