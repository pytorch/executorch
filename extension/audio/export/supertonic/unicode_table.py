# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import struct
import unicodedata
from collections.abc import Mapping, Sequence

MAGIC = b"STUTF001"
HEADER = struct.Struct("<8sI")
RECORD = struct.Struct("<IiBBH")
SCALAR_LIMIT = 0x110000


def _scalar(codepoint: int) -> bool:
    return 0 <= codepoint < SCALAR_LIMIT and not 0xD800 <= codepoint < 0xE000


def _index_entries(indexer: Sequence[int] | Mapping[str, int]):
    if not isinstance(indexer, Mapping):
        return enumerate(indexer)
    entries = []
    for key, token in indexer.items():
        try:
            codepoint = int(key)
        except ValueError as error:
            raise ValueError(f"Invalid Unicode indexer key: {key!r}") from error
        if str(codepoint) != key or not 0 <= codepoint < SCALAR_LIMIT:
            raise ValueError(f"Invalid Unicode indexer key: {key!r}")
        entries.append((codepoint, token))
    return entries


def encode_unicode_table(
    indexer: Sequence[int] | Mapping[str, int], vocabulary_size: int
) -> bytes:
    """Encode scalar→token and NFKD data; text rules run before final token lookup.

    Little-endian records contain a scalar, token ID (or -1), flags (whitespace
    and word character), canonical combining class, and the NFKD expansion.
    An empty expansion means identity. Missing records have no flags or token.
    """
    tokens = {}
    for codepoint, token in _index_entries(indexer):
        if (
            not isinstance(token, int)
            or isinstance(token, bool)
            or not -1 <= token < vocabulary_size
        ):
            raise ValueError(f"Invalid Unicode indexer token at U+{codepoint:04X}")
        if token >= 0 and _scalar(codepoint):
            tokens[codepoint] = token

    data = bytearray(HEADER.size)
    count = 0
    for codepoint in range(SCALAR_LIMIT):
        if not _scalar(codepoint):
            continue
        char = chr(codepoint)
        flags = int(char.isspace()) | (int(char.isalnum() or char == "_") << 1)
        combining = unicodedata.combining(char)
        nfkd = unicodedata.normalize("NFKD", char)
        expansion = () if nfkd == char else tuple(map(ord, nfkd))
        token = tokens.get(codepoint, -1)
        if token < 0 and not (flags or combining or expansion):
            continue
        data.extend(RECORD.pack(codepoint, token, flags, combining, len(expansion)))
        if expansion:
            data.extend(struct.pack(f"<{len(expansion)}I", *expansion))
        count += 1
    HEADER.pack_into(data, 0, MAGIC, count)
    return bytes(data)
