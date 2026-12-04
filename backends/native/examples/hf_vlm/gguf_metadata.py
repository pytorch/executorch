# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Read and validate GGUF checkpoint metadata for vision-language models."""

from __future__ import annotations

from math import isclose

import gguf

MetadataValue = bool | int | float | list[int] | list[float] | frozenset[int] | None


def metadata_value(reader: gguf.GGUFReader, name: str) -> object | None:
    field = reader.get_field(name)
    return None if field is None else field.contents()


def check_field(reader: gguf.GGUFReader, path: str, name: str, expected: str) -> None:
    actual = metadata_value(reader, name)
    if actual != expected:
        raise ValueError(f"{path}: {name} must be {expected!r}, got {actual!r}")


def _metadata_matches(actual: object, expected: MetadataValue) -> bool:
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(_metadata_matches(a, b) for a, b in zip(actual, expected))
        )
    if isinstance(expected, frozenset):
        return type(actual) is int and actual in expected
    if isinstance(expected, float):
        return (
            isinstance(actual, (int, float))
            and not isinstance(actual, bool)
            and isclose(actual, expected, rel_tol=1e-7)
        )
    return type(actual) is type(expected) and actual == expected


def check_config_fields(
    reader: gguf.GGUFReader, path: str, expected: dict[str, MetadataValue]
) -> None:
    """Compare fields for which both the checkpoint and the config supply a value."""
    for name, value in expected.items():
        actual = metadata_value(reader, name)
        if (
            value is not None
            and actual is not None
            and not _metadata_matches(actual, value)
        ):
            raise ValueError(
                f"{path}: {name} is {actual!r}, expected {value!r} from Hugging Face"
            )
