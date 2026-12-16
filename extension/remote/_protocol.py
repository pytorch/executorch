# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Shared framing for trusted little-endian Linux peers. No runtime imports."""

import hashlib
import json
import math
import struct
from dataclasses import asdict, dataclass
from typing import BinaryIO

VERSION = 1
CHUNK = 1 << 20
MAX_CONTROL = 1 << 20
MAX_TENSOR = 512 << 20
MAX_PAYLOAD = 1 << 30
MAX_MODEL = 64 << 30
FORMATS = {
    "float16": "e",
    "float32": "f",
    "float64": "d",
    "int8": "b",
    "int16": "h",
    "int32": "i",
    "int64": "q",
    "uint8": "B",
    "bool": "?",
}
SCALARS = {bool: "bool", int: "int", float: "double", type(None): "none"}
VALUE_KINDS = ("tensor", *SCALARS.values())
_CODECS = {
    k: struct.Struct("<" + fmt)
    for k, fmt in (("bool", "B"), ("int", "q"), ("double", "d"))
}
# Add a pair only after confirming a revision-specific incompatibility.
INCOMPATIBLE_REVISIONS: frozenset[frozenset[str]] = frozenset()


def negotiate(protocols, local, peer):
    if VERSION not in protocols:
        raise ValueError("No common protocol version")
    if frozenset((local, peer)) in INCOMPATIBLE_REVISIONS:
        raise ValueError("Incompatible ExecuTorch revisions")
    return VERSION


@dataclass(frozen=True)
class Limits:
    max_programs: int = 8
    max_staged_bytes: int = MAX_MODEL
    max_cache_bytes: int = MAX_MODEL
    max_tensor_bytes: int = MAX_TENSOR
    max_payload_bytes: int = MAX_PAYLOAD


@dataclass(frozen=True)
class Capabilities:
    """Features available on this connection, independently of any one PTE."""

    protocol: int
    revision: str | None
    runtime_version: str
    value_kinds: tuple[str, ...]
    dtypes: tuple[str, ...]
    limits: Limits
    threads: int
    pid: int
    idle_timeout: int | None = None


def transfer(src: BinaryIO, dst: BinaryIO | None, length: int) -> str:
    """Hash a bounded stream while optionally copying it."""
    digest = hashlib.sha256()
    while length:
        buf = src.read(min(length, CHUNK))
        if not buf:
            raise EOFError("Truncated transfer")
        digest.update(buf)
        if dst is not None:
            dst.write(buf)
        length -= len(buf)
    return digest.hexdigest()


@dataclass(frozen=True)
class TensorSpec:
    shape: tuple[int, ...]
    dtype: str

    def __post_init__(self):
        object.__setattr__(self, "shape", tuple(self.shape))
        if (
            len(self.shape) > 16
            or any(type(n) is not int or not 0 <= n <= 2**31 - 1 for n in self.shape)
            or math.prod(max(1, n) for n in self.shape) > 2**60
        ):
            raise ValueError("Invalid tensor shape")
        if self.dtype not in FORMATS:
            raise TypeError(f"Unsupported tensor dtype {self.dtype}")

    @property
    def nbytes(self):
        return math.prod(self.shape) * struct.calcsize(FORMATS[self.dtype])

    def check(self, limits):
        if self.nbytes > min(MAX_TENSOR, limits.max_tensor_bytes):
            raise ValueError("Tensor exceeds the transfer limit")


def value_nbytes(desc: TensorSpec | str, limits: Limits) -> int:
    """Check a concrete tensor or scalar descriptor without allocating its data."""
    if isinstance(desc, TensorSpec):
        desc.check(limits)
        return desc.nbytes
    return 0 if desc == "none" else _CODECS[desc].size


def check_payload_size(size: int, limits: Limits) -> None:
    if size > min(MAX_PAYLOAD, limits.max_payload_bytes):
        raise ValueError("Value payload exceeds the transfer limit")


@dataclass(frozen=True)
class TensorData:
    """A contiguous logical snapshot, owned by this call."""

    spec: TensorSpec
    data: memoryview | bytearray | bytes

    def __post_init__(self):
        if len(self.data) != self.spec.nbytes:
            raise ValueError("Tensor byte count does not match shape and dtype")

    def view(self):
        if self.spec.dtype == "float16" or not self.data:
            # memoryview.cast cannot express half floats or zero-size dimensions.
            import numpy as np

            return np.frombuffer(self.data, dtype=self.spec.dtype).reshape(
                self.spec.shape
            )
        return memoryview(self.data).cast(FORMATS[self.spec.dtype], self.spec.shape)


class ExecutionFailure(Exception):
    def __init__(self, outcome, error, slot=None):
        super().__init__(str(error))
        self.outcome = outcome
        self.error = error
        self.slot = slot


@dataclass
class Frame:
    chunks: list

    @property
    def length(self):
        return sum(map(len, self.chunks))


def value_header(fields, descriptors):
    """Use the same descriptor encoding at method load and on the wire."""
    slots = [
        {"kind": "tensor", **asdict(desc)}
        if isinstance(desc, TensorSpec)
        else {"kind": desc}
        for desc in descriptors
    ]
    header = json.dumps({**fields, "values": slots}, allow_nan=False).encode() + b"\n"
    if len(header) > MAX_CONTROL:
        raise ValueError("Value header exceeds the transfer limit")
    return header


def encode_values(fields, values, limits=Limits()):
    """One JSON line and ordered binary chunks, without joining tensor bytes."""
    descriptors, chunks = [], []
    for value in values:
        if isinstance(value, TensorData):
            value.spec.check(limits)
            descriptors.append(value.spec)
            chunks.append(value.data)
        else:
            kind = SCALARS[type(value)]
            descriptors.append(kind)
            if value is not None:
                chunks.append(_CODECS[kind].pack(value))
    check_payload_size(sum(map(len, chunks)), limits)
    return Frame([value_header(fields, descriptors), *chunks])


def _descriptor(slot, limits):
    desc = slot.pop("kind")
    if desc == "tensor":
        desc = TensorSpec(**slot)
    elif slot or desc not in SCALARS.values():
        raise ValueError("Invalid scalar descriptor")
    return desc, value_nbytes(desc, limits)


def _read_value(src, desc, size):
    if isinstance(desc, TensorSpec):
        data = bytearray(size)
        remaining = memoryview(data)
        while remaining:
            n = src.readinto(remaining[:CHUNK])
            if not n:
                raise EOFError("Truncated tensor")
            remaining = remaining[n:]
        return TensorData(desc, data)
    if desc == "none":
        return None
    (value,) = _CODECS[desc].unpack(src.read(size))
    if desc == "bool":
        if value not in (0, 1):
            raise ValueError("Invalid boolean byte")
        return bool(value)
    return value


def read_values(src, length, limits=Limits()):
    """Validate all sizes before allocating any input or output tensor."""
    header = src.readline(min(length, MAX_CONTROL + 1))
    if len(header) > MAX_CONTROL or not header.endswith(b"\n"):
        raise ValueError("Invalid value header")
    fields = json.loads(header)
    if not isinstance(fields, dict) or not isinstance(fields.get("values"), list):
        raise ValueError("Expected a list of value descriptors")
    descriptors = [_descriptor(slot, limits) for slot in fields.pop("values")]
    size = sum(n for _, n in descriptors)
    check_payload_size(size, limits)
    if length != len(header) + size:
        raise ValueError("Invalid value payload length")
    return fields, [_read_value(src, desc, n) for desc, n in descriptors]
