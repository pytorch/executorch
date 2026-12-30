# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Read SPIR-V and tag compute entry points with Edge origins."""

import base64
import json
import struct
import sys
from collections.abc import Iterator

from executorch.backends.arm.common.source_handles import (
    decode_source_handles,
    SOURCE_HANDLES,
)

SPIRV_MAGIC = 0x07230203
OP_STRING = 7
OP_ENTRY_POINT = 15
OP_EXECUTION_MODE = 16
OP_EXECUTION_MODE_ID = 331
GL_COMPUTE = 5
_DISPATCH_PREFIX = "executorch.vgf.dispatch.v1:"


def instructions(words: memoryview) -> Iterator[tuple[int, int, memoryview]]:
    if len(words) < 5 or words[0] != SPIRV_MAGIC:
        raise ValueError("Invalid SPIR-V header")
    offset = 5
    while offset < len(words):
        count, opcode = divmod(words[offset], 1 << 16)
        end = offset + count
        if not count or end > len(words):
            raise ValueError("Invalid SPIR-V instruction length")
        if (opcode == OP_ENTRY_POINT and count < 4) or (
            opcode == OP_STRING and count < 3
        ):
            raise ValueError("Truncated SPIR-V entry point or string")
        yield end, opcode, words[offset + 1 : end]
        offset = end


def literal(words: memoryview) -> str:
    return words.tobytes().split(b"\x00", 1)[0].decode("utf-8")


def tag_shader_dispatch(attrs: list[int], handles: tuple[int, ...]) -> list[int]:
    """Store source handles in a debug-only OpString without changing shader
    code or bindings.
    """
    payload = json.loads(bytes(attrs))
    if not isinstance(payload, dict):
        raise ValueError("Expected a Vulkan custom shader object")
    if payload.get("shader_language") != "SPIR-V" or not payload.get("shader_code"):
        return attrs
    entry_point = payload.get("entry_point")
    if not isinstance(entry_point, str) or not entry_point:
        raise ValueError("Missing custom shader entry_point")
    if not isinstance(payload["shader_code"], str):
        raise ValueError("Expected base64-encoded shader_code")
    code = base64.b64decode(payload["shader_code"], validate=True)
    if sys.byteorder != "little" or len(code) % 4:
        raise ValueError("Shader tagging requires little-endian SPIR-V words")
    words = memoryview(code).cast("I")
    insert_at = None
    function_id = None
    for end, opcode, args in instructions(words):
        if opcode in (OP_ENTRY_POINT, OP_EXECUTION_MODE, OP_EXECUTION_MODE_ID):
            # Debug instructions follow entry points and execution modes.
            insert_at = end * 4
        if (
            opcode == OP_ENTRY_POINT
            and args[0] == GL_COMPUTE
            and literal(args[2:]) == entry_point
        ):
            function_id = args[1]
        if opcode == OP_STRING and literal(args[1:]).startswith(_DISPATCH_PREFIX):
            raise ValueError(
                "Custom shader already contains an ExecuTorch dispatch record"
            )
    if function_id is None or not 0 < function_id < words[3] or insert_at is None:
        raise ValueError("Custom shader has no matching compute entry point")
    record = {"function_id": function_id, SOURCE_HANDLES: handles}
    label = (
        _DISPATCH_PREFIX + json.dumps(record, separators=(",", ":"))
    ).encode() + b"\0"
    label += b"\0" * (-len(label) % 4)
    count = 2 + len(label) // 4
    if count > 0xFFFF or words[3] >= 0x3FFFFF:
        raise ValueError("Custom shader provenance exceeds SPIR-V encoding limits")
    instruction = struct.pack("<II", count << 16 | OP_STRING, words[3]) + label
    # Allocate the first unused ID (the old bound) for the new OpString.
    tagged = (
        code[:12]
        + struct.pack("<I", words[3] + 1)
        + code[16:insert_at]
        + instruction
        + code[insert_at:]
    )
    payload["shader_code"] = base64.b64encode(tagged).decode("ascii")
    return list(json.dumps(payload, separators=(",", ":")).encode())


def shader_dispatch_mapping(
    words: memoryview, entry_point: str
) -> dict[int, tuple[int, ...]]:
    function_id = None
    record = None
    for _, opcode, args in instructions(words):
        if (
            opcode == OP_ENTRY_POINT
            and args[0] == GL_COMPUTE
            and literal(args[2:]) == entry_point
        ):
            function_id = args[1]
        elif opcode == OP_STRING:
            name = literal(args[1:])
            if name.startswith(_DISPATCH_PREFIX):
                if record is not None:
                    raise ValueError("Ambiguous VGF dispatch provenance")
                record = json.loads(name[len(_DISPATCH_PREFIX) :])
                if (
                    not isinstance(record, dict)
                    or type(record.get("function_id")) is not int
                ):
                    raise ValueError("Invalid VGF dispatch record")
    if record is None:
        return {}
    if (
        function_id is None
        or not 0 < function_id < words[3]
        or record["function_id"] != function_id
    ):
        raise ValueError("VGF dispatch provenance references a different entry point")
    handles = decode_source_handles(record.get(SOURCE_HANDLES))
    return {function_id: handles} if handles else {}
