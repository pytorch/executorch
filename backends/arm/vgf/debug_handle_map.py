# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Map graph result and compute entry-point IDs in a compiled VGF partition."""

import json
from collections import defaultdict

from executorch.backends.arm.common.source_handles import (
    decode_source_handles,
    SOURCE_HANDLES,
    SOURCE_VERSION,
    SOURCE_VERSION_KEY,
)
from executorch.backends.arm.common.spirv_debug import (
    instructions,
    literal,
    OP_STRING,
    shader_dispatch_mapping,
)

_OP_EXT_INST_IMPORT = 11
_OP_EXT_INST = 12
_GRAPH_DEBUG_SET = "NonSemantic.Graph.DebugInfo.1"
_DEBUG_OPERATION = 2


def _source_handles(label: str) -> tuple[int, ...]:
    if not label.startswith("{"):
        return ()
    try:
        record = json.loads(label)
    except json.JSONDecodeError:
        return ()  # DebugOperation permits arbitrary strings.
    if not isinstance(record, dict) or SOURCE_HANDLES not in record:
        return ()
    version = record.get(SOURCE_VERSION_KEY)
    if type(version) is not int or version != SOURCE_VERSION:
        return ()
    return decode_source_handles(record[SOURCE_HANDLES])


def _module_mapping(words: memoryview) -> dict[int, tuple[int, ...]]:
    """Use DebugOperation's Name and Instructions operands."""
    strings = {}
    debug_sets = set()
    handles_by_id: dict[int, set[int]] = defaultdict(set)
    for _, opcode, args in instructions(words):
        if opcode == _OP_EXT_INST_IMPORT and literal(args[1:]) == _GRAPH_DEBUG_SET:
            debug_sets.add(args[0])
        elif opcode == OP_STRING:
            strings[args[0]] = literal(args[1:])
        elif (
            opcode == _OP_EXT_INST
            and len(args) >= 6
            and args[2] in debug_sets
            and args[3] == _DEBUG_OPERATION
        ):
            # Args are result type, debug record ID, set, opcode, DebugGraph,
            # Name (OpString) and zero or more operation result IDs.
            handles = _source_handles(strings.get(args[5], ""))
            if not handles:
                continue
            for result_id in args[6:]:
                if not 0 < result_id < words[3]:
                    raise ValueError("Out-of-range SPIR-V result ID in DebugOperation")
                handles_by_id[result_id].update(handles)
    return {key: tuple(sorted(handles)) for key, handles in handles_by_id.items()}


def vgf_debug_key(segment: int, result_id: int) -> str:
    """Identify one compiled operation within a single delegate artifact."""
    return f"vgf/segment/{segment}/spirv/{result_id}"


def read_vgf_debug_handle_map(binary: bytes) -> dict[str, tuple[int, ...]]:
    """Map static identifiers to sorted tuples of source Edge handles.

    The zero-based model sequence index scopes SPIR-V IDs to a segment. The ID
    names a graph result or the compute entry-point function. Pair the key with
    the method and delegate instruction in the ETRecord.

    Raises ImportError for a missing SDK and ValueError for invalid records.
    Native decoder exceptions propagate to the optional export boundary.

    """
    import vgfpy as vgf

    data = memoryview(binary)
    if len(data) < vgf.HeaderSize():
        raise ValueError("Truncated VGF header")
    header = vgf.CreateHeaderDecoder(data, vgf.HeaderSize(), len(data))
    if not header or not header.IsValid() or not header.CheckVersion():
        raise ValueError("Invalid or unsupported VGF header")

    def section(offset: int, size: int) -> memoryview:
        if offset < 0 or size <= 0 or offset + size > len(data):
            raise ValueError("Invalid VGF table extent")
        return data[offset : offset + size]

    modules_data = section(header.GetModuleTableOffset(), header.GetModuleTableSize())
    sequence_data = section(
        header.GetModelSequenceTableOffset(), header.GetModelSequenceTableSize()
    )
    modules = vgf.CreateModuleTableDecoder(modules_data, len(modules_data))
    sequence = vgf.CreateModelSequenceTableDecoder(sequence_data, len(sequence_data))
    if not modules or not sequence:
        raise ValueError("Invalid VGF module or sequence table")

    mapping = {}
    module_maps = {}
    for segment in range(sequence.modelSequenceTableSize()):
        module = sequence.getSegmentModuleIndex(segment)
        if not 0 <= module < modules.size():
            raise ValueError("Invalid VGF segment module reference")
        if not modules.hasSPIRVCode(module):
            continue
        if module not in module_maps:
            words = modules.getSPIRVModuleCode(module)
            if modules.getModuleType(module) == vgf.ModuleType.Graph:
                module_maps[module] = _module_mapping(words)
            else:
                module_maps[module] = shader_dispatch_mapping(
                    words, modules.getModuleEntryPoint(module)
                )
        for result_id, handles in module_maps[module].items():
            mapping[vgf_debug_key(segment, result_id)] = handles
    return mapping
