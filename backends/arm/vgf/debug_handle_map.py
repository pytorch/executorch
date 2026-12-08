# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Map final graph SPIR-V result IDs in a VGF partition."""

import json
from collections import defaultdict

from executorch.backends.arm.common.source_handles import SOURCE_HANDLES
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
    handles = record[SOURCE_HANDLES]
    if not isinstance(handles, list) or any(
        type(h) is not int or h < 0 for h in handles
    ):
        raise ValueError("Invalid source Edge handles in VGF debug record")
    return tuple(handles)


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
            # Name (OpString) and zero or more *real operation result IDs*.
            handles = _source_handles(strings.get(args[5], ""))
            if not handles:
                continue
            for result_id in args[6:]:
                if not 0 < result_id < words[3]:
                    raise ValueError("Out-of-range SPIR-V result ID in DebugOperation")
                handles_by_id[result_id].update(handles)
    return {key: tuple(sorted(handles)) for key, handles in handles_by_id.items()}


def read_vgf_debug_handle_map(binary: bytes) -> dict[str, tuple[int, ...]]:
    """Keys are scoped by the caller's method and delegate instruction."""
    import vgfpy as vgf

    data = memoryview(binary)
    if len(data) < vgf.HeaderSize():
        raise ValueError("Truncated VGF header")
    header = vgf.CreateHeaderDecoder(data, vgf.HeaderSize(), len(data))
    if not header or not header.IsValid() or not header.CheckVersion():
        raise ValueError("Invalid or unsupported VGF header")

    def section(offset: int, size: int) -> memoryview:
        if size == 0 or offset + size > len(data):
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
        if module >= modules.size():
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
            mapping[f"vgf/segment/{segment}/spirv/{result_id}"] = handles
    return mapping
