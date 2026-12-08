# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
from array import array

import pytest
import torch
from executorch.backends.arm.common.source_handles import SOURCE_HANDLES
from executorch.backends.arm.vgf import VgfCompileSpec, VgfPartitioner
from executorch.backends.arm.vgf.debug_handle_map import _module_mapping
from executorch.backends.arm.vgf.model_converter import find_model_converter_binary
from executorch.devtools.etrecord import (
    get_delegate_partition_provenance,
    parse_etrecord,
)
from executorch.exir import to_edge_transform_and_lower
from executorch.exir.dialects._ops import ops
from executorch.exir.lowered_backend_module import LoweredBackendModule
from torch.fx.passes.operator_support import OperatorSupportBase


def _string_words(value):
    data = value.encode("utf-8") + b"\0"
    return list(memoryview(data.ljust((len(data) + 3) & ~3, b"\0")).cast("I"))


def _instruction(opcode, *operands):
    return [(1 + len(operands)) << 16 | opcode, *operands]


def test_debug_operation_maps_instruction_operands():
    # These are graph debug records, independent of their ordering relative
    # to each other. Debug record IDs (40/41/42) are not operation IDs (7/9).
    words = [0x07230203, 0x10000, 0, 64, 0]
    words += _instruction(11, 2, *_string_words("NonSemantic.Graph.DebugInfo.1"))
    words += _instruction(7, 3, *_string_words(json.dumps({SOURCE_HANDLES: [0, 6]})))
    words += _instruction(7, 4, *_string_words(json.dumps({SOURCE_HANDLES: [12]})))
    words += _instruction(7, 5, *_string_words("aten.add.Tensor"))
    words += _instruction(12, 1, 40, 2, 2, 8, 3, 7, 9)
    words += _instruction(12, 1, 41, 2, 2, 8, 4, 7)
    words += _instruction(12, 1, 42, 2, 2, 8, 5, 11)
    assert _module_mapping(memoryview(array("I", words))) == {7: (0, 6, 12), 9: (0, 6)}


class _KeepSinPortable(OperatorSupportBase):
    def is_node_supported(self, submodules, node):
        return node.target != ops.edge.aten.sin.default


class _SplitModel(torch.nn.Module):
    def __init__(self, repeat):
        super().__init__()
        self.repeat = repeat

    def forward(self, x, y):
        a = torch.abs(x + y)
        if not self.repeat:
            a = torch.clamp(torch.clamp(a, 0.25, 3.0), 0.5, 2.0)
        b = torch.sin(a) + y
        return torch.abs(b) if self.repeat else torch.nn.functional.silu(b)


def _compiled_ops(binary, *, only_opcodes=None):
    # Derive the oracle from actual TOSA instructions in the final module,
    # independently of the DebugOperation records used by the implementation.
    import vgfpy as vgf

    buf = memoryview(binary)
    header = vgf.CreateHeaderDecoder(buf, vgf.HeaderSize(), len(buf))
    offset, size = header.GetModuleTableOffset(), header.GetModuleTableSize()
    modules = vgf.CreateModuleTableDecoder(buf[offset : offset + size], size)
    assert modules.size() == 1
    words = modules.getSPIRVModuleCode(0)
    tosa_set = None
    by_opcode = {}
    pos = 5
    while pos < len(words):
        count, opcode = divmod(words[pos], 1 << 16)
        assert count and pos + count <= len(words)
        args = words[pos + 1 : pos + count]
        pos += count
        if opcode == 11 and args[1:].tobytes().startswith(b"TOSA."):
            tosa_set = args[0]
        elif opcode == 12 and args[2] == tosa_set:
            if only_opcodes is not None and args[3] not in only_opcodes:
                continue
            # Each requested opcode must identify a unique compiled operation.
            assert args[3] not in by_opcode
            by_opcode[args[3]] = f"vgf/segment/0/spirv/{args[1]}"
    return by_opcode


@pytest.mark.skipif(
    not find_model_converter_binary(), reason="needs ML SDK Model Converter"
)
@pytest.mark.parametrize("repeat,enabled", [(False, True), (True, True), (True, False)])
def test_etrecord_compiled_operation_map(tmp_path, repeat, enabled):
    edge = to_edge_transform_and_lower(
        torch.export.export(
            _SplitModel(repeat), (torch.randn(2, 3), torch.randn(2, 3))
        ),
        partitioner=[
            VgfPartitioner(
                VgfCompileSpec(emit_debug_info=enabled),
                additional_checks=[_KeepSinPortable()],
            )
        ],
        generate_etrecord=True,
    )
    expected = {}
    for module in edge.exported_program().graph_module.modules():
        if not isinstance(module, LoweredBackendModule):
            continue
        source = {}
        for node in module.original_module.graph.nodes:
            if node.op == "call_function":
                source.setdefault(node.target, set()).add(node.meta["debug_handle"])
        handles = frozenset().union(*source.values())
        compiled = _compiled_ops(module.processed_bytes)
        # Opcodes in the TOSA.001000.1 extended instruction set.
        targets = {
            14: ops.edge.aten.add.Tensor,
            31: ops.edge.aten.abs.default,
            10: ops.edge.aten.clamp.default,
            12: ops.edge.aten.sigmoid.default,
            27: ops.edge.aten.mul.Tensor,
        }
        expected[handles] = {
            key: tuple(sorted(source[targets[opcode]]))
            for opcode, key in compiled.items()
        }
    assert len(expected) == 2
    if repeat:
        first, second = expected.values()
        assert first.keys() & second.keys()  # Local SPIR-V IDs really collide.
    else:
        assert any(
            len(handles) == 2
            for result in expected.values()
            for handles in result.values()
        )
        assert any(
            len(set(result.values())) < len(result) for result in expected.values()
        )

    record = edge.to_executorch().get_etrecord()
    path = tmp_path / "model.etrecord"
    record.save(str(path))
    partitions = get_delegate_partition_provenance(parse_etrecord(str(path)))["forward"]
    assert len(partitions) == 2
    assert len({p.instruction_id for p in partitions}) == 2
    for p in partitions:
        assert p.backend_id == "VgfBackend"
        oracle = expected[frozenset(p.source_debug_handles)]
        assert p.delegate_debug_map == (oracle if enabled else {})


@pytest.mark.skipif(
    not find_model_converter_binary(), reason="needs ML SDK Model Converter"
)
def test_grid_sampler_dispatch_provenance(tmp_path):
    import vgfpy as vgf

    class Mixed(torch.nn.Module):
        def forward(self, x, grid):
            sampled = torch.nn.functional.grid_sample(
                torch.abs(x), grid, align_corners=False
            )
            return sampled.abs()

    edge = to_edge_transform_and_lower(
        torch.export.export(
            Mixed(), (torch.randn(1, 4, 8, 8), torch.randn(1, 8, 8, 2))
        ),
        partitioner=[VgfPartitioner(VgfCompileSpec(emit_debug_info=True))],
        generate_etrecord=True,
    )
    (module,) = [
        m
        for m in edge.exported_program().graph_module.modules()
        if isinstance(m, LoweredBackendModule)
    ]
    (sampler,) = [
        n
        for n in module.original_module.graph.nodes
        if n.target == ops.edge.aten.grid_sampler_2d.default
    ]
    data = memoryview(module.processed_bytes)
    header = vgf.CreateHeaderDecoder(data, vgf.HeaderSize(), len(data))
    offset, size = (
        header.GetModelSequenceTableOffset(),
        header.GetModelSequenceTableSize(),
    )
    sequence = vgf.CreateModelSequenceTableDecoder(data[offset : offset + size], size)
    kinds = [
        sequence.getSegmentType(i) for i in range(sequence.modelSequenceTableSize())
    ]
    assert kinds == [vgf.ModuleType.Graph, vgf.ModuleType.Compute, vgf.ModuleType.Graph]
    offset, size = header.GetModuleTableOffset(), header.GetModuleTableSize()
    modules = vgf.CreateModuleTableDecoder(data[offset : offset + size], size)
    words = modules.getSPIRVModuleCode(sequence.getSegmentModuleIndex(1))
    entry_ids = []
    pos = 5
    while pos < len(words):
        count, opcode = divmod(words[pos], 1 << 16)
        assert count and pos + count <= len(words)
        if opcode == 15 and words[pos + 1] == 5:  # OpEntryPoint GLCompute
            entry_ids.append(words[pos + 2])
        pos += count
    (entry_id,) = entry_ids
    path = tmp_path / "mixed.etrecord"
    edge.to_executorch().get_etrecord().save(str(path))
    (partition,) = get_delegate_partition_provenance(parse_etrecord(str(path)))[
        "forward"
    ]
    compute = {
        k: v
        for k, v in partition.delegate_debug_map.items()
        if k.startswith("vgf/segment/1/")
    }
    assert compute == {
        f"vgf/segment/1/spirv/{entry_id}": (sampler.meta["debug_handle"],)
    }


@pytest.mark.skipif(
    not find_model_converter_binary(), reason="needs ML SDK Model Converter"
)
def test_etrecord_conv_mul_source_handles(tmp_path):
    class ConvTimesConstant(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 4, 3, padding=1)

        def forward(self, x):
            return self.conv(x) * 0.25

    edge = to_edge_transform_and_lower(
        torch.export.export(ConvTimesConstant().eval(), (torch.randn(1, 3, 8, 8),)),
        partitioner=[VgfPartitioner(VgfCompileSpec(emit_debug_info=True))],
        generate_etrecord=True,
    )
    (module,) = [
        m
        for m in edge.exported_program().graph_module.modules()
        if isinstance(m, LoweredBackendModule)
    ]
    # Read the two original Edge handles independently of the compiled debug map.
    graph = module.original_module.graph
    (conv,) = graph.find_nodes(
        op="call_function", target=ops.edge.aten.convolution.default
    )
    mul_ops = (ops.edge.aten.mul.Tensor, ops.edge.aten.mul.Scalar)
    (mul,) = [n for n in graph.nodes if n.target in mul_ops]
    assert conv in mul.all_input_nodes
    expected = tuple(sorted((conv.meta["debug_handle"], mul.meta["debug_handle"])))
    assert expected[0] != expected[1]

    # TOSA.001000.1 opcodes. Layout conversions may repeat in this partition.
    conv2d, multiply = 2, 27
    compiled = _compiled_ops(module.processed_bytes, only_opcodes={conv2d, multiply})
    assert set(compiled) == {conv2d}

    path = tmp_path / "conv_mul.etrecord"
    edge.to_executorch().get_etrecord().save(str(path))
    (partition,) = get_delegate_partition_provenance(parse_etrecord(str(path)))[
        "forward"
    ]
    assert partition.backend_id == "VgfBackend"
    assert partition.delegate_debug_map[compiled[conv2d]] == expected
