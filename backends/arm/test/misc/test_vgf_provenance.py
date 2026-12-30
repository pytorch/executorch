# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import base64
import json
from array import array
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import tosa_serializer as ts
from executorch.backends.arm.common.arm_compile_spec import ArmCompileSpec
from executorch.backends.arm.common.source_handles import (
    annotate_partition,
    SOURCE_HANDLES,
    SOURCE_VERSION_KEY,
)
from executorch.backends.arm.common.spirv_debug import (
    instructions,
    OP_ENTRY_POINT,
    shader_dispatch_mapping,
    tag_shader_dispatch,
)
from executorch.backends.arm.debug.schema import DebugHook
from executorch.backends.arm.operators.node_visitor import NodeVisitor
from executorch.backends.arm.operators.op_tosa_custom import CustomVisitor
from executorch.backends.arm.test import common
from executorch.backends.arm.vgf import VgfCompileSpec, VgfPartitioner
from executorch.backends.arm.vgf.debug_handle_map import (
    _module_mapping,
    _source_handles,
    vgf_debug_key,
)
from executorch.backends.arm.vgf.shaders.grid_sampler import (
    build_grid_sampler_2d_payload,
    decode_payload,
    encode_payload,
)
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
    assert vgf_debug_key(1, 23) == "vgf/segment/1/spirv/23"
    # These are graph debug records, independent of their ordering relative
    # to each other. Debug record IDs (40/41/42) are not operation IDs (7/9).
    words = [0x07230203, 0x10000, 0, 64, 0]
    words += _instruction(11, 2, *_string_words("NonSemantic.Graph.DebugInfo.1"))
    words += _instruction(
        7,
        3,
        *_string_words(json.dumps({SOURCE_VERSION_KEY: 1, SOURCE_HANDLES: [1, 6]})),
    )
    words += _instruction(
        7, 4, *_string_words(json.dumps({SOURCE_VERSION_KEY: 1, SOURCE_HANDLES: [12]}))
    )
    words += _instruction(7, 5, *_string_words("aten.add.Tensor"))
    words += _instruction(12, 1, 40, 2, 2, 8, 3, 7, 9)
    words += _instruction(12, 1, 41, 2, 2, 8, 4, 7)
    words += _instruction(12, 1, 42, 2, 2, 8, 5, 11)
    assert _module_mapping(memoryview(array("I", words))) == {7: (1, 6, 12), 9: (1, 6)}


@pytest.mark.parametrize("invalid", [0, -1, True, None, "7"])
def test_reject_unset_or_invalid_handles(invalid):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["debug_handle"] = 8
    op = graph.call_function(torch.abs, (x,))
    op.meta["debug_handle"] = invalid
    graph.output(op)
    assert not annotate_partition(torch.fx.GraphModule({}, graph))
    assert all(SOURCE_HANDLES not in node.meta for node in graph.nodes)
    with pytest.raises(ValueError, match="Invalid source Edge handles"):
        _source_handles(json.dumps({SOURCE_VERSION_KEY: 1, SOURCE_HANDLES: [invalid]}))


def test_tosa_location_preserves_debug_schema_and_versioned_handles():
    hook = DebugHook(ArmCompileSpec.DebugMode.TOSA)
    visitor = NodeVisitor(VgfCompileSpec().tosa_spec, debug_hook=hook)
    graph = torch.fx.Graph()
    op = graph.call_function(torch.abs, (graph.placeholder("x"),))
    op.meta[SOURCE_HANDLES] = (4, 8)
    serializer = mock.Mock()
    visitor._serialize_operator(op, serializer, ts.Op.ABS, ["x"], ["y"])
    location = serializer.addOperator.call_args.kwargs["location"]
    metadata = json.loads(location)
    assert metadata["aten_info"]["node_name"] == op.name
    assert metadata["event_id"] == 0
    assert _source_handles(location) == (4, 8)
    metadata[SOURCE_VERSION_KEY] = 2
    assert _source_handles(json.dumps(metadata)) == ()
    assert _source_handles(location[:-1]) == ()


def test_shader_record_round_trip():
    payload = build_grid_sampler_2d_payload(0, 0, False, output_shape=(1, 4, 8, 8))
    original = memoryview(base64.b64decode(payload["shader_code"])).cast("I")
    (entry_id,) = [
        args[1]
        for _, opcode, args in instructions(original)
        if opcode == OP_ENTRY_POINT
    ]
    tagged = tag_shader_dispatch(encode_payload(payload), (7, 3, 7))
    code = decode_payload(tagged)["shader_code"]
    words = memoryview(base64.b64decode(code)).cast("I")
    assert words[3] == original[3] + 1
    assert len(list(instructions(words))) == len(list(instructions(original))) + 1
    assert shader_dispatch_mapping(words, payload["entry_point"]) == {entry_id: (3, 7)}
    with pytest.raises(ValueError, match="already contains"):
        tag_shader_dispatch(tagged, (9,))
    with pytest.raises(ValueError, match="different entry point"):
        shader_dispatch_mapping(words, "renamed")


@pytest.mark.parametrize(
    "shader",
    [
        {"shader_code": "AAAA"},
        {"shader_code": "bad!", "entry_point": "main"},
        {"shader_code": "AAAA", "entry_point": "main"},
    ],
)
def test_shader_tag_failure_preserves_original_attributes(shader, caplog):
    attrs = encode_payload({"shader_language": "SPIR-V", **shader})
    graph = torch.fx.Graph()
    node = graph.call_function(
        ops.backend.tosa.CUSTOM.default,
        ([],),
        {
            "operator_name": "example",
            "domain_name": "com.arm.VulkanCustomShader",
            "implementation_attrs": attrs,
        },
    )
    node.meta[SOURCE_HANDLES] = (3,)
    visitor = CustomVisitor(VgfCompileSpec().tosa_spec)
    with mock.patch.object(ts, "TosaSerializerAttribute") as factory:
        visitor.define_node(
            node,
            mock.Mock(),
            [SimpleNamespace(special=[])],
            SimpleNamespace(name="out"),
        )
    call = factory.return_value.CustomAttribute.call_args
    assert call.kwargs["implementation_attrs"] == attrs
    assert "Keeping untagged shader" in caplog.text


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
    vgf = pytest.importorskip("vgfpy")

    buf = memoryview(binary)
    header = vgf.CreateHeaderDecoder(buf, vgf.HeaderSize(), len(buf))
    offset, size = header.GetModuleTableOffset(), header.GetModuleTableSize()
    modules = vgf.CreateModuleTableDecoder(buf[offset : offset + size], size)
    assert modules.size() == 1
    return _graph_ops(modules.getSPIRVModuleCode(0), 0, only_opcodes)


def _graph_ops(words, segment, only_opcodes):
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
            by_opcode[args[3]] = vgf_debug_key(segment, args[1])
    return by_opcode


@common.SkipIfNoModelConverter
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
        unknown = compiled.keys() - targets.keys()
        assert not unknown, f"Unknown TOSA opcodes: {unknown}"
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
        if enabled:
            mapped = set().union(*p.delegate_debug_map.values())
            assert mapped == set(p.source_debug_handles)


@common.SkipIfNoModelConverter
def test_grid_sampler_dispatch_provenance(tmp_path):
    vgf = pytest.importorskip("vgfpy")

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
    abs_nodes = list(
        module.original_module.graph.find_nodes(
            op="call_function", target=ops.edge.aten.abs.default
        )
    )
    assert len(abs_nodes) == 2
    expected = {vgf_debug_key(1, entry_id): (sampler.meta["debug_handle"],)}
    for segment, node in zip((0, 2), abs_nodes, strict=True):
        words = modules.getSPIRVModuleCode(sequence.getSegmentModuleIndex(segment))
        abs_key = _graph_ops(words, segment, {31})[31]
        expected[abs_key] = (node.meta["debug_handle"],)
    assert partition.delegate_debug_map == expected


@common.SkipIfNoModelConverter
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


@pytest.mark.parametrize("use_loop", [False, True])
def test_annotate_partition_control_flow(use_loop: bool) -> None:
    class ControlFlow(torch.nn.Module):
        def forward(self, x):
            if use_loop:
                return torch.while_loop(lambda t: t < 3, lambda t: (t + 1,), (x,))[0]
            return torch.cond(x > 0, lambda t: t + 1, lambda t: t - 1, (x,))

    module = torch.export.export(ControlFlow(), (torch.tensor(1),)).graph_module
    # Only nested operations have handles. Either body must enable decoding.
    branches = [
        child for child in module.children() if isinstance(child, torch.fx.GraphModule)
    ]
    assert len(branches) == 2
    for handle, branch in enumerate(branches, 7):
        for node in branch.graph.nodes:
            if node.op == "call_function":
                node.meta["debug_handle"] = handle
    assert annotate_partition(module)
    for handle, branch in enumerate(branches, 7):
        origins = [
            node.meta[SOURCE_HANDLES]
            for node in branch.graph.nodes
            if node.op == "call_function"
        ]
        assert origins and all(value == (handle,) for value in origins)
