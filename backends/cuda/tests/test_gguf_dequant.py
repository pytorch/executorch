# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import struct

import pytest
import torch
from torch import nn

_FORMATS = ("q4_1", "q8_0")
_HAS_CUDA = torch.cuda.is_available() and torch.version.hip is None
requires_cuda = pytest.mark.skipif(not _HAS_CUDA, reason="NVIDIA CUDA required")


@pytest.fixture(autouse=True)
def _dependencies():
    pytest.importorskip("triton")
    pytest.importorskip("torchao")
    pytest.importorskip("gguf")


def _packed(ggml_type, rows=5, blocks=3):
    # Include zero, negative and subnormal scales. Each block has a different
    # byte stream; in Q4_1, the two nibble halves deliberately disagree.
    scales = (0.0, -0.375, 2.0**-24, 0.013, 0.25)
    mins = (-1.25, 0.125, 2.0**-24, -0.81, 0.0)
    data = []
    for b in range(rows * blocks):
        d = scales[b % len(scales)]
        if ggml_type == "q4_1":
            data.extend(struct.pack("<ee", d, mins[b % len(mins)]))
            data.extend(((j + b) % 16) | (((15 - j + b) % 16) << 4) for j in range(16))
        else:
            data.extend(struct.pack("<e", d))
            # Both signed extrema, -1 and zero, plus block-dependent values.
            data.extend((0x80, 0x7F, 0xFF, 0x00))
            data.extend((j * 37 + b * 5) % 256 for j in range(28))
    return torch.tensor(data, dtype=torch.uint8).reshape(rows, -1)


def _linear(raw, ggml_type, *, bias=False):
    from executorch.extension.llm.export.gguf import ExportableGGUFTensor

    w = ExportableGGUFTensor.from_raw(raw, ggml_type)
    module = nn.Linear(w.shape[1], w.shape[0], bias=bias, dtype=w.dtype).eval()
    module.weight = nn.Parameter(w, requires_grad=False)
    if bias:
        module.bias = nn.Parameter(
            torch.arange(w.shape[0], dtype=w.dtype) / 8, requires_grad=False
        )
    return module


@pytest.mark.skipif(torch.version.hip is not None, reason="NVIDIA CUDA routing")
@pytest.mark.parametrize("ggml_type", _FORMATS)
def test_export_replaces_only_dequantization(ggml_type):
    from executorch.backends.cuda.triton.replacement_pass import (
        ReplaceEdgeOpWithTritonOpPass,
    )
    from executorch.exir import to_edge
    from torch._subclasses.fake_tensor import FakeTensorMode

    raw = _packed(ggml_type)
    x = torch.ones(2, 3, 96, dtype=torch.bfloat16)
    ep = torch.export.export(_linear(raw, ggml_type), (x,)).run_decompositions({})
    packed = [t for t in ep.state_dict.values() if t.dtype == torch.uint8]
    assert len(packed) == 1
    torch.testing.assert_close(packed[0], raw, atol=0, rtol=0)

    edge = to_edge(ep)
    graph_module = edge.exported_program().graph_module
    (dequant,) = [
        n
        for n in graph_module.graph.nodes
        if n.op == "call_function" and n.target.name() == "torchao::dequantize_gguf"
    ]
    assert not ReplaceEdgeOpWithTritonOpPass()(graph_module).modified

    # The real backend moves the exported program to CUDA before replacing ops.
    weight = dequant.args[0]
    with FakeTensorMode():
        weight.meta["val"] = torch.empty(raw.shape, dtype=raw.dtype, device="cuda")
    users = tuple(dequant.users)
    assert ReplaceEdgeOpWithTritonOpPass()(graph_module).modified
    (replacement,) = [
        n
        for n in graph_module.graph.nodes
        if n.target is torch.ops.triton.dequantize_gguf.default
    ]
    assert replacement.args == (weight, ggml_type)
    assert tuple(replacement.users) == users
    graph_module.graph.lint()


@pytest.mark.parametrize(
    "ggml_type,dtype", [("q4_0", torch.bfloat16), ("q4_1", torch.float32)]
)
def test_other_types_and_dtypes_unchanged(ggml_type, dtype):
    from executorch.backends.cuda.triton.replacement_pass import (
        ReplaceEdgeOpWithTritonOpPass,
    )
    from executorch.extension.llm.export.gguf import dequantize_gguf
    from torch._subclasses.fake_tensor import FakeTensorMode

    class Linear(nn.Module):
        def forward(self, x, raw):
            return nn.functional.linear(x, dequantize_gguf(raw, ggml_type, dtype))

    block_bytes = 18 if ggml_type == "q4_0" else 20
    with FakeTensorMode():
        raw = torch.empty(2, block_bytes, dtype=torch.uint8, device="cuda")
        x = torch.empty(2, 32, dtype=dtype, device="cuda")
        ep = torch.export.export(Linear(), (x, raw))
    assert not ReplaceEdgeOpWithTritonOpPass()(ep.graph_module).modified
    assert any(
        n.target is torch.ops.torchao.dequantize_gguf.default for n in ep.graph.nodes
    )


@pytest.mark.skipif(torch.version.hip is not None, reason="NVIDIA CUDA routing")
@pytest.mark.parametrize(
    "use, rows, replaced",
    [
        ("linear", 4096, True),  # exactly 64 MiB of dense BF16
        ("linear", 4097, False),
        ("embedding", 5, False),
        ("mixed", 5, False),
        ("standalone", 5, False),
        ("mm_lhs", 5, False),
        ("mm_rhs", 5, True),
    ],
)
def test_edge_gguf_weight_consumers_and_budget(use, rows, replaced):
    from executorch.backends.cuda.triton.replacement_pass import (
        ReplaceEdgeOpWithTritonOpPass,
    )
    from executorch.exir.dialects._ops import ops
    from executorch.extension.llm.export import gguf  # noqa: F401 - registers the op
    from torch._subclasses.fake_tensor import FakeTensorMode

    graph = torch.fx.Graph()
    raw = graph.placeholder("raw")
    x = graph.placeholder("x")
    original = ops.edge.torchao.dequantize_gguf.default
    # Exercise Edge kwargs and the schema's implicit BF16 dtype.
    dequant = graph.call_function(original, kwargs={"weight": raw, "ggml_type": "q4_1"})
    aten = ops.edge.aten
    with FakeTensorMode():
        raw.meta["val"] = torch.empty(rows, 5120, dtype=torch.uint8, device="cuda")
        dequant.meta["val"] = torch.empty(
            rows, 8192, dtype=torch.bfloat16, device="cuda"
        )
    if use in {"linear", "mixed"}:
        linear = graph.call_function(
            aten.linear.default, kwargs={"input": x, "weight": dequant}
        )
    if use in {"embedding", "mixed"}:
        embedding = graph.call_function(aten.embedding.default, (dequant, x))
    if use in {"mm_lhs", "mm_rhs"}:
        transpose = graph.call_function(aten.transpose_copy.int, (dequant, 0, 1))
        args = (transpose, x) if use == "mm_lhs" else (x, transpose)
        outputs = graph.call_function(aten.mm.default, args)
    elif use == "mixed":
        outputs = (linear, embedding)
    elif use == "linear":
        outputs = linear
    elif use == "embedding":
        outputs = embedding
    else:
        outputs = dequant
    graph.output(outputs)
    gm = torch.fx.GraphModule(nn.Module(), graph)
    assert ReplaceEdgeOpWithTritonOpPass()(gm).modified == replaced
    assert any(n.target is original for n in gm.graph.nodes) == (not replaced)
    gm.graph.lint()


@requires_cuda
@pytest.mark.parametrize("ggml_type", _FORMATS)
@pytest.mark.parametrize("raw_shape", [(1, 1), (5, 3), (2, 5, 3)])
def test_cuda_decode_matches_gguf(ggml_type, raw_shape):
    from executorch.backends.cuda.triton.kernels.gguf_affine32_linear import (
        dequantize_gguf,
    )
    from executorch.extension.llm.export.gguf import ExportableGGUFTensor

    rows, blocks = raw_shape[-2:]
    raw = _packed(
        ggml_type, rows * (raw_shape[0] if len(raw_shape) == 3 else 1), blocks
    )
    raw = raw.reshape(*raw_shape[:-1], -1)
    expected = ExportableGGUFTensor.from_raw(raw, ggml_type).dequantize()
    actual = dequantize_gguf(raw.cuda(), ggml_type)
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@requires_cuda
@pytest.mark.parametrize(
    "ggml_type, dynamic_bias",
    [("q4_1", False), ("q8_0", False), ("q4_1", True)],
    ids=["q4_1", "q8_0", "q4_1_dynamic_bias"],
)
def test_cuda_linear_pte_ptd_roundtrip(ggml_type, dynamic_bias, tmp_path):
    from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
    from executorch.backends.cuda.cuda_weight_collector import decode_cuda_aoti_metadata
    from executorch.backends.cuda.tests.routing_test_utils import (
        static_routing_compile_specs,
    )
    from executorch.exir import to_edge_transform_and_lower
    from executorch.exir._serialize._program import deserialize_pte_binary
    from executorch.exir.scalar_type import ScalarType
    from executorch.runtime import Runtime

    raw = _packed(ggml_type)
    model = _linear(raw, ggml_type, bias=dynamic_bias)
    # Basis vectors exercise both nibble halves and every block without a
    # tolerance for differing linear reduction orders.
    x = torch.eye(96, dtype=torch.bfloat16).reshape(3, 32, 96)
    dynamic_shapes = (
        ({0: torch.export.Dim("activation_rows", min=1, max=4)},)
        if dynamic_bias
        else None
    )
    ep = torch.export.export(model, (x,), dynamic_shapes=dynamic_shapes)
    program = to_edge_transform_and_lower(
        ep,
        partitioner=[CudaPartitioner(static_routing_compile_specs())],
    ).to_executorch()
    pte_path = tmp_path / "model.pte"
    with pte_path.open("wb") as f:
        program.write_to_file(f)
    program.write_tensor_data_to_file(str(tmp_path))
    (ptd_path,) = tmp_path.glob("*.ptd")
    pte = deserialize_pte_binary(pte_path.read_bytes()).program
    (delegate,) = pte.execution_plan[0].delegates
    entries = decode_cuda_aoti_metadata(
        bytes(pte.backend_delegate_data[delegate.processed.index].data)
    ).entries
    if not dynamic_bias:
        assert len(entries) == 1
    (weight,) = [entry for entry in entries if entry.dtype == ScalarType.BYTE]
    # The weight in the delegate is the unmodified packed storage, not a
    # dense weight materialized by compile-time folding.
    assert weight.sizes == tuple(raw.shape)
    assert weight.strides == raw.stride()
    assert weight.storage_nbytes == raw.nbytes
    assert raw.numpy().tobytes() in ptd_path.read_bytes()
    method = (
        Runtime.get().load_program(pte_path, data_path=ptd_path).load_method("forward")
    )
    for inputs in (x, x[:2]) if dynamic_bias else (x,):
        (actual,) = method.execute([inputs])
        torch.testing.assert_close(actual, model(inputs), atol=0, rtol=0)
