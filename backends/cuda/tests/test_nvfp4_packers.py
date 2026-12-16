# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import executorch.backends.cuda.quantize_op_dispatch  # noqa: F401
import pytest
import torch
import torch.nn.functional as F
from executorch.backends.cuda.nvfp4_tensor import CudaNVFP4Tensor
from executorch.backends.cuda.tests.nvfp4_gemma_test_utils import GemmaPacked
from executorch.backends.cuda.tests.nvfp4_test_utils import portable_weight
from executorch.examples.models.gemma4_31b.cuda_packers import (
    convert_quantized_tensors_for_cuda,
    pack_embedding_for_cuda,
    pack_linear_for_cuda,
)
from executorch.extension.llm.export.nvfp4 import ExportableNVFP4Tensor


@pytest.mark.parametrize("kind", ["linear", "embedding"])
@pytest.mark.parametrize("parameter", [False, True])
def test_prepacked_nvfp4_replaces_meta_weight_without_repacking(kind, parameter):
    n, k = 7, 32
    q = torch.arange(n * (k // 2), dtype=torch.uint8).reshape(n, k // 2)
    s = torch.full((n, k // 16), 56, dtype=torch.uint8)
    packed = CudaNVFP4Tensor(q, s, torch.tensor([0.25]))
    source = torch.nn.Parameter(packed, requires_grad=False) if parameter else packed
    if kind == "linear":
        module = torch.nn.Linear(k, n, bias=False, device="meta", dtype=torch.bfloat16)
        pack = pack_linear_for_cuda
    else:
        module = torch.nn.Embedding(n, k, device="meta", dtype=torch.bfloat16)
        pack = pack_embedding_for_cuda
    pack(module, {"weight": source})
    assert isinstance(module.weight, CudaNVFP4Tensor)
    assert module.weight.device.type == "cpu"
    assert module.weight.shape == (n, k)
    assert not module.weight.requires_grad
    assert module.weight.qdata.data_ptr() == packed.qdata.data_ptr()
    assert module.weight.scale.data_ptr() == packed.scale.data_ptr()
    assert (
        module.weight.per_tensor_scale.data_ptr() == packed.per_tensor_scale.data_ptr()
    )
    torch.testing.assert_close(
        module.weight.dequantize(), packed.dequantize(), rtol=0, atol=0
    )


@pytest.mark.parametrize("pack", [pack_linear_for_cuda, pack_embedding_for_cuda])
def test_portable_nvfp4_is_packed(pack):
    portable = portable_weight(pts=0.5)
    qdata = torch.randint(0, 256, (70, 96), dtype=torch.uint8).view(torch.uint32)
    w = ExportableNVFP4Tensor(
        qdata, portable.scale, portable.per_tensor_scale, 16, portable.orig_dtype
    )
    if pack is pack_linear_for_cuda:
        module = torch.nn.Linear(192, 70, bias=False, device="meta")
    else:
        module = torch.nn.Embedding(70, 192, device="meta")
    pack(module, {"weight": w})
    assert isinstance(module.weight, CudaNVFP4Tensor)
    assert not module.weight.requires_grad
    assert torch.equal(module.weight.dequantize(), w.dequantize())


def test_packed_modules_export_nvfp4_ops(monkeypatch):
    monkeypatch.delenv("ET_CUDA_NVFP4_PREFILL_IMPL", raising=False)
    model = GemmaPacked()
    for packed in (model.embedding.weight, model.linear.weight):
        assert packed.unit_scale
        assert packed.act_per_tensor_scale.shape == (1, 1)
        assert packed.act_per_tensor_scale.item() == pytest.approx(0.02)
    ids = torch.tensor([[1, 5], [69, 0]])
    x = torch.randn(37, 192, dtype=torch.bfloat16)
    ep = torch.export.export(model, (ids, x), strict=True)
    nodes = {
        str(node.target): node for node in ep.graph.nodes if node.op == "call_function"
    }
    assert "triton.nvfp4_embedding.default" in nodes
    # The static activation scale reaches the NVFP4-activation op (the 64-row
    # bucket for M = 37) as a lifted constant.
    (linear,) = [n for t, n in nodes.items() if t.startswith("triton.nvfp4_nvfp4_")]
    assert isinstance(linear.args[4], torch.fx.Node)
    assert len([t for t in nodes if t.startswith("triton.nvfp4_")]) == 2


@pytest.mark.parametrize("act", ["nvfp4", "bf16"])
def test_packed_linear_decode_receives_unit_scale(act):
    x = torch.randn(1, 192, dtype=torch.bfloat16)
    model = GemmaPacked(act_dtype=act)
    ep = torch.export.export(model, (torch.tensor([[1]]), x), strict=True)
    nodes = {
        str(node.target): node for node in ep.graph.nodes if node.op == "call_function"
    }
    node = nodes[f"triton.nvfp4_{act}_decode.default"]
    names = [argument.name for argument in node.target._schema.arguments]
    assert {**dict(zip(names, node.args)), **node.kwargs}["unit_scale"] is True


def one_hot_portable():
    """Row 0 is E2M1 1.0 at column 0 and zeros elsewhere, with unit scales."""
    q = torch.zeros(16, 96, dtype=torch.uint8)
    q[0, 0] = 0x02
    s = torch.full((16, 12), 0x38, dtype=torch.uint8)
    return ExportableNVFP4Tensor(
        q.view(torch.uint32), s, torch.tensor(1.0), 16, torch.bfloat16
    )


@pytest.mark.parametrize("rows", [1, 5])
def test_packing_keeps_the_weight_only_linear(rows):
    # NVFP4 activations would round 0.30078125 (block amax 6) to 0.5.
    portable = one_hot_portable()
    x = torch.zeros(rows, 192, dtype=torch.bfloat16)
    x[:, 0], x[:, 1] = 0.30078125, 6
    integers = torch.randint(-3, 4, (rows, 192)).to(torch.bfloat16)
    random = ExportableNVFP4Tensor(
        torch.randint(0, 256, (16, 96), dtype=torch.uint8).view(torch.uint32),
        portable.scale,
        portable.per_tensor_scale,
        16,
        torch.bfloat16,
    )
    for w, inputs in ((portable, x), (random, integers)):
        before = F.linear(inputs, w)
        module = torch.nn.Linear(192, 16, bias=False, device="meta")
        pack_linear_for_cuda(module, {"weight": w})
        assert module.weight.act_dtype == "bf16"
        assert torch.equal(module(inputs), before)
    assert F.linear(x, portable)[:, 0].tolist() == [0.30078125] * rows
    module = torch.nn.Linear(192, 16, bias=False, device="meta")
    pack_linear_for_cuda(module, {"weight": portable}, nvfp4_act_dtype="nvfp4")
    assert module.weight.act_dtype == "nvfp4"
    assert module(x)[:, 0].tolist() == [0.5] * rows


@pytest.mark.parametrize("act", [None, "nvfp4"])
@pytest.mark.parametrize("rows", [1, 37])
def test_packed_linear_routes_with_the_selected_activation_dtype(act, rows):
    model = torch.nn.Sequential(torch.nn.Linear(192, 16, bias=False, device="meta"))
    model[0].weight = torch.nn.Parameter(one_hot_portable(), requires_grad=False)
    if act is None:
        convert_quantized_tensors_for_cuda(model)
    else:
        convert_quantized_tensors_for_cuda(model, nvfp4_act_dtype=act)
    x = torch.randn(rows, 192, dtype=torch.bfloat16)
    ep = torch.export.export(model, (x,), strict=True)
    ops = [str(n.target) for n in ep.graph.nodes if "nvfp4_" in str(n.target)]
    assert len(ops) == 1 and ops[0].startswith(f"triton.nvfp4_{act or 'bf16'}_")


@pytest.mark.parametrize("act", ["nvfp4", "bf16"])
def test_prepacked_nvfp4_keeps_its_activation_dtype(act):
    packed = CudaNVFP4Tensor.from_exportable(one_hot_portable()).with_act_dtype(act)
    module = torch.nn.Linear(192, 16, bias=False, device="meta")
    other = "bf16" if act == "nvfp4" else "nvfp4"
    pack_linear_for_cuda(module, {"weight": packed}, nvfp4_act_dtype=other)
    assert module.weight.act_dtype == act
