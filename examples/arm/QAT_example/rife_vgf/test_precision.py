# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from examples.arm.QAT_example.qat_loop import (
    execute_runtime_artifact,
    make_quantizer,
    quant_args_to_dict,
)
from examples.arm.QAT_example.rife_vgf.precision import (
    DQ,
    floating_tail,
    Q,
    RifePrecisionModel,
)
from torchao.quantization.pt2e.fake_quantize import (
    disable_fake_quant,
    disable_observer,
    enable_fake_quant,
)
from torchao.quantization.pt2e.quantize_pt2e import (
    convert_pt2e,
    prepare_pt2e,
    prepare_qat_pt2e,
)


class _ImageEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(6, 4, 1)

    def forward(self, first, second):
        return self.conv(torch.cat((first, second), dim=1))


@pytest.mark.parametrize("qat", [False, True])
def test_uint8_image_io_keep_fixed_qparams_and_signed_internal_boundary(qat):
    inputs = (
        torch.full((1, 3, 4, 4), 0.2),
        torch.full((1, 3, 4, 4), 0.8),
    )
    model = torch.export.export(_ImageEncoder().eval(), inputs).module()
    quantizer = make_quantizer(is_qat=qat, io_quantization="uint8", accuracy=True)
    prepare = prepare_qat_pt2e if qat else prepare_pt2e
    prepared = prepare(model, quantizer)
    if qat:
        prepared.apply(disable_fake_quant)
    prepared(*inputs)
    if qat:
        prepared.apply(disable_observer)
        prepared.apply(enable_fake_quant)
        prepared(*inputs).sum().backward()
    converted = convert_pt2e(prepared)
    quantize = torch.ops.quantized_decomposed.quantize_per_tensor.default
    dequantize = torch.ops.quantized_decomposed.dequantize_per_tensor.default
    placeholders = [n for n in converted.graph.nodes if n.op == "placeholder"]
    assert len(placeholders) == 2
    for image in placeholders:
        (external,) = image.users
        assert external.target == quantize
        assert external.args[1] == pytest.approx(1 / 255)
        assert external.args[2:] == (0, 0, 255, torch.uint8)
        (decoded,) = external.users
        assert decoded.target == dequantize
        (internal,) = decoded.users
        assert internal.target == quantize
        assert internal.args[1] == pytest.approx(1 / 254)
        assert internal.args[2:] == (-127, -127, 127, torch.int8)
    assert torch.isfinite(converted(*inputs)).all()
    (output,) = converted.graph.output_node().args[0]
    assert output.target == dequantize
    assert output.args[1] == pytest.approx(1 / 255)
    assert output.args[2:] == (0, 0, 255, torch.uint8)


class _FlowMaskModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.previous = torch.nn.Conv2d(6, 4, 1)
        self.delta = torch.nn.Conv2d(3, 4, 1)
        self.mask = torch.nn.Conv2d(3, 1, 1)
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, 8), torch.linspace(-1, 1, 8), indexing="ij"
        )
        self.register_buffer("grid", torch.stack((x, y), -1).unsqueeze(0))

    def forward(self, first, second):
        flow = self.previous(torch.cat((first, second), 1)) + self.delta(second)
        a = F.grid_sample(
            first,
            self.grid + flow[:, :2].permute(0, 2, 3, 1) * (2 / 7),
            padding_mode="border",
            align_corners=True,
        )
        b = F.grid_sample(
            second,
            self.grid + flow[:, 2:].permute(0, 2, 3, 1) * (2 / 7),
            padding_mode="border",
            align_corners=True,
        )
        mask = torch.sigmoid(self.mask(second))
        return a * mask + b * (1 - mask)


@pytest.mark.parametrize("qat", [False, True])
@pytest.mark.parametrize("io", ["int8", "uint8"])
def test_flow_mask_reconstruction_uses_deployment_codes(qat, io):
    torch.manual_seed(2029)
    inputs = (torch.rand(1, 3, 8, 8), torch.rand(1, 3, 8, 8))
    graph = torch.export.export(_FlowMaskModel().eval(), inputs).module()
    quantizer = make_quantizer(
        is_qat=qat, io_quantization=io, accuracy=True, flow_mask=True
    )
    prepared = (prepare_qat_pt2e if qat else prepare_pt2e)(graph, quantizer)
    if qat:
        prepared.apply(disable_fake_quant)
    prepared(*inputs)
    if qat:
        prepared.apply(disable_observer)
        prepared.apply(enable_fake_quant)
        training = floating_tail(prepared, prepared=True, flow_mask=True)
        before = training(*inputs)
        before.mean().backward()
        assert any(
            p.grad is not None and torch.count_nonzero(p.grad)
            for p in prepared.parameters()
        )
    converted = convert_pt2e(prepared)
    model = RifePrecisionModel(converted, flow_mask=True)
    flow, mask = model.export_model(*inputs)
    assert flow.shape == (1, 8, 8, 4)
    assert mask.shape == (1, 8, 8, 1)
    for node in model.export_model.graph.output_node().args[0]:
        assert node.target == DQ and node.args[0].target == Q
        assert node.args[3:] == (-127, 127, torch.int8)
    mask_qparams = model.export_model.graph.output_node().args[0][1].args[1:]
    assert mask_qparams[0] == pytest.approx(1 / 254)
    assert mask_qparams[1] == -127
    source_flow = next(
        n
        for n in converted.graph.nodes
        if n.target == Q and n.args[0].target == torch.ops.aten.add.Tensor
    )
    flow_qparams = model.export_model.graph.output_node().args[0][0].args[1:]
    assert flow_qparams[0] == source_flow.args[1]
    assert flow_qparams[1] == source_flow.args[2]
    assert 0 <= mask.min() <= mask.max() <= 1
    torch.testing.assert_close(
        model(*inputs), model.reconstruction(*inputs, flow, mask), rtol=0, atol=0
    )
    boundaries = model.export_model.graph.output_node().args[0]
    codes = [Q(value, *node.args[1:]) for value, node in zip((flow, mask), boundaries)]
    assert all(value.dtype == torch.int8 for value in codes)
    method = Mock()
    method.execute.return_value = codes
    runtime_image, _ = execute_runtime_artifact(
        method,
        None,
        [quant_args_to_dict(node.args[1:]) for node in boundaries],
        inputs,
        model,
    )
    torch.testing.assert_close(model(*inputs), runtime_image, rtol=0, atol=0)
    if qat:
        torch.testing.assert_close(before, model(*inputs), rtol=0, atol=2e-6)
    assert not any(
        n.target == torch.ops.aten.grid_sampler.default
        for n in model.export_model.graph.nodes
    )
