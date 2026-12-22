# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Image ranges and matching host/export precision for the two-block model."""

import copy
from collections import Counter
from dataclasses import replace

import torch
from executorch.backends.arm.common.annotation_meta import ArmAnnotationInfo
from executorch.backends.arm.quantizer import VgfQuantizer
from torch.fx import GraphModule
from torchao.quantization.pt2e.fake_quantize import FakeQuantizeBase
from torchao.quantization.pt2e.quantizer import (
    FixedQParamsQuantizationSpec,
    QuantizationSpec,
    SharedQuantizationSpec,
)
from torchao.quantization.pt2e.quantizer.quantizer import Q_ANNOTATION_KEY

Q = torch.ops.quantized_decomposed.quantize_per_tensor.default
DQ = torch.ops.quantized_decomposed.dequantize_per_tensor.default
TAIL_OPS = {
    torch.ops.aten.grid_sampler.default: 2,
    torch.ops.aten.sigmoid.default: 1,
    torch.ops.aten.sub.Tensor: 1,
    torch.ops.aten.mul.Tensor: 2,
}


class FullRangeImageQuantizer(VgfQuantizer):
    """Use all SNORM-safe codes for [0, 1] images; retain mixed concat ranges."""

    def __init__(self, *args, flow_mask=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.flow_mask = flow_mask

    def annotate(self, model):
        model = super().annotate(model)
        image_spec = FixedQParamsQuantizationSpec(
            dtype=torch.int8,
            scale=1 / 254,
            zero_point=-127,
            quant_min=-127,
            quant_max=127,
            qscheme=torch.per_tensor_affine,
        )
        uint8_spec = replace(
            image_spec,
            dtype=torch.uint8,
            scale=1 / 255,
            zero_point=0,
            quant_min=0,
            quant_max=255,
        )
        if self.flow_mask:
            self._annotate_mask(model, image_spec)
        images = {n for n in model.graph.nodes if n.op == "placeholder"}
        for node in model.graph.nodes:
            if (
                str(node.target).startswith(
                    (
                        "aten.cat.",
                        "aten.slice.",
                        "aten.alias.",
                        "aten.upsample_bilinear2d.",
                    )
                )
                and node.all_input_nodes
                and all(n in images for n in node.all_input_nodes)
            ):
                images.add(node)
            annotation = node.meta.get(Q_ANNOTATION_KEY)
            if annotation is None:
                continue
            if node.op == "output":
                for source, spec in annotation.input_qspec_map.items():
                    if isinstance(spec, QuantizationSpec) and spec.dtype == torch.uint8:
                        annotation.input_qspec_map[source] = uint8_spec
            uint8_input = (
                node.op == "placeholder"
                and isinstance(annotation.output_qspec, QuantizationSpec)
                and annotation.output_qspec.dtype == torch.uint8
            )
            if node in images:
                annotation.output_qspec = uint8_spec if uint8_input else image_spec
            if (
                node.target == torch.ops.aten.cat.default
                and node not in images
                and any(source in images for source in annotation.input_qspec_map)
            ):
                sources = list(annotation.input_qspec_map)
                anchor = (sources[0], node)
                annotation.input_qspec_map = {
                    source: (
                        self.global_config.input_activation
                        if i == 0
                        else SharedQuantizationSpec(anchor)
                    )
                    for i, source in enumerate(sources)
                }
                annotation.output_qspec = SharedQuantizationSpec(anchor)
            else:
                for source in annotation.input_qspec_map:
                    if source in images:
                        annotation.input_qspec_map[source] = image_spec
        return model

    def _annotate_mask(self, model, spec):
        for node in model.graph.nodes:
            annotation = node.meta.get(Q_ANNOTATION_KEY)
            if annotation is None:
                continue
            if node.target == torch.ops.aten.sigmoid.default:
                annotation.output_qspec = spec
            for source in annotation.input_qspec_map:
                if source.target == torch.ops.aten.sigmoid.default:
                    annotation.input_qspec_map[source] = spec


def _quantized_source(model, node, prepared):
    if prepared:
        if node.op == "call_module" and isinstance(
            model.get_submodule(node.target), FakeQuantizeBase
        ):
            return node.args[0]
    elif node.target == DQ and node.args[0].target == Q:
        return node.args[0].args[0]
    return None


def _unquantized_reconstruction(model, prepared):
    """Use probability complements and omit the unused RGB output boundary."""
    for node in model.graph.nodes:
        if node.target == torch.ops.aten.sub.Tensor:
            node.args = (1.0, node.args[1])
    output = model.graph.output_node()
    (value,) = output.args[0]
    while True:
        source = _quantized_source(model, value, prepared)
        if source is None:
            break
        value = source
    output.args = ((value,),)


def floating_tail(model, *, prepared=False, flow_mask=False):
    """Share weights, bypass final-tail quantization and retain the image output.

    Args:
        model (GraphModule): Prepared or converted two-block image model.
        prepared (bool): Whether boundaries are fake-quant modules, not Q/DQ.
        flow_mask (bool): Retain the final flow and mask quantization so image
            reconstruction uses exactly the deployment state. Omit RGB output
            quantization because deployment returns no RGB tensor.

    Returns:
        GraphModule: Image reconstruction sharing the original model weights.

    """
    result = GraphModule(model, copy.deepcopy(model.graph))
    nodes = list(result.graph.nodes)
    (flow,) = [
        n
        for n in nodes
        if n.target == torch.ops.aten.add.Tensor
        and tuple(n.meta["val"].shape[:2]) == (1, 4)
    ]
    samplers = [n for n in nodes if n.target == torch.ops.aten.grid_sampler.default]
    if len(samplers) < 2:
        raise ValueError("Expected two final image warps.")
    start, changed = nodes.index(samplers[-2]), set()
    for index, node in enumerate(nodes):
        source = _quantized_source(result, node, prepared)
        if source is None:
            continue
        if index > start and source.target in TAIL_OPS:
            if flow_mask and source.target == torch.ops.aten.sigmoid.default:
                changed.add(source)
                continue
            node.replace_all_uses_with(source)
            changed.add(source)
        elif source is flow and not flow_mask:
            node.replace_all_uses_with(source)
    if Counter(n.target for n in changed) != TAIL_OPS:
        raise ValueError("Expected two warps, sigmoid, complement and two products.")
    if flow_mask:
        _unquantized_reconstruction(result, prepared)
    result.graph.eliminate_dead_code()
    result.graph.lint()
    result.recompile()
    return result


def _flow_mask_boundaries(model):
    (flow,) = [
        n
        for n in model.graph.nodes
        if n.target == torch.ops.aten.add.Tensor
        and tuple(n.meta["val"].shape[:2]) == (1, 4)
    ]
    (mask,) = [
        n for n in model.graph.nodes if n.target == torch.ops.aten.sigmoid.default
    ]
    outputs = []
    for value in (flow, mask):
        (quantize,) = [n for n in value.users if n.target == Q]
        dequantize = next(n for n in quantize.users if n.target == DQ)
        _qparams(dequantize)
        outputs.append(dequantize)
    return outputs


def flow_mask_outputs(model):
    """Expose signed INT8 flow and mask boundaries without recalibration.

    Args:
        model (GraphModule): Converted two-block image model.

    Returns:
        GraphModule: Pixel-unit flow and mask probabilities, dequantized from
        their deployment integer codes. Reconstruction is removed.

    """
    result = GraphModule(model, copy.deepcopy(model.graph))
    graph = result.graph
    output = graph.output_node()
    outputs = []
    with graph.inserting_before(output):
        for boundary in _flow_mask_boundaries(result):
            quantize = boundary.args[0]
            nhwc = graph.call_function(
                torch.ops.aten.permute.default,
                (boundary, (0, 2, 3, 1)),
            )
            nhwc.meta["custom"] = {
                ArmAnnotationInfo.CUSTOM_META_KEY: ArmAnnotationInfo(quantized=True)
            }
            qparams = quantize.args[1:]
            codes = graph.call_function(Q, (nhwc, *qparams))
            decoded = graph.call_function(DQ, (codes, *qparams))
            outputs.append(decoded)
    output.args = (tuple(outputs),)
    result.graph.set_codegen(torch.fx.graph.CodeGen())
    result.graph.eliminate_dead_code()
    result.graph.lint()
    result.recompile()
    return result


def _qparams(node):
    if (
        node.target != DQ
        or node.args[0].target != Q
        or node.args[3] not in (-128, -127)
        or node.args[4:6] != (127, torch.int8)
    ):
        raise ValueError("Expected a signed INT8 per-tensor quantization boundary.")
    return node.args[1:3]


class RifePrecisionModel(torch.nn.Module):
    """Keep a quantized export shadow and its floating-tail host reference."""

    def __init__(self, model, *, flow_mask=False):
        super().__init__()
        self.export_model = flow_mask_outputs(model) if flow_mask else model
        self.flow_mask = flow_mask
        nodes = list(model.graph.nodes)
        (sigmoid,) = [n for n in nodes if n.target == torch.ops.aten.sigmoid.default]
        (complement,) = [n for n in nodes if n.target == torch.ops.aten.sub.Tensor]
        (flow,) = [
            n
            for n in nodes
            if n.target == Q
            and n.args[0].target == torch.ops.aten.add.Tensor
            and tuple(n.args[0].meta["val"].shape[:2]) == (1, 4)
        ]
        (output,) = model.graph.output_node().args[0]
        if output.target == DQ and output.args[5] == torch.uint8:
            output = output.args[0].args[0]
        constant = complement.args[0]
        one = DQ(model.get_buffer(constant.args[0].target), *constant.args[1:]).item()
        self.policy = {
            "mask": _qparams(sigmoid.args[0]),
            "sigmoid": next(iter(sigmoid.users)).args[1:3],
            "output": _qparams(output),
            "one": one,
            "previous": _qparams(flow.args[0].args[0]),
            "delta": _qparams(flow.args[0].args[1]),
        }
        self.reference = floating_tail(model, flow_mask=flow_mask)
        if flow_mask:
            self.reconstruction = GraphModule(
                self.reference, copy.deepcopy(self.reference.graph)
            )
            graph = self.reconstruction.graph
            for name, boundary in zip(
                ("flow", "mask"), _flow_mask_boundaries(self.reconstruction)
            ):
                with graph.inserting_before(boundary):
                    placeholder = graph.placeholder(name)
                    placeholder.meta = boundary.meta.copy()
                    nchw = graph.call_function(
                        torch.ops.aten.permute.default, (placeholder, (0, 3, 1, 2))
                    )
                for decoded in list(boundary.args[0].users):
                    if decoded.target == DQ:
                        if decoded.args[1:] != boundary.args[1:]:
                            raise ValueError(
                                "Inconsistent deployment boundary aliases."
                            )
                        decoded.replace_all_uses_with(nchw)
            graph.eliminate_dead_code()
            graph.set_codegen(torch.fx.graph.CodeGen())
            (value,) = graph.output_node().args[0]
            graph.output_node().args = (value,)
            graph.lint()
            self.reconstruction.recompile()

    def forward(self, first, second):
        return self.reference(first, second)
