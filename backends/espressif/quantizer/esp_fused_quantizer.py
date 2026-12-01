# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import operator

import torch
from executorch.backends.espressif.utils.quantization import SOFTMAX_MAX_WIDTH
from executorch.backends.transforms.permute_pass_utils import get_arg, set_arg
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
    get_symmetric_quantization_config,
)
from executorch.frontends.fused_quant.quantizer.quantizer import (
    annotate_output_qspec,
    ConvolutionQuantizer,
    FusedQuantQuantizer,
    get_core_aten_quantizers,
    OpQuantizer,
)
from torchao.quantization.pt2e.quantizer import (
    DerivedQuantizationSpec,
    FixedQParamsQuantizationSpec,
    QuantizationConfig,
    QuantizationSpec,
    SharedQuantizationSpec,
)
from torchao.quantization.pt2e.quantizer.quantizer import Q_ANNOTATION_KEY
from torchao.quantization.pt2e.quantizer.utils import annotate_input_qspec_map


_SOFTMAX_OUTPUT_FIXED_QSPEC = FixedQParamsQuantizationSpec(
    dtype=torch.int8,
    scale=1 / 256,
    zero_point=-128,
    quant_min=-128,
    quant_max=127,
    qscheme=torch.per_tensor_affine,
)

_DATA_MOVEMENT_OPS = {
    torch.ops.aten.view.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten._unsafe_view.default,
    torch.ops.aten.permute.default,
    torch.ops.aten.transpose.int,
    torch.ops.aten.t.default,
    torch.ops.aten.expand.default,
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.squeeze.default,
    torch.ops.aten.squeeze.dim,
    torch.ops.aten.squeeze.dims,
    torch.ops.aten.flatten.using_ints,
    torch.ops.aten.unflatten.int,
    torch.ops.aten.clone.default,
    torch.ops.aten.alias.default,
    torch.ops.aten.slice.Tensor,
    torch.ops.aten.select.int,
}
_SPLIT_OPS = {
    torch.ops.aten.split.Tensor,
    torch.ops.aten.split_with_sizes.default,
    torch.ops.aten.chunk.default,
    torch.ops.aten.unbind.int,
}


def _derive_bias_qparams(observers):
    input_scale, _ = observers[0].calculate_qparams()
    weight_scale, _ = observers[1].calculate_qparams()
    return input_scale * weight_scale, torch.zeros_like(weight_scale, dtype=torch.int32)


class _LinearQuantizer(OpQuantizer):
    def __init__(self, config):
        super().__init__(
            torch.ops.aten.linear.default,
            torch.ops.fused_quant.linear.default,
            config,
            weight_names=("weight",),
            other_names=("bias",),
        )

    def annotate_node(self, node: torch.fx.Node) -> None:
        # FQ fusion requires constant per-channel weight tensors.
        if get_arg(node, "weight", torch.fx.Node).op != "get_attr":
            return
        super().annotate_node(node)
        _annotate_bias(node)


class _ConvolutionQuantizer(ConvolutionQuantizer):
    def annotate_node(self, node: torch.fx.Node) -> None:
        super().annotate_node(node)
        shape = get_arg(node, "input", torch.fx.Node).meta["val"].shape
        if (
            not get_arg(node, "transposed")
            and len(shape) == 4
            and get_arg(node, "groups") in (1, shape[1])
        ):
            _annotate_bias(node)


def _annotate_bias(node: torch.fx.Node) -> None:
    bias = get_arg(node, "bias")
    if (
        not isinstance(bias, torch.fx.Node)
        or bias.op != "get_attr"
        or bias.meta["val"].dim() != 1
    ):
        return
    if len(bias.users) > 1:
        # PT2E's implicit sharing ignores DerivedQuantizationSpec inputs.
        with node.graph.inserting_before(node):
            bias_copy = node.graph.call_function(torch.ops.aten.clone.default, (bias,))
        bias_copy.meta = bias.meta.copy()
        bias_copy.meta.pop(Q_ANNOTATION_KEY, None)
        set_arg(node, "bias", bias_copy)
        bias = bias_copy
    annotate_input_qspec_map(
        node,
        bias,
        DerivedQuantizationSpec(
            derived_from=[
                (get_arg(node, "input"), node),
                (get_arg(node, "weight"), node),
            ],
            derive_qparams_fn=_derive_bias_qparams,
            dtype=torch.int32,
            quant_min=-(1 << 31),
            # INT32_MAX rounds to 2**31 in PT2E's float32 clamp before the cast.
            quant_max=(1 << 31) - 128,
            qscheme=torch.per_channel_symmetric,
            ch_axis=0,
        ),
    )


class _AvgPoolQuantizer(OpQuantizer):
    def annotate_node(self, node: torch.fx.Node) -> None:
        super().annotate_node(node)
        annotate_output_qspec(node, SharedQuantizationSpec((node.args[0], node)))


def _use_fixed_softmax_qparams(node: torch.fx.Node) -> bool:
    # Softmax preserves shape; output metadata survives the inserted Q/DQ nodes.
    value = node.meta.get("val")
    return (
        isinstance(value, torch.Tensor)
        and value.dim() > 0
        and all(type(dim) is int and dim > 0 for dim in value.shape)
        and value.numel() <= torch.iinfo(torch.int32).max
        and value.shape[-1] <= SOFTMAX_MAX_WIDTH
        and get_arg(node, "dim") in (-1, value.dim() - 1)
        and not get_arg(node, "half_to_float")
    )


def _shared_softmax_source(qspec, sources, existing_annotations):
    while isinstance(qspec, SharedQuantizationSpec):
        shared = qspec.edge_or_node
        if isinstance(shared, torch.fx.Node):
            return sources.get(shared)
        arg, user = shared
        if user in existing_annotations:
            return None
        qspec = user.meta[Q_ANNOTATION_KEY].input_qspec_map.get(arg)
    return None


def _moved_from(node: torch.fx.Node) -> torch.fx.Node | None:
    if node.target in _DATA_MOVEMENT_OPS:
        return node.args[0]
    if node.target is operator.getitem:
        split = node.args[0]
        if (
            isinstance(split, torch.fx.Node)
            and split.target in _SPLIT_OPS
            and Q_ANNOTATION_KEY not in split.meta
        ):
            return split.args[0]
    return None


def _share_softmax_qparams(
    model: torch.fx.GraphModule, existing_annotations: set[torch.fx.Node]
) -> None:
    sources = {}
    for node in model.graph.nodes:
        if node in existing_annotations:
            continue
        annotation = node.meta.get(Q_ANNOTATION_KEY)
        if annotation is None:
            source = sources.get(_moved_from(node))
            if source is not None:
                sources[node] = source
            continue
        for arg, qspec in annotation.input_qspec_map.items():
            source = sources.get(arg)
            if source is None or not isinstance(qspec, QuantizationSpec):
                continue
            output = source.meta[Q_ANNOTATION_KEY].output_qspec
            if (
                not qspec.is_dynamic
                and qspec.dtype == output.dtype
                and qspec.qscheme == output.qscheme
                and qspec.quant_min == output.quant_min
                and qspec.quant_max == output.quant_max
            ):
                annotation.input_qspec_map[arg] = SharedQuantizationSpec(source)
        if node.target == torch.ops.aten._softmax.default and isinstance(
            annotation.output_qspec, FixedQParamsQuantizationSpec
        ):
            sources[node] = node
        else:
            source = _shared_softmax_source(
                annotation.output_qspec, sources, existing_annotations
            )
            if source is not None:
                sources[node] = source


class _EspFusedQuantizer(FusedQuantQuantizer):
    """Fused Quant quantizer for the Espressif operator-library backend.

    Uses int8 per-tensor affine activations and symmetric weights.
    Use EspNNQuantizer for the EspNNBackend delegate instead.
    """

    def __init__(self) -> None:
        config = get_symmetric_quantization_config(is_per_channel=False)
        weighted_config = get_symmetric_quantization_config(is_per_channel=True)
        softmax_config = QuantizationConfig(
            input_activation=config.input_activation,
            output_activation=_SOFTMAX_OUTPUT_FIXED_QSPEC,
            weight=None,
            bias=None,
        )
        super().__init__(
            [
                OpQuantizer(
                    torch.ops.aten._softmax.default,
                    torch.ops.fused_quant._softmax.default,
                    softmax_config,
                    node_filter=_use_fixed_softmax_qparams,
                ),
                OpQuantizer(
                    torch.ops.aten.hardswish.default,
                    torch.ops.fused_quant.hardswish.default,
                    config,
                ),
                OpQuantizer(
                    torch.ops.aten.hardsigmoid.default,
                    torch.ops.fused_quant.hardsigmoid.default,
                    config,
                ),
                OpQuantizer(
                    torch.ops.aten.silu.default,
                    torch.ops.fused_quant.silu.default,
                    config,
                ),
                _LinearQuantizer(weighted_config),
                _ConvolutionQuantizer(
                    weighted_config=weighted_config, grouped_transposed_config=config
                ),
                _AvgPoolQuantizer(
                    torch.ops.aten.avg_pool2d.default,
                    torch.ops.fused_quant.avg_pool2d.default,
                    config,
                    node_filter=lambda node: get_arg(node, "divisor_override") is None,
                ),
                *get_core_aten_quantizers(config, weighted_config),
                OpQuantizer(
                    torch.ops.aten.constant_pad_nd.default,
                    torch.ops.fused_quant.constant_pad_nd.default,
                    QuantizationConfig(None, None, None, None),
                ),
            ]
        )

    def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
        existing_annotations = {
            node for node in model.graph.nodes if Q_ANNOTATION_KEY in node.meta
        }
        groups = []
        for activation in model.graph.nodes:
            if activation.target not in (
                torch.ops.aten.relu.default,
                torch.ops.aten.hardtanh.default,
            ):
                continue
            producer = activation.args[0]
            if (
                producer.target
                not in (
                    torch.ops.aten.add.Tensor,
                    torch.ops.aten.sub.Tensor,
                    torch.ops.aten.mul.Tensor,
                    torch.ops.aten.linear.default,
                    torch.ops.aten.convolution.default,
                )
                or len(producer.users) != 1
                or Q_ANNOTATION_KEY in producer.meta
                or Q_ANNOTATION_KEY in activation.meta
            ):
                continue
            if producer.target in (
                torch.ops.aten.add.Tensor,
                torch.ops.aten.sub.Tensor,
                torch.ops.aten.mul.Tensor,
            ) and (
                not isinstance(get_arg(producer, "other"), torch.fx.Node)
                or (
                    producer.target != torch.ops.aten.mul.Tensor
                    and get_arg(producer, "alpha") != 1
                )
            ):
                continue
            groups.append((producer, activation))

        super().annotate(model)
        for producer, activation in groups:
            producer_annotation = producer.meta.get(Q_ANNOTATION_KEY)
            activation_annotation = activation.meta.get(Q_ANNOTATION_KEY)
            if producer_annotation is not None and activation_annotation is not None:
                # Observe the pattern's output, without rounding its internal edge.
                producer_annotation.output_qspec = None
                activation_annotation.input_qspec_map[producer] = None
        _share_softmax_qparams(model, existing_annotations)
        for node in model.graph.find_nodes(
            op="call_function", target=torch.ops.aten.constant_pad_nd.default
        ):
            pad = get_arg(node, "pad")
            if (
                node in existing_annotations
                or Q_ANNOTATION_KEY not in node.meta
                or len(node.users) != 1
                or node.meta["val"].dim() != 4
                or len(pad) > 4
                or any(type(size) is not int or size < 0 for size in pad)
                or get_arg(node, "value") != 0
            ):
                continue
            consumer = next(iter(node.users))
            if consumer in existing_annotations:
                continue
            annotation = consumer.meta.get(Q_ANNOTATION_KEY)
            if annotation is None:
                continue
            qspec = annotation.input_qspec_map.get(node)
            if not isinstance(qspec, (QuantizationSpec, FixedQParamsQuantizationSpec)):
                continue
            # Keep observing the padded values, using the consumer's existing spec.
            annotate_output_qspec(node, qspec)
            annotation.input_qspec_map[node] = SharedQuantizationSpec(node)
        return model


def get_esp_fused_quant_quantizer() -> FusedQuantQuantizer:
    """Create the quantizer for the Espressif Fused Quant operator-library flow."""
    return _EspFusedQuantizer()
