# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import operator

import torch
from executorch.backends.espressif.utils.quantization import SOFTMAX_MAX_WIDTH
from executorch.backends.transforms.fused_quant.pre_quantize_passes.tensor_constants import (
    add_constant,
    get_constant,
)
from executorch.backends.transforms.permute_pass_utils import get_arg, set_arg
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
    get_symmetric_quantization_config,
)
from executorch.exir.passes.constant_prop_pass import _nodes_written_in_place
from executorch.frontends.fused_quant.quantizer.quantizer import (
    annotate_output_qspec,
    ConvolutionQuantizer,
    FusedQuantQuantizer,
    get_core_aten_quantizers,
    OpQuantizer,
)
from torch.export.graph_signature import InputKind
from torch.nn.utils.fusion import fuse_conv_bn_weights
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
        if len(shape) == 4 and get_arg(node, "groups") in (1, shape[1]):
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


class _SharedQparamsQuantizer(OpQuantizer):
    """Use the same observer for a unary operator's input and output."""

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


def _moved_from(node: torch.fx.Node) -> torch.fx.Node:
    while Q_ANNOTATION_KEY not in node.meta:
        data = node.args[0] if node.args else None
        if node.target is operator.getitem and isinstance(data, torch.fx.Node):
            if data.target not in _SPLIT_OPS or Q_ANNOTATION_KEY in data.meta:
                break
            data = data.args[0]
        elif node.target not in _DATA_MOVEMENT_OPS:
            break
        if not isinstance(data, torch.fx.Node):
            break
        node = data
    return node


def _output_qspec(node):
    annotation = node.meta.get(Q_ANNOTATION_KEY)
    qspec = None if annotation is None else annotation.output_qspec
    while isinstance(qspec, SharedQuantizationSpec):
        shared = qspec.edge_or_node
        if isinstance(shared, torch.fx.Node):
            annotation = shared.meta.get(Q_ANNOTATION_KEY)
            qspec = None if annotation is None else annotation.output_qspec
        else:
            arg, user = shared
            qspec = user.meta[Q_ANNOTATION_KEY].input_qspec_map.get(arg)
    return qspec


def _share_read_qparams(
    model: torch.fx.GraphModule, existing_annotations: set[torch.fx.Node]
) -> None:
    """Read compatible producer grids through unannotated data movement."""
    for node in model.graph.nodes:
        annotation = node.meta.get(Q_ANNOTATION_KEY)
        if annotation is None or node in existing_annotations:
            continue
        for arg, qspec in annotation.input_qspec_map.items():
            if (
                not isinstance(qspec, QuantizationSpec)
                or qspec.is_dynamic
                or qspec.ch_axis is not None
            ):
                continue
            source = _moved_from(arg)
            output = _output_qspec(source)
            if not isinstance(output, (QuantizationSpec, FixedQParamsQuantizationSpec)):
                continue
            if source is arg and not isinstance(output, FixedQParamsQuantizationSpec):
                continue
            if (
                not output.is_dynamic
                and qspec.dtype == output.dtype
                and qspec.qscheme == output.qscheme
                and qspec.quant_min == output.quant_min
                and qspec.quant_max == output.quant_max
            ):
                annotation.input_qspec_map[arg] = SharedQuantizationSpec(source)


def _fold_eval_conv_bn(model: torch.fx.GraphModule) -> None:
    """TorchAO 0.18's PTQ fold misses convolutions decomposed to core ATen."""
    graph = model.graph
    batch_norms = graph.find_nodes(
        op="call_function",
        target=torch.ops.aten._native_batch_norm_legit_no_training.default,
    )
    if not batch_norms:
        return
    written = _nodes_written_in_place(model)
    modified = False
    for bn in batch_norms:
        conv = get_arg(bn, "input", torch.fx.Node)
        if (
            conv.target != torch.ops.aten.convolution.default
            or get_arg(conv, "transposed") is not False
            or len(conv.users) != 1
            or not bn.users
            or any(
                user.target is not operator.getitem or user.args != (bn, 0)
                for user in bn.users
            )
            or any(Q_ANNOTATION_KEY in node.meta for node in (conv, bn, *bn.users))
            or any(
                Q_ANNOTATION_KEY in user.meta
                for output in bn.users
                for user in output.users
            )
        ):
            continue
        params = [
            get_arg(conv, "weight"),
            get_arg(conv, "bias"),
            *(
                get_arg(bn, name)
                for name in ("running_mean", "running_var", "weight", "bias")
            ),
        ]
        if any(
            arg is not None
            and (
                not isinstance(arg, torch.fx.Node)
                or arg.op != "get_attr"
                or arg in written
            )
            for arg in params
        ):
            continue
        weight, bias, mean, var, scale, shift = (
            get_constant(arg) if arg is not None else None for arg in params
        )
        eps = get_arg(bn, "eps")
        if (
            weight is None
            or mean is None
            or var is None
            or not isinstance(eps, (float, int))
        ):
            continue
        fused_weight, fused_bias = fuse_conv_bn_weights(
            weight, bias, mean, var, eps, scale, shift
        )
        # Parameters may be shared with another convolution that has a different BN.
        for name, value in (("weight", fused_weight), ("bias", fused_bias)):
            set_arg(
                conv,
                name,
                add_constant(
                    model, f"{conv.name}_bn_{name}", value, InputKind.PARAMETER
                ),
            )
        for output in list(bn.users):
            output.replace_all_uses_with(conv)
            graph.erase_node(output)
        graph.erase_node(bn)
        modified = True
    if modified:
        model.recompile()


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
                _ConvolutionQuantizer(weighted_config),
                _SharedQparamsQuantizer(
                    torch.ops.aten.avg_pool2d.default,
                    torch.ops.fused_quant.avg_pool2d.default,
                    config,
                    node_filter=lambda node: get_arg(node, "divisor_override") is None,
                ),
                _SharedQparamsQuantizer(
                    torch.ops.aten.constant_pad_nd.default,
                    torch.ops.fused_quant.constant_pad_nd.default,
                    config,
                    node_filter=lambda node: (
                        node.meta["val"].dim() == 4
                        and len(get_arg(node, "pad")) <= 4
                        and all(
                            type(size) is int and size >= 0
                            for size in get_arg(node, "pad")
                        )
                        and get_arg(node, "value") == 0
                    ),
                ),
                *get_core_aten_quantizers(config, weighted_config),
            ]
        )

    def transform_for_annotation(
        self, model: torch.fx.GraphModule
    ) -> torch.fx.GraphModule:
        _fold_eval_conv_bn(model)
        return super().transform_for_annotation(model)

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
        _share_read_qparams(model, existing_annotations)
        return model


def get_esp_fused_quant_quantizer() -> FusedQuantQuantizer:
    """Create the quantizer for the Espressif Fused Quant operator-library flow."""
    return _EspFusedQuantizer()
