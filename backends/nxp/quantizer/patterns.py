# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright 2025-2026 NXP
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from functools import partial

import torch

from executorch.backends.nxp.backend.edge_helper import node_has_well_defined_shape
from executorch.backends.nxp.backend.ir.converter.node_converters.ops_converters.clamp_converter import (
    ClampConverter,
)
from executorch.backends.nxp.backend.ir.converter.node_converters.ops_converters.hardtanh_converter import (
    HardTanhConverter,
)
from executorch.backends.nxp.quantizer.utils import (
    get_bias_qparams,
    get_bias_qparams_transp_conv,
)
from torch import fx
from torch._ops import OpOverload
from torch.fx import Node
from torchao.quantization.pt2e import (
    FakeQuantize,
    MinMaxObserver,
    MovingAverageMinMaxObserver,
    MovingAveragePerChannelMinMaxObserver,
    PerChannelMinMaxObserver,
)
from torchao.quantization.pt2e.quantizer import (
    DerivedQuantizationSpec,
    FixedQParamsQuantizationSpec,
    QuantizationSpec,
    SharedQuantizationSpec,
)
from torchao.quantization.pt2e.quantizer.quantizer import Q_ANNOTATION_KEY


@dataclass
class NodeArgsIdx:
    """
    Specifies indexes to args parameter of Node in node input annotation.


    Attributes:
        idx (int): Index to Node's args parameter (list). Selects an input Node or a list of Nodes at the index.
        inner_idx (int): If specified, index to a list pointed by 'idx' attribute. Selects an input Node at the index.
                         Default: None.
    """

    idx: int
    inner_idx: int = None


@dataclass
class PartitionAnchors:
    """
    All fields except output are lists of (node, node_args_idx) or (node, node_args_idx, quantization_spec) tuples,
    where node is from the given partition and node.args[node_args_idx] is an input to the partition. Assumes
    a single output.

    Quantizer uses inputs, weights and biases for quantization annotation. The others
    field contains tensor inputs that aren't quantized, and the literals fields contains
    is used for other types of input values as well as handling default parameters.
    """

    # Inputs can share quantization parameters
    inputs: list[
        tuple[fx.Node, NodeArgsIdx]
        | tuple[fx.Node, NodeArgsIdx, SharedQuantizationSpec],
    ] = field(default_factory=list)
    weights: list[
        tuple[fx.Node, NodeArgsIdx]
        | tuple[fx.Node, NodeArgsIdx, QuantizationSpec | FakeQuantize],
    ] = field(default_factory=list)
    biases: list[
        tuple[fx.Node, NodeArgsIdx]
        | tuple[fx.Node, NodeArgsIdx, DerivedQuantizationSpec],
    ] = field(default_factory=list)
    others: list[tuple[fx.Node, NodeArgsIdx]] = field(default_factory=list)
    literals: list[tuple[fx.Node, NodeArgsIdx]] = field(default_factory=list)
    output: list[
        tuple[fx.Node]
        | tuple[
            fx.Node,
            FixedQParamsQuantizationSpec | SharedQuantizationSpec,
        ],
    ] = field(default_factory=list)
    empty: bool = False


class QuantizationPattern(ABC):
    def __init__(self, is_qat: bool = False):
        self.is_qat = is_qat

    @abstractmethod
    def partition_types(self) -> list[OpOverload]:
        """
        List of types to be passed to find_sequential_partitions_aten.
        """
        pass

    @abstractmethod
    def get_anchors(
        self, gm: torch.fx.GraphModule, fused_partition: list[fx.GraphModule]
    ) -> PartitionAnchors | None:
        pass


class SharedSpecPattern(QuantizationPattern):
    """
    Quantization pattern for shared quantization.

    The quantization is derived from the previous node quantization and the input and output shares the same
    quantization parameters (scale and zero-point).
    """

    @abstractmethod
    def partition_types(self) -> list[OpOverload]:
        pass

    @staticmethod
    def get_shared_spec_anchors(
        gm: fx.GraphModule, fused_partition: list[fx.GraphModule]
    ) -> PartitionAnchors | None:
        node = fused_partition[0].nodes[-1]
        assert len(fused_partition[0].input_nodes) == 1
        prev_node = fused_partition[0].input_nodes[0]

        # Previous node was not quantized => we are not able to share q-params
        if Q_ANNOTATION_KEY not in prev_node.meta:
            return None

        qspec = SharedQuantizationSpec(prev_node)

        return PartitionAnchors(
            inputs=[(node, NodeArgsIdx(0))],
            weights=[],
            biases=[],
            output=[
                (node, qspec),
            ],
        )

    def get_anchors(
        self, gm: fx.GraphModule, fused_partition: list[fx.GraphModule]
    ) -> PartitionAnchors | None:
        return self.get_shared_spec_anchors(gm, fused_partition)


class SharedSpecMultipleInputPattern(QuantizationPattern):
    """
    Quantization pattern for shared quantization with multiple inputs.

    The quantization is derived from the previous node quantization and inputs and the output shares the same
    quantization parameters (scale and zero-point).
    """

    @abstractmethod
    def partition_types(self) -> list[OpOverload]:
        pass

    @staticmethod
    def get_shared_spec_anchors(
        gm: fx.GraphModule, fused_partition: list[fx.GraphModule]
    ) -> PartitionAnchors | None:
        node = fused_partition[0].nodes[-1]

        quantized_input = None
        for prev_node in node.args:
            if Q_ANNOTATION_KEY in prev_node.meta:
                quantized_input = prev_node
                break

        if quantized_input is not None:
            inputs = []
            for idx, _ in enumerate(node.args):
                inputs.append(
                    (node, NodeArgsIdx(idx), SharedQuantizationSpec(quantized_input))
                )
        else:
            return None

        return PartitionAnchors(
            inputs=inputs,
            weights=[],
            biases=[],
            output=[(node, SharedQuantizationSpec(quantized_input))],
        )

    def get_anchors(
        self, gm: fx.GraphModule, fused_partition: list[fx.GraphModule]
    ) -> PartitionAnchors | None:
        return self.get_shared_spec_anchors(gm, fused_partition)


class SingleInputBasicPattern(QuantizationPattern):
    @abstractmethod
    def partition_types(self) -> list[OpOverload]:
        pass

    @staticmethod
    def get_single_input_anchors(
        gm: fx.GraphModule, fused_partition: list[fx.GraphModule]
    ):
        node = fused_partition[0].nodes[-1]

        return PartitionAnchors(
            inputs=[(node, NodeArgsIdx(0))],
            weights=[],
            biases=[],
            output=[(node,)],
        )

    def get_anchors(
        self, gm: fx.GraphModule, fused_partition: list[fx.GraphModule]
    ) -> PartitionAnchors | None:
        return self.get_single_input_anchors(gm, fused_partition)


class BatchNormPattern(QuantizationPattern):
    def partition_types(self) -> list[OpOverload]:
        # BatchNorm quantization is needed only when in QAT mode
        return [torch.ops.aten.batch_norm.default] if self.is_qat else []

    def get_anchors(
        self, gm: fx.GraphModule, fused_partition: list[fx.GraphModule]
    ) -> PartitionAnchors | None:
        node = fused_partition[0].nodes[-1]

        return PartitionAnchors(
            inputs=[],
            weights=[],
            biases=[],
            output=[(node,)],
        )


def get_anchors_for_fixed_quant_specs(
    fused_partition: list[fx.GraphModule],
    scale: float,
    zero_point: int,
    quant_min: int = -128,
    quant_max: int = 127,
    is_qat: bool = False,
) -> PartitionAnchors:
    node = fused_partition[0].nodes[-1]
    assert len(fused_partition[0].input_nodes) == 1

    qspec_or_fake_quantize = FixedQParamsQuantizationSpec(
        dtype=torch.int8,
        scale=scale,
        zero_point=zero_point,
        quant_min=quant_min,
        quant_max=quant_max,
        qscheme=torch.per_tensor_affine,
    )

    return PartitionAnchors(
        inputs=[(node, NodeArgsIdx(0))],
        weights=[],
        biases=[],
        output=[
            (node, qspec_or_fake_quantize),
        ],
    )


class AbsPattern(SharedSpecPattern):
    """
    Quantizer for Abs operator.
    """

    def partition_types(self):
        return [torch.ops.aten.abs.default]


class AdaptiveAvgPool1DPattern(SharedSpecPattern):
    """
    Quantizer for AdaptiveAvgPool1D operator.
    """

    def partition_types(self):
        return [torch.ops.aten.adaptive_avg_pool1d.default]


class AdaptiveAvgPool2DPattern(SharedSpecPattern):
    """
    Quantizer for AdaptiveAvgPool2D operator.
    """

    def partition_types(self):
        return [torch.ops.aten.adaptive_avg_pool2d.default]


class AddmmPattern(QuantizationPattern):
    def __init__(self, neutron_quantizer, is_qat: bool):
        super().__init__(is_qat=is_qat)

        self.neutron_quantizer = neutron_quantizer
        self.neutron_target_info = (
            self.neutron_quantizer.neutron_target_spec.neutron_target_info
        )

    def partition_types(self) -> list[OpOverload]:
        return [torch.ops.aten.addmm.default]

    def get_anchors(
        self, gm: fx.GraphModule, fused_partition: list[fx.GraphModule]
    ) -> PartitionAnchors:
        addmm_node = fused_partition[0].nodes[-1]

        bias_qspec = DerivedQuantizationSpec(
            derived_from=[
                (addmm_node.args[1], addmm_node),
                (addmm_node.args[2], addmm_node),
            ],
            derive_qparams_fn=get_bias_qparams,
            dtype=torch.int32,
            quant_min=-(2**31),
            quant_max=2**31 - 1,
            qscheme=torch.per_tensor_affine,
        )

        # If the following node is a fusable activation, quantize together with activation
        output = [(addmm_node,)]
        if len(
            addmm_node.users
        ) == 1 and self.neutron_target_info.is_supported_fused_activation__aten(
            activation := next(iter(addmm_node.users))
        ):
            activation_quantizer = self.neutron_quantizer.op_to_quantizer[
                activation.target
            ]
            activation_quantizer.annotate(gm)
            output = []
            activation.meta["quantization_annotation"].input_qspec_map = {}

        return PartitionAnchors(
            inputs=[(addmm_node, NodeArgsIdx(1))],
            weights=[(addmm_node, NodeArgsIdx(2))],
            biases=[(addmm_node, NodeArgsIdx(0), bias_qspec)],
            output=output,
        )


class AddTensorPattern(QuantizationPattern):
    """
    Quantization pattern for Add Tensor quantization. Accepts 1 or 2 input nodes.

    Basic quantization for all inputs and output.
    """

    def partition_types(self) -> list[OpOverload]:
        return [torch.ops.aten.add.Tensor]

    def get_anchors(
        self, gm: fx.GraphModule, fused_partition: list[fx.GraphModule]
    ) -> PartitionAnchors | None:
        node = fused_partition[0].nodes[-1]
        inputs = [(node, NodeArgsIdx(0))]
        if len(fused_partition[0].input_nodes) == 2:
            inputs = [(node, NodeArgsIdx(0)), (node, NodeArgsIdx(1))]

        return PartitionAnchors(
            inputs=inputs,
            weights=[],
            biases=[],
            output=[(node,)],
        )


class AddTensorInPlacePattern(AddTensorPattern):
    """
    Quantization pattern for the inplace version of Add Tensor (torch.Tensor.add_).
    """

    def partition_types(self) -> list[OpOverload]:
        return [torch.ops.aten.add_.Tensor]


class AmaxPattern(SharedSpecPattern):
    """
    Quantizer for Amax operator.
    """

    def partition_types(self):
        return [torch.ops.aten.amax.default]


class AminPattern(SharedSpecPattern):
    """
    Quantizer for Amin operator.
    """

    def partition_types(self):
        return [torch.ops.aten.amin.default]


class BMMPattern(QuantizationPattern):
    """
    Quantizer for BatchMatMul operator.
    """

    def partition_types(self) -> list[OpOverload]:
        return [torch.ops.aten.bmm.default]

    def get_anchors(
        self, gm: fx.GraphModule, fused_partition: list[fx.GraphModule]
    ) -> PartitionAnchors | None:
        bmm_node = fused_partition[0].nodes[-1]

        # Use per_tensor_symmetric to enforce zero_point=0 for both inputs
        observer_or_fake_quant_ctr = (
            FakeQuantize.with_args(observer=MovingAverageMinMaxObserver)
            if self.is_qat
            else MinMaxObserver
        )
        input_quantization_spec = QuantizationSpec(
            dtype=torch.int8,
            observer_or_fake_quant_ctr=observer_or_fake_quant_ctr,
            quant_min=-127,
            quant_max=127,
            qscheme=torch.per_tensor_symmetric,  # Neutron requires the inputs to have zero point = 0.
        )

        return PartitionAnchors(
            inputs=[
                (bmm_node, NodeArgsIdx(0), input_quantization_spec),
                (bmm_node, NodeArgsIdx(1), input_quantization_spec),
            ],
            biases=[],
            output=[(bmm_node,)],
        )


class SubTensorPattern(QuantizationPattern):
    """
    Quantization pattern for Sub Tensor quantization. Accepts 1 or 2 input nodes.

    Basic quantization for all inputs and output.
    """

    def partition_types(self) -> list[OpOverload]:
        return [torch.ops.aten.sub.Tensor]

    def get_anchors(
        self, gm: fx.GraphModule, fused_partition: list[fx.GraphModule]
    ) -> PartitionAnchors | None:
        node = fused_partition[0].nodes[-1]
        inputs = [(node, NodeArgsIdx(0))]
        if len(fused_partition[0].input_nodes) == 2:
            inputs = [(node, NodeArgsIdx(0)), (node, NodeArgsIdx(1))]

        return PartitionAnchors(
            inputs=inputs,
            weights=[],
            biases=[],
            output=[(node,)],
        )


class SubTensorInPlacePattern(SubTensorPattern):
    """
    Quantization pattern for the inplace version of Sub Tensor (torch.Tensor.sub_).
    """

    def partition_types(self) -> list[OpOverload]:
        return [torch.ops.aten.sub_.Tensor]


class AvgPool1DPattern(SharedSpecPattern):
    """
    Quantizer for AvgPool1D operator.
    """

    def partition_types(self):
        return [torch.ops.aten.avg_pool1d.default]


class AvgPool2DPattern(SharedSpecPattern):
    """
    Quantizer for AvgPool2D operator.
    """

    def partition_types(self):
        return [torch.ops.aten.avg_pool2d.default]


class CatPattern(QuantizationPattern):
    """
    Quantizer for the Cat operator. The pattern is designed for the `NeutronAtenQuantizer`.

    The node can have an arbitrary number of inputs, which are all quantized.
    """

    def partition_types(self) -> list[OpOverload]:
        return [torch.ops.aten.cat.default]

    def get_anchors(
        self, gm: fx.GraphModule, fused_partition: list[fx.GraphModule]
    ) -> PartitionAnchors | None:
        node = fused_partition[0].nodes[-1]

        quantized_input = None
        for prev_node in node.args[0]:
            if Q_ANNOTATION_KEY in prev_node.meta:
                quantized_input = prev_node
                break

        if quantized_input is not None:
            inputs = []
            for idx, _ in enumerate(node.args[0]):
                inputs.append(
                    (node, NodeArgsIdx(0, idx), SharedQuantizationSpec(quantized_input))
                )
            outputs = [(node, SharedQuantizationSpec(quantized_input))]

        else:
            # No previous node was quantized => we are not able to share q-params. The conversion to IR will have to
            #  re-quantize the inputs if necessary.
            inputs = [(node, NodeArgsIdx(0, idx)) for idx in range(len(node.args[0]))]
            outputs = [(node,)]

        return PartitionAnchors(
            inputs=inputs,
            weights=[],
            biases=[],
            output=outputs,
        )


class ClampPattern(QuantizationPattern):
    """Quantizer for the `aten.clamp.default` operator."""

    def __init__(self, neutron_quantizer, is_qat=False):
        super().__init__(is_qat)
        self.neutron_quantizer = neutron_quantizer

    def partition_types(self):
        return [torch.ops.aten.clamp.default]

    def get_anchors(
        self, gm: fx.GraphModule, fused_partition: list[fx.GraphModule]
    ) -> PartitionAnchors | None:
        node = fused_partition[0].nodes[-1]

        if not ClampConverter._is_convertible_to_relu(node):
            return SharedSpecPattern.get_shared_spec_anchors(gm, fused_partition)
        else:
            return SingleInputBasicPattern.get_single_input_anchors(gm, fused_partition)


def _is_batch_norm(node_: Node) -> bool:
    return node_.op == "call_function" and node_.target in [
        torch.ops.aten.batch_norm.default,
        torch.ops.aten.native_batch_norm.default,
        torch.ops.aten._native_batch_norm_legit_no_training.default,
    ]


class ConvPattern(QuantizationPattern):
    def __init__(self, neutron_quantizer, is_qat: bool = False):
        super().__init__(is_qat=is_qat)

        self.neutron_quantizer = neutron_quantizer
        self.neutron_target_info = (
            self.neutron_quantizer.neutron_target_spec.neutron_target_info
        )

    @abstractmethod
    def partition_types(self) -> list[OpOverload]:
        pass

    def get_anchors(
        self, gm: fx.GraphModule, fused_partition: list[fx.GraphModule]
    ) -> PartitionAnchors:
        conv_node = fused_partition[0].nodes[-1]

        bias_quantization_qspec = DerivedQuantizationSpec(
            derived_from=[
                (conv_node.args[0], conv_node),
                (conv_node.args[1], conv_node),
            ],
            derive_qparams_fn=get_bias_qparams,
            dtype=torch.int32,
            quant_min=-(2**31) + 1,
            quant_max=2**31 - 1,
            qscheme=torch.per_channel_symmetric,
            ch_axis=0,
        )

        weight_observer_or_fake_quant_ctr = (
            FakeQuantize.with_args(observer=MovingAveragePerChannelMinMaxObserver)
            if self.is_qat
            else PerChannelMinMaxObserver
        )
        weight_quantization_spec = QuantizationSpec(
            dtype=torch.int8,
            observer_or_fake_quant_ctr=weight_observer_or_fake_quant_ctr,
            quant_min=-127,
            quant_max=127,
            qscheme=torch.per_channel_symmetric,
            ch_axis=0,
        )

        # Keep bias empty if not supplied
        bias = []
        if len(conv_node.args) > 2 and conv_node.args[2] is not None:
            bias = [(conv_node, NodeArgsIdx(2), bias_quantization_qspec)]

        # If the following node is a fusable activation, quantize together with activation
        output = [(conv_node,)]
        if len(conv_node.users) == 1 and (
            self.neutron_target_info.is_supported_fused_activation__aten(
                activation := next(iter(conv_node.users))
            )
            or (
                self.is_qat
                and _is_batch_norm(activation)
                and self.neutron_target_info.is_supported_fused_activation__aten(
                    activation := next(iter(activation.users))
                )
            )
        ):
            activation_quantizer = self.neutron_quantizer.op_to_quantizer[
                activation.target
            ]
            activation_quantizer.annotate(gm)
            output = []
            activation.meta["quantization_annotation"].input_qspec_map = {}

            if isinstance(bn := next(iter(conv_node.users)), Node) and _is_batch_norm(
                bn
            ):
                bn_quantizer = self.neutron_quantizer.op_to_quantizer[bn.target]
                bn_quantizer.annotate(gm)
                bn.meta["quantization_annotation"].input_qspec_map = {}
                bn.meta["quantization_annotation"].output_qspec = None

        # In order for QAT to be numerically correct, there should be no quantization between
        # convolution node and batch norm node.
        if self.is_qat:
            conv_users = conv_node.users
            possibly_bn = list(conv_users.keys())[0] if len(conv_users) == 1 else None
            if possibly_bn and _is_batch_norm(possibly_bn):
                output = []

        return PartitionAnchors(
            inputs=[(conv_node, NodeArgsIdx(0))],
            weights=[(conv_node, NodeArgsIdx(1), weight_quantization_spec)],
            biases=bias,
            output=output,
        )


class Conv2dPattern(ConvPattern):
    def partition_types(self) -> list[OpOverload]:
        return [torch.ops.aten.conv2d.default]


class Conv2dPatternPadding(ConvPattern):
    def partition_types(self) -> list[OpOverload]:
        return [torch.ops.aten.conv2d.padding]


class ConvTranspose2dPattern(QuantizationPattern):
    def __init__(self, neutron_quantizer, is_qat: bool = False):
        super().__init__(is_qat=is_qat)

        self.neutron_quantizer = neutron_quantizer
        self.neutron_target_info = (
            self.neutron_quantizer.neutron_target_spec.neutron_target_info
        )

    def partition_types(self) -> list[OpOverload]:
        return [torch.ops.aten.conv_transpose2d.input]

    def get_anchors(
        self, gm: fx.GraphModule, fused_partition: list[fx.GraphModule]
    ) -> PartitionAnchors:
        conv_node = fused_partition[0].nodes[-1]

        # When `groups` > 1, the per-channel weight qparams have shape (`out_channels` / `groups`),
        # but bias qparams have shape (`out_channels`) - not divided by `groups`.
        # So the weight qparams must be expanded to match the shape correctly.
        groups = 1 if len(conv_node.args) < 7 else conv_node.args[6]
        if groups > 1:
            out_channels = conv_node.meta["val"].shape[1]
            derive_qparams_fn = partial(
                get_bias_qparams_transp_conv, out_channels=out_channels
            )

        else:
            derive_qparams_fn = get_bias_qparams

        bias_quantization_qspec = DerivedQuantizationSpec(
            derived_from=[
                (conv_node.args[0], conv_node),
                (conv_node.args[1], conv_node),
            ],
            derive_qparams_fn=derive_qparams_fn,
            dtype=torch.int32,
            quant_min=-(2**31) + 1,
            quant_max=2**31 - 1,
            qscheme=torch.per_channel_symmetric,
            ch_axis=0,
        )

        w_ch_axis = 1
        weight_observer_or_fake_quant_ctr = (
            FakeQuantize.with_args(
                observer=MovingAveragePerChannelMinMaxObserver, ch_axis=w_ch_axis
            )
            if self.is_qat
            else PerChannelMinMaxObserver.with_args(ch_axis=w_ch_axis)
        )
        weight_quantization_spec = QuantizationSpec(
            dtype=torch.int8,
            observer_or_fake_quant_ctr=weight_observer_or_fake_quant_ctr,
            quant_min=-127,
            quant_max=127,
            qscheme=torch.per_channel_symmetric,
            ch_axis=w_ch_axis,
        )

        # Keep bias empty if not supplied
        bias = []
        if len(conv_node.args) > 2 and conv_node.args[2] is not None:
            bias = [(conv_node, NodeArgsIdx(2), bias_quantization_qspec)]

        # If the following node is a fusable activation, quantize together with activation
        output = [(conv_node,)]
        if len(
            conv_node.users
        ) == 1 and self.neutron_target_info.is_supported_fused_activation__aten(
            activation := next(iter(conv_node.users))
        ):
            activation_quantizer = self.neutron_quantizer.op_to_quantizer[
                activation.target
            ]
            activation_quantizer.annotate(gm)
            output = []
            activation.meta["quantization_annotation"].input_qspec_map = {}

        # In order for QAT to be numerically correct, there should be no quantization between
        # convolution node and batch norm node.
        if self.is_qat:
            conv_users = conv_node.users
            possibly_bn = list(conv_users.keys())[0] if len(conv_users) == 1 else None
            if possibly_bn and _is_batch_norm(possibly_bn):
                output = []

        return PartitionAnchors(
            inputs=[(conv_node, NodeArgsIdx(0))],
            weights=[(conv_node, NodeArgsIdx(1), weight_quantization_spec)],
            biases=bias,
            output=output,
        )


class DropoutPattern(SharedSpecPattern):
    """
    Quantizer for Dropout operator.
    """

    def partition_types(self):
        return [torch.ops.aten.dropout.default]


class ExpPattern(SharedSpecPattern):
    """
    Quantizer for Exp operator.
    """

    def partition_types(self):
        return [torch.ops.aten.exp.default]


class FlattenPattern(SharedSpecPattern):
    """
    Quantizer for Flatten operator.
    """

    def partition_types(self):
        return [torch.ops.aten.flatten.using_ints]


class HardSwishPattern(SingleInputBasicPattern):
    """
    Quantizer for HardSwish operator.
    """

    def partition_types(self):
        return [torch.ops.aten.hardswish.default]


class HardSwishInPlacePattern(SingleInputBasicPattern):
    """
    Quantizer for HardSwish operator with param inplace=True.
    """

    def partition_types(self):
        return [torch.ops.aten.hardswish_.default]


class HardTanhPattern(SingleInputBasicPattern):
    """
    Quantizer for HardTanh operator.
    """

    def partition_types(self):
        return [torch.ops.aten.hardtanh.default]

    def get_anchors(
        self, gm: fx.GraphModule, fused_partition: list[fx.GraphModule]
    ) -> PartitionAnchors | None:
        node = fused_partition[0].nodes[-1]

        if not HardTanhConverter._is_convertible_to_relu(node):
            return SharedSpecPattern.get_shared_spec_anchors(gm, fused_partition)
        else:
            return SingleInputBasicPattern.get_single_input_anchors(gm, fused_partition)

    def replacement_op(self):
        raise AssertionError()


class HardTanhInPlacePattern(HardTanhPattern):
    """
    Quantizer for HardTanh operator with param inplace=True.
    """

    def partition_types(self):
        return [torch.ops.aten.hardtanh_.default]


class LeakyReluPattern(SingleInputBasicPattern):
    """Quantizer for the `aten.leaky_relu.default` operator."""

    def partition_types(self):
        return [torch.ops.aten.leaky_relu.default]


class LeakyReluInPlacePattern(SingleInputBasicPattern):
    """Quantizer for the `aten.leaky_relu.default` operator, with the parameter `inplace=True`."""

    def partition_types(self):
        return [torch.ops.aten.leaky_relu_.default]


class LinearPattern(QuantizationPattern):
    def __init__(self, neutron_quantizer, is_qat: bool = False):
        super().__init__(is_qat=is_qat)

        self.neutron_quantizer = neutron_quantizer
        self.neutron_target_info = (
            self.neutron_quantizer.neutron_target_spec.neutron_target_info
        )

    def partition_types(self) -> list[OpOverload]:
        return [torch.ops.aten.linear.default]

    def get_anchors(
        self, gm: fx.GraphModule, fused_partition: list[fx.GraphModule]
    ) -> PartitionAnchors:
        linear_node = fused_partition[0].nodes[-1]

        bias_qspec = DerivedQuantizationSpec(
            derived_from=[
                (linear_node.args[0], linear_node),
                (linear_node.args[1], linear_node),
            ],
            derive_qparams_fn=get_bias_qparams,
            dtype=torch.int32,
            quant_min=-(2**31),
            quant_max=2**31 - 1,
            qscheme=torch.per_tensor_affine,
        )

        # Keep bias empty if not supplied
        bias = []
        if len(linear_node.args) > 2:
            bias = [(linear_node, NodeArgsIdx(2), bias_qspec)]

        # If the following node is a fusable activation, quantize together with activation
        output = [(linear_node,)]
        if (
            len(linear_node.users) == 1
            and len(linear_node.meta["val"].shape) <= 2
            and self.neutron_target_info.is_supported_fused_activation__aten(
                activation := next(iter(linear_node.users))
            )
        ):
            activation_quantizer = self.neutron_quantizer.op_to_quantizer[
                activation.target
            ]
            activation_quantizer.annotate(gm)
            output = []
            activation.meta["quantization_annotation"].input_qspec_map = {}

        # In order for QAT to be numerically correct, there should be no quantization between
        # linear node and batch norm node.
        if self.is_qat:
            linear_users = linear_node.users
            possibly_bn = (
                list(linear_users.keys())[0] if len(linear_users) == 1 else None
            )
            if possibly_bn and _is_batch_norm(possibly_bn):
                output = []

        return PartitionAnchors(
            inputs=[(linear_node, NodeArgsIdx(0))],
            weights=[(linear_node, NodeArgsIdx(1))],
            biases=bias,
            output=output,
        )


class LogPattern(SingleInputBasicPattern):
    """Quantizer for the `aten.log.default` operator."""

    def partition_types(self):
        return [torch.ops.aten.log.default]


class MaximumPattern(SharedSpecMultipleInputPattern):
    """
    Quantization pattern for Maximum quantization. Accepts 1 or 2 input nodes.

    Basic quantization for all inputs and output.
    """

    def partition_types(self) -> list[OpOverload]:
        return [torch.ops.aten.maximum.default]


class MaxPool1DPattern(SharedSpecPattern):
    """Quantizer for the MaxPool1D operator."""

    def partition_types(self):
        return [torch.ops.aten.max_pool1d.default]


class MaxPool2DPattern(SharedSpecPattern):
    """Quantizer for the MaxPool2D operator."""

    def partition_types(self):
        return [torch.ops.aten.max_pool2d.default]


class MeanDimPattern(SharedSpecPattern):
    """
    Quantizer for Mean Dim operator.
    """

    def partition_types(self):
        return [torch.ops.aten.mean.dim]


class MinimumPattern(SharedSpecMultipleInputPattern):
    """
    Quantization pattern for Minimum quantization. Accepts 1 or 2 input nodes.

    Basic quantization for all inputs and output.
    """

    def partition_types(self) -> list[OpOverload]:
        return [torch.ops.aten.minimum.default]


class MmPattern(QuantizationPattern):
    def __init__(self, neutron_quantizer, is_qat: bool = False):
        super().__init__(is_qat=is_qat)

        self.neutron_quantizer = neutron_quantizer
        self.neutron_target_info = (
            self.neutron_quantizer.neutron_target_spec.neutron_target_info
        )

    def partition_types(self) -> list[OpOverload]:
        return [torch.ops.aten.mm.default]

    def get_anchors(
        self, gm: fx.GraphModule, fused_partition: list[fx.GraphModule]
    ) -> PartitionAnchors:
        mm_node = fused_partition[0].nodes[-1]

        # If the following node is a fusable activation, quantize together with activation
        output = [(mm_node,)]
        if len(
            mm_node.users
        ) == 1 and self.neutron_target_info.is_supported_fused_activation__aten(
            activation := next(iter(mm_node.users))
        ):
            activation_quantizer = self.neutron_quantizer.op_to_quantizer[
                activation.target
            ]
            activation_quantizer.annotate(gm)
            output = []
            activation.meta["quantization_annotation"].input_qspec_map = {}

        return PartitionAnchors(
            inputs=[(mm_node, NodeArgsIdx(0))],
            weights=[(mm_node, NodeArgsIdx(1))],
            biases=[],
            output=output,
        )


class MulTensorPattern(QuantizationPattern):
    """
    Quantization pattern for Mul Tensor quantization. Accepts 1 or 2 input nodes.

    Neutron requires a zero point of 0 for at least one input of a Mul, and for broadcasting it must be the smaller
    input. Only that input is quantized symmetrically, and the other input keeps the quantization of its producer.
    This avoids a requantization which would split the delegated partition. The smaller input is chosen by the number
    of elements, and the second input is used if they are equal.

    A Mul with a constant input is not quantized (and therefore not delegated), because Neutron currently supports
    constant inputs of Mul only in very limited cases. The exception is a constant with a single element (for example
    `x * 2.0` after the scalar is converted to a constant). It is handled like any other input: as the smaller input
    it is quantized symmetrically, and the other input keeps the quantization of its producer. Neutron accepts it
    regardless of its value, because all of its elements are identical.
    """

    def partition_types(self) -> list[OpOverload]:
        return [torch.ops.aten.mul.Tensor]

    def get_anchors(
        self, gm: fx.GraphModule, fused_partition: list[fx.GraphModule]
    ) -> PartitionAnchors | None:
        node = fused_partition[0].nodes[-1]
        args = node.args[:2]

        if not all(node_has_well_defined_shape(arg) for arg in args):
            return None

        shapes = [arg.meta["val"].shape for arg in args]

        if any(
            arg.op == "get_attr" and shape.numel() != 1
            for arg, shape in zip(args, shapes)
        ):
            return None

        observer_or_fake_quant_ctr = (
            FakeQuantize.with_args(observer=MovingAverageMinMaxObserver)
            if self.is_qat
            else MinMaxObserver
        )
        symmetric_qspec = QuantizationSpec(
            dtype=torch.int8,
            observer_or_fake_quant_ctr=observer_or_fake_quant_ctr,
            quant_min=-127,
            quant_max=127,
            qscheme=torch.per_tensor_symmetric,
        )

        symmetric_idx = 0 if shapes[0].numel() < shapes[1].numel() else 1
        inputs = [
            (
                (node, NodeArgsIdx(idx), symmetric_qspec)
                if idx == symmetric_idx
                else (node, NodeArgsIdx(idx))
            )
            for idx in range(2)
        ]

        return PartitionAnchors(
            inputs=inputs,
            weights=[],
            biases=[],
            output=[
                (node,),
            ],
        )


class MulTensorInPlacePattern(MulTensorPattern):
    """
    Quantization pattern for the inplace version of Mul Tensor (torch.Tensor.mul_).
    """

    def partition_types(self) -> list[OpOverload]:
        return [torch.ops.aten.mul_.Tensor]


class NegPattern(SharedSpecPattern):
    """
    Quantizer for the `aten.neg.default` operator.
    """

    def partition_types(self):
        return [torch.ops.aten.neg.default]


class PadPattern(SharedSpecPattern):
    """
    Quantizer for Pad operator.
    """

    def partition_types(self):
        return [torch.ops.aten.pad.default]


class PermutePattern(SharedSpecPattern):
    """
    Quantizer for Permute operator.
    """

    def partition_types(self):
        return [torch.ops.aten.permute.default]


class PReLUPattern(QuantizationPattern):
    """
    Quantizer for PReLU operator.
    """

    def partition_types(self) -> list[OpOverload]:
        return [torch.ops.aten.prelu.default]

    def get_anchors(
        self, gm: fx.GraphModule, fused_partition: list[fx.GraphModule]
    ) -> PartitionAnchors:
        node = fused_partition[0].nodes[-1]

        inputs = [(node, NodeArgsIdx(0))]
        weights = [(node, NodeArgsIdx(1))]
        output = [(node,)]

        return PartitionAnchors(
            inputs=inputs,
            weights=weights,
            biases=[],
            output=output,
        )


class TransposeIntPattern(SharedSpecPattern):
    """
    Quantizer for Transpose Int operator.
    """

    def partition_types(self) -> list[OpOverload]:
        return [torch.ops.aten.transpose.int]


class ReluPattern(SingleInputBasicPattern):
    """
    Quantizer for Relu operator.
    """

    def partition_types(self):
        return [torch.ops.aten.relu.default]


class ReluInPlacePattern(SingleInputBasicPattern):
    """
    Quantizer for Relu operator with param inplace=True.
    """

    def partition_types(self):
        return [torch.ops.aten.relu_.default]


class ReshapePattern(SharedSpecPattern):
    """
    Quantizer for Reshape operator.
    """

    def partition_types(self):
        return [torch.ops.aten.reshape.default]


class RsqrtPattern(SingleInputBasicPattern):
    """Quantizer for the `aten.rsqrt.default` operator."""

    def partition_types(self):
        return [torch.ops.aten.rsqrt.default]


class ViewPattern(SharedSpecPattern):
    """
    Quantizer for View operator.
    """

    def partition_types(self):
        return [torch.ops.aten.view.default]


class SliceTensorPattern(SharedSpecPattern):
    """
    Quantizer for Slice operator.
    """

    def partition_types(self):
        return [torch.ops.aten.slice.Tensor]


class SoftMaxPattern(QuantizationPattern):
    """
    Quantizer for Softmax operator.

    The quantization of Softmax output is fixed to scale 1/256, zero point -128, dtype int8.
    """

    def partition_types(self) -> list[OpOverload]:
        return [torch.ops.aten.softmax.int]

    def get_anchors(
        self, gm: fx.GraphModule, fused_partition: list[fx.GraphModule]
    ) -> PartitionAnchors:
        return get_anchors_for_fixed_quant_specs(
            fused_partition, scale=1.0 / 256.0, zero_point=-128, is_qat=self.is_qat
        )


class SigmoidPattern(QuantizationPattern):
    """
    Quantizer for Sigmoid operator.

    The quantization of Sigmoid output is fixed to scale 1/256, zero point -128, dtype int8.
    """

    def partition_types(self) -> list[OpOverload]:
        return [torch.ops.aten.sigmoid.default]

    def get_anchors(
        self, gm: fx.GraphModule, fused_partition: list[fx.GraphModule]
    ) -> PartitionAnchors:
        return get_anchors_for_fixed_quant_specs(
            fused_partition, scale=1.0 / 256.0, zero_point=-128, is_qat=self.is_qat
        )


class SqueezePattern(SharedSpecPattern):
    """
    Quantizer for the `aten.squeeze.default` operator.
    """

    def partition_types(self):
        return [torch.ops.aten.squeeze.default]


class SqueezeDimPattern(SharedSpecPattern):
    """
    Quantizer for the `aten.squeeze.dim` operator.
    """

    def partition_types(self):
        return [torch.ops.aten.squeeze.dim]


class SqueezeDimsPattern(SharedSpecPattern):
    """
    Quantizer for the `aten.squeeze.dims` operator.
    """

    def partition_types(self):
        return [torch.ops.aten.squeeze.dims]


class SumPattern(SharedSpecPattern):
    """
    Quantizer for the `aten.sum.default` operator.
    """

    def partition_types(self):
        return [torch.ops.aten.sum.default]


class SumDimIntListPattern(SharedSpecPattern):
    """
    Quantizer for the `aten.sum.dim_IntList` operator.
    """

    def partition_types(self):
        return [torch.ops.aten.sum.dim_IntList]


class TanhPattern(QuantizationPattern):
    """
    Quantizer for Tanh operator.

    The quantization of Tanh output is fixed to scale 1/128, zero point 0, dtype int8.
    """

    def partition_types(self):
        return [torch.ops.aten.tanh.default]

    def get_anchors(
        self, gm: fx.GraphModule, fused_partition: list[fx.GraphModule]
    ) -> PartitionAnchors:
        return get_anchors_for_fixed_quant_specs(
            fused_partition, scale=1.0 / 128.0, zero_point=0, is_qat=self.is_qat
        )


class TanhInPlacePattern(QuantizationPattern):
    """
    Quantizer for inplace version of Tanh operator (torch.tanh_).

    The quantization of Tanh output is fixed to scale 1/128, zero point 0, dtype int8.
    """

    def partition_types(self):
        return [torch.ops.aten.tanh_.default]

    def get_anchors(
        self, gm: fx.GraphModule, fused_partition: list[fx.GraphModule]
    ) -> PartitionAnchors:
        return get_anchors_for_fixed_quant_specs(
            fused_partition, scale=1.0 / 128.0, zero_point=0, is_qat=self.is_qat
        )


class UnsqueezePattern(SharedSpecPattern):
    """Quantizer for the `aten.unsqueeze.default` operator."""

    def partition_types(self):
        return [torch.ops.aten.unsqueeze.default]


class UpsampleBilinear2DPattern(SharedSpecPattern):
    """
    Quantizer for `aten.upsample_bilinear2d.vec` operator.
    """

    def partition_types(self):
        return [torch.ops.aten.upsample_bilinear2d.vec]


class UpsampleNearest2DPattern(SharedSpecPattern):
    """
    Quantizer for `aten.upsample_nearest2d.vec` operator.
    """

    def partition_types(self):
        return [torch.ops.aten.upsample_nearest2d.vec]


class ActivationsConcatClusterPattern(QuantizationPattern):
    """
    Quantizer for activations concat cluster pattern.

    The quantizer matches a pattern where concat node is preceded by activation nodes preceded by Conv 2D or Linear.
    All activation nodes quantization parameters must be the same. Only activations, that have support for fusion
    to preceding compute node on Neutron are allowed. This cluster is usually produced by MoveActivationBeforeConcat
    pass. Cluster schema:

            │                     │
     ┌──────▼──────┐       ┌──────▼──────┐
     │ aten.conv2d │  ...  │ aten.conv2d │
     └──────┬──────┘       └──────┬──────┘
            │                     │
      ┌─────▼─────┐         ┌─────▼─────┐
      │ aten.relu │   ...   │ aten.relu │
      └─────┬─────┘         └─────┬─────┘
            └───────┐     ┌───────┘
                 ┌──▼─────▼─┐
                 │ aten.cat │
                 └────┬─────┘
                      │
    """

    def __init__(self, neutron_quantizer, is_qat: bool = False):
        super().__init__(is_qat=is_qat)

        self.neutron_quantizer = neutron_quantizer
        self.neutron_target_info = (
            self.neutron_quantizer.neutron_target_spec.neutron_target_info
        )

    @staticmethod
    def _all_activations_are_equal(activations: list[Node]) -> bool:
        first_input_node = activations[0]
        hardtanh_t = [
            torch.ops.aten.hardtanh.default,
            torch.ops.aten.hardtanh_.default,
        ]
        relu_t = [
            torch.ops.aten.relu.default,
            torch.ops.aten.relu_.default,
        ]
        tanh_t = [
            torch.ops.aten.tanh.default,
            torch.ops.aten.tanh_.default,
        ]

        def _activations_are_equal(activation1: Node, activation2: Node) -> bool:
            if (  # Targets are equal also with their inplace variants
                (activation1.target in hardtanh_t and activation2.target in hardtanh_t)
                or (activation1.target in relu_t and activation2.target in relu_t)
                or (activation1.target in tanh_t and activation2.target in tanh_t)
                or (
                    activation1.target == torch.ops.aten.sigmoid.default
                    and activation2.target == torch.ops.aten.sigmoid.default
                )
            ):
                return True
            elif (  # Hardtanh with min_val 0 and max_val 'inf' is equal to Relu
                activation1.target in hardtanh_t
                and activation1.args[1:] == (0.0, float("inf"))
                and activation2.target in relu_t
            ) or (
                activation1.target in relu_t
                and activation2.target in hardtanh_t
                and activation2.args[1:] == (0.0, float("inf"))
            ):
                return True
            else:
                return False

        return all(
            _activations_are_equal(activation, first_input_node)
            for activation in activations
        )

    def partition_types(self) -> list[OpOverload]:
        return [torch.ops.aten.cat.default]

    def get_anchors(
        self, gm: fx.GraphModule, fused_partition: list[fx.GraphModule]
    ) -> PartitionAnchors | None:
        cat_node = fused_partition[0].nodes[-1]

        # Check all cat inputs are supported activations
        if not all(
            self.neutron_target_info.is_supported_fused_activation__aten(input_node)
            for input_node in cat_node.all_input_nodes
        ):
            return None

        # Check all cat inputs are equal activations
        if not self._all_activations_are_equal(cat_node.all_input_nodes):
            return None

        # Check compute nodes are Conv 2D or Linear
        if not all(
            self.neutron_target_info.is_fusable_conv_or_linear__aten(compute_node)
            for input_node in cat_node.all_input_nodes
            for compute_node in input_node.all_input_nodes
        ):
            return None

        # Annotate compute nodes
        for input_node in cat_node.all_input_nodes:
            for compute_node in input_node.all_input_nodes:
                if compute_node.target not in self.neutron_quantizer.op_to_quantizer:
                    return None
                compute_node_quantizer = self.neutron_quantizer.op_to_quantizer[
                    compute_node.target
                ]
                compute_node_quantizer.annotate(gm)
                del compute_node.meta["quantization_annotation"].output_qspec

        # Annotate activations
        for input_node in cat_node.all_input_nodes:
            if input_node.target not in self.neutron_quantizer.op_to_quantizer:
                return None
            activation_quantizer = self.neutron_quantizer.op_to_quantizer[
                input_node.target
            ]
            activation_quantizer.annotate(gm)
            input_node.meta["quantization_annotation"].input_qspec_map = {}

        # Annotate cat node
        inputs = []
        first_input_node = cat_node.all_input_nodes[0]
        for idx in range(len(cat_node.all_input_nodes)):
            inputs.append(
                (
                    cat_node,
                    NodeArgsIdx(0, idx),
                    SharedQuantizationSpec(first_input_node),
                )
            )
        outputs = [(cat_node, SharedQuantizationSpec(first_input_node))]

        return PartitionAnchors(
            inputs=inputs,
            weights=[],
            biases=[],
            output=outputs,
        )
