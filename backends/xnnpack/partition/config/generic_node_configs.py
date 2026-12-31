# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-unsafe

import logging
import math
from typing import cast, List, Optional

import numpy as np
import torch
from executorch.backends.xnnpack.partition.config.xnnpack_config import (
    ConfigPrecisionType,
    XNNPartitionerConfig,
)
from executorch.backends.xnnpack.utils.quant_utils import is_dequant, is_quant
from executorch.backends.xnnpack.utils.utils import (
    get_input_node,
    get_param_tensor,
    is_dtype_cast,
    is_foldable_broadcast_operand,
    is_param_node,
    normalize_mean_dims,
    normalize_pool2d_args,
    why_not_x2_nearest_upsample,
)
from executorch.exir.backend.canonical_partitioners.config_partitioner import (
    format_target_name,
)
from executorch.exir.backend.utils import is_shape_dynamic, WhyNoPartition
from torch._subclasses.fake_tensor import FakeTensor
from torch.export import ExportedProgram
from torch.fx.experimental.symbolic_shapes import free_symbols

logger = logging.getLogger(__name__)
why = WhyNoPartition(logger=logger)


def _get_q_dq_quantization_params(
    node: torch.fx.Node,
) -> tuple[tuple[str, object], ...]:
    params = []
    for index, argument in enumerate(node.target._schema.arguments):
        # These are dequant-only floating output types. The quantized storage
        # dtype remains part of the parameters and must match.
        if index == 0 or argument.name in {"out_dtype", "output_dtype"}:
            continue
        value = (
            node.args[index]
            if index < len(node.args)
            else node.kwargs.get(argument.name, argument.default_value)
        )
        params.append((argument.name, value))
    return tuple(params)


def _q_dq_quantization_param_values_match(
    dequant_value: object,
    quant_value: object,
    ep: ExportedProgram,
) -> bool:
    if isinstance(dequant_value, torch.fx.Node) and is_param_node(ep, dequant_value):
        dequant_value = get_param_tensor(ep, dequant_value)
    if isinstance(quant_value, torch.fx.Node) and is_param_node(ep, quant_value):
        quant_value = get_param_tensor(ep, quant_value)

    # to_backend replaces state tensors with data-less FakeTensors before
    # partitioning, so only object identity is safely comparable in that path.
    if isinstance(dequant_value, FakeTensor) or isinstance(quant_value, FakeTensor):
        return dequant_value is quant_value

    if isinstance(dequant_value, torch.Tensor) or isinstance(quant_value, torch.Tensor):
        return (
            isinstance(dequant_value, torch.Tensor)
            and isinstance(quant_value, torch.Tensor)
            and torch.equal(dequant_value, quant_value)
        )
    if isinstance(dequant_value, (list, tuple)) or isinstance(
        quant_value, (list, tuple)
    ):
        return (
            isinstance(dequant_value, (list, tuple))
            and isinstance(quant_value, (list, tuple))
            and len(dequant_value) == len(quant_value)
            and all(
                _q_dq_quantization_param_values_match(
                    dequant_element, quant_element, ep
                )
                for dequant_element, quant_element in zip(dequant_value, quant_value)
            )
        )
    return dequant_value == quant_value


def _folded_qdq_params_match(
    node: torch.fx.Node, ep: ExportedProgram, *, require_static_per_tensor: bool = False
) -> bool:
    # Only a single-user dq -> op -> q is folded into a quantized op.
    dequant_nodes = node.all_input_nodes
    if not all(is_dequant(n) for n in dequant_nodes) or len(node.users) != 1:
        return True
    quant_node = next(iter(node.users))
    if not is_quant(quant_node):
        return True

    if require_static_per_tensor and (
        any(
            format_target_name(n.target.__name__) != "dequantize_per_tensor.default"
            for n in dequant_nodes
        )
        or format_target_name(quant_node.target.__name__)
        != "quantize_per_tensor.default"
    ):
        return False

    return all(_q_dq_params_match(n, quant_node, ep) for n in dequant_nodes)


def _q_dq_params_match(
    dequant_node: torch.fx.Node, quant_node: torch.fx.Node, ep: ExportedProgram
) -> bool:
    dequant_params = _get_q_dq_quantization_params(dequant_node)
    quant_params = _get_q_dq_quantization_params(quant_node)
    if len(dequant_params) != len(quant_params):
        return False

    for (dequant_name, dequant_value), (quant_name, quant_value) in zip(
        dequant_params, quant_params
    ):
        if dequant_name != quant_name:
            return False
        if not _q_dq_quantization_param_values_match(dequant_value, quant_value, ep):
            return False

    return True


class GenericNodePartitionerConfig(XNNPartitionerConfig):
    def __init__(self, fused_act: Optional[List[str]] = None, **kwargs):
        """
        fused_act is a list of node target names that can be fused with this
        node under quantization
        """
        self.fused_acts = fused_act or []
        super().__init__(**kwargs)

    def check_constraints(self, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        return self.check_common_constraints(node, ep)

    def _can_copy_quantized_values(
        self, node: torch.fx.Node, ep: ExportedProgram
    ) -> bool:
        """
        XNNPACK runs the ops that call this on the quantized values without
        requantizing them, so it rejects inputs and an output with different
        qparams.
        """
        if (
            ConfigPrecisionType.STATIC_QUANT in self.enabled_precision_types
            and not _folded_qdq_params_match(node, ep, require_static_per_tensor=True)
        ):
            why(
                node,
                reason="input and output must have the same static per-tensor qparams",
            )
            return False
        return True

    def get_node_and_deps(
        self, node: torch.fx.Node, ep: ExportedProgram
    ) -> List[torch.fx.Node]:
        deps = [node]
        quantized_deps = []
        if ConfigPrecisionType.STATIC_QUANT in self.enabled_precision_types:
            # try to partition dequant inputs and quant outputs if static quant is enabled
            if [(is_dequant(dq_input)) for dq_input in node.all_input_nodes].count(
                False
            ):
                # if not all inputs are dequant nodes then it isn't quantized
                return deps

            quantized_deps.extend(node.all_input_nodes)

            # ensure the node has only one user to enforce quantized pattern
            # (dq -> node -> fused act (optional) -> q)
            if len(node.users) != 1:
                return deps

            # check if quantized pattern has fused activation
            node_output = list(node.users)[0]
            if (
                node_output.op == "call_function"
                and format_target_name(node_output.target.__name__) in self.fused_acts
            ):
                quantized_deps.append(node_output)
                fused_out_users = list(node_output.users.keys())
                if len(fused_out_users) == 1:
                    node_output = fused_out_users[0]

            if not is_quant(node_output):
                # Expected node --> fused_act (optional) --> dequant
                return deps

            quantized_deps.append(node_output)

        return deps + quantized_deps


class BroadcastBinaryConfig(GenericNodePartitionerConfig):
    """
    A binary op whose rank < 4 constant operands are delegated with it, so
    they are serialized as constant data and laid out as NHWC ahead of time
    instead of being reshaped and transposed at every inference. Any other
    constant operand stays a delegate input, as for every other op.
    """

    def get_node_and_deps(
        self, node: torch.fx.Node, ep: ExportedProgram
    ) -> List[torch.fx.Node]:
        deps = super().get_node_and_deps(node, ep)
        return deps + [
            input_node
            for input_node in node.all_input_nodes
            if is_foldable_broadcast_operand(ep, input_node)
        ]


class QuantizedPerTensorConfig(GenericNodePartitionerConfig):
    target_name = "quantize_per_tensor.default"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.STATIC_QUANT]

    def get_node_and_deps(
        self, node: torch.fx.Node, ep: ExportedProgram
    ) -> List[torch.fx.Node]:
        return [node]


class DeQuantizedPerTensorConfig(GenericNodePartitionerConfig):
    target_name = "dequantize_per_tensor.default"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.STATIC_QUANT]

    def get_node_and_deps(
        self, node: torch.fx.Node, ep: ExportedProgram
    ) -> List[torch.fx.Node]:
        return [node]


class HardtanhConfig(GenericNodePartitionerConfig):
    target_name = "hardtanh.default"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32, ConfigPrecisionType.STATIC_QUANT]


class AddConfig(BroadcastBinaryConfig):
    target_name = "add.Tensor"

    def __init__(self, **kwargs):
        super().__init__(fused_act=["relu.default"], **kwargs)

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32, ConfigPrecisionType.STATIC_QUANT]

    def check_constraints(self, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        if not self.check_common_constraints(node, ep):
            return False
        # No support for add nodes with alpha != 1
        if "alpha" in node.kwargs and not np.isclose(
            node.kwargs["alpha"], 1.0, atol=1e-9, rtol=1e-9
        ):
            why(node, reason="Add node doesn't support alpha != 1")
            return False
        return True


class ReLUConfig(GenericNodePartitionerConfig):
    target_name = "relu.default"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32, ConfigPrecisionType.STATIC_QUANT]


class AbsConfig(GenericNodePartitionerConfig):
    target_name = "abs.default"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]


def _can_unsqueeze_unbatched_pool2d(node: torch.fx.Node) -> bool:
    """
    An unbatched pool2d is lowered between two reshapes, see Pool2dUnsqueezePass.
    """
    for val in (get_input_node(node, 0).meta["val"], node.meta["val"]):
        if val.dim() == 3 and sum(bool(free_symbols(d)) for d in val.shape) > 1:
            why(node, reason="XNNPACK reshape only supports one dynamic dimension")
            return False
    return True


class AvgPoolingConfig(GenericNodePartitionerConfig):
    target_name = "avg_pool2d.default"
    supports_bf16 = False

    def check_constraints(self, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        """
        XNNPACK does not support ceil_mode = True, or count_include_pad = True
        when the node has non-zero padding.
        Additionally, we only support divisor_override if divisor_override = pooling region
        """
        if not self.check_common_constraints(node, ep):
            return False

        if not _can_unsqueeze_unbatched_pool2d(node):
            return False

        args = node.args

        ceil_mode = False  # default is False
        if len(args) >= 5:
            ceil_mode = cast(bool, args[4])

        count_include_pad = True  # default is True
        if len(args) >= 6:
            count_include_pad = cast(bool, args[5])

        kernel_size, _, padding, _ = normalize_pool2d_args(node, has_dilation=False)
        pooling_region = kernel_size[0] * kernel_size[1]
        divisor_override = pooling_region  # Default divisor is pooling_region
        if len(args) >= 7:
            divisor_override = cast(int, args[6])

        if ceil_mode:
            why(node, reason="ceil mode is not supported")
            return False

        if count_include_pad and any(p != 0 for p in padding):
            why(
                node,
                reason="zero-padding in the averaging calculation is not supported",
            )
            return False

        if divisor_override != pooling_region:
            why(node, reason="divisor override is not supported")
            return False

        return True

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]


class CatConfig(GenericNodePartitionerConfig):
    target_name = "cat.default"

    def check_constraints(self, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        """
        Only support concatenation of 2 or more tensors. Concatenations of more
        than 5 tensors are split by DecomposeConcatenate during preprocessing.
        """
        if not self.check_common_constraints(node, ep):
            return False

        # all_input_nodes deduplicates, so cat([x, x]) has one input node.
        num_tensors = len(node.args[0])

        if num_tensors < 2:
            why(
                node,
                reason=f"only support concatenation of at least 2 tensors, got {num_tensors}",
            )
            return False

        return self._can_copy_quantized_values(node, ep)

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32, ConfigPrecisionType.STATIC_QUANT]


class CeilConfig(GenericNodePartitionerConfig):
    target_name = "ceil.default"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]


class CloneConfig(GenericNodePartitionerConfig):
    target_name = "clone.default"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]

    def check_constraints(self, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        if not self.check_common_constraints(node, ep):
            return False

        input_meta = node.args[0].meta["val"]
        output_meta = node.meta["val"]
        input_dim_order = list(input_meta.dim_order())
        output_dim_order = list(output_meta.dim_order())
        if input_dim_order != output_dim_order:
            why(node, reason="Only dim-order preserving clones are supported.")
            return False

        return True


class ClampConfig(GenericNodePartitionerConfig):
    target_name = "clamp.default"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32, ConfigPrecisionType.STATIC_QUANT]


class DivConfig(BroadcastBinaryConfig):
    target_name = "div.Tensor"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]


class EluConfig(GenericNodePartitionerConfig):
    target_name = "elu.default"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32, ConfigPrecisionType.STATIC_QUANT]

    def get_original_aten(self) -> Optional[torch._ops.OpOverload]:
        return torch.ops.aten.elu.default

    def check_constraints(self, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        if not self.check_common_constraints(node, ep):
            return False
        # XNNPACK's ELU has only alpha, stored in the compute dtype. An alpha
        # that overflows it gives NaN, and on x86 an infinite, zero or
        # subnormal alpha is also mishandled. SELU decomposes to elu with
        # scale != 1.
        alpha, scale, input_scale = (
            node.args[i] if len(node.args) > i else node.kwargs.get(name, 1)
            for i, name in enumerate(("alpha", "scale", "input_scale"), start=1)
        )
        finfo = torch.finfo(node.meta["val"].dtype)
        if (
            isinstance(alpha, bool)
            or not finfo.tiny <= alpha <= finfo.max
            or scale != 1
            or input_scale != 1
        ):
            why(
                node,
                reason="ELU only supports a positive normal alpha, scale = 1 and input_scale = 1",
            )
            return False
        return True


class SoftmaxConfig(GenericNodePartitionerConfig):
    target_name = "_softmax.default"

    def check_constraints(self, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        """
        Check that dim is always the last dim
        """
        if not self.check_common_constraints(node, ep):
            return False

        dim = cast(int, node.args[1])
        node_input = node.all_input_nodes[0]
        tensor_dims = node_input.meta["val"].dim()

        if not (dim == -1 or dim == tensor_dims - 1):
            why(
                node,
                reason=f"dim must be the last dim, got dim = {dim} for tensor of rank {tensor_dims}",
            )
            return False
        return True

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]


class PermuteConfig(GenericNodePartitionerConfig):
    target_name = "permute_copy.default"

    def check_constraints(self, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        return self.check_common_constraints(
            node, ep
        ) and self._can_copy_quantized_values(node, ep)

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32, ConfigPrecisionType.STATIC_QUANT]


class SigmoidConfig(GenericNodePartitionerConfig):
    target_name = "sigmoid.default"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]


class SiluConfig(GenericNodePartitionerConfig):
    target_name = "silu.default"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]

    def get_original_aten(self) -> Optional[torch._ops.OpOverload]:
        return torch.ops.aten.silu.default

    def check_constraints(self, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        if not self.check_common_constraints(node, ep):
            return False

        input_value = node.args[0].meta.get("val")
        output_value = node.meta.get("val")
        return (
            isinstance(input_value, torch.Tensor)
            and input_value.dtype == torch.float16
            and isinstance(output_value, torch.Tensor)
            and output_value.dtype == torch.float16
        )


class MishConfig(GenericNodePartitionerConfig):
    target_name = "mish.default"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]

    def get_original_aten(self) -> Optional[torch._ops.OpOverload]:
        return torch.ops.aten.mish.default

    def check_constraints(self, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        # The partitioner only tags the top-level graph. Leave Mish in control
        # flow subgraphs to the default decomposition.
        if node.graph is not ep.graph or not self.check_common_constraints(node, ep):
            return False
        x = get_input_node(node, 0).meta.get("val")
        # XNNPACK represents a scalar constant as [1], so broadcasting it with
        # a scalar input would change the output rank.
        return isinstance(x, torch.Tensor) and x.dtype == torch.float32 and x.dim() > 0


class MulConfig(BroadcastBinaryConfig):
    target_name = "mul.Tensor"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32, ConfigPrecisionType.STATIC_QUANT]


class MaximumConfig(BroadcastBinaryConfig):
    target_name = "maximum.default"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]


class MaxPool2dConfig(GenericNodePartitionerConfig):
    target_name = "max_pool2d.default"
    supports_bf16 = False

    def check_constraints(self, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        """
        XNNPACK's maxpool2d does not support ceil mode and requires stride <= kernel_size
        """
        if not self.check_common_constraints(node, ep):
            return False

        if not _can_unsqueeze_unbatched_pool2d(node):
            return False

        kernel_size, stride, _, _ = normalize_pool2d_args(node, has_dilation=True)
        is_ceil_mode = len(node.args) >= 6 and cast(bool, node.args[5])

        # Ceil mode is supported via op padding, which must be statically known.
        if is_ceil_mode and is_shape_dynamic(node):
            why(node, reason="ceil mode is not supported for dynamic shapes")
            return False

        if stride[0] > kernel_size[0] or stride[1] > kernel_size[1]:
            why(
                node,
                reason=f"stride ({stride}) must be less than or equal to kernel size ({kernel_size})",
            )
            return False

        return self._can_copy_quantized_values(node, ep)

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32, ConfigPrecisionType.STATIC_QUANT]

    def get_original_aten(self) -> Optional[torch._ops.OpOverload]:
        return torch.ops.aten.max_pool2d.default


class UpsampleBilinear2dConfig(GenericNodePartitionerConfig):
    target_name = "upsample_bilinear2d.vec"
    supports_bf16 = False

    def check_constraints(self, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        """
        XNNPACK's static_resize_bilinear does not support dynamic output sizes
        """
        if not self.check_common_constraints(node, ep):
            return False

        if is_shape_dynamic(node):
            why(node, reason="dynamic output sizes are not supported")
            return False

        # XNNPACK samples with input_size / output_size. Without align_corners,
        # ATen samples with 1 / scale_factor when one is given, which differs
        # unless input_size * scale_factor is an integer.
        align_corners = cast(
            bool,
            node.args[2] if len(node.args) > 2 else node.kwargs["align_corners"],
        )
        scale_factors = (
            node.args[3] if len(node.args) > 3 else node.kwargs.get("scale_factors")
        )
        if not align_corners and scale_factors is not None:
            input_sizes = get_input_node(node, 0).meta["val"].shape[-2:]
            output_sizes = node.meta["val"].shape[-2:]
            if any(
                not math.isclose(in_size * scale, out_size, abs_tol=1e-6)
                for in_size, out_size, scale in zip(
                    input_sizes, output_sizes, scale_factors
                )
            ):
                why(
                    node,
                    reason=f"input size * scale_factors {scale_factors} is not an integer",
                )
                return False
        return True

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]

    def get_original_aten(self) -> Optional[torch._ops.OpOverload]:
        return torch.ops.aten.upsample_bilinear2d.vec


class UpsampleNearest2dConfig(GenericNodePartitionerConfig):
    target_name = "upsample_nearest2d.vec"

    def check_constraints(self, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        if not self.check_common_constraints(node, ep):
            return False

        reason = why_not_x2_nearest_upsample(node)
        if reason is not None:
            why(node, reason=reason)
            return False
        return True

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32, ConfigPrecisionType.STATIC_QUANT]

    def get_original_aten(self) -> Optional[torch._ops.OpOverload]:
        return torch.ops.aten.upsample_nearest2d.vec


class ExpConfig(GenericNodePartitionerConfig):
    target_name = "exp.default"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]


class ViewCopyConfig(GenericNodePartitionerConfig):
    target_name = "view_copy.default"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32, ConfigPrecisionType.STATIC_QUANT]

    def check_constraints(self, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        """
        XNNPACK's static_reshape only supports 1 dynamic dimension.
        """
        if not self.check_common_constraints(node, ep):
            return False

        new_shape = node.args[1]

        # Check for symbolic dims. They aren't lowerable to XNNPACK currently.
        symbolic_dim_indices = [
            i for i, d in enumerate(new_shape) if not isinstance(d, int)
        ]
        if not all(isinstance(n, int) for n in new_shape):
            why(
                node,
                reason=f"Symbolic reshape is not supported. Output shape is {new_shape} and dims at {symbolic_dim_indices} are symbolic.",
            )
            return False

        dynamic_dim_indices = [i for i, d in enumerate(new_shape) if d == -1]
        if len(dynamic_dim_indices) > 1:
            why(
                node,
                reason=f"Only a single inferred dimension is supported. Output shape is {new_shape} and dims {dynamic_dim_indices} are inferred.",
            )
            return False

        return self._can_copy_quantized_values(node, ep)


class SqueezeDimsConfig(GenericNodePartitionerConfig):
    target_name = "squeeze_copy.dims"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32, ConfigPrecisionType.STATIC_QUANT]

    def check_constraints(self, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        if not self.check_common_constraints(node, ep):
            return False
        input_node = get_input_node(node, 0)
        if is_shape_dynamic(input_node):
            why(node, reason="Squeeze to a fixed reshape requires a static input shape")
            return False
        # Squeeze can move a per-channel axis. A folded reshape can only copy bytes.
        if not _folded_qdq_params_match(node, ep, require_static_per_tensor=True):
            why(
                node,
                reason="Quantized squeeze requires matching static per-tensor qparams",
            )
            return False
        return True


class FloorConfig(GenericNodePartitionerConfig):
    target_name = "floor.default"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]


class GeluConfig(GenericNodePartitionerConfig):
    target_name = "gelu.default"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]


class HardswishConfig(GenericNodePartitionerConfig):
    target_name = "hardswish.default"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]

    def get_original_aten(self) -> Optional[torch._ops.OpOverload]:
        return torch.ops.aten.hardswish.default


class LeakyReLUConfig(GenericNodePartitionerConfig):
    target_name = "leaky_relu.default"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]


class LogConfig(GenericNodePartitionerConfig):
    target_name = "log.default"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]


class TanhConfig(GenericNodePartitionerConfig):
    target_name = "tanh.default"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]


class ToDimOrderCopyConfig(GenericNodePartitionerConfig):
    target_name = "_to_dim_order_copy.default"

    def check_constraints(self, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        """
        Partitions dim order conversions, and fp32 <-> fp16 and fp32 <-> bf16
        dtype casts that keep the dim order.
        """
        if not self.check_common_constraints(node, ep):
            return False

        # Get input node and compare dtypes
        input_node = get_input_node(node, 0)
        input_dtype = input_node.meta["val"].dtype
        output_dtype = node.meta["val"].dtype

        if input_dtype != output_dtype:
            # A dtype cast is lowered to an XNNPACK convert node. XNNPACK has
            # no fp16 <-> bf16 convert, and bf16 also needs enable_bf16, which
            # check_common_constraints enforces.
            supported_cast = {input_dtype, output_dtype} in (
                {torch.float32, torch.float16},
                {torch.float32, torch.bfloat16},
            )
            if not supported_cast:
                why(
                    node,
                    reason=f"dtype conversion from {input_dtype} to {output_dtype} is not supported",
                )
                return False
            same_dim_order = list(input_node.meta["val"].dim_order()) == list(
                node.meta["val"].dim_order()
            )
            if not same_dim_order:
                why(
                    node,
                    reason=f"dtype conversion from {input_dtype} to {output_dtype} cannot also change the dim order",
                )
                return False
            return True

        return self._can_copy_quantized_values(node, ep)

    def get_node_and_deps(
        self, node: torch.fx.Node, ep: ExportedProgram
    ) -> List[torch.fx.Node]:
        # A cast is serialized as a convert without quantization parameters, so
        # a dq before it and a q after it stay explicit nodes.
        if is_dtype_cast(node):
            return [node]
        return super().get_node_and_deps(node, ep)

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32, ConfigPrecisionType.STATIC_QUANT]


class ToCopyConfig(ToDimOrderCopyConfig):
    """
    Programs exported with skip_dim_order keep aten._to_copy for every copy.
    Only dtype casts are partitioned, under the same dtype rules as
    ToDimOrderCopyConfig: inside the delegate, ChannelsLastTaggedReshapePass,
    RemoveRedundantCopyPass and ToCopyVisitor read any other _to_copy as an
    NCHW <-> NHWC layout copy.
    """

    target_name = "_to_copy.default"

    def check_constraints(self, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        if not is_dtype_cast(node):
            why(node, reason="only dtype casts are supported")
            return False
        return super().check_constraints(node, ep)

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        # A cast never folds the q/dq around it (see get_node_and_deps), so
        # static quantization adds nothing.
        return [ConfigPrecisionType.FP32]


class MeanDimConfig(GenericNodePartitionerConfig):
    target_name = "mean.dim"

    def check_constraints(self, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        """
        Mean Dim lowers to Global Average Pooling when it averages a 4D tensor
        that is not bf16 across the innermost dimensions with keepdim=True, and
        to a static mean reduction otherwise, computed in fp32 for bf16.
        """
        if not self.check_common_constraints(node, ep):
            return False

        # Neither lowering can encode an explicit dtype override.
        if node.kwargs.get("dtype") is not None:
            why(node, reason="mean.dim does not support dtype")
            return False

        input_node = get_input_node(node, 0)
        try:
            normalize_mean_dims(node.args[1], input_node.meta["val"].dim())
        except ValueError as error:
            why(node, reason=f"mean.dim has invalid dims: {error}")
            return False

        return True

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32, ConfigPrecisionType.STATIC_QUANT]


class MinimumConfig(BroadcastBinaryConfig):
    target_name = "minimum.default"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]


class NegConfig(GenericNodePartitionerConfig):
    target_name = "neg.default"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]


class PowConfig(GenericNodePartitionerConfig):
    target_name = "pow.Tensor_Scalar"

    def check_constraints(self, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        """
        Only support powers of two
        """
        if not self.check_common_constraints(node, ep):
            return False

        power = node.args[1]

        if not isinstance(power, int):
            why(node, reason=f"only support int powers, got {power}")
            return False

        if power != 2:
            why(node, reason=f"only support power == 2, got {power}")
            return False
        return True

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]


class SliceCopyConfig(GenericNodePartitionerConfig):
    target_name = "slice_copy.Tensor"

    def check_constraints(self, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        """
        Support slicing with stride = 1, no zero-dim tensors, Slice isn't supported
        if the input or output is dynamic
        """
        if not self.check_common_constraints(node, ep):
            return False

        stride = 1
        if len(node.args) > 4:
            stride = cast(int, node.args[4])

        if stride != 1:
            return False

        input_node = get_input_node(node, 0)
        output_node = node

        if not _folded_qdq_params_match(node, ep):
            why(
                node,
                reason="XNNPACK static slice requires matching input and output quantization parameters",
            )
            return False

        input_shape = list(input_node.meta["val"].shape)
        output_shape = list(output_node.meta["val"].shape)

        for dim in input_shape:
            if not isinstance(dim, int) or dim == 0:
                why(
                    node,
                    reason=f"input tensor has invalid shape, dim: {dim} of type {type(dim)}. Expecting non-zero, int values.",
                )
                return False

        for dim in output_shape:
            if not isinstance(dim, int) or dim == 0:
                why(
                    node,
                    reason=f"output tensor has invalid shape, dim: {dim} of type {type(dim)}. Expecting non-zero, int values.",
                )
                return False

        return True

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32, ConfigPrecisionType.STATIC_QUANT]


class SquareRootConfig(GenericNodePartitionerConfig):
    target_name = "sqrt.default"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]


class ReciprocalSquareRootConfig(GenericNodePartitionerConfig):
    target_name = "rsqrt.default"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]


class ConstantPadConfig(GenericNodePartitionerConfig):
    target_name = "constant_pad_nd.default"

    def check_constraints(self, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        """
        XNNPACK does not support cropping with negative padding sizes.
        """
        if not self.check_common_constraints(node, ep):
            return False

        # Check for negative padding values
        padding = cast(List[int], node.args[1])
        if any(p < 0 for p in padding):
            why(node, reason="XNNPACK does not support negative padding values")
            return False

        return True

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]


class SubConfig(BroadcastBinaryConfig):
    target_name = "sub.Tensor"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32, ConfigPrecisionType.STATIC_QUANT]

    def check_constraints(self, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        if not self.check_common_constraints(node, ep):
            return False
        # No support for sub nodes with alpha != 1
        if "alpha" in node.kwargs and not np.isclose(
            node.kwargs["alpha"], 1.0, atol=1e-9, rtol=1e-9
        ):
            why(node, reason="Sub node doesn't support alpha != 1")
            return False
        return True


class BMMConfig(GenericNodePartitionerConfig):
    """
    Despite being a GEMM Kernel, BMM Can be partitioned like a single node partitioner
    because it does not perform any packing on the inputs being matrix multiplied
    """

    target_name = "bmm.default"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]


class SinConfig(GenericNodePartitionerConfig):
    target_name = "sin.default"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]


class CloneDimOrderConfig(GenericNodePartitionerConfig):
    target_name = "_clone_dim_order.default"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]

    def check_constraints(self, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        if not self.check_common_constraints(node, ep):
            return False

        # Only partition no-op _clone_dim_order nodes (output dim order = input).
        # We can relax this in the future.
        # This is also a conservative check and doesn't consider ambiguity.
        dim_order = node.kwargs.get("dim_order", None)
        input_meta = node.args[0].meta["val"]
        if dim_order is not None and list(input_meta.dim_order()) != dim_order:
            why(node, reason="Only dim-order preserving clones are supported.")
            return False

        return True


class CosConfig(GenericNodePartitionerConfig):
    target_name = "cos.default"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]


class UnsqueezeCopyConfig(GenericNodePartitionerConfig):
    target_name = "unsqueeze_copy.default"

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32, ConfigPrecisionType.STATIC_QUANT]

    def check_constraints(self, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        if not self.check_common_constraints(node, ep):
            return False

        if sum(bool(free_symbols(d)) for d in node.meta["val"].shape) > 1:
            why(node, reason="XNNPACK reshape only supports one dynamic dimension")
            return False

        # As for squeeze, a folded reshape can only copy bytes.
        if not _folded_qdq_params_match(node, ep, require_static_per_tensor=True):
            why(
                node,
                reason="Quantized unsqueeze requires matching static per-tensor qparams",
            )
            return False

        return True
