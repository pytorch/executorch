# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright 2024-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Provide quantization configuration helpers for the Arm backend.

Define a small dataclass to carry activation/weight/bias specs and helper
accessors that validate specs before use. Use this module to build and validate
quantization specs consumed by the annotator.

"""

from dataclasses import dataclass, replace
from functools import partial
from typing import Any, Callable, cast, Optional

import torch
from executorch.backends.arm.constants import MEAN_RECIPROCAL_META_KEY
from torch.fx import Node
from torchao.quantization.pt2e import ObserverOrFakeQuantize

from torchao.quantization.pt2e.quantizer import (
    DerivedQuantizationSpec,
    FixedQParamsQuantizationSpec,
    QuantizationSpec,
    QuantizationSpecBase,
    SharedQuantizationSpec,
)


def _is_canonical_flow_offset_grid_sampler(node: Node) -> bool:  # noqa: C901
    if node.target != torch.ops.aten.grid_sampler.default or len(node.args) < 5:
        return False
    if tuple(node.args[2:5]) != (0, 1, True):
        return False
    image = node.args[0]
    if not isinstance(image, Node):
        return False
    image_value = image.meta.get("val")
    output_value = node.meta.get("val")
    if (
        not isinstance(image_value, torch.Tensor)
        or len(image_value.shape) != 4
        or int(image_value.shape[0]) != 1
        or int(image_value.shape[1]) not in (3, 4)
        or not isinstance(output_value, torch.Tensor)
        or tuple(output_value.shape) != tuple(image_value.shape)
    ):
        return False
    grid = node.args[1]
    if not isinstance(grid, Node) or grid.target != torch.ops.aten.permute.default:
        return False
    permutation = grid.args[1]
    if not isinstance(permutation, (list, tuple)) or list(permutation) != [0, 2, 3, 1]:
        return False
    add = grid.args[0]
    if not isinstance(add, Node) or add.target != torch.ops.aten.add.Tensor:
        return False
    if len(add.args) > 2 and add.args[2] != 1:
        return False
    if add.kwargs.get("alpha", 1) != 1:
        return False
    for base_grid, flow_slice in (
        (add.args[0], add.args[1]),
        (add.args[1], add.args[0]),
    ):
        if not isinstance(flow_slice, Node) or flow_slice.target not in (
            torch.ops.aten.slice.Tensor,
            torch.ops.aten.slice_copy.Tensor,
        ):
            continue
        flow, dim, start, end, *step = flow_slice.args
        if dim != 1 or (start, end) not in ((0, 2), (2, 4)):
            continue
        if (
            step not in ([], [1])
            or flow_slice.kwargs.get("step", 1) != 1
            or not isinstance(flow, Node)
        ):
            continue
        flow_value = flow.meta.get("val")
        while isinstance(base_grid, Node) and base_grid.target in (
            torch.ops.aten.to.dtype,
            torch.ops.aten.to.dtype_layout,
            torch.ops.aten.alias.default,
        ):
            base_grid = base_grid.args[0]
        if not isinstance(base_grid, Node):
            continue
        base_value = base_grid.meta.get("val")
        if (
            not isinstance(flow_value, torch.Tensor)
            or len(flow_value.shape) != 4
            or tuple(flow_value.shape[:2]) != (1, 4)
        ):
            continue
        height, width = map(int, flow_value.shape[2:])
        if height <= 1 or width <= 1:
            continue
        if tuple(image_value.shape[2:]) != (height, width):
            continue
        if not isinstance(base_value, torch.Tensor) or tuple(base_value.shape) != (
            1,
            2,
            height,
            width,
        ):
            continue
        if base_grid.target != torch.ops.aten.cat.default or base_grid.args[1] != 1:
            continue
        axes = base_grid.args[0]
        if not isinstance(axes, (list, tuple)) or len(axes) != 2:
            continue

        def matches_axis(axis_node, axis):
            if not isinstance(axis_node, Node) or axis_node.target not in (
                torch.ops.aten.expand.default,
                torch.ops.aten.expand_copy.default,
            ):
                return False
            view = axis_node.args[0]
            if not isinstance(view, Node) or view.target not in (
                torch.ops.aten.view.default,
                torch.ops.aten.view_copy.default,
            ):
                return False
            linspace = view.args[0]
            if (
                not isinstance(linspace, Node)
                or linspace.target != torch.ops.aten.linspace.default
            ):
                return False
            if linspace.kwargs.get("dtype") not in (None, torch.float32):
                return False
            extent = width if axis == 3 else height  # noqa: B023
            expected_view = [1, 1, 1, width] if axis == 3 else [1, 1, height, 1]  # noqa: B023  # fmt: skip
            expected_expand = [1, -1, height, -1] if axis == 3 else [1, -1, -1, width]  # noqa: B023  # fmt: skip
            return (
                tuple(linspace.args[:3]) == (-1.0, 1.0, extent)
                and list(view.args[1]) == expected_view
                and list(axis_node.args[1]) == expected_expand
            )

        if matches_axis(axes[0], 3) and matches_axis(axes[1], 2):
            return True
    return False


@dataclass(eq=True, frozen=True)
class QuantizationConfig:
    """Provide a container for quantization specs.

    Hold optional specs for input/output activations, weights, and bias, and
    expose validated accessors.

    Attributes:
        input_activation (Optional[QuantizationSpec]): Spec for input activations.
        output_activation: Output activation spec, or a factory that takes a node
            and returns its spec. Factories must not mutate the configuration.
        weight (Optional[QuantizationSpec]): Spec for weights.
        bias (Optional[QuantizationSpec]): Spec for bias values.

    """

    input_activation: Optional[QuantizationSpecBase]
    output_activation: (
        Optional[QuantizationSpecBase]
        | Callable[[Node], Optional[QuantizationSpecBase]]
    )
    weight: Optional[QuantizationSpecBase]
    bias: Optional[QuantizationSpecBase] | Callable[[Any], Any]
    label: Optional[str] = None  # Optional label for debugging/visualization purposes

    def get_input_act_qspec(
        self, node: Optional[Node] = None, input_node: Optional[Node] = None
    ) -> Optional[QuantizationSpecBase]:
        """Get the validated input activation spec.

        Validate that the input activation qscheme is supported before
        returning the spec.

        Returns:
            Optional[QuantizationSpecBase]: Input activation spec, or ``None`` when
                unset. The ``node`` and ``input_node`` arguments are used by subclasses.

        Raises:
            ValueError: If the qscheme is not per-tensor affine or symmetric.

        """
        if self.input_activation is None:
            return None
        # Validate that input_activation uses a supported qscheme
        if not hasattr(
            self.input_activation, "qscheme"
        ) or self.input_activation.qscheme not in [
            torch.per_tensor_affine,
            torch.per_tensor_symmetric,
        ]:
            raise ValueError(
                f"Unsupported quantization_spec {self.input_activation} for input_activation."
            )
        return self.input_activation

    def get_output_act_qspec(
        self, node: Optional[Node] = None
    ) -> Optional[QuantizationSpecBase]:
        """Get the validated output activation spec.

        Validate that the output activation qscheme is supported before
        returning the spec.

        Args:
            node: Node passed to an output activation factory, when configured.

        Returns:
            Optional[QuantizationSpecBase]: Output activation spec, or ``None`` when
                unset or returned by the factory.

        Raises:
            ValueError: If a factory requires a missing node, or the resulting
                qscheme is not per-tensor affine or symmetric.

        """
        output_activation = self.output_activation
        if callable(output_activation):
            if node is None:
                raise ValueError("Output activation factory requires a node")
            output_activation = output_activation(node)
        if output_activation is None:
            return None
        # Validate that output_activation uses a supported qscheme
        if not hasattr(
            output_activation, "qscheme"
        ) or output_activation.qscheme not in [
            torch.per_tensor_affine,
            torch.per_tensor_symmetric,
        ]:
            raise ValueError(
                f"Unsupported quantization_spec {output_activation} for output_activation."
            )
        return output_activation

    def get_weight_qspec(
        self, node: Optional[Node] = None
    ) -> Optional[QuantizationSpecBase]:
        """Get the validated weight spec.

        Validate that the weight qscheme is supported before returning the spec.

        Returns:
            Optional[QuantizationSpecBase]: Weight spec, or ``None`` when unset.

        Raises:
            ValueError: If the qscheme is not a supported static scheme.

        """
        if self.weight is None:
            return None
        # Validate that weight uses a supported qscheme
        if not hasattr(self.weight, "qscheme") or self.weight.qscheme not in [
            torch.per_tensor_symmetric,
            torch.per_channel_symmetric,
            torch.per_tensor_affine,
            torch.per_channel_affine,
        ]:
            raise ValueError(f"Unsupported quantization_spec {self.weight} for weight")
        return self.weight

    def get_bias_qspec(
        self, node: Optional[Node] = None
    ) -> Optional[QuantizationSpecBase] | Callable[[Any], Any]:
        """Get the derived or validated bias spec.

        For conv/linear ops, derive bias qparams from the input/weight observers.
        Otherwise, validate a user-provided floating-point bias spec.

        Args:
            node (Optional[Node]): Node whose bias spec is requested.

        Returns:
            Optional[QuantizationSpecBase]: Derived or provided bias spec, or
                ``None`` when unset.

        Raises:
            ValueError: If deriving qparams sees an unexpected number of
                observers/fake-quantizers, or if a provided bias dtype is not
                floating-point.

        """
        if self.bias is None or node is None:
            return None

        # A runtime activation scale cannot be multiplied into a static
        # derived INT32 bias scale at AOT time. Keep the bias in floating
        # point and add it after dynamic accumulator rescaling.
        if (
            isinstance(self.input_activation, QuantizationSpec)
            and self.input_activation.is_dynamic
        ):
            return None

        def _derive_qparams_fn(
            obs_or_fqs: list[ObserverOrFakeQuantize],
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Compute bias scale/zero-point from activation/weight observers.

            Expect two observers or fake-quantize modules: one for the input
            activation and one for the weight. The bias scale is the product of
            input and weight scales, and the zero-point is a tensor of zeros.

            Args:
                obs_or_fqs (list[ObserverOrFakeQuantize]): Observers/fake-quant
                    in order ``[act, weight]``.

            Returns:
                Tuple[torch.Tensor, torch.Tensor]: Bias scale tensor and
                    integer zero-point tensor.

            Raises:
                ValueError: If the list does not contain exactly two items.

            """
            # Validate expected number of observers/fake-quantizes
            if len(obs_or_fqs) != 2:
                raise ValueError(
                    f"Expecting two obs/fqs, one for activation and one for weight, got: {len(obs_or_fqs)}"
                )
            act_obs_or_fq = obs_or_fqs[0]
            weight_obs_or_fq = obs_or_fqs[1]
            act_scale, _ = act_obs_or_fq.calculate_qparams()
            weight_scale, _ = weight_obs_or_fq.calculate_qparams()
            return (act_scale * weight_scale).to(torch.float32), torch.full_like(
                weight_scale, fill_value=0, dtype=torch.int32
            )

        if node.target in [
            torch.ops.aten.conv1d.default,
            torch.ops.aten.conv2d.default,
            torch.ops.aten.linear.default,
            torch.ops.aten.conv2d.padding,
            torch.ops.aten.conv_transpose2d.input,
            torch.ops.aten.conv3d.default,
            torch.ops.aten.conv3d.padding,
        ]:
            if self.input_activation is None or self.weight is None:
                raise ValueError(
                    "Input activation and weight QuantizationConfig must be specified."
                )
            if not isinstance(
                self.input_activation, QuantizationSpec
            ) or not isinstance(self.weight, QuantizationSpec):
                raise ValueError(
                    "QuantizationConfig input_activation and weight must be instances of QuantizationSpec."
                )

            if (self.input_activation.dtype == self.weight.dtype == torch.int8) or (
                self.input_activation.dtype == torch.int16
                and self.weight.dtype == torch.int8
            ):
                input_act = node.args[0]
                weight = node.args[1]

                # If the weights are quantized per_tensor, do the same with bias
                qscheme = (
                    torch.per_tensor_symmetric
                    if self.weight is None
                    else self.weight.qscheme
                )
                ch_axis = None
                if self.weight is not None:
                    if qscheme in (
                        torch.per_channel_symmetric,
                        torch.per_channel_affine,
                    ):
                        ch_axis = self.weight.ch_axis
                        if (
                            node.target == torch.ops.aten.conv_transpose2d.input
                            and ch_axis is not None
                        ):
                            # Bias is 1-D so channel axis is always 0 even for transpose conv
                            ch_axis = 0

                quantization_spec = DerivedQuantizationSpec(
                    derived_from=((input_act, node), (weight, node)),  # type: ignore[arg-type]
                    derive_qparams_fn=_derive_qparams_fn,
                    dtype=torch.int32,
                    quant_min=torch.iinfo(torch.int32).min + 1,
                    quant_max=torch.iinfo(torch.int32).max,
                    qscheme=qscheme,
                    ch_axis=ch_axis,
                )
                return quantization_spec  # type: ignore[return-value]
            else:
                raise NotImplementedError(
                    f"Bias quantization of types: i:{self.input_activation.dtype}, w:{self.weight.dtype} not implemented"
                )

        return self.bias


class TOSAQuantizationConfig(QuantizationConfig):
    """Configures quantization, while enforcing TOSA specific constraints."""

    quantize_grid_sampler_grid = False

    # Ops whose output range matches their input's, so reusing the input qspec
    # costs no resolution. Ops that compress the value range do not belong here.
    SHARED_OUTPUT_ACT_QSPEC_PATTERNS = {
        torch.ops.aten.adaptive_avg_pool2d.default,
        torch.ops.aten.upsample_bilinear2d.vec,
        torch.ops.aten.upsample_nearest2d.vec,
        torch.ops.aten.avg_pool2d.default,
        torch.ops.aten.max_pool2d.default,
        torch.ops.aten.mean.default,
        torch.ops.aten.mean.dim,
    }

    SHARED_INPUT_ACT_QSPEC_PATTERNS = {
        torch.ops.aten.lt.Tensor,
        torch.ops.aten.le.Tensor,
        torch.ops.aten.gt.Tensor,
        torch.ops.aten.ge.Tensor,
        torch.ops.aten.eq.Tensor,
        torch.ops.aten.ne.Tensor,
    }

    def get_input_act_qspec(self, node=None, input_node=None):
        """Return the configured input quantization spec.

        For comparison operators, make sure that both inputs share the same
        quantization spec, by returning a SharedQuantizationSpec that ties the
        quantization of both inputs together.

        For trigonometric ops, ensure that input spec has fixed qparams.

        For other operators, return the default input activation spec.

        """
        # MLETORCH-1853: Fix lazy import when moving files around
        from executorch.backends.arm.quantizer.quantization_annotator import (
            _fixed_input_qspec_ops,
            _get_fixed_qparams_qspec,
        )

        if node is None or input_node is None:
            return super().get_input_act_qspec(node, input_node)

        if (
            node.target == torch.ops.aten.mul.Tensor
            and input_node is node.args[1]
            and MEAN_RECIPROCAL_META_KEY in node.meta
        ):
            spec = super().get_input_act_qspec(node, input_node)
            if (
                isinstance(spec, QuantizationSpec)
                and spec.dtype == torch.int8
                and not spec.is_dynamic
                and (spec.quant_min is None or spec.quant_min <= 0)
                and (spec.quant_max is None or spec.quant_max >= 1)
            ):
                # Below half the observer's minimum scale, 1/N rounds to the
                # zero point and even a nonzero sum produces a mean of zero.
                # With scale 1/N and zero point 0, integer 1 represents 1/N.
                return FixedQParamsQuantizationSpec(
                    dtype=spec.dtype,
                    scale=node.meta[MEAN_RECIPROCAL_META_KEY],
                    zero_point=0,
                    quant_min=spec.quant_min,
                    quant_max=spec.quant_max,
                    qscheme=spec.qscheme,
                )
            return spec

        if node.target in self.SHARED_INPUT_ACT_QSPEC_PATTERNS:
            if input_node == node.args[0]:
                return super().get_input_act_qspec(node, input_node)
            else:
                return SharedQuantizationSpec((node.args[0], node))
        elif node.target == torch.ops.aten.grid_sampler.default:
            if input_node == node.args[0]:
                input_act_qspec = super().get_input_act_qspec(node, input_node)
                return _get_fixed_qparams_qspec(
                    node.target, _fixed_input_qspec_ops, input_act_qspec
                )
            if not self.quantize_grid_sampler_grid:
                return None
            return super().get_input_act_qspec(node, input_node)
        elif node.target in _fixed_input_qspec_ops:
            input_act_qspec = super().get_input_act_qspec(node, input_node)
            return _get_fixed_qparams_qspec(
                node.target, _fixed_input_qspec_ops, input_act_qspec
            )

        return super().get_input_act_qspec(node, input_node)

    def get_weight_qspec(
        self, node: Optional[Node] = None
    ) -> Optional[QuantizationSpecBase]:
        """Return the configured weight quantization spec.

        For conv transpose, return the per-channel quantization spec with
        `ch_axis=1` to match the IOHW weight format used by TOSA, instead of
        the default `ch_axis=0`. If no weight spec is configured, return
        ``None``.

        """
        weight_qspec = super().get_weight_qspec()
        if (
            node is not None
            and weight_qspec is not None
            and isinstance(weight_qspec, QuantizationSpec)
            and weight_qspec.qscheme
            in (torch.per_channel_symmetric, torch.per_channel_affine)
            and node.target == torch.ops.aten.conv_transpose2d.input
        ):
            # MLETORCH-1853: Fix lazy import when moving files around
            from executorch.backends.arm.quantizer.quantization_annotator import (
                _adjust_weight_qspec_for_conv_transpose,
            )

            weight_qspec = _adjust_weight_qspec_for_conv_transpose(node, weight_qspec)

        return weight_qspec

    def get_output_act_qspec(
        self, node: Optional[Node] = None
    ) -> Optional[QuantizationSpecBase]:
        """Return the configured output activation quantization spec.

        If node is a pooling or upsample operator, returns a shared quantization spec.
        If no weight spec is configured, return ``None``.
        If node is a `to.dtype` operator, returns a fixed quantization spec if the input is integer and the output is float32.
        An explicit output activation factory takes precedence over these rules.

        """
        if node is None or callable(self.output_activation):
            return super().get_output_act_qspec(node)
        # MLETORCH-1853: Fix lazy import when moving files around
        from executorch.backends.arm.quantizer.quantization_annotator import (
            _fixed_output_qspec_ops,
            _get_fixed_qparams_qspec,
        )

        if node.target in _fixed_output_qspec_ops:
            output_act_qspec = super().get_output_act_qspec(node)
            if output_act_qspec is None:
                return None
            return _get_fixed_qparams_qspec(
                node.target, _fixed_output_qspec_ops, output_act_qspec
            )
        if node.target == torch.ops.aten.to.dtype:
            from executorch.backends.arm.quantizer.quantizer_support import CastCheck

            input_node = node.all_input_nodes[0]
            input_val = input_node.meta.get("val", None)
            output_val = node.meta.get("val", None)
            if (
                isinstance(input_val, torch.Tensor)
                and isinstance(output_val, torch.Tensor)
                and CastCheck.is_integer_to_integer(input_val.dtype, output_val.dtype)
            ):
                return None
            if (
                isinstance(input_val, torch.Tensor)
                and isinstance(output_val, torch.Tensor)
                and CastCheck.is_integer_to_float(input_val.dtype, output_val.dtype)
                and output_val.dtype == torch.float32
            ):
                return FixedQParamsQuantizationSpec(
                    dtype=input_val.dtype,
                    scale=1.0,
                    zero_point=0,
                    quant_min=torch.iinfo(input_val.dtype).min,
                    quant_max=torch.iinfo(input_val.dtype).max,
                    qscheme=torch.per_tensor_symmetric,
                    is_dynamic=False,
                )
            if (
                isinstance(input_val, torch.Tensor)
                and isinstance(output_val, torch.Tensor)
                and CastCheck.is_float_identity(input_val.dtype, output_val.dtype)
            ):
                return SharedQuantizationSpec((input_node, node))
            return super().get_output_act_qspec(node)
        if node.target not in self.SHARED_OUTPUT_ACT_QSPEC_PATTERNS:
            return super().get_output_act_qspec(node)
        if len(node.args) == 0:
            return super().get_output_act_qspec(node)
        return SharedQuantizationSpec((cast(Node, node.args[0]), node))


def _derive_matmul_accumulator_qparams(
    observers: list[ObserverOrFakeQuantize],
    *,
    node_name: Optional[str] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    context = f" for matmul {node_name!r}" if node_name is not None else ""
    if len(observers) != 2:
        raise ValueError(f"Matmul accumulation requires two input observers{context}")
    if any(
        observer.dtype != torch.int8
        or observer.qscheme != torch.per_tensor_symmetric
        or observer.is_dynamic
        for observer in observers
    ):
        raise ValueError(
            f"Matmul accumulation requires static symmetric INT8 observers{context}"
        )
    lhs_scale, lhs_zero = observers[0].calculate_qparams()
    rhs_scale, rhs_zero = observers[1].calculate_qparams()
    scale = (lhs_scale * rhs_scale).to(torch.float32)
    if (
        torch.any(lhs_zero != 0)
        or torch.any(rhs_zero != 0)
        or not torch.all(torch.isfinite(lhs_scale) & (lhs_scale > 0))
        or not torch.all(torch.isfinite(rhs_scale) & (rhs_scale > 0))
        or not torch.all(torch.isfinite(scale) & (scale > 0))
    ):
        raise ValueError(
            "Matmul accumulation requires zero-centered inputs and finite positive scales"
            f"{context}"
        )
    return scale, torch.zeros_like(scale, dtype=torch.int32)


def get_int8_matmul_accumulator_qspec(
    node: Node, *, input_qspec: QuantizationSpecBase
) -> DerivedQuantizationSpec:
    """Derive an INT32 output spec from the two INT8 matmul input edges.

    Args:
        node: Matmul node selected by the caller's node finder.
        input_qspec: Static symmetric INT8 spec configured for both operands.
            Actual input observers are also checked when deriving qparams.

    Returns:
        DerivedQuantizationSpec: Accumulator spec with the product input scale.

    Raises:
        ValueError: If the node or input spec is unsupported, or its reduction
            can overflow INT32 accumulation.

    """
    if node.target not in (
        torch.ops.aten.bmm.default,
        torch.ops.aten.matmul.default,
    ):
        raise ValueError(f"INT8 accumulation requires a matmul node: {node.name}")
    if (
        not isinstance(input_qspec, QuantizationSpec)
        or input_qspec.dtype != torch.int8
        or input_qspec.is_dynamic
        or input_qspec.qscheme != torch.per_tensor_symmetric
        or input_qspec.quant_min is None
        or input_qspec.quant_max is None
        or not (
            torch.iinfo(torch.int8).min
            <= input_qspec.quant_min
            < input_qspec.quant_max
            <= torch.iinfo(torch.int8).max
        )
    ):
        raise ValueError(
            f"INT8 accumulation requires static symmetric INT8 inputs: {node.name}"
        )
    if len(node.args) < 2:
        raise ValueError(
            f"INT8 accumulation requires two tensor input nodes: {node.name}"
        )
    lhs, rhs = node.args[:2]
    if not isinstance(lhs, Node) or not isinstance(rhs, Node):
        raise ValueError(
            f"INT8 accumulation requires two tensor input nodes: {node.name}"
        )
    lhs_value = lhs.meta.get("val")
    if not isinstance(lhs_value, torch.Tensor) or lhs_value.ndim < 2:
        raise ValueError(
            f"INT8 accumulation requires tensor shape metadata: {node.name}"
        )
    reduction = lhs_value.shape[-1]
    if not isinstance(reduction, int):
        raise ValueError(
            f"INT8 accumulation requires a static reduction dimension: {node.name}"
        )
    # Use the entire INT8 range, independently of the factory's supplied spec.
    max_operand = abs(torch.iinfo(torch.int8).min)
    if reduction * max_operand**2 > torch.iinfo(torch.int32).max:
        raise ValueError(
            f"Matmul reduction can overflow INT32 accumulation: {node.name}"
        )
    return DerivedQuantizationSpec(
        derived_from=[(lhs, node), (rhs, node)],
        derive_qparams_fn=partial(
            _derive_matmul_accumulator_qparams, node_name=node.name
        ),
        dtype=torch.int32,
        quant_min=torch.iinfo(torch.int32).min + 1,
        quant_max=torch.iinfo(torch.int32).max,
        qscheme=torch.per_tensor_symmetric,
    )


class VGFQuantizationConfig(TOSAQuantizationConfig):
    """Configure quantization for VGF-specific lowering paths."""

    quantize_grid_sampler_grid = True

    @staticmethod
    def _snorm_compatible_qspec(
        qspec: Optional[QuantizationSpecBase],
    ) -> Optional[QuantizationSpecBase]:
        if qspec is None:
            return None
        if not isinstance(qspec, QuantizationSpec):
            raise ValueError("SNORM-compatible qparams require a QuantizationSpec.")
        if qspec.quant_min == -127 and qspec.quant_max == 127:
            return qspec
        return replace(qspec, quant_min=-127, quant_max=127)

    def get_input_act_qspec(self, node=None, input_node=None):
        """Return the input activation spec for a VGF graph node.

        Args:
            node (Optional[Node]): Node whose input spec is requested.
            input_node (Optional[Node]): Input node whose spec is requested.

        Returns:
            Optional[QuantizationSpecBase]: Input activation spec, or ``None``.

        """
        if (
            node is not None
            and input_node is not None
            and _is_canonical_flow_offset_grid_sampler(node)
            and input_node == node.args[0]
        ):
            qspec = QuantizationConfig.get_input_act_qspec(self, node, input_node)
            if isinstance(qspec, QuantizationSpec) and qspec.dtype == torch.int8:
                return self._snorm_compatible_qspec(qspec)
        return super().get_input_act_qspec(node, input_node)

    def get_output_act_qspec(self, node=None):
        """Return the output activation spec for a VGF graph node.

        Args:
            node (Optional[Node]): Node whose output spec is requested.

        Returns:
            Optional[QuantizationSpecBase]: Output activation spec, or ``None``.

        """
        if node is not None and _is_canonical_flow_offset_grid_sampler(node):
            qspec = QuantizationConfig.get_output_act_qspec(self, node)
            if isinstance(qspec, QuantizationSpec) and qspec.dtype == torch.int8:
                return self._snorm_compatible_qspec(qspec)
        return super().get_output_act_qspec(node)
