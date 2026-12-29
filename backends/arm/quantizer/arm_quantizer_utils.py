# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2024-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Provide utilities for quantization annotations.

Use these helpers to check and mark annotation state when working with
``QuantizationAnnotation`` entries in FX node metadata.

"""

import logging
import operator
from abc import ABC, abstractmethod
from typing import Any, Callable, cast, Iterator, Optional, TYPE_CHECKING

import torch

from executorch.backends.arm.common.annotation_meta import ArmAnnotationInfo
from executorch.backends.arm.constants import DISALLOW_TFA_META_KEY
from executorch.backends.arm.quantizer.quantization_config import QuantizationConfig
from executorch.backends.cortex_m.quantizer_reporter import (
    QuantizerInfo,
    QuantizerReporterUser,
)
from torch.fx import Node

from torchao.quantization.pt2e.quantizer import (
    DerivedQuantizationSpec,
    QuantizationAnnotation,
    QuantizationSpec,
    Quantizer,
    SharedQuantizationSpec,
)
from torchao.quantization.pt2e.quantizer.quantizer import Q_ANNOTATION_KEY

logger = logging.getLogger(__name__)

NodeTarget = Callable[..., Any] | str

if TYPE_CHECKING:
    from executorch.backends.cortex_m.quantizer.pattern_matcher import PatternMatcher


def is_annotated(node: Node) -> bool:
    """Return True if the node is annotated.

    Args:
        node (Node): FX node to inspect.

    Returns:
        bool: True if ``Q_ANNOTATION_KEY`` exists and ``_annotated`` is set.

    """
    return (
        Q_ANNOTATION_KEY in node.meta
        and cast(QuantizationAnnotation, node.meta[Q_ANNOTATION_KEY])._annotated
    )


def is_output_annotated(node: Node) -> bool:
    """Return True if the node's output is annotated.

    Args:
        node (Node): FX node to inspect.

    Returns:
        bool: True if annotated and an output qspec is present.

    """
    if Q_ANNOTATION_KEY in node.meta:
        annotation = cast(QuantizationAnnotation, node.meta[Q_ANNOTATION_KEY])
        return annotation._annotated and annotation.output_qspec is not None
    else:
        return False


def mark_node_as_annotated(node: Node) -> None:
    """Mark a node as annotated.

    Create an empty ``QuantizationAnnotation`` on the node when missing and set
    its ``_annotated`` flag to True.

    Args:
        node (Node): FX node to update.

    """
    if Q_ANNOTATION_KEY not in node.meta:
        node.meta[Q_ANNOTATION_KEY] = QuantizationAnnotation()
    annotation_info = ArmAnnotationInfo(
        quantized=True,
    )
    node.meta[Q_ANNOTATION_KEY]._annotated = True
    meta_custom = node.meta.get("custom", {})
    meta_custom[ArmAnnotationInfo.CUSTOM_META_KEY] = dict(annotation_info)
    node.meta["custom"] = meta_custom


def has_float_output(node: Node) -> bool:
    meta_val = node.meta.get("val", None)
    if isinstance(meta_val, torch.Tensor):
        return meta_val.dtype.is_floating_point
    return False


def _mark_node_as_quantized(
    node: Node,
    input_qspec_map,
    output_qspec,
    is_quantized,
) -> None:
    """Fill metadata fields used for quantization, partitioning, and
    lowering.
    """
    node.meta[Q_ANNOTATION_KEY] = QuantizationAnnotation(
        input_qspec_map, output_qspec, _annotated=True
    )

    if node.op == "call_function":
        meta_custom = node.meta.get("custom", {})
        meta_custom[ArmAnnotationInfo.CUSTOM_META_KEY] = ArmAnnotationInfo(
            quantized=is_quantized
        )
        node.meta["custom"] = meta_custom

    node.meta[DISALLOW_TFA_META_KEY] = not is_quantized


def _derive_bias_qparams_fn(
    obs_or_fqs,
) -> tuple[torch.Tensor, torch.Tensor]:
    if len(obs_or_fqs) != 2:
        raise ValueError(
            f"Expecting two obs/fqs, one for activation and one for weight, got: {len(obs_or_fqs)}"
        )
    act_obs_or_fq = obs_or_fqs[0]
    weight_obs_or_fq = obs_or_fqs[1]
    act_scale, _ = act_obs_or_fq.calculate_qparams()
    weight_scale, _ = weight_obs_or_fq.calculate_qparams()
    return act_scale * weight_scale, torch.full_like(
        weight_scale, fill_value=0, dtype=torch.int32
    )


def _get_int32_bias_qspec(node):
    return DerivedQuantizationSpec(
        derived_from=((node.args[0], node), (node.args[1], node)),  # type: ignore[list-item]
        derive_qparams_fn=_derive_bias_qparams_fn,
        dtype=torch.int32,
        quant_min=torch.iinfo(torch.int32).min,
        quant_max=torch.iinfo(torch.int32).max - 1,
    )


def _get_int32_per_channel_bias_qspec(node):
    return DerivedQuantizationSpec(
        derived_from=((node.args[0], node), (node.args[1], node)),  # type: ignore[list-item]
        derive_qparams_fn=_derive_bias_qparams_fn,
        dtype=torch.int32,
        quant_min=torch.iinfo(torch.int32).min,
        quant_max=torch.iinfo(torch.int32).max - 1,
        qscheme=torch.per_channel_symmetric,
        ch_axis=0,
    )


class PatternCheck:
    """Base class for pattern checks.

    PatternChecks are used to define which patterns are supported for
    quantization and to validate quantization configuration constraints.

    """

    @classmethod
    def is_per_tensor(cls, qspec) -> bool:
        from torchao.quantization.pt2e.quantizer import QuantizationSpecBase

        if not isinstance(qspec, QuantizationSpecBase):
            return False
        return qspec.qscheme in (  # type: ignore[attr-defined]
            torch.per_tensor_affine,
            torch.per_tensor_symmetric,
        )

    @classmethod
    def is_per_channel(cls, qspec) -> bool:
        from torchao.quantization.pt2e.quantizer import QuantizationSpecBase

        if not isinstance(qspec, QuantizationSpecBase):
            return False
        return qspec.qscheme in (  # type: ignore[attr-defined]
            torch.per_channel_affine,
            torch.per_channel_symmetric,
        )

    @classmethod
    def is_int8_activations(
        cls, qconfig: QuantizationConfig, output_node: Node | None = None
    ) -> bool:
        input_qspec = qconfig.get_input_act_qspec()
        output_qspec = qconfig.get_output_act_qspec(output_node)
        from torchao.quantization.pt2e.quantizer import QuantizationSpecBase

        if not isinstance(input_qspec, QuantizationSpecBase) or not isinstance(
            output_qspec, QuantizationSpecBase
        ):
            return False
        return (
            input_qspec.dtype == torch.int8 and output_qspec.dtype == torch.int8  # type: ignore[attr-defined]
        )

    @classmethod
    def check_pattern(cls, pattern: list[Node]) -> bool:
        return True

    @classmethod
    def check_quantization_config(
        cls, pattern: list[Node], quantization_config: QuantizationConfig
    ) -> bool:
        return True


class NodeFinder(ABC):
    @abstractmethod
    def find_nodes(self, model: torch.fx.GraphModule) -> Iterator[Node]:
        """Return nodes of the graph module depending on NodeFinder type.

        Args:
            model (GraphModule): The graph module to search for matching nodes.

        """
        pass


class PatternQuantizer(Quantizer, QuantizerReporterUser):
    """Quantizes a graph according to an OperatorConfig.

    Args:
        quantization_config (QuantizationConfig): The quantization config to use for annotation.
        node_finder (NodeFinder): The node finder to use for finding nodes to match patterns.
        pattern_matcher (PatternMatcher): The pattern matcher to use for finding patterns in the nodes.

    """

    PARAMETER_TARGETS = {
        torch.ops.aten.linear.default,
        torch.ops.aten.convolution.default,
        torch.ops.aten.conv1d.default,
        torch.ops.aten.conv1d.padding,
        torch.ops.aten.conv2d.default,
        torch.ops.aten.conv2d.padding,
        torch.ops.aten.conv3d.default,
        torch.ops.aten.conv3d.padding,
        torch.ops.aten.conv_transpose2d.input,
    }

    # These operands are parameters or mutable state, not activation inputs.
    # Observing mutable state would redirect in-place updates to the observer
    # output instead of the registered buffer.
    UNOBSERVED_INPUT_INDICES: dict[NodeTarget, tuple[int, ...]] = {
        torch.ops.aten.batch_norm.default: (1, 2, 3, 4),
    }

    def __init__(
        self,
        quantization_config: QuantizationConfig | None,
        node_finder: "NodeFinder",
        pattern_matcher: "PatternMatcher",
    ) -> None:
        super().__init__()
        QuantizerReporterUser.__init__(self)
        self.quantization_config: QuantizationConfig | None = quantization_config
        self.node_finder: "NodeFinder" = node_finder
        self.pattern_matcher: "PatternMatcher" = pattern_matcher

    def get_quantizer_info(self):
        name = self.__class__.__name__
        targeted_nodes_description = str(self.node_finder)
        if self.quantization_config is None:
            qconfig_label = "NO_QCONFIG"
        else:
            qconfig_label = (
                self.quantization_config.label
                if self.quantization_config.label is not None
                else self.quantization_config.__class__.__name__  # no label, fallback to class name
            )
        support_config_path = self.pattern_matcher.support_dict_name

        return QuantizerInfo(
            name,
            targeted_nodes_description,
            qconfig_label,
            support_config_path,
        )

    def is_weight(self, node: Node) -> bool:
        """Returns True if node is used as a weight by all users."""
        if node.op != "get_attr":
            return False

        # Ensure that the node is used as a weight by all users
        for user_node in node.users:
            if user_node.target not in self.PARAMETER_TARGETS:
                return False

            args = list(user_node.args)
            if not (len(args) > 1 and node == args[1]):
                return False

        return True

    def is_bias(self, node: Node) -> bool:
        """Returns True if node is used as a bias by all users."""
        if node.op != "get_attr":
            return False

        # Ensure that the node is used as a bias by all users
        for user_node in node.users:
            if user_node.target not in self.PARAMETER_TARGETS:
                return False

            args = list(user_node.args)
            if not (len(args) > 2 and node == args[2]):
                return False

        return True

    def is_unobserved_input(self, node: Node, input_node: Node) -> bool:
        """Return whether an input must remain directly connected to state.

        Args:
            node: Consumer node whose positional inputs are inspected.
            input_node: Input node being considered for quantization annotation.

        Returns:
            True when the input occupies an unobserved position for the target.

        """
        return any(
            index < len(node.args) and input_node is node.args[index]
            for index in self.UNOBSERVED_INPUT_INDICES.get(node.target, ())
        )

    def annotate_match(
        self,
        match: list[Node],
        config: QuantizationConfig | None,
    ) -> None:
        """Annotates a matched pattern according to the given quantization
        config.

        Args:
            match: Nodes in the accepted pattern to annotate.
            config: Quantization configuration for the pattern, or None to mark
                its nodes as unquantized.

        """

        for node in match:
            input_qspec_map = {}
            output_qspec = None

            for input_node in node.all_input_nodes:
                if not has_float_output(input_node):
                    continue
                if self.is_unobserved_input(node, input_node):
                    continue
                if self.is_weight(input_node):
                    input_qspec_map[input_node] = (
                        config.get_weight_qspec(node) if config else None
                    )
                elif self.is_bias(input_node):
                    input_qspec_map[input_node] = (
                        config.get_bias_qspec(node) if config else None  # type: ignore[assignment]
                    )
                elif input_node not in match:
                    input_qspec_map[input_node] = (
                        config.get_input_act_qspec(node, input_node) if config else None
                    )

            if all(node not in match for node in node.users) and output_qspec is None:
                if has_float_output(node):
                    output_qspec = config.get_output_act_qspec(node) if config else None

            _mark_node_as_quantized(
                node,
                input_qspec_map,
                output_qspec,
                config is not None,
            )

    def annotate(self, model: torch.fx.GraphModule) -> None:  # type: ignore[override]
        nodes = self.node_finder.find_nodes(model)
        matches = self.pattern_matcher.find_pattern_matches(
            nodes, self.quantization_config  # type: ignore[arg-type]
        )
        for result in matches:
            if result.accepted:
                self.annotate_match(result.pattern, self.quantization_config)
                self.report_accept(result.pattern)
            else:
                self.report_reject(
                    result.pattern,
                    result.message or "Pattern rejected.",
                )

    def validate(self, model: torch.fx.GraphModule) -> bool:  # type: ignore[override]
        return True


# Ops whose second operand contributes only its shape, never its values, so it
# must not be tied into the shared qparams of the first.
_SHAPE_AS_OPS = {
    torch.ops.aten.expand_as.default,
    torch.ops.aten.view_as.default,
}


# Whether ``node`` shares qparams with its input ``input_node``: always for an
# ordinary shared op, but for a shape-as op only through its data operand.
def _shares_qparams_with(node: Node, input_node: Node) -> bool:
    return node.target not in _SHAPE_AS_OPS or input_node is node.args[0]


class SharedQspecQuantizer(Quantizer, QuantizerReporterUser):
    """Assures that specific ops share quantization parameters on all
    inputs/outputs.
    """

    SHARED_QSPEC_OPS_DEFAULT: list[Callable[..., object]] = [
        torch.ops.aten.clone.default,
        torch.ops.aten.lift_fresh_copy.default,
        torch.ops.aten.detach_.default,
        torch.ops.aten.alias.default,
        torch.ops.aten.alias_copy.default,
        torch.ops.aten.copy_.default,
        torch.ops.aten.detach_copy.default,
        torch.ops.aten.unfold_copy.default,
        torch.ops.aten.unbind.int,
        torch.ops.aten.minimum.default,
        torch.ops.aten.maximum.default,
        torch.ops.aten.min.dim,
        torch.ops.aten.max.dim,
        torch.ops.aten.amin.default,
        torch.ops.aten.amax.default,
        torch.ops.aten.permute.default,
        torch.ops.aten.permute_copy.default,
        torch.ops.aten.transpose.int,
        torch.ops.aten.swapaxes.default,
        torch.ops.aten.transpose_copy.int,
        torch.ops.aten.t_copy.default,
        torch.ops.aten.t.default,
        torch.ops.aten.repeat.default,
        torch.ops.aten.repeat_interleave.self_int,
        torch.ops.aten.expand_copy.default,
        torch.ops.aten.expand.default,
        torch.ops.aten.expand_as.default,
        torch.ops.aten.select.int,
        torch.ops.aten.select_copy.int,
        torch.ops.aten.slice.Tensor,
        torch.ops.aten.slice_copy.Tensor,
        torch.ops.aten.split.Tensor,
        torch.ops.aten.split_with_sizes.default,
        torch.ops.aten.split_copy.Tensor,
        torch.ops.aten.tile.default,
        torch.ops.aten.flip.default,
        torch.ops.aten.roll.default,
        torch.ops.aten.index_select.default,
        torch.ops.aten.index_put.default,
        torch.ops.aten.index_put_.default,
        torch.ops.aten.index_copy.default,
        torch.ops.aten.index_copy_.default,
        torch.ops.aten.contiguous.default,
        torch.ops.aten.as_strided_copy.default,
        torch.ops.aten.pixel_shuffle.default,
        torch.ops.aten.pixel_unshuffle.default,
        torch.ops.aten.cat.default,
        torch.ops.aten.concat.default,
        torch.ops.aten.concatenate.default,
        torch.ops.aten.stack.default,
        torch.ops.aten.dropout.default,
        torch.ops.aten.dropout_.default,
        torch.ops.aten.chunk.default,
        torch.ops.aten.index.Tensor,
        torch.ops.aten.gather.default,
        operator.getitem,
        torch.ops.aten.squeeze.default,
        torch.ops.aten.squeeze_copy.default,
        torch.ops.aten.squeeze_copy.dim,
        torch.ops.aten.squeeze.dim,
        torch.ops.aten.squeeze.dims,
        torch.ops.aten.squeeze_.dim,
        torch.ops.aten.unsqueeze.default,
        torch.ops.aten.unsqueeze_copy.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten.view.default,
        torch.ops.aten.view_as.default,
        torch.ops.aten.view_copy.default,
        torch.ops.aten._unsafe_view.default,
        torch.ops.aten.unflatten.int,
        torch.ops.aten.flatten.using_ints,
        torch.ops.aten.pad.default,
        torch.ops.aten.constant_pad_nd.default,
        torch.ops.aten.clamp.default,
        torch.ops.aten.clamp.Tensor,
        torch.ops.aten.clamp_min.default,
        torch.ops.aten.clamp_max.default,
        torch.ops.aten.clip.default,
        torch.ops.aten.hardtanh.default,
        torch.ops.aten.hardtanh_.default,
        torch.ops.aten.relu.default,
        torch.ops.aten.relu_.default,
        torch.ops.aten.eq.Tensor,
        torch.ops.aten.eq.Scalar,
        torch.ops.aten.ne.Tensor,
        torch.ops.aten.ne.Scalar,
        torch.ops.aten.ge.Tensor,
        torch.ops.aten.ge.Scalar,
        torch.ops.aten.gt.Tensor,
        torch.ops.aten.gt.Scalar,
        torch.ops.aten.le.Tensor,
        torch.ops.aten.le.Scalar,
        torch.ops.aten.lt.Tensor,
        torch.ops.aten.lt.Scalar,
        torch.ops.aten.where.self,
        torch.ops.aten.where.default,
        torch.ops.higher_order.while_loop,
        torch.ops.higher_order.cond,
    ]

    def __init__(self, targets: Optional[list[Callable[..., object]]] = None) -> None:
        super().__init__()
        QuantizerReporterUser.__init__(self)
        self.global_config: Optional[QuantizationConfig] = None
        if targets is None:
            self.targets = self.SHARED_QSPEC_OPS_DEFAULT
            self.support_config_path = (
                __name__ + f".{self.__class__.__name__}.SHARED_QSPEC_OPS_DEFAULT"
            )
        else:
            self.targets = targets
            self.support_config_path = (
                f"CUSTOM TARGETS: {', '.join([str(target) for target in targets])}"
            )

    def get_quantizer_info(self):
        name = self.__class__.__name__
        targeted_nodes_description = ""
        qconfig_label = "shared qparams for connected targeted nodes"
        support_config_path = self.support_config_path
        return QuantizerInfo(
            name,
            targeted_nodes_description,
            qconfig_label,
            support_config_path,
        )

    def _is_annotated(self, node: Node) -> bool:
        return Q_ANNOTATION_KEY in node.meta

    def _get_input_nodes_with_float_output(self, node: Node) -> list[Node]:
        return [
            n
            for n in node.all_input_nodes
            if has_float_output(n) and _shares_qparams_with(node, n)
        ]

    def _get_user_nodes_with_float_input(self, node: Node) -> list[Node]:
        return [n for n in node.users.keys() if has_float_output(node)]

    def _skip_shared_qspec_from_io(self, node: Node, qspec: QuantizationSpec) -> bool:
        return node.op in ("placeholder", "output") and qspec.dtype == torch.uint8

    def _maybe_enqueue_shared_node(
        self, neighbor: Node, shared_nodes: set[Node], bfs_queue: list[Node]
    ) -> None:
        if neighbor.target in self.targets and neighbor not in shared_nodes:
            if not self._is_annotated(neighbor):
                bfs_queue.append(neighbor)

    def _append_output_qspec(self, node: Node, adjacent_qspecs: list[Any]) -> None:
        if not self._is_annotated(node):
            return
        output_qspec = node.meta.get(  # type: ignore[union-attr]
            Q_ANNOTATION_KEY
        ).output_qspec
        if output_qspec is None:
            return
        if self._skip_shared_qspec_from_io(node, output_qspec):
            return
        adjacent_qspecs.append(output_qspec)

    def _append_input_qspec(
        self, user_node: Node, input_node: Node, adjacent_qspecs: list[Any]
    ) -> None:
        if not self._is_annotated(user_node):
            return
        qspec_map = user_node.meta.get(Q_ANNOTATION_KEY)
        if qspec_map is None:
            return
        if input_node not in qspec_map.input_qspec_map:
            return
        input_qspec = qspec_map.input_qspec_map[input_node]
        if input_qspec is None:
            return
        if self._skip_shared_qspec_from_io(user_node, input_qspec):
            return
        adjacent_qspecs.append(input_qspec)

    def _is_quantized_io_boundary(self, node: Node) -> bool:
        """Return True if node is a model input/output annotated by the
        quantizer.

        Such a node sits on the quantized interface but its qspec is often
        filtered out of shared-cluster propagation: a uint8 IO qspec is skipped
        by _skip_shared_qspec_from_io, and an input-state placeholder may carry
        an annotation with no output_qspec. Its presence still signals that the
        cluster is on the quantized data path.

        """
        return node.op in ("placeholder", "output") and self._is_annotated(node)

    def _qspec_contains_uint8(self, qspec: Any) -> bool:
        if isinstance(qspec, list):
            return any(self._qspec_contains_uint8(element) for element in qspec)
        return getattr(qspec, "dtype", None) == torch.uint8

    def _is_uint8_quantized_io_boundary(self, node: Node) -> bool:
        if node.op not in ("placeholder", "output") or not self._is_annotated(node):
            return False

        annotation = node.meta.get(Q_ANNOTATION_KEY)
        if annotation is None:
            return False

        if self._qspec_contains_uint8(annotation.output_qspec):
            return True

        return any(
            self._qspec_contains_uint8(qspec)
            for qspec in annotation.input_qspec_map.values()
        )

    def _model_has_uint8_io(self, model: torch.fx.GraphModule) -> bool:
        return any(
            self._is_uint8_quantized_io_boundary(node) for node in model.graph.nodes
        )

    def _get_shared_clique(
        self, root_node: Node
    ) -> tuple[set[Node], list[Any], bool, bool]:
        shared_nodes = set()
        bfs_queue = [root_node]
        adjacent_qspecs: list[Any] = []
        touches_quantized_io = False
        touches_uint8_quantized_io = False

        while bfs_queue:
            node = bfs_queue.pop(0)
            shared_nodes.add(node)

            for input_node in node.all_input_nodes:
                if not _shares_qparams_with(node, input_node):
                    continue
                self._maybe_enqueue_shared_node(input_node, shared_nodes, bfs_queue)
                self._append_output_qspec(input_node, adjacent_qspecs)
                touches_quantized_io |= self._is_quantized_io_boundary(input_node)
                touches_uint8_quantized_io |= self._is_uint8_quantized_io_boundary(
                    input_node
                )

            for output_node in node.users.keys():
                if not _shares_qparams_with(output_node, node):
                    continue
                self._maybe_enqueue_shared_node(output_node, shared_nodes, bfs_queue)
                self._append_input_qspec(output_node, node, adjacent_qspecs)
                touches_quantized_io |= self._is_quantized_io_boundary(output_node)
                touches_uint8_quantized_io |= self._is_uint8_quantized_io_boundary(
                    output_node
                )

        return (
            shared_nodes,
            adjacent_qspecs,
            touches_quantized_io,
            touches_uint8_quantized_io,
        )

    def _should_skip_while_shared_qspec(self, node: Node) -> bool:
        return node.target == torch.ops.higher_order.while_loop and bool(
            node.meta.get("additional_inputs")
        )

    def _annotate_while_with_additional_inputs(
        self,
        root_node: Node,
        adjacent_qspecs: list[Any],
    ) -> bool:
        if not self._should_skip_while_shared_qspec(root_node):
            return False
        if len(adjacent_qspecs) == 0:
            self.report_reject(
                [root_node],
                "Couldn't find any adjacent quantization spec to annotate while_loop.",
            )
            return True

        input_qspec = adjacent_qspecs[0]
        input_qspec_map: dict[Node, Optional[QuantizationSpec]] = {
            n: input_qspec for n in self._get_input_nodes_with_float_output(root_node)
        }
        output_qspec: Optional[QuantizationSpec] = None
        if len(self._get_user_nodes_with_float_input(root_node)) > 0:
            output_qspec = input_qspec

        _mark_node_as_quantized(
            root_node,
            input_qspec_map,
            output_qspec,
            is_quantized=True,
        )
        self.report_accept([root_node])
        return True

    def _annotate_shared_cluster(self, root_node: Node) -> None:
        if (
            len(self._get_input_nodes_with_float_output(root_node)) == 0
            and len(self._get_user_nodes_with_float_input(root_node)) == 0
        ):
            self.report_reject(
                [root_node],
                "No float inputs nor outputs to annotate",
            )
            _mark_node_as_quantized(
                root_node,
                {},
                None,
                is_quantized=True,
            )
            return

        (
            shared_nodes,
            adjacent_qspecs,
            touches_quantized_io,
            touches_uint8_quantized_io,
        ) = self._get_shared_clique(root_node)

        # If there is no neighbor qspec to propagate but the cluster sits on the
        # quantized I/O boundary (e.g. a state-passthrough cat whose only neighbors
        # are a uint8 model input skipped by _skip_shared_qspec_from_io and an
        # input-state placeholder with no output_qspec), initiate quantization from
        # the global config rather than leaving the cluster in float. Without this,
        # such clusters fall off the integer delegate onto CPU.
        if (
            len(adjacent_qspecs) == 0
            and touches_quantized_io
            and self.global_config is not None
        ):
            global_input_qspec = self.global_config.get_input_act_qspec()
            if global_input_qspec is not None:
                adjacent_qspecs = [global_input_qspec]

        node_order = {node: index for index, node in enumerate(root_node.graph.nodes)}
        ordered_nodes = sorted(shared_nodes, key=lambda node: node_order.get(node, 0))

        if self._annotate_while_with_additional_inputs(root_node, adjacent_qspecs):
            return

        # Ensure the root node is the first one in the graph.
        root_node = ordered_nodes[0]
        if len(adjacent_qspecs) > 0:
            root_node_float_inputs = self._get_input_nodes_with_float_output(root_node)
            if len(root_node_float_inputs) > 0:

                root_node_first_input = root_node_float_inputs[0]
                shared_qspec = SharedQuantizationSpec(
                    (root_node_first_input, root_node)
                )
                for node in shared_nodes:
                    input_qspec_map: dict[Node, Optional[QuantizationSpec]] = {
                        n: shared_qspec  # type: ignore[misc]
                        for n in self._get_input_nodes_with_float_output(node)
                    }
                    if len(self._get_user_nodes_with_float_input(node)) == 0:
                        output_qspec = None
                    else:
                        output_qspec = shared_qspec
                    _mark_node_as_quantized(
                        node, input_qspec_map, output_qspec, is_quantized=True
                    )

                root_node.meta[Q_ANNOTATION_KEY].input_qspec_map[
                    root_node_first_input
                ] = adjacent_qspecs[0]
                self.report_accept(ordered_nodes)
                return

        self.report_reject(
            ordered_nodes,
            "All inputs and outputs to these nodes are non-quantized.",
        )
        return

    def _annotate_graph_outputs(self, model: torch.fx.GraphModule) -> None:
        for output_node in model.graph.nodes:
            if output_node.op != "output" or self._is_annotated(output_node):
                continue

            input_qspec_map = {
                input_node: input_node.meta[Q_ANNOTATION_KEY].output_qspec
                for input_node in output_node.all_input_nodes
                if is_output_annotated(input_node)
            }
            if input_qspec_map:
                _mark_node_as_quantized(
                    output_node,
                    input_qspec_map,
                    None,
                    is_quantized=True,
                )

    def annotate(self, model: torch.fx.GraphModule) -> None:  # type: ignore[override]
        for node in model.graph.nodes:
            if node.target in self.targets and not self._is_annotated(node):
                self._annotate_shared_cluster(node)
        self._annotate_graph_outputs(model)

    def validate(self, model: torch.fx.GraphModule) -> bool:  # type: ignore[override]
        return True
