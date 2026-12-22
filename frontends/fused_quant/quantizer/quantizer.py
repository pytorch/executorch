# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import dataclasses
import re
from abc import ABC, abstractmethod
from typing import Callable, cast, Iterable, Optional

import torch
from executorch.backends.transforms.fused_quant.fuse_aten import (
    arg_names,
    fuse_aten,
    output_node,
    verify_canonical_affine_qdq,
)
from executorch.backends.transforms.fused_quant.graph_utils import is_dequantize_node
from executorch.backends.transforms.permute_pass_utils import get_arg
from torch import fx
from torch._ops import OpOverload
from torch.export import ExportedProgram
from torch.fx.passes.tools_common import stable_topological_sort
from torchao.quantization.pt2e import MinMaxObserver
from torchao.quantization.pt2e.quantizer import (
    ComposableQuantizer,
    QuantizationConfig,
    QuantizationSpecBase,
    Quantizer,
    SharedQuantizationSpec,
    utils as ao_utils,
)
from torchao.quantization.pt2e.quantizer.quantizer import (
    Q_ANNOTATION_KEY,
    QuantizationAnnotation,
)


# Annotations hold node references and do not survive export, but meta["custom"]
# does, so annotating a node with a live qspec also marks it there for fusion.
QUANTIZED_KEY = "fq_quantized"


def annotate_input_qspec_map(
    node: fx.Node, input_node: fx.Node, qspec: Optional[QuantizationSpecBase]
) -> None:
    ao_utils.annotate_input_qspec_map(node, input_node, qspec)
    if qspec is not None:
        node.meta.setdefault("custom", {})[QUANTIZED_KEY] = True


def annotate_output_qspec(node: fx.Node, qspec: Optional[QuantizationSpecBase]) -> None:
    ao_utils.annotate_output_qspec(node, qspec)
    if qspec is not None:
        node.meta.setdefault("custom", {})[QUANTIZED_KEY] = True


class QuantizerBase(Quantizer, ABC):
    """A torchao Quantizer that also fuses."""

    def validate(self, model: fx.GraphModule) -> None:
        """Unused; satisfies the torchao Quantizer contract."""

    @abstractmethod
    def annotate(self, model: fx.GraphModule) -> fx.GraphModule:
        """Stamp QuantizationAnnotation meta on the ops this quantizer owns."""
        ...

    @abstractmethod
    def fuse(self, exported_program: ExportedProgram) -> bool:
        """Fold each dequant -> op -> quant into a fused op; return whether the
        graph changed."""
        ...

    @abstractmethod
    def preserved_ops(self) -> Iterable[OpOverload]:
        """Ops this quantizer matches, kept intact through decomposition."""
        ...


class OpQuantizer(QuantizerBase):
    """A single-op quantizer implementation: annotates and fuses a single op type.

    Args:
        op: The ATen op to match, annotate, and preserve from decomposition.
        fused_op: The fused_quant op to lower matched instances into.
        config: The per-instance quantization config.
        activation_names: Schema names of quantized activation inputs (annotated
            with config.input_activation).
        weight_names: Schema names of quantized weight inputs (annotated with
            config.weight).
        other_names: Schema names of tensor passthroughs (e.g. "bias") that
            occupy the fused op's tensor prefix with a null qparams block.
        output_indices: Outputs to quantize with config.output_activation. Defaults
            to just output 0; a multi-output op can pass e.g. (0, 1). All quantized
            outputs share the single config.output_activation.
        node_filter: Optional predicate restricting which op nodes this quantizer
            owns.
    """

    def __init__(
        self,
        op: OpOverload,
        fused_op: OpOverload,
        config: QuantizationConfig,
        *,
        activation_names: tuple[str, ...] = ("input",),
        weight_names: tuple[str, ...] = (),
        other_names: tuple[str, ...] = (),
        output_indices: tuple[int, ...] = (0,),
        node_filter: Optional[Callable[[fx.Node], bool]] = None,
    ) -> None:
        # Validate arg names.
        valid_names = arg_names(op)
        for name in (*activation_names, *weight_names, *other_names):
            if name not in valid_names:
                raise ValueError(
                    f"{type(self).__name__}: {name!r} is not an argument of {op}; "
                    f"expected one of {valid_names}"
                )

        self.op = op
        self.fused_op = fused_op
        self.config = config
        self.activation_names = activation_names
        self.weight_names = weight_names
        self.other_names = other_names
        self.output_indices = output_indices
        self.node_filter = node_filter

    def matches(self, node: fx.Node) -> bool:
        """Whether this quantizer handles node, the shared gate for annotate and fuse.

        Requires node to pass node_filter, every quantized edge to be a float tensor,
        and every other tensor input to be absent or a float tensor.
        """
        if self.node_filter is not None and not self.node_filter(node):
            return False

        def is_float_tensor(x: fx.Node) -> bool:
            # A dequantize node's output is float by definition; convert-inserted
            # dq/q nodes may not carry meta["val"], so check the target directly.
            if is_dequantize_node(x):
                return True
            return (
                isinstance(x.meta.get("val"), torch.Tensor)
                and x.meta["val"].is_floating_point()
            )

        for name in (*self.activation_names, *self.weight_names):
            # get_arg is not necessarily Node type, e.g. aten.sub(1, x) or aten.div(x, 2.0).
            arg = get_arg(node, name)
            if not isinstance(arg, fx.Node) or not is_float_tensor(arg):
                return False
        for name in self.other_names:
            arg = get_arg(node, name)
            if arg is not None and (
                not isinstance(arg, fx.Node) or not is_float_tensor(arg)
            ):
                return False
        if self.config_for(node).output_activation is not None:
            for output_index in self.output_indices:
                out = output_node(node, output_index)
                if out is not None and not is_float_tensor(out):
                    return False
        return True

    def annotate(self, model: fx.GraphModule) -> fx.GraphModule:
        """Annotate every matching node in the graph. Skips already annotated nodes."""
        for node in model.graph.find_nodes(op="call_function", target=self.op):
            if Q_ANNOTATION_KEY not in node.meta and self.matches(node):
                self.annotate_node(node)
        return model

    def annotate_node(self, node: fx.Node) -> None:
        """Annotate node. Subclasses may override this for custom annotation."""
        config = self.config_for(node)
        for name in self.activation_names:
            annotate_input_qspec_map(
                node, cast(fx.Node, get_arg(node, name)), config.input_activation
            )
        for name in self.weight_names:
            annotate_input_qspec_map(
                node, cast(fx.Node, get_arg(node, name)), config.weight
            )
        # output_node is None if a multi-output op's getitem(output_index) is unused.
        if config.output_activation is not None:
            for output_index in self.output_indices:
                out = output_node(node, output_index)
                if out is not None:
                    annotate_output_qspec(out, config.output_activation)
        node.meta.setdefault(Q_ANNOTATION_KEY, QuantizationAnnotation(_annotated=True))
        node.meta.setdefault("custom", {})[QUANTIZED_KEY] = True

    def fuse(self, exported_program: ExportedProgram) -> bool:
        """Fold each owned node into fused_op.

        A node claimed by a no-op annotation, or one merely sandwiched between its
        neighbors' dq/q, carries no mark and is left alone.
        """
        modified = False
        graph = exported_program.graph
        for node in graph.find_nodes(op="call_function", target=self.op):
            if node.meta.get("custom", {}).get(QUANTIZED_KEY) and self.matches(node):
                self.fuse_node(exported_program, node)
                modified = True
        return modified

    def fuse_node(self, exported_program: ExportedProgram, node: fx.Node) -> fx.Node:
        """Fuse a generic aten op to a matching fused_quant op.

        Subclasses may override for custom fusion logic.
        """
        return fuse_aten(
            exported_program,
            node,
            self.fused_op,
            self.activation_names,
            self.weight_names,
            self.other_names,
            self.output_indices,
        )

    def config_for(self, node: fx.Node) -> QuantizationConfig:
        """The config node is annotated with. Subclasses may vary it per node."""
        return self.config

    def preserved_ops(self) -> Iterable[OpOverload]:
        return (self.op,)


class NoopQuantizer(OpQuantizer):
    """Annotates matching ops with a no-op config so that later quantizers do not
    touch them; must be listed before the quantizer it suppresses.

    A skipped op stays an unfused float aten op, so the later to_edge decomposes
    it into core-aten; the backend must have a kernel for that or compilation
    fails at lowering.
    """

    def __init__(self, op: OpOverload, node_filter: Callable[[fx.Node], bool]) -> None:
        super().__init__(
            op,
            op,  # fused_op target, unused.
            QuantizationConfig(None, None, None, None),
            activation_names=(),
            node_filter=node_filter,
        )

    def annotate_node(self, node: fx.Node) -> None:
        node.meta[Q_ANNOTATION_KEY] = QuantizationAnnotation(input_qspec_map={})

    def fuse(self, exported_program: ExportedProgram) -> bool:
        return False


class UpsampleNearest2dQuantizer(OpQuantizer):
    """Fuses aten.upsample_nearest2d.vec into fused_quant.upsample_nearest2d
    without inserting observers in PTQ (and absorbing existing q/dq in both PTQ
    and QAT, or leaving qparams null when absent)."""

    def __init__(self) -> None:
        super().__init__(
            torch.ops.aten.upsample_nearest2d.vec,
            torch.ops.fused_quant.upsample_nearest2d.default,
            QuantizationConfig(None, None, None, None),
            activation_names=(),
            other_names=("input",),
        )


class MaxPoolQuantizer(OpQuantizer):
    """max_pool2d_with_indices: output 0 (the pooled values, via getitem 0) shares
    the input's observer; the indices output is left unquantized."""

    def __init__(self, config: QuantizationConfig) -> None:
        super().__init__(
            torch.ops.aten.max_pool2d_with_indices.default,
            torch.ops.fused_quant.max_pool2d_with_indices.default,
            config,
        )

    def annotate_node(self, node: fx.Node) -> None:
        """Annotate as usual, then re-point output 0 to share input 0's observer."""
        super().annotate_node(node)
        out = output_node(node)
        if out is not None and self.config.output_activation is not None:
            annotate_output_qspec(
                out,
                SharedQuantizationSpec((cast(fx.Node, node.args[0]), node)),
            )


class FusedQuantQuantizer(ComposableQuantizer, QuantizerBase):
    """Composes several QuantizerBase instances into a single Quantizer.

    Order matters: annotation runs in list order and the first quantizer to claim a
    node wins (later ones skip an already-annotated node). A quantizer that narrows
    or suppresses another, e.g. a node_filtered override or a NoopQuantizer, must
    come before the general one it overrides.
    """

    def __init__(self, quantizers: list[QuantizerBase]) -> None:
        for q in quantizers:
            if not isinstance(q, QuantizerBase):
                raise TypeError(f"{type(q).__name__} is not a QuantizerBase")
        super().__init__(list(quantizers))

    @property
    def child_quantizers(self) -> list[QuantizerBase]:
        """The composed quantizers, typed as the QuantizerBase instances __init__
        admits (ComposableQuantizer types them as plain Quantizer)."""
        return cast(list[QuantizerBase], self.quantizers)

    def fuse(self, exported_program: ExportedProgram) -> bool:
        """Fuse via every child quantizer; return whether anything fused.

        ``exported_program`` is the program exported from the output of
        ``convert_pt2e``. Its affine q/dq must be canonical (see
        ``verify_canonical_affine_qdq``); that is checked before anything fuses.
        Each claimed node then gets a private copy of every shared dequantize it
        reads, since fusion only absorbs a dequantize with a single user.
        """
        verify_canonical_affine_qdq(exported_program.graph)
        modified = _duplicate_shared_dequantize(exported_program.graph)
        for q in self.child_quantizers:
            modified |= q.fuse(exported_program)
        if modified:
            graph_module = exported_program.graph_module
            stable_topological_sort(graph_module)
            graph_module.graph.eliminate_dead_code()
            graph_module.recompile()
        return modified

    def preserved_ops(self) -> list[OpOverload]:
        """The union of every child quantizer's preserved ops, plus torchao's
        affine quantize/dequantize so QAT models keep their q/dq intact."""
        return [
            *(op for q in self.child_quantizers for op in q.preserved_ops()),
            torch.ops.torchao.quantize_affine.default,
            torch.ops.torchao.dequantize_affine.default,
        ]


class ScalarBinaryQuantizer(OpQuantizer):
    """Quantizer for a binary op's ``.Scalar`` overload.

    PyTorch traces ``x + 1e-5`` (e.g. RMSNorm's ``variance + eps``) to
    ``aten.add.Tensor`` with a Python scalar as ``other`` rather than
    ``aten.add.Scalar``. ``transform_for_annotation`` rewrites any such
    ``.Tensor`` node into ``scalar_op`` before annotation, so both traced
    scalar arithmetic and explicit ``scalar_op`` nodes (e.g. from
    decompositions) are annotated and fused uniformly as a single-activation
    ``OpQuantizer``.
    """

    def __init__(
        self,
        scalar_op: OpOverload,
        fused_op: OpOverload,
        config: QuantizationConfig,
        *,
        node_filter: Optional[Callable[[fx.Node], bool]] = None,
    ) -> None:
        super().__init__(
            scalar_op,
            fused_op,
            config,
            activation_names=("input",),
            node_filter=node_filter,
        )

    def transform_for_annotation(self, model: fx.GraphModule) -> fx.GraphModule:
        return rewrite_scalar_binary_ops(model, (self.op,))


def rewrite_scalar_binary_ops(
    model: fx.GraphModule, scalar_ops: Iterable[OpOverload]
) -> fx.GraphModule:
    """Retarget each binary ``.Tensor`` node whose ``other`` is a Python scalar
    to the ``.Scalar`` overload of its op in ``scalar_ops``."""
    modified = False
    for scalar_op in scalar_ops:
        for node in model.graph.find_nodes(
            op="call_function", target=scalar_op.overloadpacket.Tensor
        ):
            if arg1_is_scalar(node):
                node.target = scalar_op
                modified = True
    if modified:
        model.recompile()
    return model


_PER_CHANNEL_QSCHEMES = (torch.per_channel_affine, torch.per_channel_symmetric)


class ConvolutionQuantizer(OpQuantizer):
    """Quantizer for regular (non-transposed) ``aten.convolution``."""

    def __init__(self, config: QuantizationConfig) -> None:
        super().__init__(
            torch.ops.aten.convolution.default,
            torch.ops.fused_quant.convolution.default,
            config,
            activation_names=("input",),
            weight_names=("weight",),
            other_names=("bias",),
            node_filter=lambda node: not get_arg(node, "transposed"),
        )


class TransposedConvolutionQuantizer(OpQuantizer):
    """Quantizer for ungrouped transposed ``aten.convolution``.

    A transposed convolution's weight is ``[C_in, C_out, ...]``, so
    per-output-channel weight scales sit on axis 1, not axis 0.
    """

    def __init__(self, config: QuantizationConfig) -> None:
        weight = config.weight
        if weight is not None and weight.qscheme in _PER_CHANNEL_QSCHEMES:
            config = dataclasses.replace(
                config, weight=dataclasses.replace(weight, ch_axis=1)
            )
        super().__init__(
            torch.ops.aten.convolution.default,
            torch.ops.fused_quant.convolution.default,
            config,
            activation_names=("input",),
            weight_names=("weight",),
            other_names=("bias",),
            node_filter=lambda node: (
                bool(get_arg(node, "transposed")) and get_arg(node, "groups") == 1
            ),
        )


class GroupedTransposedConvolutionQuantizer(OpQuantizer):
    """Quantizer for grouped transposed ``aten.convolution``.

    With ``groups > 1``, axis 1 of a transposed convolution's weight holds only
    ``C_out // groups`` channels, so per-channel weight quantization is not
    valid here.
    """

    @classmethod
    def from_configs(
        cls,
        config: QuantizationConfig,
        weighted_config: QuantizationConfig,
    ) -> "GroupedTransposedConvolutionQuantizer":
        """Use ``weighted_config`` unless its weights are per channel, in which
        case fall back to ``config`` (which must quantize weights per tensor)."""
        weight = weighted_config.weight
        if weight is None or weight.qscheme not in _PER_CHANNEL_QSCHEMES:
            return cls(weighted_config)
        if config.weight is None:
            raise ValueError(
                "GroupedTransposedConvolutionQuantizer: fallback config must "
                "quantize weights per tensor when weighted_config is per channel"
            )
        return cls(config)

    def __init__(self, config: QuantizationConfig) -> None:
        weight = config.weight
        if weight is not None and weight.qscheme in _PER_CHANNEL_QSCHEMES:
            raise ValueError(
                "GroupedTransposedConvolutionQuantizer: config must quantize "
                "weights per tensor, since grouped transposed convolutions "
                "cannot quantize output channels along a single axis"
            )
        super().__init__(
            torch.ops.aten.convolution.default,
            torch.ops.fused_quant.convolution.default,
            config,
            activation_names=("input",),
            weight_names=("weight",),
            other_names=("bias",),
            node_filter=lambda node: (
                bool(get_arg(node, "transposed")) and get_arg(node, "groups") != 1
            ),
        )


def _with_per_tensor_weight(config: QuantizationConfig) -> QuantizationConfig:
    weight = config.weight
    if weight is None or weight.qscheme not in _PER_CHANNEL_QSCHEMES:
        return config
    return dataclasses.replace(
        config,
        weight=dataclasses.replace(
            weight,
            qscheme=(
                torch.per_tensor_symmetric
                if weight.qscheme == torch.per_channel_symmetric
                else torch.per_tensor_affine
            ),
            ch_axis=None,
            observer_or_fake_quant_ctr=MinMaxObserver,
        ),
    )


def get_core_aten_quantizers(
    config: QuantizationConfig,
    weighted_config: Optional[QuantizationConfig] = None,
) -> list[QuantizerBase]:
    """Op quantizers that every backend can share.

    Every op quantized here is core ATen, so each quantizer sees its op after
    export's default decompositions without the op being preserved, and
    whatever is left unclaimed decomposes to the portable kernels. This is not
    every core ATen op. Backends add quantizers for the non-core ops they keep
    whole.

    Convolution uses ``weighted_config``; everything else uses ``config``. Both
    are ordinary ``QuantizationConfig`` values, split by which ops they apply to
    rather than by granularity. The exception is grouped transposed convolution:
    it cannot have per-channel weights, so when ``weighted_config`` is per
    channel it uses ``config``, whose weights must then be per tensor (see
    ``GroupedTransposedConvolutionQuantizer``).

    Without ``weighted_config``, convolution uses ``config``, and a grouped
    transposed convolution gets ``config``'s weight dtype and range per tensor.

    An op with a rule of its own has a named quantizer; every other op is a
    plain ``OpQuantizer``.
    """
    if weighted_config is None:
        config, weighted_config = _with_per_tensor_weight(config), config
    aten, fused_quant = torch.ops.aten, torch.ops.fused_quant
    return [
        OpQuantizer(
            aten.add.Tensor,
            fused_quant.add.default,
            config,
            activation_names=("input", "other"),
        ),
        ScalarBinaryQuantizer(aten.add.Scalar, fused_quant.add.Scalar, config),
        OpQuantizer(
            aten.mul.Tensor,
            fused_quant.mul.default,
            config,
            activation_names=("input", "other"),
        ),
        ScalarBinaryQuantizer(aten.mul.Scalar, fused_quant.mul.Scalar, config),
        OpQuantizer(
            aten.sub.Tensor,
            fused_quant.sub.default,
            config,
            activation_names=("input", "other"),
        ),
        ScalarBinaryQuantizer(aten.sub.Scalar, fused_quant.sub.Scalar, config),
        OpQuantizer(
            aten.div.Tensor,
            fused_quant.div.default,
            config,
            activation_names=("input", "other"),
        ),
        ScalarBinaryQuantizer(aten.div.Scalar, fused_quant.div.Scalar, config),
        OpQuantizer(
            aten.minimum.default,
            fused_quant.minimum.default,
            config,
            activation_names=("input", "other"),
        ),
        OpQuantizer(
            aten.maximum.default,
            fused_quant.maximum.default,
            config,
            activation_names=("input", "other"),
        ),
        OpQuantizer(
            aten.bmm.default,
            fused_quant.bmm.default,
            config,
            activation_names=("input", "mat2"),
        ),
        OpQuantizer(aten.relu.default, fused_quant.relu.default, config),
        MaxPoolQuantizer(config),
        OpQuantizer(aten.avg_pool2d.default, fused_quant.avg_pool2d.default, config),
        UpsampleNearest2dQuantizer(),
        TransposedConvolutionQuantizer(weighted_config),
        GroupedTransposedConvolutionQuantizer.from_configs(config, weighted_config),
        ConvolutionQuantizer(weighted_config),
        OpQuantizer(aten.sigmoid.default, fused_quant.sigmoid.default, config),
        OpQuantizer(aten.tanh.default, fused_quant.tanh.default, config),
        OpQuantizer(aten.hardtanh.default, fused_quant.hard_tanh.default, config),
        OpQuantizer(aten.gelu.default, fused_quant.gelu.default, config),
        OpQuantizer(aten.elu.default, fused_quant.elu.default, config),
        OpQuantizer(aten.leaky_relu.default, fused_quant.leaky_relu.default, config),
        OpQuantizer(aten.rsqrt.default, fused_quant.rsqrt.default, config),
        OpQuantizer(aten.sqrt.default, fused_quant.sqrt.default, config),
        OpQuantizer(aten.pow.Tensor_Scalar, fused_quant.pow.Tensor_Scalar, config),
        OpQuantizer(aten.clamp.default, fused_quant.clamp.default, config),
        OpQuantizer(aten.mean.dim, fused_quant.mean.dim, config),
        OpQuantizer(aten.sum.dim_IntList, fused_quant.sum.dim_IntList, config),
        OpQuantizer(aten.amax.default, fused_quant.amax.default, config),
        OpQuantizer(aten._softmax.default, fused_quant._softmax.default, config),
        OpQuantizer(
            aten._log_softmax.default, fused_quant._log_softmax.default, config
        ),
        OpQuantizer(
            aten.native_layer_norm.default,
            fused_quant.native_layer_norm.default,
            config,
        ),
    ]


def _op_quantizers(quantizers: Iterable[QuantizerBase]) -> list[OpQuantizer]:
    op_quantizers = list(quantizers)
    for quantizer in op_quantizers:
        if not isinstance(quantizer, OpQuantizer):
            raise TypeError(f"{type(quantizer).__name__} is not an OpQuantizer")
    return cast(list[OpQuantizer], op_quantizers)


def with_node_filter(
    quantizers: Iterable[QuantizerBase], node_filter: Callable[[fx.Node], bool]
) -> list[OpQuantizer]:
    """Shallow copies of quantizers that own only the nodes node_filter accepts.

    A quantizer's own node_filter still applies: its copy owns a node only if
    both accept it. The inputs are left as they are, so one list of quantizers
    can give both a scoped override and the defaults it overrides.
    """
    scoped = []
    for quantizer in _op_quantizers(quantizers):
        own_filter = quantizer.node_filter
        copied = copy.copy(quantizer)
        copied.node_filter = (
            node_filter
            if own_filter is None
            else lambda node, own_filter=own_filter: own_filter(node)
            and node_filter(node)
        )
        scoped.append(copied)
    return scoped


def keep_in_float(
    quantizers: Iterable[QuantizerBase], node_filter: Callable[[fx.Node], bool]
) -> list[NoopQuantizer]:
    """One NoopQuantizer per op of quantizers, claiming the nodes node_filter
    accepts so that they stay in float.

    Meant as overrides, listed before the quantizers they suppress. Like any
    NoopQuantizer, it only suppresses quantizers that annotate their own op.
    """
    ops = dict.fromkeys(q.op for q in _op_quantizers(quantizers))
    return [NoopQuantizer(op, node_filter) for op in ops]


# =============================================================================
# node_filter predicates
# =============================================================================


def module_fqn_filter(pattern: str) -> Callable[[fx.Node], bool]:
    """A node_filter matching nodes whose module FQN matches pattern (regex
    search over nn_module_stack)."""
    regex = re.compile(pattern)

    def _filter(node: fx.Node) -> bool:
        return any(
            regex.search(fqn) is not None
            for fqn, _ in node.meta.get("nn_module_stack", {}).values()
        )

    return _filter


def module_type_filter(module_type: type) -> Callable[[fx.Node], bool]:
    """A node_filter matching nodes under a module of exactly module_type (not a
    subclass), from nn_module_stack."""
    name = f"{module_type.__module__}.{module_type.__qualname__}"

    def _filter(node: fx.Node) -> bool:
        # torch.export records the type as its qualified name, older captures
        # as the type itself.
        return any(
            (t if isinstance(t, str) else f"{t.__module__}.{t.__qualname__}") == name
            for _, t in node.meta.get("nn_module_stack", {}).values()
        )

    return _filter


def arg1_is_scalar(node: fx.Node) -> bool:
    """A node_filter for the .Scalar binary variants: True when the second
    operand is a Python scalar (e.g. x + eps) rather than a tensor."""
    return not isinstance(node.args[1], fx.Node)


def _duplicate_shared_dequantize(graph: fx.Graph) -> bool:
    """Give every claimed node a private copy of each shared dequantize it reads.

    ``DuplicateDQPass`` in ``convert_pt2e`` skips affine dequantize and users whose
    annotation observes nothing.
    """
    modified = False
    for node in list(graph.nodes):
        if node.op != "call_function" or not node.meta.get("custom", {}).get(
            QUANTIZED_KEY
        ):
            continue
        for dq in node.all_input_nodes:
            if not is_dequantize_node(dq) or len(dq.users) <= 1:
                continue
            with graph.inserting_after(dq):
                dq_copy = graph.node_copy(dq)
            node.replace_input_with(dq, dq_copy)
            modified = True
    return modified
