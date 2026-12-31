# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Native backend partitioner.

Claims core ATen ops (torch.Tag.core) plus an explicit opt-in set, and delegates
whole torch.cond control-flow ops whose branches are fully supported. Graph
cleanup (CSE, reinplace) runs before lowering via transform_passes, since
ExecuTorch forbids a partitioner from mutating the graph module.
"""

import operator
from typing import Callable, final, List, Mapping, Optional, Tuple

# Register torch.ops.kvcache.update_and_attend and torch.ops.torchao.dequantize_gguf,
# referenced in _SUPPORTED_NON_CORE_OPS.
import executorch.extension.llm.cache.update_and_attend  # noqa: F401
import executorch.extension.llm.export.gguf  # noqa: F401
import torch
from executorch.backends.native.custom_ops import gated_delta_rule_op, rope_op
from executorch.backends.native.passes import backend_inplace_aten_variants

from executorch.exir.backend.compile_spec_schema import CompileSpec

from executorch.exir.backend.partitioner import (
    DelegationSpec,
    Partitioner,
    PartitionResult,
)
from executorch.exir.backend.utils import tag_constant_data, tag_mutated_buffer

from torch.export.exported_program import ExportedProgram
from torch.fx import GraphModule, Node
from torch.fx.passes.infra.partitioner import CapabilityBasedPartitioner
from torch.fx.passes.operator_support import OperatorSupportBase

_REFLECTION_PAD_OPS = {
    2: torch.ops.aten.reflection_pad1d.default,
    4: torch.ops.aten.reflection_pad2d.default,
    6: torch.ops.aten.reflection_pad3d.default,
}

# Ops kept intact for native fusion or direct lowering.
_SUPPORTED_NON_CORE_OPS = [
    torch.ops.aten.matmul.default,
    torch.ops.aten.linear.default,
    torch.ops.aten.addmm.default,
    torch.ops.aten.scaled_dot_product_attention.default,
    # GGUF weight dequantize stays in the delegate; the serializer folds it into a
    # PackedQuant weight on the consuming op.
    torch.ops.torchao.dequantize_gguf.default,
    torch.ops.torchao.choose_qparams_affine.default,
    torch.ops.torchao.quantize_affine.default,
    torch.ops.torchao.dequantize_affine.default,
    rope_op,
    gated_delta_rule_op,
    torch.ops.aten.rms_norm.default,
    # Attention over a runtime-owned KV cache; engines bind the cache at load.
    torch.ops.kvcache.update_and_attend.default,
    torch.ops.aten.softplus.default,
    torch.ops.aten.silu.default,
    torch.ops.aten.glu.default,
    *_REFLECTION_PAD_OPS.values(),
    torch.ops.aten.log10.default,
    torch.ops.aten.max.default,
]

# A SymInt, and any op arg that references one, is an execution-time value. An
# engine must use its current value on every execute, not the one seen at load,
# or reject the graph at load.
_SUPPORTED_SYMBOLIC_OPS = {
    operator.add,
    operator.floordiv,
    operator.mul,
    operator.neg,
    operator.sub,
}

# Maps a control-flow higher-order op to the arg indices of its branch submodule
# get_attr nodes (cond's true and false fns).
_HOP_SUBMODULE_ARG_INDICES = {
    torch.ops.higher_order.cond: (1, 2),
}

EXTERNAL_CONSTANTS_TAG_KEY = "external_constants_tag"
# Opt preprocess into handing constants back on NativeDelegateInfo instead of
# copying them into a NamedDataStore. Set by to_native; a program lowered this way
# has no constants to serialize into a PTE, so it must not reach to_executorch.
PTN_SERIALIZATION_KEY = "serialize_as_ptn"


class NativeSupportedOperators(OperatorSupportBase):
    _NON_CORE = set(_SUPPORTED_NON_CORE_OPS) | backend_inplace_aten_variants()

    def is_node_supported(
        self, submodules: Mapping[str, torch.nn.Module], node: Node
    ) -> bool:
        if node.op in ("placeholder", "output", "get_attr"):
            return False
        if node.op != "call_function":
            return False
        if isinstance(node.target, torch._ops.HigherOrderOperator):
            return False
        if node.target is operator.getitem:
            return self._is_getitem_supported(submodules, node)
        if node.target in _SUPPORTED_SYMBOLIC_OPS:
            return True

        from executorch.exir.dialects.edge._ops import EdgeOpOverload

        target = node.target
        if isinstance(target, EdgeOpOverload):
            target = target._op
        if isinstance(target, torch._ops.OpOverload):
            if target in self._NON_CORE:
                return True
            return torch.Tag.core in target.tags or torch.Tag.view_copy in target.tags
        return False

    def _is_getitem_supported(
        self, submodules: Mapping[str, torch.nn.Module], node: Node
    ) -> bool:
        # Tuple projections are folded into their producer during serialization.
        if len(node.args) < 2:
            return False
        producer, index = node.args[:2]
        if (
            not isinstance(producer, Node)
            or not isinstance(index, int)
            or isinstance(index, bool)
            or index < 0
        ):
            return False
        values = producer.meta.get("val")
        if not isinstance(values, (tuple, list)) or index >= len(values):
            return False
        if not self.is_node_supported(submodules, producer):
            return False
        return (
            sum(
                user.target is operator.getitem
                and len(user.args) >= 2
                and user.args[1] == index
                for user in producer.users
            )
            == 1
        )


def _branch_graph_module(gm: GraphModule, node: Node) -> Optional[GraphModule]:
    """Resolve a get_attr node to the branch/body GraphModule it names."""
    if node.op != "get_attr":
        return None
    try:
        sub = gm.get_submodule(str(node.target))
    except AttributeError:
        return None
    return sub if isinstance(sub, GraphModule) else None


def _hop_branch_nodes(node: Node) -> List[Node]:
    """The get_attr arg nodes carrying a control-flow HOP's branch submodules."""
    indices = _HOP_SUBMODULE_ARG_INDICES.get(node.target)
    if indices is None:
        return []
    out: List[Node] = []
    for i in indices:
        if i < len(node.args):
            arg = node.args[i]
            if isinstance(arg, Node) and arg.op == "get_attr":
                out.append(arg)
    return out


def _submodule_fully_supported(
    gm: GraphModule, op_support: OperatorSupportBase
) -> bool:
    """True if every op in a branch (recursing into nested HOPs) is supported."""
    for node in gm.graph.nodes:
        if node.op != "call_function":
            continue
        if isinstance(node.target, torch._ops.HigherOrderOperator):
            branch_nodes = _hop_branch_nodes(node)
            if not branch_nodes:
                return False
            for b in branch_nodes:
                sub = _branch_graph_module(gm, b)
                if sub is None or not _submodule_fully_supported(sub, op_support):
                    return False
        elif not op_support.is_node_supported({}, node):
            return False
    return True


@final
class NativePartitioner(Partitioner):
    def __init__(
        self,
        external_constants_tag: Optional[str] = "native_weights",
        *,
        _serialize_as_ptn: bool = False,
        _zero_initialized_buffers: frozenset[str] = frozenset(),
    ) -> None:
        """Partition for the native backend.

        Args:
            external_constants_tag: NamedDataStore tag for constants, or None
                to embed them in the PTE.
            _serialize_as_ptn: Reserved for ``to_native``. This path omits the
                constants that ``to_executorch`` needs to build a complete PTE.
            _zero_initialized_buffers: Nonpersistent buffers written by any
                method in the PTN, including methods other than this one.
        """
        from executorch.backends.native.preprocess import NativeBackend

        if _serialize_as_ptn and external_constants_tag is not None:
            raise ValueError(
                "NativePartitioner: external_constants_tag only applies to the "
                "NamedDataStore path; pass external_constants_tag=None alongside "
                "_serialize_as_ptn=True."
            )

        self._serialize_as_ptn = _serialize_as_ptn
        self._zero_initialized_buffers = _zero_initialized_buffers
        compile_specs: List[CompileSpec] = []
        if external_constants_tag is not None:
            compile_specs.append(
                CompileSpec(
                    EXTERNAL_CONSTANTS_TAG_KEY,
                    external_constants_tag.encode("utf-8"),
                )
            )
        if _serialize_as_ptn:
            compile_specs.append(CompileSpec(PTN_SERIALIZATION_KEY, b"1"))
        self.delegation_spec = DelegationSpec(NativeBackend.__name__, compile_specs)

    def ops_to_not_decompose(
        self, ep: ExportedProgram
    ) -> Tuple[List[torch._ops.OpOverload], Optional[Callable[[Node], bool]]]:
        # Already-partitioned graph -> nothing to preserve.
        from executorch.exir.lowered_backend_module import executorch_call_delegate

        for node in ep.graph.nodes:
            if node.op == "call_function" and node.target is executorch_call_delegate:
                return ([], None)

        present: List[torch._ops.OpOverload] = []
        seen = set()
        for node in ep.graph.nodes:
            if node.op != "call_function":
                continue
            if not isinstance(node.target, torch._ops.OpOverload):
                continue
            target = node.target
            if target is torch.ops.aten.pad.default:
                padding = node.args[1] if len(node.args) > 1 else node.kwargs.get("pad")
                mode = node.args[2] if len(node.args) > 2 else node.kwargs.get("mode")
                if mode == "reflect" and isinstance(padding, (list, tuple)):
                    target = _REFLECTION_PAD_OPS.get(len(padding), target)
            if target in _SUPPORTED_NON_CORE_OPS and target not in seen:
                present.append(target)
                seen.add(target)

        return (present, None)

    def partition(self, exported_program: ExportedProgram) -> PartitionResult:
        partition_tags = {}
        op_support = NativeSupportedOperators()

        capability_partitioner = CapabilityBasedPartitioner(
            exported_program.graph_module,
            op_support,
            allows_single_node_partition=True,
        )

        partition_list = capability_partitioner.propose_partitions()

        for partition in partition_list:
            for node in partition.nodes:
                tag = f"tag{partition.id}"
                node.meta["delegation_tag"] = tag
                partition_tags[tag] = self.delegation_spec

        # Delegate each control-flow HOP whose branches are fully supported. HOPs
        # are unsupported by is_node_supported (so the capability partitioner skips
        # them); tagging the HOP node and its branch get_attr args together makes
        # the fuser pull the branch submodules into one delegated subgraph.
        gm = exported_program.graph_module
        hop_id = 0
        for node in gm.graph.nodes:
            if node.op != "call_function":
                continue
            if node.target not in _HOP_SUBMODULE_ARG_INDICES:
                continue
            branch_nodes = _hop_branch_nodes(node)
            if not branch_nodes:
                continue
            if not all(
                (sub := _branch_graph_module(gm, b)) is not None
                and _submodule_fully_supported(sub, op_support)
                for b in branch_nodes
            ):
                continue
            tag = f"hop_tag{hop_id}"
            hop_id += 1
            node.meta["delegation_tag"] = tag
            for b in branch_nodes:
                b.meta["delegation_tag"] = tag
            partition_tags[tag] = self.delegation_spec

        tag_constant_data(exported_program)
        if self._serialize_as_ptn:
            sig = exported_program.graph_signature
            buffers = sig.inputs_to_buffers
            non_persistent = sig.non_persistent_buffers
            nodes = {node.name: node for node in gm.graph.nodes}
            writers = {key: nodes[name] for name, key in sig.buffers_to_mutate.items()}
            for name, key in buffers.items():
                buffer = nodes[name]
                if key in self._zero_initialized_buffers and key in non_persistent:
                    buffer.meta["native_mutable_buffer"] = key
                # A full overwrite has no data dependency on the old buffer.
                if not buffer.users and key in writers:
                    tag = writers[key].meta.get("delegation_tag")
                    if tag is not None:
                        buffer.meta["delegation_tag"] = tag
        tag_mutated_buffer(exported_program)

        return PartitionResult(
            tagged_exported_program=exported_program,
            partition_tags=partition_tags,
        )
