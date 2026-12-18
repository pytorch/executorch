#
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#

"""
MLX Program Builder - converts an ExportedProgram to an MLXGraph.

This module is responsible for:
1. Walking the FX graph from an ExportedProgram
2. Converting each node to the corresponding MLX op
3. Managing tensor and value slots
4. Building the final MLXGraph dataclass for serialization

Op handlers are registered in ops.py.
Pattern handlers are registered in patterns.py.
"""

from __future__ import annotations

import traceback
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, DefaultDict, Dict, List, Optional, Set, Tuple, Union

import torch
from executorch.backends.mlx._logging import logger
from executorch.backends.mlx.builder.op_helpers import torch_dtype_to_scalar_type
from executorch.backends.mlx.builder.op_registry import (
    Handler,
    PatternHandler,
    REGISTRY,
)
from executorch.backends.mlx.builder.pattern_matcher import PatternMatcher
from executorch.backends.mlx.builder.slot_manager import (
    IdSpace,
    IdType,
    Slot,
    SlotManager,
)
from executorch.backends.mlx.serialization.mlx_graph_schema import (
    FloatOrVid,
    IdCopyNode,
    Instruction,
    InstructionChain,
    IntOrVid,
    IntOrVidOrTid,
    MLXGraph,
    NamedSlot,
    OpNodeUnion,
    ShapeDim,
    SlotType,
    SlotVariant,
    TensorMeta,
    Tid,
    Vid,
)
from executorch.exir._serialize._named_data_store import (
    _tensor_to_bytes,
    NamedDataStore,
)
from executorch.exir.tensor_layout import TensorLayout
from torch.export.exported_program import ExportedProgram
from torch.fx.node import Node
from torch.utils import _pytree as pytree


def _check_dtype(node: Node) -> Optional[str]:
    """
    Check if a node has a supported dtype.

    Args:
        node: The FX node to check

    Returns:
        None if the node's dtype is supported, otherwise an error message string
    """
    fake_val = node.meta.get("val", None)
    if fake_val is not None and hasattr(fake_val, "dtype"):
        try:
            torch_dtype_to_scalar_type(fake_val.dtype)
        except ValueError:
            return f"has unsupported dtype: {fake_val.dtype}"
    return None


def _check_input_dtypes(node: Node) -> Optional[str]:
    """
    Check if all input tensors to a node have supported dtypes.

    Args:
        node: The FX node to check

    Returns:
        None if all input dtypes are supported, otherwise an error message string
        describing which input (arg position or kwarg name) has an unsupported dtype
    """
    # Check positional args, including tensor lists such as aten.cat's
    for i, arg in enumerate(node.args):
        for a in pytree.tree_leaves(arg):
            if isinstance(a, Node):
                dtype_error = _check_dtype(a)
                if dtype_error is not None:
                    return f"arg[{i}] ({a.name}) {dtype_error}"

    # Check kwargs
    for kwarg_name, kwarg_val in node.kwargs.items():
        if isinstance(kwarg_val, Node):
            dtype_error = _check_dtype(kwarg_val)
            if dtype_error is not None:
                return f"kwarg '{kwarg_name}' ({kwarg_val.name}) {dtype_error}"

    return None


@dataclass
class NodeInfo:
    handled: bool = False
    handler: Optional[Union[Handler, PatternHandler]] = None
    supported: bool = False
    unsupported_reason: Optional[str] = None
    name: Optional[str] = None
    remaining_reads: int = 0


class MLXProgramBuilder:
    """
    Builds an MLXGraph from an ExportedProgram.

    Args:
        ep: The ExportedProgram to build from
    """

    def __init__(self, ep: ExportedProgram, named_data_key_prefix: str = ""):
        self.ep: ExportedProgram = ep
        self._chains: List[List[Instruction]] = [[]]  # chain 0 = main
        self._current_chain: int = 0
        self.init_chain_idx: int = -1
        self.extra_constants: Dict[str, torch.Tensor] = {}
        self.slot_manager = SlotManager()
        self.node_info: DefaultDict[Node, NodeInfo] = defaultdict(NodeInfo)
        self._mlx_graph: Optional[MLXGraph] = None
        self._mutated_input_slots: Set[Slot] = set()
        # Map from SymInt symbol names (e.g., "s77") to the FX Node that produces them.
        # This is used to resolve symbolic tensor dimensions to Vid references.
        self._symint_to_node: Dict[str, Node] = {}
        # Maps for remapping local slot indices to global Tid/Vid indices during build
        self._tid_slot_map: List[Tuple[Tid, Slot]] = []
        self._vid_slot_map: List[Tuple[Vid, Slot]] = []
        # Prefix for named_data_store keys and named_slots to avoid collisions
        # in multi-method programs where different methods may have lifted tensor
        # constants with the same auto-generated name.
        self._named_data_key_prefix: str = named_data_key_prefix
        # Unprefixed canonical-name → Slot for constants, populated by _build_io_maps().
        # Used by get_named_data_store() to look up tensors without prefix interference.
        self._constant_name_to_slot: Dict[str, Slot] = {}
        # Per-weight memo for repacking handlers, keyed by the raw weight's
        # canonical name. Lets a weight feeding two ops (a tied embedding and
        # lm_head, say) be repacked once, which also makes it safe to release
        # the raw tensor after the first repack.
        self.repack_cache: Dict[str, Any] = {}
        # True while classifying nodes rather than emitting; gates weight release.
        self._check_only: bool = False

    def _prefix_key(self, name: str) -> str:
        """Apply the named-data key prefix for the .pte namespace.

        This is the single point where canonical (unprefixed) names are
        transformed into the external keys used in the .pte's ``named_data``
        section and the FlatBuffer ``named_slots`` field.
        """
        if self._named_data_key_prefix:
            return f"{self._named_data_key_prefix}/{name}"
        return name

    def emit(self, op: OpNodeUnion) -> None:
        self._chains[self._current_chain].append(Instruction(op=op))

    def emit_init(self, op: OpNodeUnion) -> None:
        if self.init_chain_idx == -1:
            self.init_chain_idx = len(self._chains)
            self._chains.append([])
        self._chains[self.init_chain_idx].append(Instruction(op=op))

    @contextmanager
    def new_chain(self):
        """Context manager that creates a new instruction chain and redirects emit() to it.

        Usage:
            with P.new_chain() as chain_idx:
                P.emit(MulNode(...))   # goes to the new chain
            # P.emit() goes back to the previous chain
        """
        chain_idx = len(self._chains)
        self._chains.append([])
        prev_chain = self._current_chain
        self._current_chain = chain_idx
        try:
            yield chain_idx
        finally:
            self._current_chain = prev_chain

    def args(self, node: Node) -> Tuple[Any, ...]:
        return self.slot_map(node.args)

    def kwargs(self, node: Node) -> Dict[str, Any]:
        return self.slot_map(node.kwargs)

    def slot_map(self, tree):
        leaves, spec = pytree.tree_flatten(tree)
        new_leaves = []
        for a in leaves:
            if isinstance(a, Node):
                # Use make_or_get_slots which handles both single and multi-output nodes.
                # For single-output nodes, returns a 1-tuple; for multi-output, returns n-tuple.
                # We unwrap single-element tuples for convenience.
                slots = self.make_or_get_slots(a)
                if len(slots) == 1:
                    new_leaves.append(slots[0])
                else:
                    new_leaves.append(slots)
            else:
                new_leaves.append(a)

        for a in new_leaves:
            if isinstance(a, Slot):
                assert self.slot_manager.is_alive(
                    a
                ), f"Slot {a} is not alive; it was either already freed or never created"

        return pytree.tree_unflatten(new_leaves, spec)

    def make_or_get_slots(
        self, node: Node, id_space: IdSpace = IdSpace.Temp
    ) -> Tuple[Slot, ...]:
        """Get or create slots for a multi-output node. Always returns a tuple."""
        return self.slot_manager.make_or_get_slots(node, id_space)

    def make_or_get_slot(self, node: Node, id_space: IdSpace = IdSpace.Temp) -> Slot:
        """Get or create a slot for a single-output node. Returns a single Slot."""
        return self.slot_manager.make_or_get_slot(node, id_space)

    def set_slot(self, node: Node, slot: Slot):
        self.slot_manager.set_slot(node, slot)

    def make_tmp_slot(self) -> Tuple[str, Slot]:
        """Create a temporary tensor slot."""
        return self.slot_manager.make_tmp_slot()

    def make_tmp_value_slot(self) -> Tuple[str, Slot]:
        """Create a temporary value (SymInt) slot."""
        return self.slot_manager.make_tmp_value_slot()

    def tmp_scope(self):
        """Context manager scoping temporary slot ids for reuse.

        See :meth:`SlotManager.tmp_scope`.
        """
        return self.slot_manager.tmp_scope()

    def make_or_get_constant(self, name: str, tensor: torch.Tensor) -> Slot:
        """
        Creates an extra constant outside of the ExportedProgram state_dict.
        Ops can use this to add constants during build that do not exist in the
        ExportedProgram state_dict, e.g., doing naive packing of quantized ops.
        """
        assert name not in self.ep.state_dict
        assert name not in self.ep.constants

        if name in self.extra_constants:
            # During fake tensor tracing, we can't use torch.equal
            # Just assume tensors with same name are the same
            slot = self.slot_manager.get_slot(name)
            assert slot is not None
            return slot

        slot = self.slot_manager.make_constant_slot(name)
        self.extra_constants[name] = tensor
        return slot

    def get_placeholder_target_and_tensor(self, node: Node) -> Tuple[str, torch.Tensor]:
        assert node.op == "placeholder"
        placeholder_name = node.name

        sig = self.ep.graph_signature
        sd = self.ep.state_dict
        consts = self.ep.constants

        for ispec in sig.input_specs:
            if ispec.arg.name != placeholder_name:
                continue
            target = ispec.target
            if target is None:
                continue
            if target in sd:
                return (target, sd[target])
            if target in consts:
                return (target, consts[target])

        raise KeyError(f"Unable to resolve placeholder {placeholder_name}")

    def get_placeholder_target(self, node: Node) -> str:
        """Resolve a placeholder to its state_dict / constants key.

        Unlike get_placeholder_target_and_tensor this never touches the data, so
        it still answers after the tensor has been released.
        """
        assert node.op == "placeholder"
        for ispec in self.ep.graph_signature.input_specs:
            if ispec.arg.name == node.name and ispec.target is not None:
                return ispec.target
        raise KeyError(f"Unable to resolve placeholder {node.name}")

    def release_placeholder_tensor(self, node: Node) -> None:
        """Drop a placeholder's data once a handler has finished repacking it.

        A repacking handler replaces a raw weight with new constants, leaving
        the original dead. It would otherwise stay in the ExportedProgram until
        get_named_data_store() sweeps unused constants -- which only runs after
        the whole graph is built. Dropping it frees the raw weight only when
        nothing else holds it: during lowering, the delegate's program shares
        its tensors with the owning program (see
        MLXBackend.copy_exported_program_for_preprocess).

        Only call this when the raw data is fully consumed: the lowering must
        not reference the placeholder's slot in any emitted instruction, or it
        will have no data to serialize (get_named_data_store raises in that
        case rather than emitting a .pte with a missing weight).

        Ignored during a support check. Those run against the caller's own
        program rather than a delegate submodule, and torch still needs its
        state dict afterwards -- deleting there fails later in
        _unlift_exported_program_lifted_states. The check-only builder is
        discarded anyway, so there is nothing to reclaim.
        """
        if self._check_only:
            return
        self._delete_constant_tensor(self.get_placeholder_target(node))

    def slot_to_tid(self, slot: Slot) -> Tid:
        """Convert a tensor Slot to a Tid, recording it for later remapping."""
        assert slot.id_type == IdType.Tensor
        # Use local slot.idx as placeholder - will be remapped to global idx in build()
        tid = Tid(idx=slot.idx)
        self._tid_slot_map.append((tid, slot))
        return tid

    def slot_to_vid(self, slot: Slot) -> Vid:
        """Convert a value Slot to a Vid, recording it for later remapping."""
        assert slot.id_type != IdType.Tensor
        vid = Vid(idx=slot.idx)
        self._vid_slot_map.append((vid, slot))
        return vid

    def to_int_or_vid(self, v: Union[int, Slot]) -> IntOrVid:
        if isinstance(v, Slot):
            return IntOrVid.from_vid(self.slot_to_vid(v))
        return IntOrVid.from_literal(int(v))

    def to_float_or_vid(
        self, v: Union[float, int, Slot], dtype: Optional[torch.dtype] = None
    ) -> FloatOrVid:
        if isinstance(v, Slot):
            return FloatOrVid.from_vid(self.slot_to_vid(v))
        # For an int dtype, raise to keep the op on the CPU, so the int is not
        # rounded. A bool fill needs only v != 0, which a double keeps.
        if dtype not in (None, torch.bool) and not dtype.is_floating_point:
            if isinstance(v, int) and float(v) != v:
                raise ValueError(f"{v} does not fit a double exactly")
        return FloatOrVid.from_literal(float(v))

    def to_int_or_vid_or_tid(self, v: Union[int, Slot]) -> IntOrVidOrTid:
        if isinstance(v, Slot):
            if v.id_type == IdType.Tensor:
                return IntOrVidOrTid.from_tid(self.slot_to_tid(v))
            return IntOrVidOrTid.from_vid(self.slot_to_vid(v))
        return IntOrVidOrTid.from_literal(int(v))

    def _mark_read(self, node: Node, consumer: Optional[Node] = None):
        assert self.node_info[node].handled, f"Node {node} is not handled"
        assert (
            self.node_info[node].remaining_reads > 0
        ), f"Reading node {node}, but it has no remaining reads"
        self.node_info[node].remaining_reads -= 1

        if self.node_info[node].remaining_reads == 0:
            slot = self.slot_manager.get_slot(node)
            if slot is None:
                return
            if not isinstance(slot, tuple):
                slot = (slot,)
            # When the consuming node reuses one of this node's slots in place as
            # its own output (out == in, e.g. an in-place unary like exp_), the
            # slot's lifetime transfers to the consumer: it must NOT be reclaimed
            # here, or a later allocation could grab the same id while the
            # consumer (which shares it) is still live. The consumer frees it when
            # its own reads finish. Slot equality is identity-based.
            aliased: set = set()
            if consumer is not None:
                consumer_slot = self.slot_manager.get_slot(consumer)
                if consumer_slot is not None:
                    if not isinstance(consumer_slot, tuple):
                        consumer_slot = (consumer_slot,)
                    aliased = set(consumer_slot)
            for s in slot:
                if s.id_space != IdSpace.Temp:
                    continue
                if s in aliased:
                    continue
                if s.id_type == IdType.Tensor:
                    self.slot_manager.tid_managers[IdSpace.Temp].return_id(s.idx)
                else:
                    self.slot_manager.vid_managers[IdSpace.Temp].return_id(s.idx)

    def _mark_node_handled(self, node: Node, *, handler: Optional[Handler] = None):
        if self.node_info[node].handled:
            return
        self.node_info[node].handled = True
        self.node_info[node].remaining_reads = len(node.users)
        self.node_info[node].handler = handler

        if handler == PatternHandler.deferred_handler:
            return

        def mark_read(n: Node):
            flat_args, spec = pytree.tree_flatten((n.args, n.kwargs))
            seen = set()
            for a in flat_args:
                if isinstance(a, Node):
                    if a not in seen:
                        self._mark_read(a, consumer=n)
                        seen.add(a)

        if isinstance(handler, PatternHandler):
            for n in handler.body:
                mark_read(n)
        mark_read(node)

    def _mark_node_supported(self, node: Node, *, handler: Optional[Handler] = None):
        self.node_info[node].supported = True
        self._mark_node_handled(node, handler=handler)

    def _mark_node_unsupported(self, node: Node, reason: str):
        self.node_info[node].supported = False
        self.node_info[node].unsupported_reason = reason
        self._mark_node_handled(node)

    def _is_handled(self, node: Node) -> bool:
        return self.node_info[node].handled

    def _mark_supported(
        self, nodes: Union[List[Node], Node], *, handler: Optional[Handler] = None
    ) -> None:
        if isinstance(nodes, Node):
            nodes = [nodes]
        for node in nodes:
            self._mark_node_supported(node, handler=handler)

    def _mark_unsupported(self, nodes: Union[List[Node], Node], reason: str) -> None:
        if isinstance(nodes, Node):
            nodes = [nodes]
        for node in nodes:
            self._mark_node_unsupported(node, reason)

    def _make_io_slots(self):  # noqa: C901
        from torch.export.graph_signature import (
            ConstantArgument,
            InputKind,
            OutputKind,
            SymIntArgument,
            TensorArgument,
        )

        output_kind_targets = defaultdict(set)
        constant_tensors = {}
        user_inputs = []
        user_outputs = []
        mutable_buffers = []
        unused_placeholders = {
            node.name
            for node in self.ep.graph.nodes
            if node.op == "placeholder" and not node.users
        }

        for ospec in self.ep.graph_signature.output_specs:
            kind = ospec.kind
            arg = ospec.arg
            name = arg.name
            target = ospec.target
            if target is not None:
                output_kind_targets[kind].add(target)
            if kind == OutputKind.USER_OUTPUT:
                user_outputs.append(name)

        for ispec in self.ep.graph_signature.input_specs:
            kind = ispec.kind
            arg = ispec.arg
            name = arg.name
            target = ispec.target

            if isinstance(arg, TensorArgument):
                if kind == InputKind.PARAMETER:
                    # Parameters are treated as constants (not mutated)
                    constant_tensors[name] = target
                elif kind == InputKind.BUFFER:
                    if target in output_kind_targets[OutputKind.BUFFER_MUTATION]:
                        mutable_buffers.append(name)
                    else:
                        # Non-mutated buffers (like lifted tensor constants) are constants
                        constant_tensors[name] = target
                elif kind == InputKind.USER_INPUT:
                    user_inputs.append(name)
                elif kind == InputKind.CONSTANT_TENSOR:
                    constant_tensors[name] = target
                else:
                    raise NotImplementedError(
                        f"Support for input {arg} is not implemented"
                    )
            elif isinstance(arg, SymIntArgument):
                if kind == InputKind.USER_INPUT:
                    user_inputs.append(name)
                else:
                    raise NotImplementedError(
                        f"Support for input {arg} is not implemented"
                    )
            elif isinstance(arg, ConstantArgument) and name in unused_placeholders:
                # Export can retain specialized arguments (including None) in the
                # signature even though the graph does not consume them.
                continue
            else:
                raise NotImplementedError(f"Support for input {arg} is not implemented")

        constant_targets = set()
        for node in self.ep.graph.nodes:
            if node.op == "placeholder":
                if node.users == {}:
                    continue
                if node.name in constant_tensors:
                    # Constant data is named by target, so a second slot would get none.
                    target = constant_tensors[node.name]
                    if target in constant_targets:
                        raise ValueError(
                            f"constant '{target}' has more than one placeholder, "
                            f"'{node.name}' is a second one"
                        )
                    constant_targets.add(target)
                    self.make_or_get_slot(node, id_space=IdSpace.Constant)
                elif node.name in user_inputs:
                    val = node.meta.get("val", None)
                    if isinstance(val, torch.Tensor) and not val.is_contiguous():
                        raise ValueError(
                            f"MLX backend requires contiguous input tensors, "
                            f"but input '{node.name}' has non-contiguous strides. "
                            f"shape={list(val.shape)}, stride={list(val.stride())}. "
                            f"Ensure example inputs passed to torch.export.export() "
                            f"are contiguous (call .contiguous() on them)."
                        )
                    self.make_or_get_slot(node, id_space=IdSpace.Input)
                elif node.name in mutable_buffers:
                    self.make_or_get_slot(node, id_space=IdSpace.MutableBuffer)
                else:
                    raise NotImplementedError(
                        f"Support for placeholder {node.name} is not implemented"
                    )
            elif node.op == "output":
                outs, _ = pytree.tree_flatten(node.args)
                for o in outs:
                    if isinstance(o, Node) and o.name in user_outputs:
                        self.make_or_get_slot(o, id_space=IdSpace.Output)

    def _mark_noop(self):
        """Mark noops and dead nodes."""
        dead = set()
        noop_handler = REGISTRY.get_noop_handler()
        if noop_handler is None:
            return

        for n in reversed(self.ep.graph.nodes):
            handler = REGISTRY.get_handler(n)
            if handler == noop_handler:
                dead.add(n)

            if n.op != "output" and all(user in dead for user in n.users):
                self.node_info[n].handler = noop_handler
                dead.add(n)

    def _apply_patterns(self) -> None:
        """
        Find and apply pattern handlers to the graph.

        Uses PatternMatcher to discover multi-node patterns and assigns
        handlers to matched nodes. This must run BEFORE _mark_noop so
        pattern body nodes don't get incorrectly marked as dead.
        """
        matcher = PatternMatcher(self.ep, REGISTRY)
        for handler in matcher.find_patterns():
            handler.set_handlers(self)

    def _process_nodes(self, check_only: bool = False) -> None:  # noqa C901
        """
        Common logic for processing all nodes: create slots, match patterns, run handlers.

        This method:
        1. Creates I/O slots for placeholders and outputs
        2. Matches patterns FIRST (so body nodes get handlers and aren't marked dead)
        3. Marks dead/noop nodes
        4. Runs handlers for remaining nodes, marking them supported/unsupported

        The ordering is important: patterns must be matched before noops because
        some pattern body nodes (e.g., update_cache) have no users since they
        mutate in-place, but they're not dead - they're handled by the pattern.

        With ``check_only``, a handler that provides a support check is asked
        instead of being run. Only support status is populated in that mode; no
        instructions are emitted for those nodes and no constants are repacked.
        """
        self._check_only = check_only
        self._make_io_slots()

        # Apply patterns BEFORE _mark_noop so pattern body nodes don't get
        # incorrectly marked as dead (e.g., update_cache nodes have no users
        # since they mutate in-place, but they're not dead)
        self._apply_patterns()
        self._mark_noop()

        def mark_unsupported(n: Node, reason: str) -> None:
            if n.meta.get("val", None) is not None:
                self.slot_manager.make_or_get_slots(n)
            self._mark_unsupported(n, reason)

        for n in self.ep.graph.nodes:
            if self._is_handled(n):
                continue

            if self.node_info[n].handler is not None:
                handler = self.node_info[n].handler
                if (
                    check_only
                    and isinstance(handler, PatternHandler)
                    and type(handler).has_support_check()
                ):
                    if handler.supported(self, n):
                        self._mark_supported(n, handler=handler)
                    else:
                        mark_unsupported(
                            n,
                            f"{type(handler).__name__}.supported() rejected "
                            f"target={n.target}",
                        )
                    continue
                with self.tmp_scope():
                    handler(self, n)
                self._mark_supported(n, handler=handler)
                continue

            # Check input dtypes before processing node
            unsupported_dtype_msg = _check_input_dtypes(n)
            if unsupported_dtype_msg is not None:
                mark_unsupported(n, unsupported_dtype_msg)
                continue

            if n.op in ("placeholder", "output"):
                dtype_error = _check_dtype(n)
                if dtype_error is not None:
                    # A placeholder consumed entirely by pattern handlers (which
                    # repack it into new constants -- e.g. an MX fp8/e8m0 weight
                    # reinterpreted to uint32/uint8) is never emitted as an MLX
                    # tensor, so its own (unserializable) dtype is irrelevant. Its
                    # users are the pattern's head/body nodes, which at this point
                    # have a handler assigned (by _apply_patterns) but are not yet
                    # marked handled, so check for a claimed handler too.
                    if (
                        n.op == "placeholder"
                        and n.users
                        and all(
                            self._is_handled(u) or self.node_info[u].handler is not None
                            for u in n.users
                        )
                    ):
                        self._mark_supported(n)
                        continue
                    self._mark_unsupported(n, f"{n.op} {dtype_error}")
                    continue
                self._mark_supported(n)
                continue

            handler = REGISTRY.get_handler(n)
            if handler is None:
                mark_unsupported(n, f"no handler for target={n.target}")
                continue

            if check_only:
                check = REGISTRY.get_support_check(n)
                if check is not None:
                    if check(self, n):
                        self._mark_supported(n, handler=handler)
                    else:
                        mark_unsupported(
                            n, f"{check.__name__} rejected target={n.target}"
                        )
                    continue

            try:
                with self.tmp_scope():
                    handler(self, n)
                self._mark_supported(n, handler=handler)
            except Exception as e:
                trace_str = traceback.format_exc()
                msg = f"{handler} failed for {n.target}: {e}.\n{trace_str}"
                mark_unsupported(n, msg)

    def check_support_only(self) -> None:
        """
        Check which nodes are supported without building the full MLXGraph.

        This method populates node_info with supported/unsupported status for each
        node, but avoids calling _build_mlx_graph() which can corrupt the shape_env
        by evaluating symbolic shapes.

        Use this method for ops_to_not_decompose() and similar queries where you
        only need to know support status, not the full compiled graph.

        Handlers that provide a support check are asked rather than run, so they
        do not repack their weights here; the rest are still run, because
        whether a handler throws is the only way to know if it can lower a node.
        """
        self._process_nodes(check_only=True)
        # NOTE: We intentionally skip _verify_build() and _build_mlx_graph() here
        # because _build_mlx_graph() calls int() on tensor shapes which evaluates
        # SymInts and corrupts the shape_env. This method is used for
        # ops_to_not_decompose() where we only need support status.

    def _emit_buffer_mutation_writebacks(self):
        """Emit copy-back instructions for BUFFER_MUTATION outputs.

        When a model mutates a buffer (e.g., via .copy_() or .mul_()),
        torch.export functionalizes it: the new value is a computation result,
        and the output spec marks it as BUFFER_MUTATION with a target buffer.

        This method emits an IdCopyNode for each BUFFER_MUTATION output,
        copying the computation result back to the mutable buffer slot so
        the updated value persists across execution calls.
        """
        from torch.export.graph_signature import InputKind, OutputKind

        # Map buffer target name -> input placeholder name
        target_to_placeholder = {}
        for ispec in self.ep.graph_signature.input_specs:
            if ispec.kind == InputKind.BUFFER and ispec.target is not None:
                target_to_placeholder[ispec.target] = ispec.arg.name

        for ospec in self.ep.graph_signature.output_specs:
            if ospec.kind != OutputKind.BUFFER_MUTATION:
                continue

            result_slot = self.slot_manager.get_slot(ospec.arg.name)
            placeholder_name = target_to_placeholder.get(ospec.target)
            if result_slot is None or placeholder_name is None:
                continue

            buffer_slot = self.slot_manager.get_slot(placeholder_name)
            if buffer_slot is None or buffer_slot.id_space != IdSpace.MutableBuffer:
                continue

            self.emit(
                IdCopyNode(
                    x=self.slot_to_tid(result_slot),
                    out=self.slot_to_tid(buffer_slot),
                )
            )

    def _emit_user_input_mutation_writebacks(self):
        """Copy each USER_INPUT_MUTATION result into its input's slot.

        The delegate returns no output for such a mutation; after a run the
        runtime writes the input slot back into the caller's input tensor.
        """
        from torch.export.graph_signature import OutputKind

        for ospec in self.ep.graph_signature.output_specs:
            if ospec.kind != OutputKind.USER_INPUT_MUTATION:
                continue
            result_slot = self.slot_manager.get_slot(ospec.arg.name)
            input_slot = self.slot_manager.get_slot(ospec.target)
            assert result_slot is not None
            assert input_slot is not None and input_slot.id_space == IdSpace.Input
            if result_slot != input_slot:
                self.emit(
                    IdCopyNode(
                        x=self.slot_to_tid(result_slot),
                        out=self.slot_to_tid(input_slot),
                    )
                )
            self._mutated_input_slots.add(input_slot)

    def build(self) -> MLXGraph:
        if self._mlx_graph is not None:
            return self._mlx_graph

        self._process_nodes()
        self._emit_buffer_mutation_writebacks()
        self._emit_user_input_mutation_writebacks()
        self._verify_build()
        self._mlx_graph = self._build_mlx_graph()
        return self._mlx_graph

    def _verify_build(self):
        noop_handler = REGISTRY.get_noop_handler()

        for n, info in self.node_info.items():
            assert info.handled
            assert (
                info.remaining_reads == 0
            ), f"Expected {n} to have no remaining reads, but it has {info.remaining_reads}"
            if n.op == "output":
                assert self.slot_manager.get_slot(n) is None
                continue
            if (
                info.handler in (noop_handler, PatternHandler.deferred_handler)
                or n.users == {}
            ):
                # Deferred body nodes may or may not have slots — this is fine.
                # Pattern handlers absorb nodes into their body and may set
                # slots on them (e.g., GatedDeltaRuleHandler sets getitem[0]'s
                # slot to the ScanNode output). Dead nodes (no users) also
                # skip the slot check.
                pass
            else:
                assert (
                    self.slot_manager.get_slot(n) is not None
                ), f"Expected slot for node {n}"

    def _collect_used_slots(
        self,
    ) -> Tuple[Set[Slot], Dict[IdSpace, int], Dict[IdSpace, int]]:
        """
        Collect all used slots and count tensors/values per IdSpace.

        For constants and temps, only includes those actually referenced by
        instructions. This ensures unused slots are not serialized or counted.

        Returns:
            (used_slots, num_tensors, num_values)
        """
        # Get slots actually referenced by instructions
        instruction_referenced: Set[Slot] = {slot for _, slot in self._tid_slot_map}
        instruction_referenced.update({slot for _, slot in self._vid_slot_map})

        used_slots: Set[Slot] = set()
        for _n, slot in self.slot_manager.name_to_slot.items():
            if not isinstance(slot, tuple):
                slot = (slot,)
            for s in slot:
                # For constants and temps, only include if referenced by instructions
                if s.id_space in (IdSpace.Constant, IdSpace.Temp):
                    if s in instruction_referenced:
                        used_slots.add(s)
                else:
                    # Inputs, outputs, mutable buffers - always include
                    used_slots.add(s)

        # Count distinct physical slots. Slots that share (id_space, idx) are the
        # same slot reused across disjoint lifetimes (delete-as-you-go reclaim /
        # tmp_scope) and are coalesced to a single global id below, so they must
        # be counted once. (For non-tensors, SymInt/SymBool share the vid pool.)
        #
        # NOTE: the key here is (is_tensor, id_space, idx), while
        # _create_slot_mappings keys only on (id_space, idx). The two stay
        # equivalent only because tids and vids are coalesced in separate passes
        # there (is_tensor is constant within each), so this count matches the
        # number of distinct global ids per space. Keep the two in sync.
        num_tensors: Dict[IdSpace, int] = defaultdict(int)
        num_values: Dict[IdSpace, int] = defaultdict(int)
        seen_keys: Set[Tuple[bool, IdSpace, int]] = set()
        for s in used_slots:
            is_tensor = s.id_type == IdType.Tensor
            key = (is_tensor, s.id_space, s.idx)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            if is_tensor:
                num_tensors[s.id_space] += 1
            else:
                num_values[s.id_space] += 1

        return used_slots, num_tensors, num_values

    def _create_slot_mappings(
        self, used_slots: Set[Slot]
    ) -> Tuple[Dict[Slot, int], Dict[Slot, int]]:
        """
        Create slot→Tid and slot→Vid mappings, and remap existing references.

        Returns:
            (slot_to_tid, slot_to_vid)
        """
        id_space_order = {
            IdSpace.Constant: 0,
            IdSpace.Input: 1,
            IdSpace.Output: 2,
            IdSpace.MutableBuffer: 3,
            IdSpace.Temp: 4,
        }

        # Coalesce slots that share (id_space, idx) to a single global id. Such
        # slots are the same physical slot reused across disjoint lifetimes
        # (delete-as-you-go reclaim / tmp_scope), so they must map to the same
        # global Tid/Vid. Sorting by (id_space, idx) keeps per-space id ranges
        # contiguous, matching the counts from _collect_used_slots.
        def _coalesce(slots: List[Slot]) -> Dict[Slot, int]:
            mapping: Dict[Slot, int] = {}
            key_to_global: Dict[Tuple[IdSpace, int], int] = {}
            for s in sorted(slots, key=lambda s: (id_space_order[s.id_space], s.idx)):
                key = (s.id_space, s.idx)
                gid = key_to_global.get(key)
                if gid is None:
                    gid = len(key_to_global)
                    key_to_global[key] = gid
                mapping[s] = gid
            return mapping

        # Create Tid mapping
        slot_to_tid = _coalesce([s for s in used_slots if s.id_type == IdType.Tensor])

        # Create Vid mapping
        slot_to_vid = _coalesce([s for s in used_slots if s.id_type != IdType.Tensor])

        # Remap all Tid/Vid values in instructions to use global indices
        if hasattr(self, "_tid_slot_map"):
            for tid, slot in self._tid_slot_map:
                if slot in slot_to_tid:
                    tid.idx = slot_to_tid[slot]
                else:
                    logger.warning(f"Slot {slot} not found in slot_to_tid mapping")

        if hasattr(self, "_vid_slot_map"):
            for vid, slot in self._vid_slot_map:
                if slot in slot_to_vid:
                    vid.idx = slot_to_vid[slot]
                else:
                    logger.warning(f"Slot {slot} not found in slot_to_vid mapping")

        return slot_to_tid, slot_to_vid

    def _to_slot_variant(
        self,
        slot: Slot,
        slot_to_tid: Dict[Slot, int],
        slot_to_vid: Dict[Slot, int],
    ) -> SlotVariant:
        """Convert a Slot to a SlotVariant using the provided mappings."""
        if slot.id_type == IdType.Tensor:
            idx = slot_to_tid[slot]
            slot_type = SlotType.TensorSlot
        elif slot.id_type == IdType.SymInt:
            idx = slot_to_vid[slot]
            slot_type = SlotType.IntValueSlot
        elif slot.id_type == IdType.SymBool:
            idx = slot_to_vid[slot]
            slot_type = SlotType.BoolValueSlot
        else:
            raise NotImplementedError(f"Unsupported slot type {slot.id_type}")
        return SlotVariant(idx=idx, slot_type=slot_type)

    def _build_io_maps(
        self,
        used_slots: Set[Slot],
        slot_to_tid: Dict[Slot, int],
        slot_to_vid: Dict[Slot, int],
    ) -> Tuple[
        List[SlotVariant],
        List[SlotVariant],
        List[SlotVariant],
        List[NamedSlot],
        List[int],
    ]:
        """
        Build input/output/mutable_buffer maps and named slots.

        Returns:
            (input_map, output_map, mutable_buffer_map, named_slots,
            mutated_inputs)
        """
        input_slots: List[Slot] = []
        output_map: List[SlotVariant] = []
        mutable_buffer_map: List[SlotVariant] = []
        # Canonical (unprefixed) name → Slot.  The prefix is applied only at
        # the exit boundaries: NamedSlot construction and NamedDataStore keys.
        name_to_slot: Dict[str, Slot] = {}

        for ispec in self.ep.graph_signature.input_specs:
            slot = self.slot_manager.get_slot(ispec.arg.name)
            if slot is None:
                continue
            assert isinstance(slot, Slot)
            name = ispec.target if ispec.target is not None else ispec.arg.name
            if slot.id_space == IdSpace.Input:
                input_slots.append(slot)
                name_to_slot[name] = slot
            elif slot.id_space == IdSpace.MutableBuffer:
                mutable_buffer_map.append(
                    self._to_slot_variant(slot, slot_to_tid, slot_to_vid)
                )
                name_to_slot[name] = slot
            else:
                if slot in used_slots:
                    name_to_slot[name] = slot

        for ospec in self.ep.graph_signature.output_specs:
            name = ospec.arg.name
            slot = self.slot_manager.get_slot(name)
            if slot is None:
                continue
            assert isinstance(slot, Slot)
            if slot.id_space == IdSpace.Output:
                output_map.append(self._to_slot_variant(slot, slot_to_tid, slot_to_vid))
                name = ospec.target if ospec.target is not None else ospec.arg.name
                name_to_slot[name] = slot
            elif slot.id_space == IdSpace.MutableBuffer:
                name = ospec.target if ospec.target is not None else ospec.arg.name
                name_to_slot[name] = slot

        for name in self.extra_constants:
            slot = self.slot_manager.get_slot(name)
            assert slot is not None and isinstance(slot, Slot)
            if slot in used_slots:
                name_to_slot[name] = slot

        # Store unprefixed constant mapping for get_named_data_store()
        self._constant_name_to_slot = {
            n: s for n, s in name_to_slot.items() if s.id_space == IdSpace.Constant
        }

        # Apply prefix at the exit boundary — the FlatBuffer named_slots
        named_slots = [
            NamedSlot(
                name=self._prefix_key(n),
                slot=self._to_slot_variant(s, slot_to_tid, slot_to_vid),
            )
            for n, s in name_to_slot.items()
        ]

        input_map = [
            self._to_slot_variant(s, slot_to_tid, slot_to_vid) for s in input_slots
        ]
        mutated_inputs = [
            i for i, s in enumerate(input_slots) if s in self._mutated_input_slots
        ]
        return input_map, output_map, mutable_buffer_map, named_slots, mutated_inputs

    def _build_tensor_meta(  # noqa: C901
        self,
        used_slots: Set[Slot],
        slot_to_tid: Dict[Slot, int],
        slot_to_vid: Dict[Slot, int],
        num_tensors: Dict[IdSpace, int],
    ) -> List[TensorMeta]:
        """
        Build tensor metadata list with shape/dtype information.

        Static dimensions are stored as ShapeDim(value=N).
        Dynamic dimensions (SymInt) are stored as ShapeDim(value=-1)
        with min/max bounds from the shape_env.

        Note: tensor_meta shapes are only consumed by the runtime for
        constant and mutable buffer allocation (which are always static).
        Dynamic dim metadata is informational — the runtime resolves
        dynamic shapes via SymSizeNode at execution time.
        """

        def _get_dim_bounds(dim: torch.SymInt) -> tuple:
            """Get (min, max) bounds for a symbolic dimension."""
            try:
                node = dim.node
                shape_env = node.shape_env
                if shape_env is not None:
                    expr = node.expr
                    lower = int(shape_env.bound_sympy(expr).lower)
                    upper = int(shape_env.bound_sympy(expr).upper)
                    if upper > 2**30:
                        return (lower, -1)  # treat as unbounded
                    return (lower, upper)
            except Exception:
                pass
            return (0, -1)  # unbounded fallback

        def to_tensor_meta(t: torch.Tensor) -> TensorMeta:
            shape: List[ShapeDim] = []
            for dim in t.shape:
                if isinstance(dim, torch.SymInt):
                    lo, hi = _get_dim_bounds(dim)
                    shape.append(ShapeDim(value=-1, min_value=lo, max_value=hi))
                else:
                    shape.append(ShapeDim(value=int(dim)))

            dim_order = list(range(len(t.shape))) if len(t.shape) > 0 else None

            return TensorMeta(
                shape=shape,
                scalar_type=torch_dtype_to_scalar_type(t.dtype),
                dim_order=dim_order,
            )

        tensor_meta: Dict[int, TensorMeta] = {}
        for n in self.node_info:
            slot = self.slot_manager.get_slot(n)
            if not isinstance(slot, tuple):
                slot = (slot,)
            fake_val = n.meta.get("val", None)
            if not isinstance(fake_val, tuple):
                fake_val = (fake_val,)
            for s, fv in zip(slot, fake_val):
                if s not in used_slots:
                    continue
                if s.id_type != IdType.Tensor:
                    continue
                if s.id_space == IdSpace.Temp:
                    continue
                idx = slot_to_tid[s]
                if fv is not None and hasattr(fv, "shape"):
                    tensor_meta[idx] = to_tensor_meta(fv)

        for name, t in self.extra_constants.items():
            slot = self.slot_manager.get_slot(name)
            assert slot is not None and isinstance(slot, Slot)
            if slot in used_slots:
                idx = slot_to_tid[slot]
                tensor_meta[idx] = to_tensor_meta(t)

        num_non_temp_tensors = sum(num_tensors.values()) - num_tensors[IdSpace.Temp]
        return [tensor_meta.get(i) for i in range(num_non_temp_tensors)]

    def _min_runtime_version(self, mutated_inputs: List[int]) -> int:
        """The oldest MLX runtime that can run this program correctly.

        The runtime rejects a program whose version exceeds the one it
        supports, so a program only requires a newer runtime when it uses a
        feature an older one would silently ignore.
        """
        # Version 3: descending SortNode/ArgsortNode. Older runtimes ignore the
        # field and silently return ascending order.
        from executorch.backends.mlx.serialization.mlx_graph_schema import (
            ArgsortNode,
            SortNode,
        )

        for chain in self._chains:
            for instr in chain:
                if (
                    isinstance(instr.op, (SortNode, ArgsortNode))
                    and instr.op.descending
                ):
                    return 3
        # Version 2: a runtime that predates mutated_inputs would skip the
        # write-back into those inputs.
        if mutated_inputs:
            return 2
        return 1

    def _build_mlx_graph(self) -> MLXGraph:
        # Check support
        for node, info in self.node_info.items():
            if not info.supported:
                raise ValueError(
                    f"Found unsupported node: {node}\nReason: {info.unsupported_reason}"
                )

        # Collect slots and create mappings
        used_slots, num_tensors, num_values = self._collect_used_slots()
        slot_to_tid, slot_to_vid = self._create_slot_mappings(used_slots)

        # Store for use in get_constant_data() - needed to serialize in Tid order
        self._slot_to_final_tid = slot_to_tid

        # Build I/O maps and metadata
        (
            input_map,
            output_map,
            mutable_buffer_map,
            named_slots,
            mutated_inputs,
        ) = self._build_io_maps(used_slots, slot_to_tid, slot_to_vid)
        tensor_meta_list = self._build_tensor_meta(
            used_slots, slot_to_tid, slot_to_vid, num_tensors
        )

        # Compute final counts
        num_constant_tensors = num_tensors[IdSpace.Constant]
        num_temp_tensors = num_tensors[IdSpace.Temp]
        num_values_count = sum(num_values.values())

        return MLXGraph(
            version=str(self._min_runtime_version(mutated_inputs)),
            num_constant_tensors=num_constant_tensors,
            num_input_tensors=num_tensors[IdSpace.Input],
            num_output_tensors=num_tensors[IdSpace.Output],
            num_mutable_buffer_tensors=num_tensors[IdSpace.MutableBuffer],
            num_temp_tensors=num_temp_tensors,
            num_values=num_values_count,
            instruction_chains=[
                InstructionChain(instructions=chain) for chain in self._chains
            ],
            main_chain_idx=0,
            init_chain_idx=self.init_chain_idx,
            input_map=input_map,
            output_map=output_map,
            mutable_buffer_map=mutable_buffer_map,
            named_slots=named_slots,
            tensor_meta=tensor_meta_list,
            mutated_inputs=mutated_inputs,
        )

    def get_named_data_store(
        self, constant_bytes: Dict[int, Tuple[torch.Tensor, bytes]]
    ) -> NamedDataStore:
        """
        Get a NamedDataStore containing all constant tensors.

        ``constant_bytes`` maps the id of a tensor of the program to the tensor
        and its bytes. Delegates that share a constant read the same tensor, so
        passing one map to all of them stores its bytes once rather than once
        per delegate. The map holds the tensor so that its id stays unique, and
        takes only the program's tensors, which outlive the lowering anyway,
        not the constants a handler creates.

        Uses the unprefixed canonical-name → Slot mapping built by
        ``_build_io_maps()`` so that tensor lookups hit ``ep.state_dict`` /
        ``ep.constants`` / ``extra_constants`` (which all use unprefixed
        keys).  The prefix is applied at the exit boundary — the
        ``NamedDataStore`` key — so it matches the FlatBuffer ``named_slots``.

        Each constant is deleted from the EP immediately after its bytes are
        added to the NamedDataStore. This frees constants a handler created. A
        tensor of the program stays alive, held by ``constant_bytes`` (and,
        during lowering, by the owning program).
        """
        named_data_store = NamedDataStore()

        # Sort by final TID for deterministic ordering
        entries = sorted(
            self._constant_name_to_slot.items(),
            key=lambda x: self._slot_to_final_tid.get(x[1], 0),
        )

        # Drop EP constants not used by the MLX graph; this frees only those
        # that nothing else holds.
        used = set(self._constant_name_to_slot.keys())
        for ispec in self.ep.graph_signature.input_specs:
            if ispec.arg.name in used and ispec.target is not None:
                used.add(ispec.target)

        for d in (self.ep._state_dict, self.ep._constants):
            for name in list(d.keys()):
                if name not in used and isinstance(d[name], torch.Tensor):
                    del d[name]

        program_tensors = {
            id(tensor)
            for d in (self.ep._state_dict, self.ep._constants)
            for tensor in d.values()
        }

        logger.debug(f"Adding {len(entries)} constants to NamedDataStore...")
        for canonical_name, _slot in entries:
            tensor = self._find_constant_tensor(canonical_name)
            if tensor is None:
                # Every entry here is a constant the graph references, so missing
                # data means a handler released a weight it still needed (see
                # release_placeholder_tensor). Serializing anyway would emit a
                # .pte with a silently missing weight.
                raise RuntimeError(
                    f"No data for constant '{canonical_name}', which the MLX "
                    f"graph references. A handler likely released it while a "
                    f"lowering still needed it."
                )

            t = tensor.detach().cpu().contiguous()
            data, layout = t, None
            if id(tensor) in program_tensors:
                if id(tensor) not in constant_bytes:
                    constant_bytes[id(tensor)] = (tensor, _tensor_to_bytes(t))
                data = constant_bytes[id(tensor)][1]
                layout = TensorLayout.from_tensor(t)
            named_data_store.add_named_data(
                key=self._prefix_key(canonical_name),
                data=data,
                alignment=16,
                tensor_layout=layout,
            )

            # The bytes are in the NamedDataStore, so the EP reference is no
            # longer needed. This frees the tensor only if nothing else holds it.
            self._delete_constant_tensor(canonical_name)
            del tensor, t

        logger.debug("Done adding constants to NamedDataStore")

        return named_data_store

    def get_mutable_buffer_names(self) -> List[str]:
        """
        Get the names of all mutable buffers in Tid order.

        Returns:
            List of mutable buffer names in the order they appear in mutable_buffer_map.
        """
        assert self._mlx_graph is not None, "Must call build() first"

        names = []
        for name, slot in self.slot_manager.name_to_slot.items():
            if isinstance(slot, tuple):
                continue
            if slot.id_space != IdSpace.MutableBuffer:
                continue
            if slot in self._slot_to_final_tid:
                names.append((name, self._slot_to_final_tid[slot]))

        # Sort by Tid and return just the names
        names.sort(key=lambda x: x[1])
        return [n for n, _ in names]

    def _find_constant_tensor(self, name: str) -> Optional[torch.Tensor]:
        """Find a constant tensor by name from various sources."""
        result = self._resolve_constant(name)
        if result is None:
            return None

        d, k = result
        return d[k]

    def _delete_constant_tensor(self, name: str) -> None:
        """Delete a constant from the EP; this frees it only if nothing else does."""

        result = self._resolve_constant(name)
        if result:
            d, k = result
            del d[k]

    def _resolve_constant(self, name):
        """Returns (dict, key) or None."""
        if name in self.ep._state_dict:
            return self.ep._state_dict, name
        if name in self.ep._constants:
            return self.ep._constants, name
        if name in self.extra_constants:
            return self.extra_constants, name
        for ispec in self.ep.graph_signature.input_specs:
            if ispec.arg.name == name and ispec.target is not None:
                if ispec.target in self.ep._state_dict:
                    return self.ep._state_dict, ispec.target
                if ispec.target in self.ep._constants:
                    return self.ep._constants, ispec.target
        return None
