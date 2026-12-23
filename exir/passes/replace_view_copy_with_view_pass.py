# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import copy
import logging
import operator
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

import torch
from executorch.exir import memory

from executorch.exir.dialects._ops import ops
from executorch.exir.operator.convert import (
    output_to_aliased_input_map,
    unwrap_op_overload,
)
from executorch.exir.tensor import (
    contiguous_stride_from_shape,
    determine_tensor_dynanism,
    dim_order_from_stride,
    TensorShapeDynamism,
    TensorSpec,
)
from torch.fx.passes.infra.pass_base import PassBase, PassResult
from torch.utils import _pytree as pytree

logger: logging.Logger = logging.getLogger(__name__)


def _is_view_copy(node: torch.fx.Node) -> bool:
    return node.op == "call_function" and node.target in (
        torch.ops.aten.view_copy.default,
        ops.edge.aten.view_copy.default,
    )


_VIEW_OP = memory.view


def _schema(node: torch.fx.Node) -> Optional[torch.FunctionSchema]:
    if node.op != "call_function":
        return None
    try:
        return unwrap_op_overload(node.target)._schema
    except (AttributeError, TypeError):
        return None


def _schema_arg(node: torch.fx.Node, schema: torch.FunctionSchema, index: int) -> Any:
    if index < len(node.args):
        return node.args[index]
    return node.kwargs.get(schema.arguments[index].name)


def _mutated_inputs(node: torch.fx.Node) -> Set[torch.fx.Node]:
    mutated: Set[torch.fx.Node] = set()

    share_idx = node.meta.get("_share_alloc_with_arg_idx")
    if isinstance(share_idx, int) and share_idx < len(node.args):
        arg = node.args[share_idx]
        if isinstance(arg, torch.fx.Node):
            mutated.add(arg)

    schema = _schema(node)
    if schema is None:
        return mutated
    for index, argument in enumerate(schema.arguments):
        alias_info = argument.alias_info
        if alias_info is None or not alias_info.is_write:
            continue
        arg = _schema_arg(node, schema, index)
        if isinstance(arg, torch.fx.Node):
            mutated.add(arg)
    return mutated


def _alias_source(
    node: torch.fx.Node, aliasing_ops: FrozenSet[Any]
) -> Optional[torch.fx.Node]:
    if node.op != "call_function":
        return None

    if node.target in aliasing_ops and node.args:
        base = node.args[0]
        return base if isinstance(base, torch.fx.Node) else None

    share_idx = node.meta.get("_share_alloc_with_arg_idx")
    if isinstance(share_idx, int) and share_idx < len(node.args):
        base = node.args[share_idx]
        return base if isinstance(base, torch.fx.Node) else None

    if node.target == operator.getitem and len(node.args) == 2:
        container, output_index = node.args
        if not isinstance(container, torch.fx.Node) or not isinstance(
            output_index, int
        ):
            return None
        schema = _schema(container)
        if schema is None:
            return None
        input_index = output_to_aliased_input_map(schema).get(output_index)
        if input_index is None:
            return None
        base = _schema_arg(container, schema, input_index)
        return base if isinstance(base, torch.fx.Node) else None

    schema = _schema(node)
    if schema is None or len(schema.returns) != 1:
        return None
    input_index = output_to_aliased_input_map(schema).get(0)
    if input_index is None:
        return None
    base = _schema_arg(node, schema, input_index)
    return base if isinstance(base, torch.fx.Node) else None


def _alias_root(
    node: torch.fx.Node,
    aliasing_ops: FrozenSet[Any],
    roots: Dict[torch.fx.Node, torch.fx.Node],
) -> torch.fx.Node:
    if node in roots:
        return roots[node]
    source = _alias_source(node, aliasing_ops)
    root = (
        node
        if source is None or source is node
        else _alias_root(source, aliasing_ops, roots)
    )
    roots[node] = root
    return root


def _is_alias_only_node(node: torch.fx.Node, aliasing_ops: FrozenSet[Any]) -> bool:
    if node.op != "call_function":
        return False
    if node.target in aliasing_ops:
        return True
    return (
        node.target == operator.getitem
        and _alias_source(node, aliasing_ops) is not None
    )


def is_copy_to_view_safe(
    node: torch.fx.Node,
    aliasing_ops: Optional[Iterable[Any]] = None,
) -> bool:
    """Return whether replacing a copy with an alias preserves mutation semantics.

    The replacement merges the storage of ``node`` and its first argument. A
    mutation of either storage is safe only after the other storage's last read.
    Existing aliases and outputs of in-place operations are included in each
    storage group.
    """
    if not node.args or not isinstance(node.args[0], torch.fx.Node):
        return False

    aliases = (
        frozenset(aliasing_ops) if aliasing_ops is not None else frozenset({_VIEW_OP})
    )
    roots: Dict[torch.fx.Node, torch.fx.Node] = {}
    base_root = _alias_root(node.args[0], aliases, roots)
    copy_root = _alias_root(node, aliases, roots)
    if base_root is copy_root:
        return True

    nodes = list(node.graph.nodes)
    copy_index = nodes.index(node)
    last_base_read = copy_index
    last_copy_read = copy_index

    for index, current in enumerate(nodes):
        if _is_alias_only_node(current, aliases):
            continue
        input_roots = {
            _alias_root(input_node, aliases, roots)
            for input_node in current.all_input_nodes
        }
        if base_root in input_roots:
            last_base_read = index
        if copy_root in input_roots:
            last_copy_read = index

    # 2 kinds of bases need a copy if the view is mutated:
    # - An input, a parameter or a buffer. The caller or the next call may need it.
    # - An in-place result on an earlier view. If the pass replaces the spec of that
    #   view later, this view would keep the old spec, with its own memory. ensures
    #   runs after the pass, so the earlier view can already be a memory.view.
    in_place_root = _alias_root(node.args[0], frozenset(), {})
    copy_if_mutated = (
        base_root.op != "call_function"
        or _is_view_copy(in_place_root)
        or in_place_root.target == _VIEW_OP
    )

    for index, current in enumerate(nodes[copy_index + 1 :], copy_index + 1):
        mutated_roots = {
            _alias_root(input_node, aliases, roots)
            for input_node in _mutated_inputs(current)
        }
        if copy_root in mutated_roots and (copy_if_mutated or index <= last_base_read):
            return False
        if base_root in mutated_roots and index <= last_copy_read:
            return False
    return True


class _Guard:
    def __init__(
        self, name: str, field_lambda, expected_val: Any  # pyre-ignore[2]
    ) -> None:
        self.name: str = name
        self.field_lambda = field_lambda  # pyre-ignore[4]
        self.expected_val = copy.deepcopy(expected_val)  # pyre-ignore[4]

    def __call__(self, view_spec) -> None:  # pyre-ignore[2]
        assert view_spec._unguarded_access
        observed_val = self.field_lambda(view_spec)
        if observed_val != self.expected_val:
            raise Exception(
                f"Guard {self.name} failed.  Expected to see value {self.expected_val}, but saw value {observed_val}."
            )


class _ViewSpec(TensorSpec):
    def __init__(self, base: TensorSpec, shape: List[int]) -> None:
        """
        A _ViewSpec is TensorSpec that shares non-size related fields with its base.
        The size-related fields are: shape, stride, dim_order, and shape_dynamism.

        If either the base or view spec updates a non-size related field, the change
        is reflected in both specs.  But size related fields are not linked and can
        be set separately.

        A _ViewSpec can only be created from a non-sparse, strided TensorSpec.
        On creation, a _ViewSpec must be compatible with its base with respect to
        shape_dynamism, dtype, and nbytes.

        A _ViewSpec contains _guards that are evaluated on every __getattribute__ call.
        The purpose of the guards is to make sure the _ViewSpec is still compatible
        with its base.
        """

        # Explicitly put all attributes into _self_fields or _base_fields
        # Any attribute that is not in _self_fields or _base_fields will
        # raise an Exception.  If TensorSpec is extended with a new attribute,
        # we should explicitly decide how _ViewSpec will handle it.
        self._self_fields = [
            # We need to get the debug method from self
            # so that the object id it prints is correct.
            "debug",  # method
            "__repr__",  # method
            # The following are related to size and should use self
            "shape",
            "stride",
            "dim_order",
            "shape_dynamism",
            "nbytes",  # method
            "allocated_memory",  # property
            "is_dynamic_shape_tensor",  # property
            "is_static_shape_tensor",  # property
            "is_upper_bound_tensor",  # property
            "is_dynamic_unbound_tensor",  # property
        ]
        self._base_fields = [
            "scalar_type",
            "const",
            "alignment",
            "storage",
            "requires_grad",
            "layout",
            "is_sparse",
            "init_mem_planning_fields",  # method
            "realign",  # method
            "from_tensor",  # class method
            "lifetime",
            "mem_id",
            "mem_obj_id",
            "mem_offset",
            "storage_base",
            "storage_base_offset",
            "min_allocated_memory",
            "dtype",  # property
            "extra_tensor_info",  # property
            "device",
            "device_index",
        ]

        # Make sure _self_fields and _base_fields are disjoint
        assert len(set(self._self_fields) & set(self._base_fields)) == 0

        self._guards: List[_Guard] = []
        self._unguarded_access = False

        # Make sure base is not sparse and add a guard
        if base.is_sparse:
            raise Exception(
                "_ViewSpec can only be created from non-sparse TensorSpec, but base.is_sparse=True."
            )
        self._guards.append(
            _Guard(
                "is_sparse",
                lambda view_spec: view_spec.is_sparse,
                False,
            )
        )

        # Make sure base layout is strided and add a guard
        if base.layout != torch.strided:
            raise Exception(
                f"_ViewSpec can only be created from TensorSpec with layout={torch.strided}, but got layout={base.layout}."
            )
        self._guards.append(
            _Guard(
                "layout",
                lambda view_spec: view_spec.layout,
                torch.strided,
            )
        )

        self._base = base
        self.shape: List[int] = shape
        self.stride: Tuple[int] = contiguous_stride_from_shape(torch.Size(self.shape))
        self.dim_order: Tuple[int, ...] = dim_order_from_stride(self.stride)
        self.shape_dynamism: TensorShapeDynamism = determine_tensor_dynanism(
            torch.Size(self.shape)
        )

        # Check compatibility with base on creation
        if self.shape_dynamism != base.shape_dynamism:
            raise Exception(
                f"_ViewSpec is incompatible with its base on creation.  It has shape_dynamism={self.shape_dynamism}, but its base has shape_dynamism={base.shape_dynamism}."
            )
        self._guards.append(
            _Guard(
                "shape_dynamism_init",
                lambda view_spec: view_spec.shape_dynamism,
                base.shape_dynamism,
            )
        )
        self._guards.append(
            _Guard(
                "shape_dynamism_eq_base",
                lambda view_spec: view_spec.shape_dynamism
                == view_spec._base.shape_dynamism,
                True,
            )
        )

        if self.dtype != base.dtype:
            raise Exception(
                f"_ViewSpec is incompatible with its base on creation.  It has dtype={self.dtype}, but its base has dtype={base.dtype}."
            )
        self._guards.append(
            _Guard("dtype", lambda view_spec: view_spec.dtype, base.dtype)
        )

        # We do not guard nbytes because dynamic symints are replaced by upper bounds.
        # We do guard on rank, though
        if self.nbytes() != base.nbytes():
            raise Exception(
                f"_ViewSpec is incompatible with its base on creation.  It has nbytes={self.nbytes()}, but its base has nbytes={base.nbytes()}."
            )
        self._guards.append(
            _Guard("rank", lambda view_spec: len(view_spec.shape), len(shape))
        )

    def _run_guards(self) -> None:
        unguarded_access = self._unguarded_access
        try:
            self._unguarded_access = True
            for g in self._guards:
                g(self)
        finally:
            self._unguarded_access = unguarded_access

    def __getattribute__(self, name: str):  # pyre-ignore
        # Special field so we don't recurse infinitely
        if name in [
            "_base",
            "_self_fields",
            "_base_fields",
            "_guards",
            "_unguarded_access",
            "_run_guards",
        ]:
            return object.__getattribute__(self, name)

        # Get some attributes from self
        if name in self._self_fields:
            val = object.__getattribute__(self, name)
        elif name in self._base_fields:
            val = object.__getattribute__(self._base, name)
        else:
            if len(name) > 0 and name[0] != "_":
                logger.warning(
                    f"Getting non-private attribute {name} on self, but it is not in _self_fields or _base_fields.  Is this intended?"
                )
            val = object.__getattribute__(self, name)

        if not self._unguarded_access:
            self._run_guards()
        return val

    def __setattr__(self, name: str, val) -> None:  # pyre-ignore
        # Special field so we don't recurse infinitely
        if name in [
            "_base",
            "_self_fields",
            "_base_fields",
            "_guards",
            "_unguarded_access",
            "_run_guards",
        ]:
            object.__setattr__(self, name, val)
            return

        if name in self._self_fields:
            object.__setattr__(self, name, val)
            return

        if name in self._base_fields:
            object.__setattr__(self._base, name, val)
            return

        if len(name) > 0 and name[0] != "_":
            logger.warning(
                f"Setting non-private attribute {name} on self, but it is not in _self_fields or _base_fields.  Is this intended?"
            )
        object.__setattr__(self, name, val)


class ReplaceViewCopyWithViewPass(PassBase):
    def __init__(self) -> None:
        super().__init__()

    def call(self, graph_module: torch.fx.GraphModule) -> PassResult:
        """
        This pass replaces view_copy nodes with view nodes.

        This should be run after the NormalizeViewCopyBasePass.

        Only contiguous inputs can share storage with the contiguous view spec.
        During memory planning, view nodes share the same storage as their base.
        """

        n_replaced = 0
        for module in graph_module.modules():
            if not isinstance(module, torch.fx.GraphModule):
                continue
            # Process consumers before producers so nested view copies are
            # analyzed with their final aliasing behavior.
            for node in reversed(module.graph.nodes):
                # Note: We only replace view_copy nodes that are not output, since
                # the output pointer could be modified at runtime (T187925929)
                if (
                    _is_view_copy(node)
                    and all(u.op != "output" for u in node.users)
                    and node.args[0].meta["val"].is_contiguous()
                    and is_copy_to_view_safe(node)
                ):
                    base, _ = node.args
                    node.target = _VIEW_OP

                    # Create spec for the node.
                    # _ViewSpec gives a view into its base spec for non-size
                    # related information.

                    # the shape is not the same as node.args[1] because node.args[1]
                    # can have an inferred sizes (-1).
                    shape = node.meta["val"].shape
                    old_spec = node.meta.get("spec")
                    view_spec = _ViewSpec(base.meta["spec"], shape)
                    node.meta["spec"] = view_spec

                    if old_spec is not None:
                        # SpecPropPass may have propagated this spec to results of
                        # in-place consumers, getitems, and outputs. Preserve those
                        # aliases when replacing the view node's spec object.
                        for other_node in module.graph.nodes:
                            if "spec" in other_node.meta:
                                other_node.meta["spec"] = pytree.tree_map(
                                    lambda spec, old=old_spec, new=view_spec: (
                                        new if spec is old else spec
                                    ),
                                    other_node.meta["spec"],
                                )

                    n_replaced += 1

            module.recompile()

        logger.debug(f"Replaced {n_replaced} view_copy nodes with {_VIEW_OP} nodes.")
        return PassResult(graph_module, n_replaced > 0)

    def ensures(self, graph_module: torch.fx.GraphModule) -> None:
        for module in graph_module.modules():
            if not isinstance(module, torch.fx.GraphModule):
                continue
            for node in module.graph.nodes:
                # Note: We only replace view_copy nodes that are not output, since
                # the output pointer could be modified at runtime (T187925929)
                assert not (
                    _is_view_copy(node)
                    and all(u.op != "output" for u in node.users)
                    and node.args[0].meta["val"].is_contiguous()
                    and is_copy_to_view_safe(node)
                )
                if node.op == "call_function" and node.target == _VIEW_OP:
                    assert isinstance(node.meta["spec"], _ViewSpec)

    def requires(self, graph_module: torch.fx.GraphModule) -> None:
        """
        This pass should be called after NormalizeViewCopyBasePass.
        We check that all view_copy nodes have been normalized.
        """
        for module in graph_module.modules():
            if not isinstance(module, torch.fx.GraphModule):
                continue
            for node in module.graph.nodes:
                # Note: We only replace view_copy nodes that are not output, since
                # the output pointer could be modified at runtime (T187925929)
                if _is_view_copy(node) and all(u.op != "output" for u in node.users):
                    base, size = node.args
                    assert not _is_view_copy(base)
