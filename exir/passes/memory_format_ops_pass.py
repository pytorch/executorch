# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import logging
import operator
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.utils._pytree as pytree
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.dialects.edge._ops import EdgeOpOverload
from executorch.exir.dim_order_utils import get_dim_order, get_memory_format
from executorch.exir.pass_base import ExportPass, PassResult, ProxyValue
from executorch.exir.passes.dim_order_ops_registry import (
    DimOrderOpsMap,
    MemoryFormatOpsMap,
)
from executorch.exir.tensor import dim_order_from_stride
from torch.fx.experimental.symbolic_shapes import guard_or_false
from torch.fx.passes.infra.pass_base import PassBase

logger = logging.getLogger(__file__)
logger.setLevel(logging.INFO)


class ReplaceEmptyLikePass(ExportPass):
    """
    Replaces aten.empty_like with aten.empty.memory_format.

    It runs after view ops have become copies and no-op views are removed, so
    a preserve_format buffer gets the layout its input has in the Edge
    program. The eager strides can differ: a permuted view is a contiguous
    copy here.
    The replacement takes only the input's sizes, so with static shapes it
    does not depend on the input and partitioners can merge around it.
    Any layout other than contiguous or 4-D channels last becomes
    aten.empty_permuted, as PyTorch's decomposition does.
    """

    def call_operator(self, op, args, kwargs, meta):
        if op != torch.ops.aten.empty_like.default:
            return super().call_operator(op, args, kwargs, meta)

        source = args[0]
        tensor = source.to_tensor()
        sizes = self.call_size_operator_all(source, meta)
        new_kwargs = dict(kwargs)
        memory_format = new_kwargs.pop("memory_format", None)
        new_kwargs["dtype"] = kwargs.get("dtype") or tensor.dtype
        new_kwargs["layout"] = kwargs.get("layout") or tensor.layout
        new_kwargs["device"] = kwargs.get("device") or tensor.device

        if memory_format in (None, torch.preserve_format):
            dim_order = [
                int(d)
                for d in dim_order_from_stride(tensor.stride(), tuple(tensor.shape))
            ]
            if dim_order not in (list(range(tensor.dim())), [0, 2, 3, 1]):
                return super().call_operator(
                    torch.ops.aten.empty_permuted.default,
                    (sizes, dim_order),
                    new_kwargs,
                    meta,
                )
            memory_format = get_memory_format(dim_order)
        new_kwargs["memory_format"] = memory_format

        return super().call_operator(
            torch.ops.aten.empty.memory_format, (sizes,), new_kwargs, meta
        )


class NonzeroDimOrderPass(ExportPass):
    """
    Copies the result of nonzero into the default dim order.

    ATen returns that result column by column, in dim order (1, 0), which most
    portable kernels cannot read and the dim order ops cannot express. The pass
    runs before partitioning, so every op and every delegate is compiled for the
    layout it reads at run time. FoldNonzeroCopyPass removes the copy again
    where nonzero can write the default dim order itself.

    The copy is a clone into the contiguous format, which MemoryFormatOpsPass
    turns into _clone_dim_order when dim order ops are on.

    Passes that run before partitioning must keep the copy, or the ops that
    read the result read the (1, 0) layout. A delegate that takes the copy gets
    the (1, 0) result as its input, so it must follow the dim order of its
    inputs.
    """

    def __init__(self) -> None:
        super().__init__()
        # Maps each copy to the nonzero result it copies.
        self._results: Dict[ProxyValue, ProxyValue] = {}
        # Values computed from a copy that are laid out differently than in
        # ATen, and the tuples of multi-output ops that read a copy.
        self._relaid: Set[ProxyValue] = set()
        # Values whose layout in ATen is unknown here: views of a relaid
        # value, since the view became a new tensor, results of control flow
        # that reads a copy, and values computed from either.
        self._unknown_layout: Set[ProxyValue] = set()
        # Results of views of a relaid value. call_getitem reads it to find
        # the pieces of a view with more than one output, like split.
        self._views: Set[ProxyValue] = set()
        # The outputs of a cond or map result that are computed from nonzero.
        # A loop has no entry, and no entry means every output, since a loop
        # passes what one step returns to the next.
        self._outputs: Dict[ProxyValue, Set[int]] = {}

    def call(self, graph_module: torch.fx.GraphModule) -> PassResult:
        # Retracing the whole graph is the costly part, so skip it without
        # nonzero.
        if not _calls(graph_module, exir_ops.edge.aten.nonzero.default):
            return PassResult(graph_module, False)
        return super().call(graph_module)

    def call_operator(self, op, args, kwargs, meta):
        redirected = False
        if op == exir_ops.edge.aten.as_strided_copy.default:
            if args[0] in self._results:
                # as_strided reads its input through explicit strides, so it
                # reads the result in the layout that ATen gave it.
                args = (self._results[args[0]], *args[1:])
                redirected = True
            elif args[0] in self._relaid:
                raise RuntimeError(_AS_STRIDED_ERROR)
        result = super().call_operator(op, args, kwargs, meta)
        if op != exir_ops.edge.aten.nonzero.default:
            if redirected:
                # Eager returns a view of the storage of the result, while here
                # it is a new tensor, so as_strided of it reads other elements.
                self._track(result, meta, unknown_layout=False, relaid=True)
            elif self._reads_copy(args, kwargs) and not _contiguous_copy(kwargs):
                # Eager reads a view through the storage of its input, while
                # here it is a new contiguous tensor.
                view = (
                    isinstance(op, EdgeOpOverload)
                    and torch.Tag.view_copy in op._op.tags
                    and self._is_relaid(args[0])
                )
                unknown_layout = view or any(
                    isinstance(arg, ProxyValue) and arg in self._unknown_layout
                    for arg in pytree.tree_leaves((args, kwargs))
                )
                if view:
                    self._views.add(result)
                self._track(result, meta, unknown_layout, relaid=view)
            return result
        # Only nonzero binds the size that depends on the data; the copy reads it.
        copy_meta = meta.copy()
        copy_meta.data.pop("unbacked_bindings", None)
        copy = super().call_operator(
            exir_ops.edge.aten.clone.default,
            (result,),
            {"memory_format": torch.contiguous_format},
            copy_meta,
        )
        self._results[copy] = result
        return copy

    def call_cond(self, pred, true_fn, false_fn, inputs, meta):
        self._check_bodies(inputs, true_fn, false_fn)
        result = super().call_cond(pred, true_fn, false_fn, inputs, meta)
        return self._track_control_flow(result, inputs, meta, true_fn, false_fn)

    def call_while(self, cond_fn, body_fn, carried_inputs, additional_inputs, meta):
        operands = [*carried_inputs, *additional_inputs]
        self._check_bodies(operands, cond_fn, body_fn, carried=len(carried_inputs))
        result = super().call_while(
            cond_fn, body_fn, carried_inputs, additional_inputs, meta
        )
        return self._track_control_flow(result, operands, meta, body_fn, carry=True)

    def call_map(self, f, mapped_args, operands, meta):
        self._check_bodies([*mapped_args, *operands], f)
        result = super().call_map(f, mapped_args, operands, meta)
        return self._track_control_flow(result, [*mapped_args, *operands], meta, f)

    def call_scan(self, combine_fn, init, xs, additional_inputs, meta):
        operands = [*init, *xs, *additional_inputs]
        self._check_bodies(operands, combine_fn, carried=len(init))
        result = super().call_scan(combine_fn, init, xs, additional_inputs, meta)
        return self._track_control_flow(result, operands, meta, combine_fn, carry=True)

    def _check_bodies(self, operands, *bodies, carried: int = 0) -> None:
        # A body is retraced from the operand data, so this pass cannot
        # redirect as_strided in it. It refuses the export instead when
        # as_strided in a body reads an operand laid out differently than in
        # ATen, or a value computed from one.
        relaid = [
            isinstance(operand, ProxyValue) and self._is_relaid(operand)
            for operand in operands
        ]
        if any(relaid):
            # A loop passes what a step returns to the next step, so any
            # carried input can hold a relaid value.
            relaid[:carried] = [True] * carried
        if any(_walk(body, relaid, from_nonzero=False)[1] for body in bodies):
            raise RuntimeError(_AS_STRIDED_ERROR)

    def _track_control_flow(self, result, operands, meta, *bodies, carry=False):
        # Track the outputs that a body computes from an operand that reads a
        # copy, or from a nonzero of its own.
        inputs = [self._reads_copy([operand], {}) for operand in operands]
        outputs = set().union(
            *(
                _output_positions(body, _walk(body, inputs, from_nonzero=True)[0])
                for body in bodies
            )
        )
        if outputs:
            # The layout of the results in ATen is unknown here, as for a view.
            self._track(result, meta, unknown_layout=True, relaid=False)
            # A loop passes what a step returns to the next step.
            if not carry:
                self._outputs[result] = outputs
        return result

    def call_getitem(self, value, key, meta):
        result = super().call_getitem(value, key, meta)
        if value in self._relaid and key in self._outputs.get(value, (key,)):
            self._track(
                result, meta, value in self._unknown_layout, relaid=value in self._views
            )
        return result

    def _track(self, result, meta, unknown_layout: bool, relaid: bool) -> None:
        if not (
            isinstance(result, ProxyValue)
            and (result.is_tensor() or isinstance(result.data, (list, tuple)))
        ):
            # A size read from a copy, like sym_size, has no layout.
            return
        if unknown_layout:
            self._unknown_layout.add(result)
        if (
            relaid
            or not (isinstance(result, ProxyValue) and result.is_tensor())
            or self._layout_changed(result, meta)
            # Only a value with one dim that moves elements has one layout.
            or (unknown_layout and len(_layout(result.to_tensor())) > 1)
        ):
            self._relaid.add(result)

    def _is_relaid(self, value) -> bool:
        if value in self._relaid:
            return True
        result = self._results.get(value)
        return result is not None and _layout(value.to_tensor()) != _layout(
            result.to_tensor()
        )

    def _reads_copy(self, args, kwargs) -> bool:
        return any(
            isinstance(arg, ProxyValue)
            and (
                arg in self._results
                or arg in self._relaid
                or arg in self._unknown_layout
            )
            for arg in pytree.tree_leaves((args, kwargs))
        )

    @staticmethod
    def _layout_changed(result, meta) -> bool:
        original = meta.data.get("val")
        if not (
            isinstance(result, ProxyValue)
            and result.is_tensor()
            and isinstance(original, torch.Tensor)
        ):
            return False
        return _layout(result.to_tensor()) != _layout(original)


class FoldNonzeroCopyPass(PassBase):
    """
    Removes the copy that NonzeroDimOrderPass adds after nonzero when the copy
    is the only reader of the result and both run outside any delegate. The
    nonzero kernel then writes its result in the default dim order itself. So
    the program needs one buffer for it, and runtimes whose nonzero kernel
    always writes in that order return the right indices too.

    It runs after SpecPropPass, because a retrace gives nonzero the layout of
    ATen again, and it changes the graph in place.
    """

    def call(self, graph_module: torch.fx.GraphModule) -> PassResult:
        modified = False
        for module in graph_module.modules():
            if not isinstance(module, torch.fx.GraphModule):
                continue
            folded = False
            for node in list(module.graph.nodes):
                if (
                    node.target != exir_ops.edge.aten.nonzero.default
                    or len(node.users) != 1
                ):
                    continue
                (copy,) = node.users
                if copy.target not in (
                    exir_ops.edge.dim_order_ops._clone_dim_order.default,
                    exir_ops.edge.aten.clone.default,
                ):
                    continue
                # The copy node becomes the nonzero, since the graph signature
                # can name it as an output.
                layout = {
                    key: copy.meta[key]
                    for key in ("val", "tensor_meta", "spec")
                    if key in copy.meta
                }
                copy.target = node.target
                copy.args = node.args
                copy.kwargs = node.kwargs
                copy.meta = {**node.meta, **layout}
                module.graph.erase_node(node)
                folded = True
            if folded:
                module.recompile()
                modified = True
        return PassResult(graph_module, modified)


_AS_STRIDED_ERROR = (
    "as_strided reads a value computed from the result of nonzero, and that "
    "value has a different memory layout here than in PyTorch, so as_strided "
    "would read different elements. Call .contiguous() on the result of "
    "nonzero, or .clone(memory_format=torch.contiguous_format) on the value "
    "that as_strided reads."
)


def _calls(graph_module: torch.fx.GraphModule, target) -> bool:
    # Walk every submodule, since contains_any_call_fn_target_op skips
    # while_loop bodies.
    return any(
        node.target == target
        for module in graph_module.modules()
        if isinstance(module, torch.fx.GraphModule)
        for node in module.graph.nodes
    )


# The argument of each loop that holds its carried inputs.
_CARRIED = {torch.ops.higher_order.while_loop: 2, torch.ops.higher_order.scan: 1}


def _contiguous_copy(kwargs) -> bool:
    # .contiguous() and .to(memory_format=torch.contiguous_format) give the
    # same layout in eager and here.
    return kwargs.get("memory_format") == torch.contiguous_format


def _has_layout(node: torch.fx.Node) -> bool:
    # A size has no layout. A tensor with one dim that moves elements has the
    # same layout in eager and here, unless it is a view, or a piece of one,
    # which eager reads through the storage of its input.
    val = node.meta.get("val")
    if isinstance(val, torch.Tensor):
        source = node.args[0] if node.target is operator.getitem else node
        return len(_layout(val)) > 1 or (
            isinstance(source.target, EdgeOpOverload)
            and torch.Tag.view_copy in source.target._op.tags
        )
    return not isinstance(val, (int, float, bool, torch.SymInt, torch.SymFloat))


def _body_inputs(
    node: torch.fx.Node,
    body: torch.fx.GraphModule,
    operands: List[torch.fx.Node],
    reached: Set[torch.fx.Node],
) -> List[bool]:
    # The placeholders of a body take the last operands of its control flow
    # node, in order. A loop passes what one step returns to the next, so its
    # carried inputs count once any input does.
    count = len(body.graph.find_nodes(op="placeholder"))
    inputs = [arg in reached for arg in operands[len(operands) - count :]]
    if node.target in _CARRIED and any(inputs):
        carried = len(node.args[_CARRIED[node.target]])
        inputs[:carried] = [True] * carried
    return inputs


def _output_positions(
    body: torch.fx.GraphModule, reached: Set[torch.fx.Node]
) -> Set[int]:
    (output,) = body.graph.find_nodes(op="output")
    return {
        index
        for index, value in enumerate(pytree.tree_leaves(output.args[0]))
        if value in reached
    }


def _walk_nested(
    body: torch.fx.GraphModule,
    node: torch.fx.Node,
    body_nodes: List[torch.fx.Node],
    reached: Set[torch.fx.Node],
    from_nonzero: bool,
) -> Optional[Set[int]]:
    # Returns the positions of the outputs of node that its bodies compute from
    # reached values, or None when as_strided in a body reads one of them.
    operands = [
        arg
        for arg in pytree.tree_leaves(node.args)
        if isinstance(arg, torch.fx.Node) and arg not in body_nodes
    ]
    found: Set[int] = set()
    for body_node in body_nodes:
        module = getattr(body, body_node.target)
        marks = _body_inputs(node, module, operands, reached)
        inner, reads = _walk(module, marks, from_nonzero)
        if reads:
            return None
        found |= _output_positions(module, inner)
    if found and node.target in _CARRIED:
        found = set(range(len(node.meta["val"])))
    return found


def _walk(
    body: torch.fx.GraphModule, inputs: List[bool], from_nonzero: bool
) -> Tuple[Set[torch.fx.Node], bool]:
    # Returns the nodes of body computed from one of the marked inputs, or
    # also from nonzero when from_nonzero is set, following the operands and
    # outputs of nested control flow. Without from_nonzero, it also returns
    # whether as_strided reads one of them.
    reached = {
        node
        for node, marked in zip(body.graph.find_nodes(op="placeholder"), inputs)
        if marked
    }
    # The outputs of each nested control flow node that are reached.
    outputs: Dict[torch.fx.Node, Set[int]] = {}
    for node in body.graph.nodes:
        if node.op != "call_function" or _contiguous_copy(node.kwargs):
            continue
        if node.target is operator.getitem and node.args[0] in outputs:
            if node.args[1] in outputs[node.args[0]] and _has_layout(node):
                reached.add(node)
            continue
        body_nodes = [
            arg
            for arg in node.args
            if isinstance(arg, torch.fx.Node)
            and arg.op == "get_attr"
            and isinstance(getattr(body, arg.target), torch.fx.GraphModule)
        ]
        if body_nodes:
            found = _walk_nested(body, node, body_nodes, reached, from_nonzero)
            if found is None:
                return reached, True
            outputs[node] = found
        elif from_nonzero and node.target == exir_ops.edge.aten.nonzero.default:
            reached.add(node)
        elif reached.intersection(node.all_input_nodes):
            if (
                not from_nonzero
                and node.target == exir_ops.edge.aten.as_strided_copy.default
            ):
                return reached, True
            if _has_layout(node):
                reached.add(node)
    return reached, False


def _layout(tensor: torch.Tensor) -> List[int]:
    # A dim of size 1 moves no element, whatever its place in the dim order.
    return [
        int(d)
        for d in dim_order_from_stride(tensor.stride(), tuple(tensor.shape))
        if not guard_or_false(tensor.shape[d] == 1)
    ]


class MemoryFormatOpsPass(ExportPass):
    """
    This pass replaces ops which takes torch.memory_format as an argument with
    'equivalent' op which takes dim_order. This is towards the larger ExecuTorch
    goal to move away from torch.memory_format. There is a 1:1 mapping between
    the aten op and the new edge dialect dim_order op.
    """

    def call_operator(self, op, args, kwargs, meta):
        if not (isinstance(op, EdgeOpOverload) and op in DimOrderOpsMap):
            return super().call_operator(
                op,
                args,
                kwargs,
                meta,
            )

        # new kwargs with dim_order, and no memory_format for the new op
        nkwargs = dict(copy.deepcopy(kwargs))  # orig kwargs are immutable

        # Get the target memory format for the EdgeOp, defaulting to
        # preserve_format (clone() with no memory_format kwarg preserves
        # the input's layout instead of forcing contiguous).
        mem_format = nkwargs.pop("memory_format", torch.preserve_format)

        # Get input tensor and ndim
        input_tensor: Optional[torch.Tensor] = None
        if isinstance(args[0], ProxyValue) and args[0].is_tensor():
            input_tensor = args[0].to_tensor()
            ndim = input_tensor.dim()
        elif isinstance(args[0], torch.Tensor):
            input_tensor = args[0]
            ndim = input_tensor.dim()
        elif isinstance(args[0], torch.fx.immutable_collections.immutable_list):
            ndim = len(args[0])
        else:
            assert (
                0
            ), f"Expecting a Tensor, a ProxyValue, or a Sequence, but got {type(args[0])}"

        # Derive dim_order based on memory format
        dim_order: List[int]
        if mem_format in (None, torch.preserve_format):
            # preserve_format: inherit dim_order from input tensor
            if input_tensor is not None:
                dim_order = [int(d) for d in input_tensor.dim_order()]
            else:
                # Fallback to contiguous if no single input tensor is available
                # (e.g. list inputs like torch.stack).
                dim_order = list(range(ndim))
        else:
            # Explicit memory format (contiguous_format, channels_last, etc.)
            dim_order = get_dim_order(mem_format, ndim)

        nkwargs["dim_order"] = dim_order
        logger.debug(
            f"{op.__name__} = rank: {ndim}, memory_format: {mem_format}."
            f" {DimOrderOpsMap[op].__name__} = dim_order: {nkwargs['dim_order']}"
        )

        t = DimOrderOpsMap[op]

        return super().call_operator(
            t,
            args,
            nkwargs,
            meta,
        )


class DimOrderOpsRevertPass(ExportPass):
    """
    This pass is to revert the dim_order ops back to the memory format ops.
    """

    def call_operator(self, op, args, kwargs, meta):
        if not (isinstance(op, EdgeOpOverload) and op in MemoryFormatOpsMap):
            return super().call_operator(
                op,
                args,
                kwargs,
                meta,
            )

        # new kwargs with dim_order, and no memory_format for the new op
        nkwargs = dict(copy.deepcopy(kwargs))  # orig kwargs are immutable

        # can always get the shape, assuming rank is specialized
        if isinstance(args[0], ProxyValue) and args[0].is_tensor():
            ndim = args[0].to_tensor().dim()
        elif isinstance(args[0], torch.Tensor):
            ndim = args[0].dim()
        elif isinstance(args[0], torch.fx.immutable_collections.immutable_list):
            ndim = len(args[0])
        else:
            assert 0, f"Expecting a Tensor or a ProxyValue but got {type(args[0])}"

        # get the "to" memory format for the EdgeOp
        default_dim_order = list(range(ndim))
        dim_order = nkwargs.pop("dim_order", default_dim_order)

        nkwargs["memory_format"] = get_memory_format(dim_order)

        logger.debug(
            f" {op.__name__} = dim_order: {dim_order}."
            f" {MemoryFormatOpsMap[op].__name__} = rank: {ndim}, memory_format: {nkwargs['memory_format']}."
        )

        t = MemoryFormatOpsMap[op]

        return super().call_operator(
            t,
            args,
            nkwargs,
            meta,
        )
