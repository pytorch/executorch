# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import executorch.exir.passes.dim_order_ops_registry  # noqa: F401

import torch
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.dim_order_utils import (
    get_dim_order,
    is_channel_last_dim_order,
    is_contiguous_dim_order,
)
from executorch.exir.pass_base import ExportPass, NodeMetadata, PassResult, ProxyValue
from executorch.exir.tensor import dim_order_from_stride
from torch._prims_common import is_contiguous_for_memory_format_or_false
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.utils import _pytree as pytree


# aten.copy_ writes mutated buffers and inputs back, and reinplace_pass can
# turn a copy into copy_.
_IN_PLACE_COPY_OPS = (torch.ops.aten.copy_.default, exir_ops.edge.aten.copy_.default)


# tensors_have_same_dim_order() in the kernels accepts a mix of these two.
_CHANNELS_LAST_DIM_ORDERS = {(0, 2, 3, 1), (0, 2, 3, 4, 1)}


def _elementwise_kernel_refuses(op, values) -> bool:
    # A custom op may take mixed dim orders, an in-place op has to write its own input.
    if (
        torch.Tag.pointwise not in op.tags
        or op.namespace != "aten"
        or op._schema.is_mutable
    ):
        return False
    values = pytree.tree_map_only(ProxyValue, lambda value: value.data, values)
    # The program stores these. Tensor.dim_order() differs for an image from an HWC array.
    dim_orders = {
        dim_order_from_stride(value.stride(), tuple(value.shape))
        for value in pytree.tree_leaves(values)
        if isinstance(value, torch.Tensor)
    }
    return not (
        all(dim_order == tuple(range(len(dim_order))) for dim_order in dim_orders)
        or dim_orders <= _CHANNELS_LAST_DIM_ORDERS
    )


def _meta_with_own_memory(meta: NodeMetadata) -> NodeMetadata:
    # reinplace_pass may let a node reuse the memory of its input. A copy into another
    # layout needs memory of its own.
    meta = meta.copy()
    meta.data.pop("_share_alloc_with_arg_idx", None)
    meta.data.pop("_shared_alloc_offset", None)
    return meta


def _same_sizes(a, b) -> bool:
    # Tracing can assume that a symbolic size is not 1, and so prove it equal to
    # a static size, although it can be 1 at runtime. Compare the sizes as
    # written instead.
    return len(a) == len(b) and all(
        (isinstance(x, int) and isinstance(y, int) and x == y)
        or (
            isinstance(x, torch.SymInt)
            and isinstance(y, torch.SymInt)
            and x.node.expr == y.node.expr
        )
        for x, y in zip(a, b)
    )


def _copy_is_correct(op, destination, source, memory_format, has_dim_order) -> bool:
    if op in _IN_PLACE_COPY_OPS and not has_dim_order(source):
        return False
    # A single value is the same in any memory order.
    if statically_known_true(source.numel() == 1):
        return True
    # The kernels treat missing leading dims as size 1.
    source = source[(None,) * (destination.dim() - source.dim())]
    if _same_sizes(source.shape, destination.shape):
        return is_contiguous_for_memory_format_or_false(
            source, memory_format=memory_format
        )
    # A symbolic size can be 1 at runtime even when tracing assumes it is not.
    broadcasts = any(
        isinstance(s, int) and isinstance(d, int) and s != d
        for s, d in zip(source.shape, destination.shape)
    )
    return broadcasts and is_contiguous_for_memory_format_or_false(
        destination, memory_format=torch.contiguous_format
    )


class LegalizePortableDimOrderPass(ExportPass):
    """Insert dim-order copies around portable ops that need another layout.

    Runs during ``edge -> executorch`` lowering on leftover edge ops. The ops of
    ``_target_ops`` get default dim order on their primary input. The portable
    ``copy`` kernels read the source in the memory order of the tensor
    they copy into, except when they broadcast: then they write that tensor as
    if it were contiguous. The in-place ``copy_`` also needs both tensors to
    have the same dim order. When a copy would go wrong, the source is first
    copied into the dim order of the destination, and into its shape when the
    destination is channels last.

    Elementwise kernels refuse mixed dim orders, and those of ``_contiguous_ops`` need
    contiguous inputs. There, channels last inputs with 4 dims get contiguous copies. If
    the first input got one (any input, for elementwise ops), a channels last result is
    copied back, because later ops, delegates and the caller expect that layout. An op
    whose result has a third dim order does not get these copies, and neither does a
    program with control flow or its own ``as_strided``.
    """

    _copy_op = exir_ops.edge.dim_order_ops._to_dim_order_copy.default
    # The results of these stay contiguous, even if the program expects channels last.
    _target_ops = {
        exir_ops.edge.aten._adaptive_avg_pool2d.default,
        exir_ops.edge.aten.avg_pool2d.default,
        exir_ops.edge.aten.avg_pool3d.default,
        exir_ops.edge.aten.expand_copy.default,
        exir_ops.edge.aten.mean.dim,
        exir_ops.edge.aten.sum.dim_IntList,
    }

    _contiguous_ops = {
        exir_ops.edge.aten.alias_copy.default,
        exir_ops.edge.aten.cat.default,
        exir_ops.edge.aten.flip.default,
        exir_ops.edge.aten.gather.default,
        exir_ops.edge.aten.index.Tensor,
        exir_ops.edge.aten.index_put.default,
        exir_ops.edge.aten.masked_scatter.default,
        exir_ops.edge.aten.narrow_copy.default,
        exir_ops.edge.aten.permute_copy.default,
        exir_ops.edge.aten.scatter.src,
        exir_ops.edge.aten.scatter.value,
        exir_ops.edge.aten.select_copy.int,
        exir_ops.edge.aten.slice_copy.Tensor,
        exir_ops.edge.aten.unsqueeze_copy.default,
    }

    def call(self, graph_module: torch.fx.GraphModule) -> PassResult:
        # The runtime reads loop results as contiguous, and the branches of torch.cond
        # have to return the same dim orders.
        has_loop_or_cond = any(
            isinstance(module, torch.fx.GraphModule)
            for module in graph_module.children()
        )
        as_strided = graph_module.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.as_strided_copy.default
        )
        # as_strided reads the memory. The one in adaptive_avg_pool2d reads one pixel.
        inputs = [node.args[0].meta.get("val") for node in as_strided]
        self._may_run_contiguous = not has_loop_or_cond and all(
            isinstance(x, torch.Tensor) and _same_sizes(x.shape[2:], (1, 1))
            for x in inputs
        )
        return super().call(graph_module)

    def call_operator(self, op, args, kwargs, meta):
        if op == exir_ops.edge.aten.copy.default or op in _IN_PLACE_COPY_OPS:
            return self._legalize_copy(op, args, kwargs, meta)
        if op in self._target_ops and not is_contiguous_dim_order(args[0].data):
            copy = self._copy_to(args[0], torch.contiguous_format, meta)
            args = (copy, *args[1:])
        # Without a single tensor in "val", it is not known what to copy back.
        elif (
            self._may_run_contiguous
            and isinstance(meta.data.get("val"), torch.Tensor)
            and (
                op in self._contiguous_ops
                or _elementwise_kernel_refuses(op, (args, meta.data["val"]))
            )
        ):
            return self._run_contiguous(op, args, kwargs, meta)
        return super().call_operator(op, args, kwargs, meta)

    def _copy_to(self, value, memory_format, meta):
        kwargs = {"dim_order": get_dim_order(memory_format, value.data.dim())}
        meta = _meta_with_own_memory(meta)
        return super().call_operator(self._copy_op, (value,), kwargs, meta)

    def _run_contiguous(self, op, args, kwargs, meta):
        val = meta.data["val"]
        # No copy can restore a third dim order, and a delegate behind it may need that.
        if not (is_contiguous_dim_order(val) or is_channel_last_dim_order(val)):
            return super().call_operator(op, args, kwargs, meta)

        def to_contiguous(value):
            if value.is_tensor() and is_channel_last_dim_order(value.data):
                return self._copy_to(value, torch.contiguous_format, meta)
            return value

        contiguous_args = pytree.tree_map_only(ProxyValue, to_contiguous, args)
        result = super().call_operator(op, contiguous_args, kwargs, meta)
        # Behind a pool, "val" can be channels last although the first input is not.
        n = len(args) if torch.Tag.pointwise in op.tags else 1
        if contiguous_args[:n] != args[:n] and is_channel_last_dim_order(val):
            result = self._copy_to(result, torch.channels_last, meta)
        return result

    def _legalize_copy(self, op, args, kwargs, meta):
        destination, source = args[0], args[1]
        if not (isinstance(destination, ProxyValue) and isinstance(source, ProxyValue)):
            return super().call_operator(op, args, kwargs, meta)
        destination_tensor = destination.to_tensor()
        # exir can convert a tensor only to these two dim orders.
        if is_channel_last_dim_order(destination_tensor):
            memory_format = torch.channels_last
            has_dim_order = is_channel_last_dim_order
        elif is_contiguous_dim_order(destination_tensor):
            memory_format = torch.contiguous_format
            has_dim_order = is_contiguous_dim_order
        else:
            return super().call_operator(op, args, kwargs, meta)
        if _copy_is_correct(
            op, destination_tensor, source.to_tensor(), memory_format, has_dim_order
        ):
            return super().call_operator(op, args, kwargs, meta)

        if memory_format == torch.channels_last and not _same_sizes(
            source.to_tensor().shape, destination_tensor.shape
        ):
            # Through self, so that the pass legalizes the input of expand_copy too.
            source = self.call_operator(
                exir_ops.edge.aten.expand_copy.default,
                (source, self.call_size_operator_all(destination, meta)),
                {},
                meta,
            )
        if not has_dim_order(source.to_tensor()):
            source = self._copy_to(source, memory_format, meta)
        return super().call_operator(op, (destination, source, *args[2:]), kwargs, meta)
