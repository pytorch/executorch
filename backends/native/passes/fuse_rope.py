# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Fuse HuggingFace frequency construction and rotate_half into ``native.rope``."""

import math

import torch

from executorch.backends.native.custom_ops import rope_op
from executorch.backends.native.passes._utils import (
    _fake_tensor,
    _resolve_aten,
    _single_user,
)
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.dialects.edge._ops import EdgeOpOverload
from executorch.exir.pass_base import ExportPass, PassResult
from torch._subclasses.fake_tensor import maybe_get_fake_constant
from torch.fx import Graph, GraphModule, Node
from torch.fx.experimental.symbolic_shapes import statically_known_true

_SLICE_OPS = {
    torch.ops.aten.slice_copy.Tensor,
    torch.ops.aten.slice.Tensor,
}


def _ndim(node: object) -> "int | None":
    t = _fake_tensor(node)
    return t.dim() if t is not None else None


def _last_dim_size(node: object) -> "int | None":
    t = _fake_tensor(node)
    if t is None:
        return None
    size = t.shape[-1]
    return int(size) if isinstance(size, int) else None


def _half_slice_source(node: object, first: bool) -> "Node | None":
    """Return ``X`` if ``node`` slices X's last dim to its first/second half.

    Matches the ``slice_copy`` (functional) form, since this runs before
    ReplaceCopyWithAliasPass. The slice must be single-use, on the last dim, and
    cover exactly ``[0, d/2)`` (first) or ``[d/2, d)`` (second) of an even last
    dim ``d``.
    """
    if not isinstance(node, Node) or _resolve_aten(node.target) not in _SLICE_OPS:
        return None
    if not _single_user(node):
        return None
    args = node.args
    if len(args) < 2 or (args[4] if len(args) > 4 else node.kwargs.get("step", 1)) != 1:
        return None
    src, dim = args[0], args[1]
    if not isinstance(src, Node) or not isinstance(dim, int):
        return None
    d = _last_dim_size(src)
    nd = _ndim(src)
    if d is None or nd is None or d % 2 != 0 or dim % nd != nd - 1:
        return None
    half = d // 2
    start = args[2] if len(args) > 2 else 0
    end = args[3] if len(args) > 3 else None
    start = 0 if start is None else start
    end = d if end is None else end
    if not isinstance(start, int) or not isinstance(end, int):
        return None
    end = min(end, d)
    if first:
        return src if (start == 0 and end == half) else None
    return src if (start == half and end == d) else None


def _rotate_half_source(rotated_mul: Node) -> "tuple[Node, Node] | None":
    """Match ``cat([-x2, x1], -1) * sin`` and return ``(X, sin)``."""
    if len(rotated_mul.args) < 2:
        return None
    a0, a1 = rotated_mul.args[0], rotated_mul.args[1]
    cat_node, sin = None, None
    for cand, other in ((a0, a1), (a1, a0)):
        if (
            isinstance(cand, Node)
            and _resolve_aten(cand.target) is torch.ops.aten.cat.default
        ):
            cat_node, sin = cand, other
            break
    if cat_node is None or not isinstance(sin, Node) or not _single_user(cat_node):
        return None

    tensors = cat_node.args[0]
    if not isinstance(tensors, (list, tuple)) or len(tensors) != 2:
        return None
    neg_node, x1_node = tensors
    if not isinstance(neg_node, Node) or not isinstance(x1_node, Node):
        return None
    if _resolve_aten(
        neg_node.target
    ) is not torch.ops.aten.neg.default or not _single_user(neg_node):
        return None
    x2_node = neg_node.args[0]

    x_from_x1 = _half_slice_source(x1_node, first=True)
    x_from_x2 = _half_slice_source(x2_node, first=False)
    if x_from_x1 is None or x_from_x1 is not x_from_x2:
        return None

    cat_dim = cat_node.args[1] if len(cat_node.args) > 1 else 0
    nd = _ndim(x_from_x1)
    if not isinstance(cat_dim, int) or nd is None or cat_dim % nd != nd - 1:
        return None
    return (x_from_x1, sin)


def _other_factor(mul_node: Node, x: Node) -> "Node | None":
    """Return the other multiplicand of ``mul_node`` if one of them is ``x``."""
    if len(mul_node.args) < 2:
        return None
    a0, a1 = mul_node.args[0], mul_node.args[1]
    if a0 is x and isinstance(a1, Node):
        return a1
    if a1 is x and isinstance(a0, Node):
        return a0
    return None


def _rope_operands(add_node: Node) -> "tuple[Node, Node, Node] | None":
    """Match ``x*cos + rotate_half(x)*sin`` and return ``(x, cos, sin)``.

    ``rotate_half(x) = cat([-x2, x1], -1)`` with ``x1 = x[..., :d/2]`` and
    ``x2 = x[..., d/2:]``. Returns None if the add is not this pattern. All
    intermediate nodes must be single-use so they DCE away after the rewrite;
    ``x``/``cos``/``sin`` may be shared (q and k reuse the same cos/sin).
    """
    mul = torch.ops.aten.mul.Tensor
    if add_node.kwargs.get("alpha", 1) != 1:
        return None
    operands = [a for a in add_node.args if isinstance(a, Node)]
    if len(operands) != 2:
        return None
    a, b = operands
    for direct, rotated in ((a, b), (b, a)):
        if _resolve_aten(direct.target) is not mul or not _single_user(direct):
            continue
        if _resolve_aten(rotated.target) is not mul or not _single_user(rotated):
            continue
        match = _rotate_half_source(rotated)
        if match is None:
            continue
        x, sin = match
        cos = _other_factor(direct, x)
        if cos is None:
            continue
        return (x, cos, sin)
    return None


def _last_dim_slice(node: object) -> "tuple[Node, int, int] | None":
    """Return ``(src, start, end)`` if ``node`` slices ``src``'s last dim.

    Matches the functional ``slice_copy`` (and aliasing ``slice``) forms on the
    last dim with concrete int bounds.
    """
    if not isinstance(node, Node) or _resolve_aten(node.target) not in _SLICE_OPS:
        return None
    args = node.args
    if len(args) < 2 or (args[4] if len(args) > 4 else node.kwargs.get("step", 1)) != 1:
        return None
    src, dim = args[0], args[1]
    if not isinstance(src, Node) or not isinstance(dim, int):
        return None
    nd = _ndim(src)
    d = _last_dim_size(src)
    if nd is None or d is None or dim % nd != nd - 1:
        return None
    start = args[2] if len(args) > 2 else 0
    end = args[3] if len(args) > 3 else None
    start = 0 if start is None else start
    end = d if end is None else end
    if not isinstance(start, int) or not isinstance(end, int):
        return None
    return (src, start, min(end, d))


def _partial_rotary_cat(x: object, add_node: Node) -> "tuple[Node, Node] | None":
    """Detect the partial-rotary wrapper around a rope apply.

    Returns ``(full_x, cat_node)`` when ``x`` is ``full_x[..., :rotary]`` and the
    apply result ``add_node`` is concatenated with the pass-through
    ``full_x[..., rotary:]`` on the last dim; else None.
    """
    x_slice = _last_dim_slice(x)
    if x_slice is None:
        return None
    full_x, x_start, rotary = x_slice
    if x_start != 0:
        return None
    users = list(add_node.users)
    if len(users) != 1:
        return None
    cat = users[0]
    if _resolve_aten(cat.target) is not torch.ops.aten.cat.default:
        return None
    tensors = cat.args[0]
    if not isinstance(tensors, (list, tuple)) or len(tensors) != 2:
        return None
    if tensors[0] is not add_node:
        return None
    pass_slice = _last_dim_slice(tensors[1])
    if pass_slice is None:
        return None
    pass_src, pass_start, pass_end = pass_slice
    d = _last_dim_size(full_x)
    if pass_src is not full_x or pass_start != rotary or d is None or pass_end != d:
        return None
    cat_dim = cat.args[1] if len(cat.args) > 1 else 0
    nd = _ndim(full_x)
    if not isinstance(cat_dim, int) or nd is None or cat_dim % nd != nd - 1:
        return None
    return (full_x, cat)


def _is_op(node: object, *ops: torch._ops.OpOverload) -> bool:
    return isinstance(node, Node) and _resolve_aten(node.target) in ops


def _same_shape(a: object, b: object) -> bool:
    ta, tb = _fake_tensor(a), _fake_tensor(b)
    return (
        ta is not None
        and tb is not None
        and ta.dim() == tb.dim()
        and all(statically_known_true(x == y) for x, y in zip(ta.shape, tb.shape))
    )


def _identity_views(node: Node) -> Node:
    # Matmul decomposition adds shape-preserving expand/view wrappers.
    while _is_op(
        node,
        torch.ops.aten.view_copy.default,
        torch.ops.aten.view.default,
        torch.ops.aten.expand_copy.default,
        torch.ops.aten.expand.default,
    ) and _same_shape(node, node.args[0]):
        node = node.args[0]
    return node


def _unsqueeze_source(node: object, dim: int) -> "Node | None":
    if not _is_op(
        node, torch.ops.aten.unsqueeze_copy.default, torch.ops.aten.unsqueeze.default
    ):
        return None
    nd = _ndim(node)
    axis = node.args[1]
    if nd is None or not isinstance(axis, int) or axis % nd != dim:
        return None
    return node.args[0]


def _float_source(node: Node) -> "Node | None":
    """Peel one FP32 cast, without discarding earlier precision changes."""
    t = _fake_tensor(node)
    if t is None or t.dtype != torch.float32:
        return None
    if _is_op(node, torch.ops.aten._to_copy.default):
        src = node.args[0]
        src_t = _fake_tensor(src)
        if src_t is None or src_t.device != t.device:
            return None
        return src
    return node


def _scalar_constant(node: object) -> "float | None":
    if isinstance(node, (int, float)):
        return float(node) if math.isfinite(node) else None
    t = _fake_tensor(node)
    constant = maybe_get_fake_constant(t)
    if constant is None or constant.dim() != 0:
        return None
    value = constant.item()
    return (
        float(value)
        if isinstance(value, (int, float)) and math.isfinite(value)
        else None
    )


def _rows_equal(node: object) -> bool:
    """Whether ``node`` repeats one row along dim 0: it broadcasts a size-1 or
    absent leading dim there, through ops that keep every row equal."""
    t = _fake_tensor(node)
    if not isinstance(node, Node) or t is None or t.dim() == 0:
        return False
    if _is_op(node, torch.ops.aten.expand_copy.default, torch.ops.aten.expand.default):
        st = _fake_tensor(node.args[0])
        if st is None:
            return False
        if st.dim() < t.dim() or statically_known_true(st.shape[0] == 1):
            return True
        return _rows_equal(node.args[0])
    if _is_op(node, *_SLICE_OPS, torch.ops.aten._to_copy.default):
        return _rows_equal(node.args[0])
    if _is_op(
        node, torch.ops.aten.unsqueeze_copy.default, torch.ops.aten.unsqueeze.default
    ):
        return node.args[1] % t.dim() != 0 and _rows_equal(node.args[0])
    if _is_op(node, torch.ops.aten.cos.default, torch.ops.aten.sin.default):
        return _rows_equal(node.args[0])
    if _is_op(node, torch.ops.aten.where.self, torch.ops.aten.select_scatter.default):
        return _restored_row_base(node) is not None
    if _is_op(node, torch.ops.aten.mul.Tensor):
        operands = node.args[:2]

        def broadcast(operand: object) -> bool:
            ot = _fake_tensor(operand)
            if not isinstance(operand, Node):
                return True
            return ot is not None and (
                ot.dim() < t.dim() or statically_known_true(ot.shape[0] == 1)
            )

        return all(_rows_equal(o) or broadcast(o) for o in operands) and any(
            _rows_equal(o) for o in operands
        )
    return False


def _row_of(node: object, base: Node) -> "int | None":
    """The index ``k`` if ``node`` is ``base.select(0, k)``."""
    if not _is_op(node, torch.ops.aten.select_copy.int, torch.ops.aten.select.int):
        return None
    if node.args[0] is not base or node.args[1] % _ndim(base) != 0:
        return None
    index = node.args[2]
    return index if isinstance(index, int) else None


def _rewrites_row_with_its_values(row: object, base: Node, k: int) -> bool:
    """Whether ``row`` is ``base[k]`` with a slice overwritten by the same slice
    of another row of ``base``: no change when the rows are equal."""
    if not _is_op(row, torch.ops.aten.slice_scatter.default):
        return False
    dst, src, *bounds = row.args
    if _row_of(dst, base) != k:
        return False
    if _is_op(src, torch.ops.aten.copy.default):
        st, vt = _fake_tensor(src), _fake_tensor(src.args[1])
        if vt is None or st.dtype != vt.dtype or not _same_shape(src, src.args[1]):
            return False
        src = src.args[1]
    if not _is_op(src, *_SLICE_OPS) or list(src.args[1:]) != bounds:
        return False
    return _row_of(src.args[0], base) is not None


def _restored_row_base(node: object) -> "Node | None":
    """``base`` if ``node`` writes ``base[k]``, rewritten with its own values,
    back into ``base``: a select_scatter, or the where over an arange mask it
    decomposes to."""
    if _is_op(node, torch.ops.aten.select_scatter.default):
        base, row, dim, k = node.args[:4]
        if dim % _ndim(base) != 0:
            return None
    elif _is_op(node, torch.ops.aten.where.self):
        mask, expanded, base = node.args[:3]
        if not _is_op(
            expanded, torch.ops.aten.expand_copy.default, torch.ops.aten.expand.default
        ) or not _same_shape(expanded, base):
            return None
        row = _unsqueeze_source(expanded.args[0], 0)
        k = _arange_row_mask(mask, base)
    else:
        return None
    if not isinstance(base, Node) or k is None or not _rows_equal(base):
        return None
    return base if _rewrites_row_with_its_values(row, base, k) else None


def _arange_row_mask(mask: object, base: Node) -> "int | None":
    """``k`` if ``mask`` is ``arange(n).view(-1, 1, ...) == k`` for ``base``'s
    leading dim n."""
    if not _is_op(mask, torch.ops.aten.eq.Scalar):
        return None
    k = mask.args[1]
    row_ids = mask.args[0]
    if not isinstance(k, int) or not _is_op(
        row_ids, torch.ops.aten.view_copy.default, torch.ops.aten.view.default
    ):
        return None
    arange = row_ids.args[0]
    bt, rt = _fake_tensor(base), _fake_tensor(row_ids)
    if not _is_op(arange, torch.ops.aten.arange.start_step) or bt is None or rt is None:
        return None
    # The arange counts 0, 1, ..., n - 1 for base's leading dim n.
    counts_leading_dim = (
        arange.args[0] == 0
        and statically_known_true(arange.args[1] == bt.shape[0])
        and (len(arange.args) < 3 or arange.args[2] == 1)
    )
    # The view keeps those ids in the leading dim and size 1 in every other.
    is_leading_column = rt.dim() == bt.dim() and all(
        statically_known_true(size == 1) for size in rt.shape[1:]
    )
    return k if counts_leading_dim and is_leading_column else None


def _repeated_row_source(table: Node) -> "Node | None":
    """``W`` if ``table`` is ``cat([r, r], -1)`` of a row ``r`` of ``W``, after
    any rewrites of that row with its own values, and ``W``'s rows are equal.

    This is a multimodal rotary whose position rows (time, height, width) all
    hold the token positions, as for text: transformers' interleaved M-RoPE
    copies slices of the other rows' tables into the first.
    """
    if not _is_op(table, torch.ops.aten.cat.default):
        return None
    tensors = table.args[0]
    if (
        not isinstance(tensors, (list, tuple))
        or len(tensors) != 2
        or tensors[0] is not tensors[1]
        or (table.args[1] if len(table.args) > 1 else 0) % _ndim(table)
        != _ndim(table) - 1
    ):
        return None
    row = tensors[0]
    if not _is_op(row, torch.ops.aten.select_copy.int, torch.ops.aten.select.int):
        return None
    base = row.args[0]
    if not isinstance(base, Node) or _row_of(row, base) is None:
        return None
    while (restored := _restored_row_base(base)) is not None:
        base = restored
    return base if _rows_equal(base) else None


def _trig_source(
    table: Node, trig: torch._ops.OpOverload, x: Node
) -> "tuple[Node, float, int, bool] | None":
    """Match FP32 trig -> optional scale -> model-dtype cast -> head broadcast.

    Returns the phase, the attention scale, the head axis the table broadcasts
    over (1 for an input in [B, H, T, D], 2 for one in [B, T, H, D]), and
    whether the phase holds equal rows of positions in a leading dim (see
    _repeated_row_source); then the table repeats one row's trig.
    """
    t, xt = _fake_tensor(table), _fake_tensor(x)
    if (
        t is None
        or xt is None
        or t.dtype != xt.dtype
        or xt.dim() != 4
        or not xt.is_floating_point()
    ):
        return None
    head_axis = next(
        (axis for axis in (1, 2) if _unsqueeze_source(table, axis) is not None), None
    )
    if head_axis is None:
        return None
    node = _unsqueeze_source(table, head_axis)
    if _is_op(node, torch.ops.aten._to_copy.default):
        src = node.args[0]
        st = _fake_tensor(src)
        if st is None or st.device != t.device:
            return None
        node = src
    equal_rows_source = _repeated_row_source(node)
    has_equal_rows = equal_rows_source is not None
    if equal_rows_source is not None:
        node = equal_rows_source
    nt = _fake_tensor(node)
    if nt is None or nt.dtype != torch.float32:
        return None
    attention_scale = 1.0
    if _is_op(node, torch.ops.aten.mul.Tensor, torch.ops.aten.mul.Scalar):
        a, b = node.args[:2]
        if _is_op(b, trig):
            a, b = b, a
        attention_scale = _scalar_constant(b)
        if attention_scale is None:
            return None
        node = a
    if not _is_op(node, trig):
        return None
    phase = node.args[0]
    pt = _fake_tensor(phase)
    if (
        pt is None
        or pt.dtype != torch.float32
        or pt.dim() != (4 if has_equal_rows else 3)
    ):
        return None
    return phase, attention_scale, head_axis, has_equal_rows


def _broadcast_frequency_product(
    product: Node, has_equal_rows: bool = False
) -> "tuple[Node, Node] | None":
    """Match ``position_ids[..., None].float() * inv_freq``, the outer product
    some HF models (e.g. Muse Glimmer) build without a matmul: positions
    [B, T], or with ``has_equal_rows`` [R, B, T] whose rows are equal."""
    rank = 3 if has_equal_rows else 2
    t = _fake_tensor(product)
    if t is None or t.dtype != torch.float32 or t.dim() != rank + 1:
        return None
    a, b = product.args[:2]
    for pos, inv in ((a, b), (b, a)):
        if not isinstance(pos, Node) or not isinstance(inv, Node):
            continue
        pos = _float_source(pos)
        position_ids = _unsqueeze_source(pos, rank) if pos is not None else None
        inv_freq = _float_source(inv)
        if (
            position_ids is not None
            and _ndim(position_ids) == rank
            and (not has_equal_rows or _rows_equal(position_ids))
            and inv_freq is not None
            and _ndim(inv_freq) == 1
        ):
            return position_ids, inv_freq
    return None


def _frequency_product(phase: Node) -> "tuple[Node, Node] | None":  # noqa: C901
    """Recover positions/inverse frequencies from HF's duplicated outer product."""
    if not _is_op(phase, torch.ops.aten.cat.default):
        return None
    tensors = phase.args[0]
    if (
        not isinstance(tensors, (list, tuple))
        or len(tensors) != 2
        or tensors[0] is not tensors[1]
    ):
        return None
    if (phase.args[1] if len(phase.args) > 1 else 0) not in (-1, 2):
        return None
    if _is_op(tensors[0], torch.ops.aten.mul.Tensor):
        return _broadcast_frequency_product(tensors[0])
    transposed = tensors[0]
    if _is_op(
        transposed, torch.ops.aten.permute_copy.default, torch.ops.aten.permute.default
    ):
        if list(transposed.args[1]) != [0, 2, 1]:
            return None
    elif _is_op(
        transposed, torch.ops.aten.transpose_copy.int, torch.ops.aten.transpose.int
    ):
        if {transposed.args[1] % 3, transposed.args[2] % 3} != {1, 2}:
            return None
    else:
        return None
    product = _identity_views(transposed.args[0])
    if not _is_op(product, torch.ops.aten.bmm.default, torch.ops.aten.matmul.default):
        return None
    inv, pos = (_identity_views(a) for a in product.args[:2])
    pos = _float_source(pos)
    if pos is None:
        return None
    position_ids = _unsqueeze_source(pos, 1)
    if position_ids is None or _ndim(position_ids) != 2:
        return None
    # Only the batch dimension may be expanded on inverse frequencies.
    while _is_op(
        inv, torch.ops.aten.expand_copy.default, torch.ops.aten.expand.default
    ):
        src = inv.args[0]
        it, st = _fake_tensor(inv), _fake_tensor(src)
        if it is None or st is None or it.dim() != 3 or st.dim() != 3:
            return None
        if not all(
            statically_known_true(a == b) for a, b in zip(it.shape[1:], st.shape[1:])
        ):
            return None
        inv = src
    inv = _float_source(inv)
    if inv is None:
        return None
    inv = _unsqueeze_source(inv, 2)
    inv_freq = _unsqueeze_source(inv, 0)
    if inv_freq is None or _ndim(inv_freq) != 1:
        return None
    # Both matmul operands and the product must use the FP32 contract.
    for n in (*product.args[:2], product):
        t = _fake_tensor(n)
        if t is None or t.dtype != torch.float32:
            return None
    return position_ids, inv_freq


def _rope_frequencies(
    x: Node, cos: Node, sin: Node
) -> "tuple[Node, Node, float, int, bool] | None":
    """Positions, inverse frequencies, attention scale and head axis of the
    tables, and whether the positions are a [R, B, T] tensor of equal rows,
    whose first row the caller takes, rather than [B, T]."""
    cosine = _trig_source(cos, torch.ops.aten.cos.default, x)
    sine = _trig_source(sin, torch.ops.aten.sin.default, x)
    if cosine is None or sine is None or cosine != sine:
        return None
    phase, attention_scale, head_axis, has_equal_rows = cosine
    token_axis = 3 - head_axis
    operands = (
        _broadcast_frequency_product(phase, has_equal_rows=True)
        if has_equal_rows
        else _frequency_product(phase)
    )
    if operands is None:
        return None
    positions, inv_freq = operands
    xt, pt, it, ct = (_fake_tensor(n) for n in (x, positions, inv_freq, cos))
    if (
        xt is None
        or pt is None
        or it is None
        or ct is None
        or not _same_shape(cos, sin)
    ):
        return None
    if has_equal_rows:
        pt = pt[0]
    checks = (
        (pt.shape[0] == 1) | (pt.shape[0] == xt.shape[0]),
        pt.shape[1] == xt.shape[token_axis],
        2 * it.shape[0] == xt.shape[3],
        ct.shape[0] == pt.shape[0],
        ct.shape[token_axis] == pt.shape[1],
        ct.shape[3] == xt.shape[3],
    )
    if not all(statically_known_true(check) for check in checks):
        return None
    return positions, inv_freq, attention_scale, head_axis, has_equal_rows


def _first_row(graph: Graph, node: Node, like: Node) -> Node:
    """``node.select(0, 0)``, in the dialect of ``like``'s op."""
    select = (
        exir_ops.edge.aten.select_copy.int
        if isinstance(like.target, EdgeOpOverload)
        else torch.ops.aten.select_copy.int
    )
    row = graph.call_function(select, (node, 0, 0))
    row.meta["val"] = node.meta["val"].select(0, 0)
    return row


def _swap_heads_and_tokens(graph: Graph, node: Node, like: Node) -> Node:
    """``node.permute(0, 2, 1, 3)``, in the dialect of ``like``'s op."""
    permute = (
        exir_ops.edge.aten.permute_copy.default
        if isinstance(like.target, EdgeOpOverload)
        else torch.ops.aten.permute_copy.default
    )
    swapped = graph.call_function(permute, (node, [0, 2, 1, 3]))
    swapped.meta["val"] = node.meta["val"].permute(0, 2, 1, 3)
    return swapped


class FuseRoPEPass(ExportPass):
    """Fuse HF frequency construction and split-half rotary embedding.

    Matches FP32 position/inverse-frequency matmul, duplicated phases, scaled
    cos/sin cast to the input dtype, and the rotate_half apply. Emits
    ``native.rope(x, position_ids, inv_freq, False, attention_scale)``.
    Precomputed tables and unrecognized frequency constructions stay decomposed.

    An apply in [B, T, H, D], whose tables broadcast over dim 2, rotates a
    [B, H, T, D] view: the op sits between two ``permute(0, 2, 1, 3)``.

    Multimodal rotary tables built from [R, B, T] position rows that are all
    equal, as text positions are, rotate by the first row's positions, however
    the table interleaves the rows' frequencies (transformers' M-RoPE).

    Partial rotary also folds the prefix slice and passthrough concatenation:
    the op rotates ``2 * inv_freq.numel()`` channels of the full input. Frequency
    producers may be shared by Q/K or other layers; DCE removes only unused ones.
    Runs pre-partition, before ReplaceCopyWithAliasPass.
    """

    def call(self, graph_module: GraphModule) -> PassResult:
        graph = graph_module.graph
        add_op = torch.ops.aten.add.Tensor
        modified = False

        for node in list(graph.nodes):
            if node.op != "call_function" or _resolve_aten(node.target) is not add_op:
                continue
            operands = _rope_operands(node)
            if operands is None:
                continue
            x, cos, sin = operands
            frequencies = _rope_frequencies(x, cos, sin)
            if frequencies is None:
                continue
            (
                position_ids,
                inv_freq,
                attention_scale,
                head_axis,
                has_equal_rows,
            ) = frequencies

            # Partial rotary: rewrite the slice/apply/cat to one native.rope on the
            # full tensor (rope passes the tail through), so no strided slice is
            # left behind. Otherwise rewrite the apply add in place.
            partial = _partial_rotary_cat(x, node)
            rope_input = partial[0] if partial is not None else x
            replaced = partial[1] if partial is not None else node
            if not _same_shape(rope_input, replaced):
                continue

            with graph.inserting_before(replaced):
                if has_equal_rows:
                    position_ids = _first_row(graph, position_ids, replaced)
                if head_axis == 2:
                    rope_input = _swap_heads_and_tokens(graph, rope_input, replaced)
                fused = graph.call_function(
                    rope_op,
                    (rope_input, position_ids, inv_freq, False, attention_scale),
                )
                result = fused
                if head_axis == 2:
                    fused.meta.update(rope_input.meta)
                    result = _swap_heads_and_tokens(graph, fused, replaced)
            result.meta.update(replaced.meta)
            replaced.replace_all_uses_with(result)
            graph.erase_node(replaced)
            modified = True

        if modified:
            graph.eliminate_dead_code()
            graph.lint()

        return PassResult(graph_module, modified)
