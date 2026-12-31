# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Preflight plans and the transactional rewrite of the Triton replacement pass.

An op whose calls a Triton kernel takes only sometimes registers a planner in
``replacement_pass.PLANNERS``. The planner is a pure preflight: it inspects a
node, never changes the graph, and lists the implementations that could run
it, each with the reason it cannot (None if it can): the regular lowering
(Inductor) and the family's replacement. The replacement pass then

- fails the export, with every reason, if none can;
- uses the only one that can;
- otherwise lets measured routing pick (see ``measured_routing.py``) for a
  family that opts in with ``measure``, or takes its ``static_choice``.

A failed rewrite to a replacement is rolled back and keeps the node if the
regular lowering can run it, and raises ``ReplacementError`` otherwise.
"""

from __future__ import annotations

import dataclasses
import logging
import operator
from dataclasses import dataclass
from typing import Any, Optional

import torch
from executorch.exir.dialects._ops import ops as exir_ops
from torch._prims_common import is_contiguous_or_false
from torch.fx import Graph, Node
from torch.fx.experimental.symbolic_shapes import (
    free_unbacked_symbols,
    statically_known_true,
)
from torch.fx.node import map_arg

logger: logging.Logger = logging.getLogger(__name__)

REGULAR_LOWERING = "inductor"


class ReplacementError(RuntimeError):
    """A call no other implementation can run could not be replaced."""


@dataclass(frozen=True)
class Candidate:
    """One implementation of a call: the regular lowering, or a replacement
    ``kernel(*args, **kwargs)``."""

    name: str
    # Why it cannot run the call; None if it can.
    reason: Optional[str] = None
    # For the pass's logs, e.g. the template.
    label: str = ""
    kernel: Any = None
    args: tuple[Any, ...] = ()
    kwargs: dict[str, Any] = dataclasses.field(default_factory=dict)
    # How many of the first args ``replace`` may turn from copies into views. The kernel
    # must honor the strides of these args.
    num_viewable_args: int = 0


@dataclass(frozen=True)
class ReplacementPlan:
    # The kind of op ("conv"), for logs and errors.
    kind: str
    # The regular lowering, then the replacement.
    candidates: tuple[Candidate, ...]
    # The family's static pick among the legal candidates, and why.
    static_choice: str = REGULAR_LOWERING
    static_reason: str = ""
    # The normalized call, for errors.
    signature: str = ""
    # Whether measured routing may pick for this family; otherwise its static
    # choice is taken.
    measure: bool = False

    def __post_init__(self) -> None:
        names = [c.name for c in self.candidates]
        if len(names) != 2 or names[0] != REGULAR_LOWERING or names[1] == names[0]:
            raise ReplacementError(
                f"{self.signature}: a plan lists the regular lowering and one "
                f"replacement, not {names}"
            )
        replacement = self.candidates[1]
        if replacement.reason is None and not (
            callable(replacement.kernel) and (replacement.args or replacement.kwargs)
        ):
            raise ReplacementError(
                f"{self.signature}: the replacement {replacement.name!r} can run "
                "the call but has no kernel and arguments to run it with"
            )
        legal = [c.name for c in self.legal()]
        if legal and self.static_choice not in legal:
            raise ReplacementError(
                f"{self.signature}: the static choice {self.static_choice!r} "
                f"cannot run the call ({self.describe()})"
            )

    def legal(self) -> list[Candidate]:
        return [c for c in self.candidates if c.reason is None]

    def candidate(self, name: str) -> Candidate:
        return next(c for c in self.candidates if c.name == name)

    def regular_lowering_runs_it(self) -> bool:
        return self.candidate(REGULAR_LOWERING).reason is None

    def describe(self) -> str:
        return "; ".join(f"{c.name}: {c.reason or 'legal'}" for c in self.candidates)


def regular_only(kind: str, reason: str) -> ReplacementPlan:
    """A plan whose replacement cannot run the call, for ``reason``."""
    return ReplacementPlan(kind, (Candidate(REGULAR_LOWERING), Candidate(kind, reason)))


def is_static(t: Optional[torch.Tensor]) -> bool:
    """Whether ``t`` is None or a fake tensor with static sizes, strides and
    storage offset, as a planner needs to classify a call."""
    from torch._subclasses.fake_tensor import FakeTensor

    return t is None or (
        isinstance(t, FakeTensor)
        and all(type(s) is int for s in (*t.shape, *t.stride(), t.storage_offset()))
    )


def device_supports(min_capability: int, device: torch.device) -> bool:
    """Whether a kernel that needs compute capability ``min_capability`` (e.g.
    80 for sm_80; 0 for every NVIDIA GPU) runs on ``device``, the GPU the model
    is lowered and autotuned on. Newer GPUs run it through the package's PTX;
    older ones load a variant exported for them."""
    if torch.version.hip is not None or device.type != "cuda":
        return False
    if min_capability == 0:
        return True
    major, minor = torch.cuda.get_device_capability(device)
    return 10 * major + minor >= min_capability


# The ops that split heads, as views. Most are copies in the graph, the others views.
_VIEWS = {
    exir_ops.edge.aten.permute_copy.default: exir_ops.edge.aten.permute.default,
    exir_ops.edge.aten.select.int: exir_ops.edge.aten.select.int,
    exir_ops.edge.aten.slice.Tensor: exir_ops.edge.aten.slice.Tensor,
    exir_ops.edge.aten.split.Tensor: exir_ops.edge.aten.split.Tensor,
    exir_ops.edge.aten.split_with_sizes_copy.default: exir_ops.edge.aten.split_with_sizes.default,
    exir_ops.edge.aten.transpose_copy.int: exir_ops.edge.aten.transpose.int,
    exir_ops.edge.aten.unbind_copy.int: exir_ops.edge.aten.unbind.int,
    exir_ops.edge.aten.view_copy.default: exir_ops.edge.aten.reshape.default,
    operator.getitem: operator.getitem,
}

# Not bmm and matmul: Inductor may pad their rows, which leaves gaps between batches.
_PRODUCTS = (
    exir_ops.edge.aten.addmm.default,
    exir_ops.edge.aten.linear.default,
)


def _is_stored(node: Node) -> bool:
    """Whether ``node`` is an input or a product that Inductor stores as it is. It
    computes most other tensors again in every kernel that reads them."""
    if node.op == "placeholder":
        return True
    # Inductor may pad a width that is no multiple of 8.
    if node.target not in _PRODUCTS or not statically_known_true(
        node.meta["val"].shape[-1] % 8 == 0
    ):
        return False
    if node.target != exir_ops.edge.aten.linear.default:
        return True
    # at::linear makes one product if its input and its bias, a vector, are contiguous.
    # Only a layer norm and a program input surely are as recorded: Inductor's view_copy
    # keeps the strides of a permuted tensor.
    x, *bias = node.args[0], *node.args[2:], *node.kwargs.values()
    is_input = x.op == "placeholder" and is_contiguous_or_false(x.meta["val"])
    return (is_input or x.target == exir_ops.edge.aten.layer_norm.default) and all(
        b.meta["val"].dim() == 1 and not getattr(b.target, "is_view", False)
        for b in bias
    )


def _as_views(arg: Node) -> Node:
    """New views of the tensor that ``arg`` was copied from, or ``arg`` itself if

    - Inductor may not store that tensor: every view would get a buffer of its own;
    - a row would get gaps;
    - an offset may not fit in int32, in which the kernels compute them;
    - a stride has a data-dependent length: Inductor cannot prove that it is its own.
    """
    steps, view = [], arg
    while view.target in _VIEWS and not view.kwargs:
        steps.insert(0, (_VIEWS[view.target], view.args[1:]))
        view = view.args[0]
    if not _is_stored(view):
        return arg
    values = [view.meta["val"]]
    for op, args in steps:
        values.append(op(values[-1], *map_arg(args, lambda n: n.meta["val"])))
    sizes, strides = values[-1].shape, values[-1].stride()
    end = sum((size - 1) * stride for size, stride in zip(sizes, strides))
    fits = statically_known_true(end < 2**31)
    if not fits or not statically_known_true(strides[-1] == 1):
        return arg
    if free_unbacked_symbols(strides):
        return arg
    for (op, args), value in zip(steps, values[1:]):
        view = view.graph.call_function(op, (view, *args))
        view.meta["val"] = value
    return view


def replace(
    graph: Graph, node: Node, plan: ReplacementPlan, choice: Candidate
) -> Optional[Node]:
    """Replaces ``node`` with ``choice.kernel(*choice.args, **choice.kwargs)``
    as one transaction, and returns the new node. The first ``choice.num_viewable_args``
    args can become new views, and the new value then comes from the kernel.

    Every user's arguments are saved before they are rewired, so a failure at
    any step restores them all and removes the new nodes; then, if the regular
    lowering can run the call, it logs and returns None, and otherwise
    raises. A pure node that only ``node`` used (e.g. a transpose the
    replacement reads around) is removed with it.
    """
    saved = {user: (user.args, user.kwargs) for user in node.users}
    inputs = list(node.all_input_nodes)
    before = node.prev
    try:
        with graph.inserting_before(node):
            views = map_arg(choice.args[: choice.num_viewable_args], _as_views)
            args = (*views, *choice.args[choice.num_viewable_args :])
            new_node = graph.call_function(choice.kernel, args, choice.kwargs)
        new_node.meta = node.meta.copy()
        if choice.num_viewable_args:
            args, kwargs = map_arg((args, choice.kwargs), lambda n: n.meta["val"])
            new_node.meta["val"] = choice.kernel(*args, **kwargs)
        for user in saved:
            user.replace_input_with(node, new_node)
        graph.erase_node(node)
    except Exception as e:
        for user, (args, kwargs) in saved.items():
            user.args, user.kwargs = args, kwargs
        while node.prev is not before:
            graph.erase_node(node.prev)
        if not plan.regular_lowering_runs_it():
            raise ReplacementError(
                f"{plan.signature} ({plan.describe()}): replacing {node.name} "
                f"failed: {e!r}"
            ) from e
        logger.warning("Kept %s: replacing it failed: %r", node.name, e)
        return None
    for orphan in inputs:
        if orphan.op == "call_function" and not orphan.users and not orphan.is_impure():
            graph.erase_node(orphan)
    return new_node
