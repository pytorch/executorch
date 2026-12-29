# Copyright 2026 NXP
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging

import torch

from torch.ao.quantization.fx.utils import get_new_attr_name_with_prefix
from torch.export.unflatten import _assign_attr, _AttrKind
from torch.fx import GraphModule, Node
from torch.fx.passes.infra.pass_base import PassBase, PassResult

try:
    from torch._subclasses.fake_tensor import (  # type: ignore[attr-defined]
        get_fake_mode,
    )
except ImportError:  # TODO: delete once executorch requires torch 2.17
    from torch._subclasses.fake_tensor import FakeTensorMode, maybe_get_fake_mode

    def get_fake_mode(t: object) -> FakeTensorMode:
        mode = maybe_get_fake_mode(t)
        if mode is None:
            raise AttributeError(f"{type(t).__name__} is not a fake tensor")
        return mode


logger = logging.getLogger(__name__)


class ConvertScalarToAttrPass(PassBase):
    """
    Convert scalar (Python `int`/`float`) arguments of elementwise operators into
    `get_attr` nodes holding a constant tensor. For example `aten.mul.Tensor(x, 2.0)`
    is rewritten so the scalar `2.0` becomes a `get_attr` node referencing a tensor
    constant with the value `2.0`.

                       x                                                     x     get_attr(2.0)
                       |                                                     |    /
        ┌──────────────▼─────────────┐     replace with     ┌────────────────▼───────────────┐
        |   aten.mul.Tensor(x, 2.0)  |  ─────────────────►  |  aten.mul.Tensor(x, get_attr)  |
        └──────────────┬─────────────┘                      └────────────────┬───────────────┘
                       |                                                     |
                       v                                                     v
                      out                                                   out

    If not done, the scalar arguments prevent from proper QDQ pattern utilization and
    the operator cannot be delegated to Neutron.
    """

    _target_ops = (
        torch.ops.aten.add.Tensor,
        torch.ops.aten.sub.Tensor,
        torch.ops.aten.mul.Tensor,
    )

    @staticmethod
    def _get_ref_dtype(node: Node) -> torch.dtype:
        # Infer the constant dtype from a sibling tensor input of the operator so
        # the created constant matches the operator's tensor operand.
        # Fall back to the node's own output dtype, then `float32`.
        for arg in node.args:
            if isinstance(arg, Node):
                arg_val = arg.meta.get("val")
                if isinstance(arg_val, torch.Tensor):
                    return arg_val.dtype

        node_val = node.meta.get("val")
        if isinstance(node_val, torch.Tensor):
            return node_val.dtype

        return None

    def _create_scalar_attr_node(self, node: Node, scalar_value: float) -> Node:
        tensor_dtype = self._get_ref_dtype(node)
        # Don't change anything if type cannot be inferred.
        if tensor_dtype is None:
            logger.warning(f"Cannot infer dtype of node `{node}`")
            return None

        # Create a constant tensor holding the scalar value.
        tensor = torch.tensor(scalar_value, dtype=self._get_ref_dtype(node))
        tensor_name = get_new_attr_name_with_prefix("_scalar_const_")(self.graph_module)

        _assign_attr(
            torch.nn.Parameter(tensor, requires_grad=False),
            self.graph_module,
            tensor_name,
            _AttrKind.PARAMETER,
        )

        fake_mode = get_fake_mode(node.meta["val"])
        with self.graph_module.graph.inserting_before(node):
            get_attr_node = self.graph_module.graph.create_node(
                "get_attr", tensor_name, (), {}
            )
            get_attr_node.meta["val"] = fake_mode.from_tensor(
                tensor, static_shapes=True
            )

        return get_attr_node

    def call(self, graph_module: GraphModule) -> PassResult:
        self.graph_module = graph_module
        made_changes = False

        for node in list(graph_module.graph.nodes):
            if node.op != "call_function":
                continue

            if node.target not in self._target_ops:
                continue

            new_args = list(node.args)
            node_changed = False
            for i, arg in enumerate(new_args):
                # Note: `bool` is subclass on `int`.
                if isinstance(arg, bool) or not isinstance(arg, (int, float)):
                    continue

                new_arg = self._create_scalar_attr_node(node, arg)
                if new_arg is not None:
                    new_args[i] = new_arg
                    node_changed = True

            if node_changed:
                node.args = tuple(new_args)
                made_changes = True

        self.graph_module.graph.eliminate_dead_code()
        self.graph_module.recompile()

        return PassResult(graph_module, made_changes)
