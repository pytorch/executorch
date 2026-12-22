# Copyright 2024-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from typing import Any, cast, Set, Type, Union

import torch
from executorch.backends.arm._passes import ArmPass
from executorch.backends.arm._passes.arm_pass_utils import (
    create_node,
    get_first_fake_tensor,
)
from executorch.backends.arm._passes.match_arg_ranks_pass import MatchArgRanksPass
from executorch.exir.graph_module import get_cond_while_submodules
from executorch.exir.pass_base import ExportPass, PassResult, ProxyValue
from torch.fx import GraphModule, Node
from torch.fx.node import Argument
from torchao.quantization.pt2e.utils import get_new_attr_name_with_prefix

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


class ScalarsToAttributePass(ArmPass):
    """For ops in 'targeted_ops', convert inputs that are scalar values to
    attribute Nodes that output the same value.
    """

    _passes_required_after: Set[Type[ExportPass]] = {MatchArgRanksPass}

    targeted_ops = [
        torch.ops.aten.add.Tensor,
        torch.ops.aten.sub.Tensor,
        torch.ops.aten.rsub.Scalar,
        torch.ops.aten.mul.Tensor,
        torch.ops.aten.div.Tensor,
        torch.ops.aten.div_.Tensor,
        torch.ops.aten.div.Tensor_mode,
    ]

    @staticmethod
    def _is_scalar_arg(arg: object) -> bool:
        return isinstance(arg, (int, float))

    def _has_scalar_arg(self, node: Node) -> bool:
        return (
            node.op == "call_function"
            and node.target in self.targeted_ops
            and any(self._is_scalar_arg(arg) for arg in node.args)
        )

    def should_run_pass(self, graph_module: GraphModule) -> bool:
        if any(
            self._has_scalar_arg(cast(Node, node)) for node in graph_module.graph.nodes
        ):
            return True
        return any(
            any(
                self._has_scalar_arg(cast(Node, node)) for node in submodule.graph.nodes
            )
            for _, submodule, _ in get_cond_while_submodules(graph_module)
        )

    def _convert_scalar_args(
        self,
        graph_module: GraphModule,
        n: Node,
    ) -> bool:
        """Convert scalar literal args of targeted_ops in node n of graph_module
        into attribute get_attr nodes with registered buffers.
        """
        if n.op != "call_function" or n.target not in self.targeted_ops:
            return False

        biggest_rank = 1
        for arg in n.args:
            if isinstance(arg, Node):
                shape = get_first_fake_tensor(arg).shape
                biggest_rank = max(biggest_rank, len(shape))

        modified = False
        output_fake_tensor = get_first_fake_tensor(n)
        new_args: list[Argument] = []
        for arg in n.args:
            if isinstance(arg, Node):
                new_args.append(arg)
                continue
            if not self._is_scalar_arg(arg):
                new_args.append(arg)
                continue
            if isinstance(arg, int) and not torch.is_floating_point(output_fake_tensor):
                new_args.append(arg)
                continue

            prefix = "_tensor_constant_"
            get_new_attr_name = get_new_attr_name_with_prefix(prefix)
            tensor_constant_name = get_new_attr_name(graph_module)
            float_tensor = torch.tensor(
                float(cast(Union[int, float], arg)),
                device=output_fake_tensor.device,
                dtype=output_fake_tensor.dtype,
            ).reshape((1,) * biggest_rank)
            graph_module.register_buffer(tensor_constant_name, float_tensor)
            fake_mode = get_fake_mode(n.meta["val"])

            with graph_module.graph.inserting_before(n):
                get_attr_node = graph_module.graph.create_node(
                    "get_attr", tensor_constant_name, (), {}
                )
                get_attr_node.meta["val"] = fake_mode.from_tensor(
                    float_tensor, static_shapes=True
                )
                provenance = {
                    key: n.meta[key]
                    for key in (
                        "debug_handle",
                        "from_node",
                        "nn_module_stack",
                        "source_fn_stack",
                        "stack_trace",
                        "torch_fn",
                    )
                    if key in n.meta
                }
                get_attr_node.meta.update(provenance)
                self._scalar_provenance[float_tensor] = provenance
                new_args.append(get_attr_node)
            n.args = tuple(new_args)

            # Replace rsub.Scalar with sub.Tensor as retracing will fail otherwise
            if n.target == torch.ops.aten.rsub.Scalar:
                with graph_module.graph.inserting_after(n):
                    reversed_args = (n.args[1], n.args[0])
                    # Preserve rsub provenance and transform metadata.
                    # create_node also clears stale input/output qparams.
                    sub = create_node(
                        graph=graph_module.graph,
                        op_target=torch.ops.aten.sub.Tensor,
                        args=reversed_args,
                        from_node=n,
                    )
                    n.replace_all_uses_with(sub)
                graph_module.graph.erase_node(n)
            modified = True
        return modified

    def handle_control_nodes(self, graph_module: GraphModule) -> bool:
        """Apply scalar argument conversion on subgraphs of control-flow
        nodes.
        """
        modified = False
        for _, submodule, _ in get_cond_while_submodules(graph_module):
            for submodule_node in submodule.graph.nodes:
                modified |= self._convert_scalar_args(submodule, submodule_node)
        return modified

    def on_attr(self, attr: ProxyValue) -> None:
        # ExportPass recreates get_attr nodes and can rename their buffers.
        # Match by tensor identity so equal literals retain distinct origins.
        if provenance := self._scalar_provenance.get(attr.data):
            attr.node.meta.update(provenance)

    def call(self, graph_module: GraphModule) -> PassResult:
        self._scalar_provenance: dict[torch.Tensor, dict[str, Any]] = {}
        try:
            return self._convert_scalars(graph_module)
        finally:
            self._scalar_provenance.clear()

    def _convert_scalars(self, graph_module: GraphModule) -> PassResult:
        # convert scalars in control-flow subgraphs and main graph
        modified = False
        for node in list(graph_module.graph.nodes):
            n = cast(Node, node)
            modified |= self._convert_scalar_args(graph_module, n)
        modified |= self.handle_control_nodes(graph_module)
        if modified:
            graph_module = super().call(graph_module).graph_module
        return PassResult(graph_module, modified)
