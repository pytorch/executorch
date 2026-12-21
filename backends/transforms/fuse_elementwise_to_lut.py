# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Find and lower single-input, single-output pointwise regions."""

from collections import Counter
from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import Any, cast

import torch
from executorch.backends.transforms.utils import (
    create_constant_placeholder,
    delete_constant_placeholder,
    get_param_tensor,
    is_param_node,
)
from executorch.exir.pass_base import ExportPass
from torch.export import ExportedProgram
from torch.export.graph_signature import InputKind
from torch.fx import GraphModule, Node
from torch.fx.node import map_arg
from torch.fx.passes.infra.pass_base import PassResult


@dataclass(frozen=True)
class FusionRegion:
    nodes: tuple[Node, ...]
    input_node: Node


class FuseElementwiseToLUTPass(ExportPass):
    """Find single-input, single-output pointwise regions and replace them.

    The default evaluator composes exact int8 code mappings using a TABLE
    target with ``(input, table)`` arguments and ``table[input + 128]`` semantics.
    QuantizedElementwiseToLUTPass specializes eligibility and evaluation for
    operators with affine quantization metadata and floating-point semantics.
    Backends supply their table format, rounding and replacement behavior.
    """

    def __init__(
        self,
        exported_program: ExportedProgram,
        table_op: Callable,
        supported_ops: Collection[Callable],
        *,
        region_filter: Callable[[FusionRegion], bool] | None = None,
        supported_dtypes: Collection[torch.dtype] = (torch.int8,),
        min_region_size: int = 2,
    ) -> None:
        super().__init__()
        self.exported_program = exported_program
        self.table_op = table_op
        self.supported_ops = {*supported_ops, table_op}
        self.region_filter = region_filter
        self.supported_dtypes = supported_dtypes
        self.min_region_size = min_region_size
        self._node_order: dict[Node, int] = {}
        self._supported_nodes: set[Node] = set()
        self._region_roots: dict[Node, Node | None] = {}
        self._last_table_constant: Node | None = None
        self._table_constant_names: set[str] = set()

    def _constant(self, node: Node) -> torch.Tensor | None:
        if node.op != "placeholder" or not is_param_node(self.exported_program, node):
            return None
        signature = self.exported_program.graph_signature
        buffer_target = signature.inputs_to_buffers.get(node.name)
        if buffer_target in signature.buffers_to_mutate.values():
            return None
        return get_param_tensor(self.exported_program, node)

    def _is_supported_node(self, node: Node) -> bool:
        if node.op != "call_function" or node.target not in self.supported_ops:
            return False
        value = node.meta.get("val")
        if (
            not isinstance(value, torch.Tensor)
            or value.dtype not in self.supported_dtypes
        ):
            return False
        if node.target == self.table_op:
            _, table = node.args
            data = self._constant(table)
            return (
                data is not None and data.dtype == torch.int8 and data.shape == (256,)
            )
        return all(
            data is None or data.numel() == 1
            for arg in node.all_input_nodes
            for data in (self._constant(arg),)
        )

    def _data_inputs(self, node: Node) -> list[Node]:
        return [arg for arg in node.all_input_nodes if self._constant(arg) is None]

    def _prepare_graph(self, nodes: list[Node]) -> None:
        self._node_order = {node: index for index, node in enumerate(nodes)}
        self._supported_nodes = {
            node for node in nodes if self._is_supported_node(node)
        }
        self._region_roots = {}
        for node in nodes:
            if node not in self._supported_nodes:
                continue
            roots = {
                self._region_roots.get(arg, arg) for arg in self._data_inputs(node)
            } - {None}
            # Multiple independent inputs make this node a region boundary.
            self._region_roots[node] = (
                node if len(roots) > 1 else next(iter(roots), None)
            )

    def _single_input_suffix(self, nodes: tuple[Node, ...]) -> FusionRegion | None:
        candidates = set(nodes)
        inputs = Counter(
            arg
            for node in nodes
            for arg in self._data_inputs(node)
            if arg not in candidates
        )
        # A multi-input prefix can still feed a single-input suffix.
        for start in range(len(nodes) - self.min_region_size + 1):
            if len(inputs) == 1:
                return FusionRegion(nodes[start:], next(iter(inputs)))
            node = nodes[start]
            candidates.remove(node)
            for arg in self._data_inputs(node):
                inputs[arg] -= 1
                if inputs[arg] == 0:
                    del inputs[arg]
            users = sum(user in candidates for user in node.users)
            if users:
                inputs[node] = users
        return None

    def _find_fusion_region(self, sink: Node) -> FusionRegion | None:
        if not self._node_order:
            self._prepare_graph(list(sink.graph.nodes))
        root = self._region_roots.get(sink)
        if root is sink:
            return None
        sink_order = self._node_order[sink]
        candidates: set[Node] = set()
        pending = [sink]
        while pending:
            node = pending.pop()
            if (
                node in candidates
                or node is root
                or node not in self._supported_nodes
                or (
                    node is not sink
                    and any(
                        user not in self._supported_nodes
                        or self._node_order.get(user, sink_order + 1) > sink_order
                        for user in node.users
                    )
                )
            ):
                continue
            candidates.add(node)
            pending.extend(self._data_inputs(node))

        # An interior result with an outside consumer is a boundary tensor.
        exposed = [
            node
            for node in candidates
            if node is not sink and any(user not in candidates for user in node.users)
        ]
        while exposed:
            node = exposed.pop()
            if node not in candidates:
                continue
            candidates.remove(node)
            exposed.extend(arg for arg in node.all_input_nodes if arg in candidates)

        if len(candidates) < self.min_region_size:
            return None
        region = self._single_input_suffix(
            tuple(sorted(candidates, key=self._node_order.__getitem__))
        )
        if region is None:
            return None
        input_value = region.input_node.meta.get("val")
        if (
            not isinstance(input_value, torch.Tensor)
            or input_value.dtype not in self.supported_dtypes
        ):
            return None
        if any(
            self._data_inputs(node) and node.meta["val"].shape != input_value.shape
            for node in region.nodes
        ):
            return None
        if self.region_filter is not None and not self.region_filter(region):
            return None
        return region

    def _build_lookup_table(self, region: FusionRegion) -> torch.Tensor:
        values = {region.input_node: torch.arange(-128, 128, dtype=torch.int8)}
        for node in region.nodes:
            for arg in node.all_input_nodes:
                constant = self._constant(arg)
                if constant is not None:
                    values[arg] = (
                        constant.reshape(()) if constant.numel() == 1 else constant
                    )
            args = map_arg(node.args, values.__getitem__)
            kwargs = map_arg(node.kwargs, values.__getitem__)
            if node.target == self.table_op:
                input_tensor, table = args
                values[node] = table[input_tensor.to(torch.int64) + 128]
            else:
                values[node] = node.target(*args, **kwargs)
        table = values[region.nodes[-1]]
        if table.dtype != torch.int8 or table.shape != (256,):
            raise ValueError(
                "Configured pointwise operators must produce 256 int8 codes"
            )
        return table

    def _insert_table_constant(self, region: FusionRegion, table: torch.Tensor) -> Node:
        sink = region.nodes[-1]
        graph = sink.graph
        base_name = f"b_{sink.name}_table_constant"
        name = base_name
        suffix = 1
        while name in self._table_constant_names:
            name = f"{base_name}_{suffix}"
            suffix += 1
        self._table_constant_names.add(name)
        insertion_point = (
            graph.inserting_after(self._last_table_constant)
            if self._last_table_constant is not None
            else graph.inserting_before(
                next(node for node in graph.nodes if node.op == "placeholder")
            )
        )
        with insertion_point:
            table_node = self._create_table_constant(sink, name, table)
        self._table_constant_names.add(table_node.name)
        self._last_table_constant = table_node
        return table_node

    def _create_table_constant(
        self, sink: Node, name: str, table: torch.Tensor
    ) -> Node:
        return create_constant_placeholder(
            self.exported_program,
            sink.graph,
            name,
            InputKind.BUFFER,
            table,
            persistent_buffer=True,
        )

    def _fuse_region(self, region: FusionRegion) -> None:
        table_node = self._insert_table_constant(
            region, self._build_lookup_table(region)
        )
        sink = region.nodes[-1]
        sink.target = self.table_op
        sink.args = (region.input_node, table_node)
        sink.kwargs = {}

    def call(self, graph_module: GraphModule) -> PassResult:
        graph = graph_module.graph
        modified = False
        nodes = list(graph.nodes)
        self._prepare_graph(nodes)
        self._last_table_constant = None
        self._table_constant_names = {node.name for node in nodes}
        self._table_constant_names.update(graph._graph_namespace._used_names)
        self._table_constant_names.update(self.exported_program.state_dict)
        self._table_constant_names.update(self.exported_program.constants)
        self._table_constant_names.update(
            spec.target
            for spec in (
                *self.exported_program.graph_signature.input_specs,
                *self.exported_program.graph_signature.output_specs,
            )
            if spec.target is not None
        )
        self._table_constant_names.update(
            node.meta["requested_name"]
            for node in nodes
            if node.op == "placeholder" and "requested_name" in node.meta
        )
        erased: set[Node] = set()
        for sink in reversed(nodes):
            if sink in erased or sink not in self._supported_nodes:
                continue
            region = self._find_fusion_region(sink)
            if region is None:
                continue
            old_constants = {
                arg
                for node in region.nodes
                for arg in node.all_input_nodes
                if self._constant(arg) is not None
            }
            self._fuse_region(region)
            for node in reversed(region.nodes[:-1]):
                graph.erase_node(node)
                erased.add(node)
            signature = self.exported_program.graph_signature
            protected = {
                spec.target
                for spec in signature.output_specs
                if spec.target is not None
            }
            for constant in old_constants:
                if not constant.users:
                    target = next(
                        spec.target
                        for spec in signature.input_specs
                        if spec.arg.name == constant.name
                    )
                    if target not in protected:
                        delete_constant_placeholder(self.exported_program, constant)
                        erased.add(constant)
            modified = True

        if modified:
            graph_module.recompile()
        return PassResult(graph_module, modified)


class QuantizedElementwiseToLUTPass(FuseElementwiseToLUTPass):
    """Evaluate affine-quantized regions in FP32, rounding only table outputs.

    Interior quantization still saturates to each declared real value range.
    A backend supplies the qparams decoder, supported dtype pairs, operator
    targets and table generation; this class has no backend dependencies.
    """

    def __init__(
        self,
        exported_program: ExportedProgram,
        table_op: Callable,
        table_targets: Collection[Callable],
        arithmetic_ops: Collection[Callable],
        *,
        quantize_op: Callable,
        dequantize_op: Callable,
        clamp_op: Callable,
        qparams_from_node: Callable[[Node], Any],
        supported_dtypes: Collection[torch.dtype],
        quantized_dtypes: Collection[tuple[torch.dtype, torch.dtype]],
    ) -> None:
        super().__init__(
            exported_program,
            table_op,
            {*table_targets, *arithmetic_ops, quantize_op, dequantize_op},
            supported_dtypes=supported_dtypes,
            min_region_size=1,
        )
        self.table_targets = set(table_targets)
        self.quantize_op = quantize_op
        self.dequantize_op = dequantize_op
        self.clamp_op = clamp_op
        self._qparams_from_node = qparams_from_node
        self.quantized_dtypes = quantized_dtypes

    def _is_supported_node(self, node: Node) -> bool:
        if node.target == self.table_op or not super()._is_supported_node(node):
            return False
        if node.target in (self.quantize_op, self.dequantize_op):
            if any(isinstance(arg, Node) for arg in node.args[1:]):
                return False
            if node.target == self.quantize_op:
                source = node.args[0]
                if not isinstance(source, Node):
                    return False
                if (
                    source.target == self.dequantize_op
                    and source.args[5] != node.args[5]
                ):
                    # Keep dtype-changing requantization outside the LUT domain.
                    return False
                return self._is_supported_node(source)
            return True
        inputs = node.meta.get("input_qparams", {})
        outputs = node.meta.get("output_qparams", {})
        if not inputs and not outputs:
            return node.meta["val"].is_floating_point()
        return (
            bool(inputs)
            and set(outputs) == {0}
            and all(
                not qparams.per_channel
                for qparams in (*inputs.values(), *outputs.values())
            )
            and all(
                index in inputs or self._constant(arg) is not None
                for index, arg in enumerate(node.args)
                if isinstance(arg, Node)
            )
        )

    def _region_input_qparams(self, region: FusionRegion) -> list[Any]:
        qparams = []
        for node in region.nodes:
            for index, arg in enumerate(node.args):
                if arg is not region.input_node:
                    continue
                if node.target == self.dequantize_op:
                    qparams.append(self._qparams_from_node(node))
                elif index in node.meta.get("input_qparams", {}):
                    qparams.append(node.meta["input_qparams"][index])
                else:
                    return []
        return qparams

    def _region_output_qparams(self, region: FusionRegion) -> dict[int, Any]:
        sink = region.nodes[-1]
        if sink.target == self.quantize_op:
            return {0: self._qparams_from_node(sink)}
        return sink.meta.get("output_qparams", {})

    def _find_fusion_region(self, sink: Node) -> FusionRegion | None:
        if sink.target != self.quantize_op and set(
            sink.meta.get("output_qparams", {})
        ) != {0}:
            return None
        region = super()._find_fusion_region(sink)
        if region is None or (
            len(region.nodes) == 1 and sink.target not in self.table_targets
        ):
            return None
        pointwise_ops = sum(
            node.target not in (self.quantize_op, self.dequantize_op)
            for node in region.nodes
        )
        if pointwise_ops == 0:
            return None
        if pointwise_ops == 1:
            table_index = next(
                (
                    index
                    for index, node in enumerate(region.nodes)
                    if node.target in self.table_targets
                ),
                None,
            )
            if table_index is not None:
                for index in range(table_index - 1, -1, -1):
                    if region.nodes[index].target == self.quantize_op:
                        # A lone TABLE already lowers the operator; keep its
                        # input requantization visible near singularities.
                        region = FusionRegion(
                            region.nodes[index + 1 :], region.nodes[index]
                        )
                        break
        qparams = self._region_input_qparams(region)
        if (
            not qparams
            or region.input_node.meta["val"].dtype != qparams[0].dtype
            or any(value != qparams[0] for value in qparams)
        ):
            return None
        outputs = self._region_output_qparams(region)
        if (
            not outputs
            or (qparams[0].dtype, outputs[0].dtype) not in self.quantized_dtypes
        ):
            return None
        return region

    def _evaluate_region(
        self, region: FusionRegion, value: torch.Tensor
    ) -> torch.Tensor:
        values = {region.input_node: value.to(torch.float32)}
        for node in region.nodes:
            args = []
            for index, arg in enumerate(node.args):
                if not isinstance(arg, Node):
                    args.append(arg)
                    continue
                constant = self._constant(arg)
                if constant is None:
                    args.append(values[arg])
                    continue
                tensor = constant.reshape(()).to(torch.float32)
                qparams = node.meta.get("input_qparams", {}).get(index)
                if node.target == self.dequantize_op:
                    qparams = self._qparams_from_node(node)
                args.append(
                    (tensor - qparams.get_zp_per_tensor())
                    * qparams.get_scale_per_tensor()
                    if qparams
                    else tensor
                )
            # Preserve saturation without rounding interior values to codes.
            values[node] = (
                cast(torch.Tensor, args[0])
                if node.target in (self.quantize_op, self.dequantize_op)
                else self._evaluate_node(
                    node, args, map_arg(node.kwargs, values.__getitem__)
                )
            )
            qparams = (
                self._qparams_from_node(node)
                if node.target in (self.quantize_op, self.dequantize_op)
                else node.meta.get("output_qparams", {}).get(0)
            )
            if qparams is not None and node is not region.nodes[-1]:
                scale = qparams.get_scale_per_tensor()
                zp = qparams.get_zp_per_tensor()
                values[node] = values[node].clamp(
                    (qparams.qmin - zp) * scale, (qparams.qmax - zp) * scale
                )
        return values[region.nodes[-1]]

    def _evaluate_node(self, node: Node, args: list, kwargs: dict) -> torch.Tensor:
        if node.target == self.clamp_op and node.meta.get("output_qparams"):
            # Clamp bounds are already expressed in output code space.
            qparams = node.meta["output_qparams"][0]
            for index in range(1, len(args)):
                if args[index] is not None:
                    args[index] = (
                        args[index] - qparams.get_zp_per_tensor()
                    ) * qparams.get_scale_per_tensor()
            kwargs = dict(kwargs)
            for key in ("min", "max"):
                if kwargs.get(key) is not None:
                    kwargs[key] = (
                        kwargs[key] - qparams.get_zp_per_tensor()
                    ) * qparams.get_scale_per_tensor()
        return cast(Callable, node.target)(*args, **kwargs)

    def _fuse_region(self, region: FusionRegion) -> None:
        sink = region.nodes[-1]
        input_qparams = {0: self._region_input_qparams(region)[0]}
        output_qparams = self._region_output_qparams(region)
        table, lshift = self.generate_table_values(
            lambda value: self._evaluate_region(region, value),
            input_qparams[0],
            output_qparams[0],
        )
        table_node = self._insert_table_constant(region, table)
        sink.target = self.table_op
        sink.args = (region.input_node, table_node)
        sink.kwargs = {}
        sink.meta["input_qparams"] = input_qparams
        sink.meta["output_qparams"] = output_qparams
        sink.meta["val"] = torch.empty_like(
            sink.meta["val"], dtype=output_qparams[0].dtype
        )
        if lshift != 0:
            self._rescale_table(region, sink, lshift)

    def _rescale_table(self, region: FusionRegion, sink: Node, lshift: int) -> None:
        raise ValueError("This backend does not support shifted table outputs")

    def generate_table_values(
        self, torch_op: Callable, in_quantargs: Any, out_quantargs: Any
    ) -> tuple[torch.Tensor, int]:
        raise NotImplementedError
