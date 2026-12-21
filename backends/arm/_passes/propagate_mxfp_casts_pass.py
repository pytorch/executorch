# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Set, Type

import torch
from executorch.backends.arm._passes.arm_pass import ArmPass
from executorch.backends.arm._passes.arm_pass_utils import create_node
from executorch.backends.arm.tosa.tosa_mx_tensor import TosaMxTensor, TosaMxType
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportPass, PassResult


class PropagateMXFPCastsPass(ArmPass):
    """Move activation conversion across operations that preserve whole blocks.

    Run after lowering to TOSA. Move a composite CAST before a reshape,
    transpose, slice, concat or nearest resize when the operation preserves
    complete blocks along the final axis and the shapes are static. The
    operation then rearranges or copies the existing payloads and scales.

    Stop at a shrinking slice or nearest resize when its input has a single
    user. For shared inputs, propagating further lets overlapping slices reuse
    one conversion. Floating-point users keep the original operations, and casts
    to different MXFP formats stay separate.

    """

    _passes_required_after: Set[Type[ExportPass]] = set()

    @staticmethod
    def _skip_inverse_transposes(node):
        transpose = exir_ops.backend.tosa.TRANSPOSE.default
        while node.target == transpose and node.args[0].target == transpose:
            inner = node.args[0]
            permutation = [inner.args[1][axis] for axis in node.args[1]]
            if permutation != list(range(len(permutation))):
                break
            node = inner.args[0]
        return node

    @staticmethod
    def _can_propagate(node, block_size: int):
        node = PropagateMXFPCastsPass._skip_inverse_transposes(node)
        tosa = exir_ops.backend.tosa
        if node.target not in {
            tosa.RESHAPE.default,
            tosa.TRANSPOSE.default,
            tosa.SLICE.default,
            tosa.CONCAT.default,
            tosa.RESIZE.default,
        }:
            return False
        value = node.meta.get("val")
        if value is None or isinstance(value, TosaMxTensor) or value.ndim < 1:
            return False
        if (
            any(type(d) is not int or d <= 0 for d in value.shape)
            or value.shape[-1] % block_size
        ):
            return False
        inputs = node.args[0] if node.target == tosa.CONCAT.default else [node.args[0]]
        for operand in inputs:
            operand_value = operand.meta.get("val")
            if operand_value is None or isinstance(operand_value, TosaMxTensor):
                return False
            if operand_value.dtype != value.dtype or operand_value.ndim < 1:
                return False
            if (
                any(type(d) is not int or d <= 0 for d in operand_value.shape)
                or operand_value.shape[-1] % block_size
            ):
                return False
        if (
            node.target in (tosa.SLICE.default, tosa.RESIZE.default)
            and len(inputs[0].users) == 1
            and value.numel() < inputs[0].meta["val"].numel()
        ):
            return False
        if node.target == tosa.TRANSPOSE.default:
            return node.args[1][-1] == value.ndim - 1
        if node.target == tosa.SLICE.default:
            start, size = [
                arg.meta["val"] if isinstance(arg, torch.fx.Node) else arg
                for arg in node.args[1:3]
            ]
            return (
                all(type(d) is int for d in (*start, *size))
                and start[-1] % block_size == 0
                and size[-1] % block_size == 0
            )
        if node.target == tosa.RESIZE.default:
            parameters = [
                arg.meta["val"] if isinstance(arg, torch.fx.Node) else arg
                for arg in node.args[1:4]
            ]
            return (
                node.kwargs.get("resize_mode") == "nearest"
                and value.ndim == 4
                and all(type(d) is int for values in parameters for d in values)
            )
        return True

    @staticmethod
    def _emit(graph, source, target, args, kwargs=None):
        kwargs = kwargs or {}
        node = create_node(graph, target, args=args, kwargs=kwargs, from_node=source)
        node.meta["val"] = target(
            *torch.fx.map_arg(args, lambda n: n.meta["val"]), **kwargs
        )
        return node

    def call(self, graph_module):
        graph = graph_module.graph
        cache = {}
        changed = False

        def convert(source, tensor_type, anchor):
            source = self._skip_inverse_transposes(source)
            key = (source, tensor_type)
            if key in cache:
                return cache[key]
            if self._can_propagate(source, tensor_type.block_size.value):
                args = list(source.args)
                if source.target == exir_ops.backend.tosa.CONCAT.default:
                    args[0] = [convert(n, tensor_type, anchor) for n in args[0]]
                else:
                    args[0] = convert(args[0], tensor_type, anchor)
                value = self._emit(
                    graph,
                    source,
                    source.target,
                    tuple(args),
                    dict(source.kwargs),
                )
            else:
                value = self._emit(
                    graph,
                    anchor,
                    exir_ops.backend.tosa.CAST.default,
                    (source,),
                    {"mx_format": tensor_type.type_id},
                )
            cache[key] = value
            return value

        for node in list(graph.nodes):
            if (
                node.target != exir_ops.backend.tosa.CAST.default
                or not node.kwargs.get("mx_format")
            ):
                continue
            tensor_type = TosaMxType.from_id(node.kwargs["mx_format"])
            if not self._can_propagate(node.args[0], tensor_type.block_size.value):
                continue
            with graph.inserting_before(node):
                value = convert(node.args[0], tensor_type, node)
            node.replace_all_uses_with(value)
            graph.erase_node(node)
            changed = True
        if changed:
            graph.eliminate_dead_code()
            graph_module.recompile()
            graph.lint()
        return PassResult(graph_module, changed)
