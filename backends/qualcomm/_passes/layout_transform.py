# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
import _operator
from typing import List, Tuple

import torch

from executorch.backends.qualcomm._passes.utils import get_runtime_inputs
from executorch.backends.qualcomm.builders.utils import (
    is_mutable_buffer_output,
    is_static_parameter,
)
from executorch.backends.qualcomm.utils.constants import (
    QCOM_AXIS_ORDER,
    QCOM_INSERTED_PERMUTE,
    QCOM_LAYOUT_CHANGE,
    QCOM_QUANT_ATTRS,
)
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import (
    ExportedProgramPassBase,
    ExportedProgramPassResult,
    ExportPass,
)
from executorch.exir.program._program import _update_exported_program_graph_module
from executorch.exir.sym_util import eval_shape


class LayoutTransform(ExportedProgramPassBase):
    """
    QNN delegate requires channel last layout format, this pass aims to
    help generate the correct transformation by inserting fewest amount of
    'permute' operators in the graph.
    Please notice that permute op is inserted during qnn_preprocess.

    Operations are divided into 3 categories: sensitive_layout, agnostic_layout, and pytorch_layout.
    sensitive_layout: These ops must be lowered to QNN in NHWC format. A permute(NCHW->NHWC) op will be inserted in front of the sensitive_layout op.
    agnostic_layout: These ops are agnostic to layout format, which means it can be passed to QNN in either NCHW or NHWC format.
    pytorch_layout: These ops must be lowered to QNN in NCHW format. A permute(NHWC->NCHW) op will be inserted in front of the pytorch_layout op.
    Some ops change their category with their arguments, see is_layout_sensitive and is_layout_agnostic.

    For optimization purposes, permute is only inserted when it is necessary to switch between sensitive_layout and pytorch_layout.
    For example, a model consists of three kinds of operations: conv(sensitive_layout), relu(agnostic_layout), and unsqueeze(pytorch_layout)
    If a graph originally looks like : in -> conv -> relu -> conv -> relu -> unsqueeze -> out
    After layout_transform pass: in -> permute(NCHW->NHWC) -> conv -> relu -> conv -> relu -> permute(NHWC->NCHW) -> unsqueeze -> out
    The reason for inserting the 1st permute is because conv is layout sensitive. Since relu is agnostic to layout, it doesn't matter what format is used.
    This format works fine until unsqueeze is encountered, which is a pytorch_format operation, so a 2nd permute is necessary to convert it back to pytorch format.
    """

    layout_sensitive_ops = {
        exir_ops.edge.aten.adaptive_avg_pool2d.default,
        exir_ops.edge.aten._adaptive_avg_pool3d.default,
        exir_ops.edge.aten.adaptive_max_pool2d.default,
        exir_ops.edge.aten.avg_pool2d.default,
        exir_ops.edge.aten.avg_pool3d.default,
        exir_ops.edge.aten.convolution.default,
        exir_ops.edge.aten.convolution_backward.default,
        exir_ops.edge.aten.grid_sampler_2d.default,
        exir_ops.edge.aten.grid_sampler_3d.default,
        exir_ops.edge.aten.instance_norm.default,
        exir_ops.edge.aten.max_pool2d_with_indices.default,
        exir_ops.edge.aten._native_batch_norm_legit_no_training.default,
        exir_ops.edge.aten._native_batch_norm_legit.no_stats,
        exir_ops.edge.aten.native_group_norm.default,
        exir_ops.edge.aten.pixel_shuffle.default,
        exir_ops.edge.aten.pixel_unshuffle.default,
        exir_ops.edge.qnn_custom.space_to_depth.default,
        exir_ops.edge.aten.upsample_bicubic2d.default,
        exir_ops.edge.aten.upsample_bicubic2d.vec,
        exir_ops.edge.aten.upsample_bilinear2d.default,
        exir_ops.edge.aten.upsample_bilinear2d.vec,
        exir_ops.edge.aten.upsample_nearest2d.default,
        exir_ops.edge.aten.upsample_nearest2d.vec,
    }

    conv_weight_index = {
        exir_ops.edge.aten.convolution.default: 1,
        exir_ops.edge.aten.convolution_backward.default: 2,
    }

    layout_agnostic_ops = {
        exir_ops.edge.aten.abs.default,
        exir_ops.edge.aten.add.Tensor,
        exir_ops.edge.aten.amax.default,
        exir_ops.edge.aten.amin.default,
        exir_ops.edge.aten.asin.default,
        exir_ops.edge.aten.atan.default,
        exir_ops.edge.aten.bitwise_or.Tensor,
        exir_ops.edge.aten.bitwise_xor.Tensor,
        exir_ops.edge.aten.bitwise_and.Tensor,
        exir_ops.edge.aten.cat.default,
        exir_ops.edge.aten.ceil.default,
        exir_ops.edge.aten.clamp.default,
        exir_ops.edge.aten.constant_pad_nd.default,
        exir_ops.edge.aten.cumsum.default,
        exir_ops.edge.aten.div.Tensor,
        exir_ops.edge.aten.div.Tensor_mode,
        exir_ops.edge.aten.elu.default,
        exir_ops.edge.aten.eq.Tensor,
        exir_ops.edge.aten.exp.default,
        exir_ops.edge.aten.flip.default,
        exir_ops.edge.aten.floor.default,
        exir_ops.edge.aten.floor_divide.default,
        exir_ops.edge.aten.full.default,
        exir_ops.edge.aten.full_like.default,
        exir_ops.edge.aten.ge.Tensor,
        exir_ops.edge.aten.gelu.default,
        exir_ops.edge.aten.gt.Tensor,
        exir_ops.edge.aten.hardswish.default,
        exir_ops.edge.aten.hardsigmoid.default,
        exir_ops.edge.aten.hardtanh.default,
        exir_ops.edge.aten.le.Tensor,
        exir_ops.edge.aten.linear.default,
        exir_ops.edge.aten.log.default,
        exir_ops.edge.aten.logical_and.default,
        exir_ops.edge.aten.logical_not.default,
        exir_ops.edge.aten.lt.Scalar,
        exir_ops.edge.aten.lt.Tensor,
        exir_ops.edge.aten.max.dim,
        exir_ops.edge.aten.maximum.default,
        exir_ops.edge.aten.mean.dim,
        exir_ops.edge.aten.min.dim,
        exir_ops.edge.aten.minimum.default,
        exir_ops.edge.aten.mul.Tensor,
        exir_ops.edge.aten.ne.Scalar,
        exir_ops.edge.aten.ne.Tensor,
        exir_ops.edge.aten.neg.default,
        exir_ops.edge.aten.pow.Tensor_Scalar,
        exir_ops.edge.aten.prelu.default,
        exir_ops.edge.aten.rand.default,
        exir_ops.edge.aten.randn.default,
        exir_ops.edge.aten.reflection_pad1d.default,
        exir_ops.edge.aten.reflection_pad2d.default,
        exir_ops.edge.aten.repeat.default,
        exir_ops.edge.aten.relu.default,
        exir_ops.edge.aten.round.default,
        exir_ops.edge.aten.scatter.src,
        exir_ops.edge.aten.scatter.value,
        exir_ops.edge.aten.scatter_add.default,
        exir_ops.edge.aten.scatter_reduce.two,
        exir_ops.edge.aten.sigmoid.default,
        exir_ops.edge.aten.sign.default,
        exir_ops.edge.aten.slice_copy.Tensor,
        exir_ops.edge.aten.sort.default,
        exir_ops.edge.aten.split_with_sizes.default,
        exir_ops.edge.aten.split_with_sizes_copy.default,
        exir_ops.edge.aten.sqrt.default,
        exir_ops.edge.aten.sub.Tensor,
        exir_ops.edge.aten.sum.dim_IntList,
        exir_ops.edge.aten.topk.default,
        exir_ops.edge.aten._to_copy.default,
        exir_ops.edge.aten.where.self,
        torch.ops.aten.scalar_tensor.default,
    }

    layout_type = {
        1: ("N", "N"),
        2: ("NC", "NC"),
        3: ("NCW", "NWC"),
        4: ("NCHW", "NHWC"),
        5: ("NCDHW", "NDHWC"),
    }

    @classmethod
    def get_axis_order(cls, size: List[int], reverse=False) -> Tuple[int]:
        old_layout, new_layout = cls.layout_type[len(size)]
        if reverse:
            old_layout, new_layout = new_layout, old_layout
        return tuple(old_layout.find(x) for x in new_layout)

    def __init__(self, insert_permute=False):
        super().__init__()
        self.insert_permute = insert_permute
        self.transformed_tag = QCOM_AXIS_ORDER
        self.runtime_nodes = set()
        self.keep_channels_last = False

    def mark_as_transformed(self, node: torch.fx.Node) -> None:
        if isinstance(node.meta["val"], (tuple, list)):
            for getitem_node in node.users:
                if getitem_node.target.__name__ != "getitem":
                    raise AssertionError(
                        f"Expected tuple-output node {node.name} ({node.target}) to have a "
                        f"getitem user, got {getitem_node.target.__name__}"
                    )
                tensor = node.meta["val"][getitem_node.args[1]]
                if tensor is not None:
                    node.meta[self.transformed_tag] = self.get_axis_order(
                        eval_shape(tensor.shape)
                    )
                    return
        else:
            node.meta[self.transformed_tag] = self.get_axis_order(
                eval_shape(node.meta["val"].shape)
            )

    def is_transformed_node(self, node: torch.fx.Node) -> bool:
        return self.transformed_tag in node.meta

    def is_channels_last(self, node: torch.fx.Node) -> bool:
        val = node.meta["val"]
        return val.dim_order() != tuple(range(val.dim()))

    def is_layout_sensitive(self, node: torch.fx.Node) -> bool:
        if node.target in {
            exir_ops.edge.aten._softmax.default,
            exir_ops.edge.aten._log_softmax.default,
        }:
            # QNN only supports the last axis, and channel-last makes dim 1 the last.
            return node.args[1] not in (-1, node.meta["val"].dim() - 1)
        if node.target == exir_ops.edge.aten.prelu.default:
            # QNN applies a weight per channel to the last axis.
            per_channel = node.args[1].meta["val"].numel() > 1
            return per_channel and node.meta["val"].dim() in (3, 4, 5)
        weight_index = self.conv_weight_index.get(node.target)
        if weight_index and node.args[weight_index] in self.runtime_nodes:
            # A convolution runs on the CPU when its weight depends on an input or a state.
            return False
        return node.target in self.layout_sensitive_ops

    def is_layout_agnostic(self, node: torch.fx.Node) -> bool:
        if node.target is _operator.getitem:
            # A getitem has the layout of the op it reads, e.g. a layer norm stays NCHW.
            source = node.args[0]
            return self.is_layout_sensitive(source) or self.is_layout_agnostic(source)
        if (
            node.target == exir_ops.edge.aten._to_copy.default
            and node.meta["val"].dtype == torch.int64
            and all(user.op == "output" for user in node.users)
            and not (self.keep_channels_last and self.is_channels_last(node))
        ):
            # FuseConsecutiveCast keeps int64 only for a cast that the output reads, so
            # the permute has to come before the cast.
            return False
        if node.target not in self.layout_agnostic_ops:
            return False
        # An op that changes the number of dims, or broadcasts a tensor with fewer dims,
        # needs the PyTorch layout, unless that tensor has 1 element and at most 1 dim.
        val = node.meta["val"]
        num_dims = (val[0] if isinstance(val, (tuple, list)) else val).dim()
        inputs = [arg.meta["val"] for arg in node.all_input_nodes]
        return all(
            x.dim() == num_dims or (x.dim() < 2 and x.numel() == 1) for x in inputs
        )

    def is_edge_condition(self, node, exported_program: torch.export.ExportedProgram):
        if not isinstance(node, torch.fx.Node):
            return True

        if any(
            [
                self.is_transformed_node(node),
                node.op == "get_attr",
                (
                    node.target == exir_ops.edge.aten.permute_copy.default
                    and node.meta.get(QCOM_INSERTED_PERMUTE, False)
                ),
                (
                    node.op != "output"
                    and not isinstance(node.meta["val"], (tuple, list))
                    and len(node.meta["val"].shape) == 0
                ),
                # A mutable buffer keeps the PyTorch layout between runs, so a read of it
                # needs a permute.
                is_static_parameter(node, exported_program),
            ]
        ):
            return True

        return False

    def insert_node(self, graph_module, node, revert_layout: bool) -> None:
        tensor = node.meta["val"]
        # Both layouts are the same with 1 or 2 dims, and a bias that is a state has to
        # stay a direct input of its convolution.
        if not self.insert_permute or tensor.dim() < 3:
            return

        permute_input = node
        users = node.users.copy()

        with graph_module.graph.inserting_after(permute_input):
            permute = self.create_call_function_node(
                graph_module,
                exir_ops.edge.aten.permute_copy.default,
                (
                    permute_input,
                    self.get_axis_order(eval_shape(tensor.shape), revert_layout),
                ),
            )
            permute.meta["val"] = tensor
            permute.meta[QCOM_QUANT_ATTRS] = permute_input.meta.get(QCOM_QUANT_ATTRS)
            # we need this to check the annotation boundary
            permute.meta[QCOM_INSERTED_PERMUTE] = True

            # this is the case when residual connection happened:
            # e.g. consider following graph
            # x --> permute --> layer_norm --> permute --> conv2d --> add
            #               └-------------------------------------┙
            # we should have premute node to be correctly inserted as:
            # x --> permute --> layer_norm --> permute --> qnn_permute --> conv2d --> add
            #               └--------------------------------------> qnn_premute -┙
            # i.e. insert permute by condition between user and current node
            #      if there are multiple users included
            is_node_transformed = self.is_transformed_node(node)
            for user in users:
                is_user_transformed = (
                    self.is_transformed_node(user) or QCOM_LAYOUT_CHANGE in user.meta
                )
                # insert permute only in exclusive condition
                if is_node_transformed != is_user_transformed:
                    user.replace_input_with(permute_input, permute)

    def create_call_function_node(
        self,
        graph_module: torch.fx.GraphModule,
        target: torch.fx.node.Target,
        args: Tuple[torch.fx.node.Argument, ...],
    ):
        return graph_module.graph.create_node(
            "call_function",
            target=target,
            args=args,
        )

    def traverse(
        self, node: torch.fx.Node, exported_program: torch.export.ExportedProgram
    ) -> None:
        for index, arg in enumerate(node.args):
            if (
                node.target == exir_ops.edge.aten.convolution_backward.default
                and index == 1
            ):
                continue
            if isinstance(arg, list):
                for arg_node in arg:
                    self.annotate_layout(
                        arg_node, exported_program, revert_layout=False
                    )
            else:
                self.annotate_layout(arg, exported_program, revert_layout=False)

        node_users = set(node.users.keys())
        for user in node_users:
            self.annotate_layout(user, exported_program, revert_layout=True)

    def annotate_sensitive_nodes(
        self,
        sensitive_nodes: List[torch.fx.Node],
        exported_program: torch.export.ExportedProgram,
    ) -> None:
        graph_module = exported_program.graph_module
        for node in sensitive_nodes:
            if self.is_transformed_node(node):
                continue
            if node.target != exir_ops.edge.aten.prelu.default:
                self.mark_as_transformed(node)
                self.traverse(node, exported_program)
            elif not self.is_channels_last(node):
                # Only its weight needs channel-last, so the ops next to it do not change.
                # Known gap: on a channels_last input, it is right only if width == channels.
                self.mark_as_transformed(node)
                if not self.is_edge_condition(node.args[0], exported_program):
                    self.insert_node(graph_module, node.args[0], revert_layout=False)
                self.insert_node(graph_module, node, revert_layout=True)

    def annotate_layout(
        self,
        node: torch.fx.Node,
        exported_program: torch.export.ExportedProgram,
        revert_layout,
    ) -> None:
        graph_module = exported_program.graph_module
        if self.is_edge_condition(node, exported_program):
            return
        elif self.is_layout_agnostic(node) or self.is_layout_sensitive(node):
            self.mark_as_transformed(node)
            self.traverse(node, exported_program)
        elif not revert_layout:
            self.insert_node(graph_module, node, revert_layout=revert_layout)
        else:
            # A repeated input gets one permute, a second one would go in front of it.
            for arg in node.all_input_nodes:
                if self.is_transformed_node(arg):
                    self.insert_node(graph_module, arg, revert_layout=revert_layout)

    def call(
        self, exported_program: torch.export.ExportedProgram
    ) -> ExportedProgramPassResult:
        graph_module = exported_program.graph_module
        graph = graph_module.graph
        output = graph.output_node()
        # A channels-last output in a tuple is read in its dim order, if it reads the
        # permute directly. In a list it stays NCHW. The outputs are in a tuple if exir
        # moved a state to the front, and in a program that is lowered as a whole.
        self.keep_channels_last = isinstance(output.args[0], tuple)
        # ConstantFolding runs later. It makes a weight static, unless the weight
        # depends on an input or a state.
        runtime_inputs = get_runtime_inputs(exported_program)
        self.runtime_nodes = set()
        for node in graph.nodes:
            if node.name in runtime_inputs or not self.runtime_nodes.isdisjoint(
                node.all_input_nodes
            ):
                self.runtime_nodes.add(node)

        sensitive_nodes = [
            node for node in graph.nodes if self.is_layout_sensitive(node)
        ]
        # The layout of the op that a PReLU reads has to be final, so PReLUs come last.
        prelu = exir_ops.edge.aten.prelu.default
        sensitive_nodes.sort(key=lambda node: node.target == prelu)

        # perform first run traversal for identifying nodes subjected to layout changes
        if self.insert_permute:
            self.insert_permute, self.transformed_tag = False, QCOM_LAYOUT_CHANGE
            self.annotate_sensitive_nodes(sensitive_nodes, exported_program)
            self.insert_permute, self.transformed_tag = True, QCOM_AXIS_ORDER

            for node in graph.nodes:
                if hasattr(node, "meta"):
                    # Pop QCOM_AXIS_ORDER written by the to-edge LayoutTransform pass.
                    # Without this, annotate_sensitive_nodes would see is_transformed_node=True
                    # for every sensitive node (deepcopy carries the tag from to-edge) and
                    # skip them entirely, so no permute nodes would ever be inserted.
                    node.meta.pop(QCOM_AXIS_ORDER, "")

        self.annotate_sensitive_nodes(sensitive_nodes, exported_program)

        if self.insert_permute and self.keep_channels_last:
            for node in output.all_input_nodes:
                if (
                    node.meta.get(QCOM_INSERTED_PERMUTE)
                    and self.is_channels_last(node)
                    and not is_mutable_buffer_output(node, exported_program)
                ):
                    output.replace_input_with(node, node.args[0])
            graph.eliminate_dead_code()

        graph_module.recompile()
        if not self.insert_permute:
            exported_program = _update_exported_program_graph_module(
                exported_program, ExportPass()(graph_module).graph_module
            )
        return ExportedProgramPassResult(exported_program, True)
