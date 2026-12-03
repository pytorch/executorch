# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
import operator
from typing import List, Optional

import torch
from executorch.backends.xnnpack._passes.decompose_batch_norm import DecomposeBatchNorm
from executorch.backends.xnnpack._passes.fuse_batch_norm import FuseBatchNormPass
from executorch.backends.xnnpack.partition.config.xnnpack_config import (
    ConfigPrecisionType,
    XNNPartitionerConfig,
)
from executorch.backends.xnnpack.utils.quant_utils import is_dequant
from executorch.backends.xnnpack.utils.utils import is_param_node
from executorch.exir.backend.utils import WhyNoPartition
from executorch.exir.dialects._ops import ops as exir_ops
from torch.export import ExportedProgram

logger = logging.getLogger(__name__)
why = WhyNoPartition(logger=logger)


class BatchNormConfig(XNNPartitionerConfig):
    target_name = "_native_batch_norm_legit_no_training.default"

    def check_constraints(self, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        if not self.check_common_constraints(node, ep):
            return False

        bn = node
        input_node = node.all_input_nodes[0]

        can_decompose = DecomposeBatchNorm.can_decompose_batch_norm(node, ep, why)
        can_fuse = FuseBatchNormPass.can_fuse(input_node, bn, ep)

        if not can_fuse and not can_decompose:
            why(node, f"BatchNorm cannot be decomposed or fused with {input_node}")
            return False

        # Unless it fuses into a linear, a BatchNorm becomes a depthwise convolution
        # or folds into a convolution, and the pinned XNNPACK defines neither in bf16.
        if input_node.meta["val"].dtype == torch.bfloat16 and not (
            can_fuse and input_node.target == exir_ops.edge.aten.linear.default
        ):
            why(
                node,
                "XNNPACK supports a bf16 BatchNorm only when it fuses into a linear",
            )
            return False

        return True

    def get_node_and_deps(
        self, node: torch.fx.Node, ep: ExportedProgram
    ) -> List[torch.fx.Node]:
        deps = [node]

        # weight, bias, running_mean, running_var
        deps.extend(node.all_input_nodes[1:5])

        # All the users of batchnorm node must be getitem ops. batchnorm
        # returns a 3-element tuple. Each user must only access the first
        # element of the tuple.
        if [
            (user.target == operator.getitem and user.args[1] == 0)
            for user in node.users
        ].count(False):
            return []

        deps.extend(list(node.users.keys()))
        return deps

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]


class MaxDimConfig(XNNPartitionerConfig):
    target_name = "max.dim"

    def check_constraints(self, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        # We support max_dim as long as we don't return indices
        supported_dtypes = {torch.float32, torch.float16, torch.int8, torch.qint8}
        node_val = node.meta.get("val")
        output_0 = node_val[0]

        input_node = node.all_input_nodes[0]
        if len(input_node.meta.get("val").shape) != 4:
            why(node, f"Unsupported input rank {input_node.meta.get('val').shape}")
            return False
        # Don't check indicies dtype
        if output_0.dtype not in supported_dtypes:
            why(node, f"Unsupported output dtype {output_0.dtype}")
            return False

        max_input = node.all_input_nodes[0]
        if max_input.meta.get("val").dtype not in supported_dtypes:
            why(node, f"Unsupported input dtype {max_input.meta.get('val').dtype}")
            return False

        # Make sure that all users are getitems of the first output
        for user in node.users:
            if not (user.target == operator.getitem and user.args[1] == 0):
                why(node, "Unsupported user of max.dim")
                return False

        return True

    def get_node_and_deps(
        self, node: torch.fx.Node, ep: ExportedProgram
    ) -> List[torch.fx.Node]:
        getitems = list(node.users)

        return [node] + getitems

    def get_original_aten(self) -> Optional[torch._ops.OpOverload]:
        return None

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]


class SplitWithSizesCopyConfig(XNNPartitionerConfig):
    target_name = "split_with_sizes_copy.default"
    supports_bf16 = False

    def check_constraints(self, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        if not self.check_common_constraints(node, ep):
            return False

        input_node = node.all_input_nodes[0]
        if is_dequant(input_node):
            why(node, "Quantized split_with_sizes_copy is not supported")
            return False

        for dim in input_node.meta["val"].shape:
            if not isinstance(dim, int) or dim == 0:
                why(node, "split_with_sizes_copy needs a static, non-empty input")
                return False

        split_sizes = node.args[1]
        if any(not isinstance(size, int) or size == 0 for size in split_sizes):
            why(node, "split_with_sizes_copy needs static, non-zero split sizes")
            return False

        for user in node.users:
            if user.target != operator.getitem:
                why(node, f"Unsupported user of split_with_sizes_copy: {user.target}")
                return False

        return True

    def get_node_and_deps(
        self, node: torch.fx.Node, ep: ExportedProgram
    ) -> List[torch.fx.Node]:
        return [node] + list(node.users)

    def get_original_aten(self) -> Optional[torch._ops.OpOverload]:
        return None

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]


class PreluConfig(XNNPartitionerConfig):
    target_name = "prelu.default"

    def check_constraints(self, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        if not self.check_common_constraints(node, ep):
            return False

        weight = node.all_input_nodes[1]
        is_param = is_param_node(ep, weight)
        if not is_param:
            why(node, "Prelu weight must be a parameter")
            return False
        return True

    def get_original_aten(self) -> Optional[torch._ops.OpOverload]:
        return torch.ops.aten.prelu.default

    def get_node_and_deps(
        self, node: torch.fx.Node, ep: ExportedProgram
    ) -> List[torch.fx.Node]:
        weight = node.all_input_nodes[1]

        return [node, weight]

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32]
