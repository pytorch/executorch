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
from executorch.backends.xnnpack.partition.config.generic_node_configs import (
    _q_dq_params_match,
)
from executorch.backends.xnnpack.partition.config.xnnpack_config import (
    ConfigPrecisionType,
    XNNPartitionerConfig,
)
from executorch.backends.xnnpack.utils.quant_utils import is_dequant, is_quant
from executorch.backends.xnnpack.utils.utils import is_param_node
from executorch.exir.backend.canonical_partitioners.config_partitioner import (
    format_target_name,
)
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

        # Only linear fusion is enabled for bf16 BatchNorm. Conv folding and
        # standalone decomposition into a depthwise conv are tracked in #25857.
        if input_node.meta["val"].dtype == torch.bfloat16 and not (
            can_fuse and input_node.target == exir_ops.edge.aten.linear.default
        ):
            why(
                node,
                "The partitioner only delegates bf16 BatchNorm fused into linear",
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
        # max.dim is lowered to a 2D max pool over H or W.
        keepdim = len(node.args) > 2 and node.args[2]
        if node.args[1] not in (2, 3) or not keepdim:
            why(node, "Only dim 2 and dim 3 with keepdim=True are supported")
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


def _is_per_tensor(node: torch.fx.Node, target_name: str) -> bool:
    return (is_quant(node) or is_dequant(node)) and format_target_name(
        node.target.__name__  # pyre-ignore
    ) == target_name


class SplitWithSizesCopyConfig(XNNPartitionerConfig):
    target_name = "split_with_sizes_copy.default"

    def check_constraints(self, node: torch.fx.Node, ep: ExportedProgram) -> bool:
        if not self.check_common_constraints(node, ep):
            return False

        input_node = node.all_input_nodes[0]
        if any(not isinstance(dim, int) for dim in input_node.meta["val"].shape):
            why(node, "split_with_sizes_copy needs a static input shape")
            return False

        split_sizes = node.args[1]
        if any(not isinstance(size, int) or size == 0 for size in split_sizes):
            why(node, "split_with_sizes_copy needs static, non-zero split sizes")
            return False

        return True

    def _get_quant_nodes(
        self, node: torch.fx.Node, ep: ExportedProgram
    ) -> Optional[List[torch.fx.Node]]:
        if ConfigPrecisionType.STATIC_QUANT not in self.enabled_precision_types:
            return None

        dequant_node = node.all_input_nodes[0]
        if not _is_per_tensor(dequant_node, "dequantize_per_tensor.default"):
            return None

        quant_nodes = []
        for getitem in node.users:
            users = list(getitem.users)
            if (
                len(users) != 1
                or not _is_per_tensor(users[0], "quantize_per_tensor.default")
                or not _q_dq_params_match(dequant_node, users[0], ep)
            ):
                return None
            quant_nodes.append(users[0])
        return quant_nodes

    def get_node_and_deps(
        self, node: torch.fx.Node, ep: ExportedProgram
    ) -> List[torch.fx.Node]:
        deps = [node] + list(node.users)
        quant_nodes = self._get_quant_nodes(node, ep)
        if quant_nodes is not None:
            deps += [node.all_input_nodes[0]] + quant_nodes
        return deps

    def get_original_aten(self) -> Optional[torch._ops.OpOverload]:
        return None

    def supported_precision_types(self) -> List[ConfigPrecisionType]:
        return [ConfigPrecisionType.FP32, ConfigPrecisionType.STATIC_QUANT]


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
