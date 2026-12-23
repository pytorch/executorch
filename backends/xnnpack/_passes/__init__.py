# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-unsafe

from typing import List, Optional, Type

import torch

from executorch.backends.transforms.remove_clone_ops import RemoveCloneOpsTransform
from executorch.backends.transforms.remove_getitem_op import RemoveGetItemPass
from executorch.backends.xnnpack._passes.channels_last_tagged_reshape_pass import (
    ChannelsLastTaggedReshapePass,
)
from executorch.backends.xnnpack._passes.conv1d_unsqueeze_pass import (
    Conv1dUnsqueezePass,
)
from executorch.backends.xnnpack._passes.convert_conv3d_to_linear import (
    ConvertConv3dToLinearPass,
)
from executorch.backends.xnnpack._passes.convert_to_linear import ConvertToLinearPass
from executorch.backends.xnnpack._passes.convert_to_sdpa import ConvertToSDPAPass
from executorch.backends.xnnpack._passes.convert_to_upsample_bilinear2d import (
    ConvertToUpsampleBilinear2d,
)
from executorch.backends.xnnpack._passes.decompose_batch_norm import DecomposeBatchNorm
from executorch.backends.xnnpack._passes.decompose_cat import DecomposeConcatenate
from executorch.backends.xnnpack._passes.decompose_conv_transpose import (
    DecomposeConvTransposePass,
)
from executorch.backends.xnnpack._passes.decompose_depthwise_conv_transpose import (
    DecomposeDepthwiseConvTransposePass,
)
from executorch.backends.xnnpack._passes.decompose_mish import DecomposeMishPass
from executorch.backends.xnnpack._passes.fold_computed_params import (
    FoldComputedParamsPass,
)
from executorch.backends.xnnpack._passes.fuse_activation_pass import FuseActivationPass
from executorch.backends.xnnpack._passes.fuse_batch_norm import FuseBatchNormPass
from executorch.backends.xnnpack._passes.fuse_pad_into_conv_pass import (
    FusePadIntoConvPass,
)
from executorch.backends.xnnpack._passes.insert_pad_qdq import InsertPadQDQPass
from executorch.backends.xnnpack._passes.pool2d_unsqueeze_pass import (
    Pool2dUnsqueezePass,
)
from executorch.backends.xnnpack._passes.propagate_custom_meta_pass import (
    PropagateCustomMetaPass,
)
from executorch.backends.xnnpack._passes.remove_redundant_copy_pass import (
    RemoveRedundantCopyPass,
)
from executorch.backends.xnnpack._passes.rewrite_fp16_silu import RewriteFp16SiluPass
from executorch.backends.xnnpack._passes.xnnpack_pass import XNNPACKPass
from executorch.backends.xnnpack.utils.utils import is_identity_to_copy
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportPass, PassResult
from executorch.exir.passes.const_prop_pass import ConstPropPass
from executorch.exir.passes.memory_format_ops_pass import DimOrderOpsRevertPass
from executorch.exir.program._program import _transform
from torch._export.pass_base import PassType
from torch.export import ExportedProgram


class ConvertIdentityToCopyToClonePass(ExportPass):
    def call(self, graph_module: torch.fx.GraphModule) -> PassResult:
        modified = False
        for node in graph_module.graph.nodes:
            if is_identity_to_copy(node):
                node.target = exir_ops.edge.aten.clone.default
                node.kwargs = {}
                modified = True
        if modified:
            graph_module.recompile()
        return PassResult(graph_module, modified)


class XNNPACKRemoveCloneOpsTransform(RemoveCloneOpsTransform):
    def __init__(self):
        super().__init__(preserve_input_output_copies=True)


class XNNPACKPassManager:
    def __init__(
        self,
        exported_program: ExportedProgram,
        passes: Optional[List[Type[PassType]]] = None,
    ) -> None:
        """
        A helper class to run multiple XNNPACK passes on a program
        If passes list is empty, all passes in XNNPACK will be run.
        Else only run passes in the list will be run.
        """
        self._exported_program = exported_program

        if not passes:
            # All the XNNPACK passes
            self.passes = [
                FoldComputedParamsPass,
                RewriteFp16SiluPass,
                DecomposeMishPass,
                ConvertIdentityToCopyToClonePass,
                XNNPACKRemoveCloneOpsTransform,
                # TODO - remove this pass once we have a better support for dim_order ops lowering
                DimOrderOpsRevertPass,
                ConvertToUpsampleBilinear2d,
                ConvertToLinearPass,
                ConvertConv3dToLinearPass,
                PropagateCustomMetaPass,
                ConvertToSDPAPass,
                ConstPropPass,
                FuseBatchNormPass,
                DecomposeBatchNorm,
                DecomposeDepthwiseConvTransposePass,
                DecomposeConvTransposePass,
                FuseActivationPass,
                DecomposeConcatenate,
                RemoveGetItemPass,
                InsertPadQDQPass,
                Conv1dUnsqueezePass,
                Pool2dUnsqueezePass,
                ChannelsLastTaggedReshapePass,
                RemoveRedundantCopyPass,
                FusePadIntoConvPass,
            ]
        else:
            self.passes = passes

    @property
    def exported_program(self) -> ExportedProgram:
        return self._exported_program

    def transform(self) -> ExportedProgram:
        """
        Returns a transformed ExportedProgram
        """
        ep = self.exported_program
        for pass_ in self.passes:
            if issubclass(pass_, XNNPACKPass):
                transform_pass = pass_(ep)
            elif issubclass(pass_, ExportPass):
                transform_pass = pass_()
            else:
                raise RuntimeError(
                    f"Expecting ExportPass or ExportPass(), but got pass: {pass_} with type: {type(pass_)}"
                )
            ep = _transform(ep, transform_pass)
        return ep
