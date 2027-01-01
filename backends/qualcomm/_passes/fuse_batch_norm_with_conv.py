# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Collection

from executorch.backends.transforms.fuse_batch_norm_with_conv import (
    FuseBatchNormWithConvPass,
)
from torch.export import ExportedProgram
from torch.fx import Node


class FuseBatchNormWithConv(FuseBatchNormWithConvPass):
    """
    Takes the values from the current program, but the program given to __init__ decides
    what is fused. The current one lists the buffers that forward writes. If it decided,
    a BatchNorm whose statistics forward writes would stay, and could give wrong values
    (https://github.com/pytorch/executorch/issues/27383).
    """

    def __init__(
        self,
        exported_program: ExportedProgram,
        *,
        mutable_buffers: Collection[str] = (),
    ) -> None:
        super().__init__(exported_program, mutable_buffers=mutable_buffers)
        self.original_program = exported_program

    def can_fuse(self, conv: Node, bn: Node, program: ExportedProgram) -> bool:
        return super().can_fuse(conv, bn, self.original_program)
