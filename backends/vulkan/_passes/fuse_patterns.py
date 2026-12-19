# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Collection, Optional

import executorch.backends.vulkan.patterns as vk_patterns

import torch

from executorch.backends.vulkan.patterns.quantized_linear import (
    mark_choose_qparams_for_linear,
)
from executorch.exir import ExportedProgram
from executorch.exir.pass_base import ExportPass, PassResult


class FusePatternsPass(ExportPass):
    def __init__(
        self,
        skip_patterns: Collection[str] = (),
        skip_decode_activation_qparams: bool = False,
    ) -> None:
        super().__init__()
        self._exported_program: Optional[ExportedProgram] = None
        self.skip_patterns = skip_patterns
        self._skip_decode_activation_qparams = skip_decode_activation_qparams

    def call(self, graph_module: torch.fx.GraphModule):
        assert self._exported_program is not None

        total_replaced = vk_patterns.replace_all_fusable_subgraphs(
            self._exported_program, graph_module, self.skip_patterns
        )

        if self._skip_decode_activation_qparams:
            total_replaced += mark_choose_qparams_for_linear(graph_module)

        if total_replaced > 0:
            graph_module.recompile()
            # Re-trace the graph
            graph_module = super().call(graph_module).graph_module

        return PassResult(graph_module, total_replaced > 0)
