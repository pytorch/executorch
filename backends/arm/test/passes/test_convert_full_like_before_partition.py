# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch

from executorch.backends.arm._passes.convert_full_like_to_full_pass import (
    ConvertFullLikeToFullPass,
)
from executorch.backends.arm.test.tester.arm_tester import ToEdgeTransformAndLower
from executorch.backends.arm.tosa.compile_spec import TosaCompileSpec
from executorch.backends.arm.tosa.partitioner import TOSAPartitioner


def test_full_like_does_not_keep_shape_only_delegate_input():
    """Materialize static factory shape before unsupported ops split a graph."""

    class Factory(torch.nn.Module):
        def forward(self, x):
            return torch.full_like(x, 3)

    x = torch.randn(2, 3)
    exported = torch.export.export(Factory(), (x,))
    result = ConvertFullLikeToFullPass(tfa_pass=True)(exported.graph_module)
    nodes = list(result.graph_module.graph.nodes)
    assert not any(n.target == torch.ops.aten.full_like.default for n in nodes)
    full = next(n for n in nodes if n.target == torch.ops.aten.full.default)
    assert not full.all_input_nodes
    assert torch.equal(result.graph_module(x)[0], torch.full_like(x, 3))


def test_full_like_preparation_keeps_copied_export_signature():
    class Factory(torch.nn.Module):
        def forward(self, input):
            return torch.full_like(input, 3)

    x = torch.randn(2, 3)
    exported = torch.export.export(Factory(), (x,))
    stage = ToEdgeTransformAndLower(
        partitioners=[TOSAPartitioner(TosaCompileSpec("TOSA-1.0+FP"))]
    )
    stage.run(exported)
    exported.validate()
    stage.artifact.exported_program().validate()
