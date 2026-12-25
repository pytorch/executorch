# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# In-place writes through views are replaced before annotation, so observers see
# the written value (pytorch/ao#5040). Host only, no QNN run.

import torch
from executorch.backends.qualcomm.tests.rework.conftest import calibrate
from executorch.backends.qualcomm.tests.rework.passes.conftest import (
    enumerate_backends_quantized,
    repack_pass_fixtures,
)
from executorch.backends.qualcomm.tests.rework.passes.passes_helper import (
    Assertions,
    PassPipeline,
)
from executorch.backends.transforms.replace_inplace_ops import ReplaceInplaceOpsPass
from torchao.quantization.utils import compute_error


class FillNewZeros(torch.nn.Module):
    # torchvision's batch_images fills new_full with copy_ through a view.
    def __init__(self, scale=None):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 3, 3)
        self.scale = scale

    def forward(self, x):
        buf = x.new_zeros(1, 3, 8, 8)
        # A value computed after the buffer makes observers see the zeros first.
        buf.select(0, 0).copy_(x if self.scale is None else x * self.scale)
        return self.conv(buf)


def _is_dequantize(node):
    return node.op == "call_function" and "dequantize" in str(node.target)


@enumerate_backends_quantized()
@repack_pass_fixtures
def test_in_place_write_through_view(request, kwargs):
    backend_type = kwargs["backend_type"]
    # Default config: a moving-average observer must not be pulled toward the zeros.
    quantizer = kwargs["quantizer"]
    for scale in (None, 3):
        torch.manual_seed(0)
        module = FillNewZeros(scale).eval()
        x = torch.randn(3, 8, 8)

        gm = PassPipeline.lower_annotation_gm(
            module, (x,), ReplaceInplaceOpsPass, backend_type=backend_type
        )
        Assertions.assert_no_target(gm, torch.ops.aten.copy_.default)
        Assertions.assert_target_count(gm, torch.ops.aten.select_scatter.default, 1)

        calibration = [(torch.randn(3, 8, 8),) for _ in range(4)]
        with calibrate(module, calibration, quantizer) as quantized:
            nodes = {n.target: n for n in quantized.graph.nodes}
            assert torch.ops.aten.copy_.default not in nodes
            assert _is_dequantize(nodes[torch.ops.aten.copy.default].args[1])
            conv_input = nodes[torch.ops.aten.conv2d.default].args[0]
            assert _is_dequantize(conv_input)
            # The zero-filled base is quantized with the scatter's output qparams.
            base = nodes[torch.ops.aten.slice_scatter.default].args[0]
            assert _is_dequantize(base)
            assert base.args[1:3] == conv_input.args[1:3], f"scale={scale}"
            sqnr = compute_error(module(x), quantized(x)).item()
            assert sqnr > 20, f"scale={scale}: SQNR {sqnr:.2f}"
