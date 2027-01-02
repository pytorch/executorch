import torch
from executorch.backends.openvino.tests.ops.base_openvino_op_test import (
    BaseOpenvinoOpTest,
)


class TestPixelShuffleOperator(BaseOpenvinoOpTest):

    def test_pixel_shuffle(self):
        self.execute_layer_test(torch.nn.PixelShuffle(2), (torch.randn(1, 8, 3, 4),))
