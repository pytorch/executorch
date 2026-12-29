# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from executorch.backends.cortex_m.test.tester import CortexMTester


@pytest.mark.parametrize("op", [torch.add, torch.sub, torch.mul, torch.minimum])
@pytest.mark.parametrize("vector_first", [False, True])
def test_implementation_portable_broadcast(op, vector_first, cortex_m_target):
    class Binary(torch.nn.Module):
        def forward(self, x, y):
            return op(x, y)

    activation = torch.arange(48, dtype=torch.float32).reshape(2, 3, 2, 4)
    activation = activation.to(memory_format=torch.channels_last)
    vector = torch.tensor([3.0, 12.0, 24.0, 36.0])
    inputs = (vector, activation) if vector_first else (activation, vector)
    tester = CortexMTester(Binary(), inputs, target_config=cortex_m_target)
    tester.export().to_edge().run_passes().to_executorch().serialize()
    tester.run_method_and_compare_outputs(inputs=inputs, atol=0, rtol=0)
