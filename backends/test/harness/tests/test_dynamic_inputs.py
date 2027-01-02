# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from executorch.backends.test.harness import Tester as HarnessTester
from executorch.backends.test.harness.stages import Quantize
from executorch.backends.test.harness.tester import _generate_random_input_shapes
from torch.export import Dim


def test_generate_random_inputs_applies_derived_dimension() -> None:
    root = Dim("size", min=2, max=20)
    inputs = (torch.randn(14, 224),)
    tester = HarnessTester(
        torch.nn.Identity(), inputs, dynamic_shapes=({0: root, 1: root * 16},)
    )
    generated = next(tester.generate_random_inputs())

    assert generated[0].shape == (15, 240)


def test_generate_random_inputs_uses_lower_neighbor_at_maximum() -> None:
    root = Dim("size", min=2, max=20)
    tester = HarnessTester(
        torch.nn.Identity(),
        (torch.randn(20, 320),),
        dynamic_shapes=({0: root, 1: root * 16},),
    )

    generated = next(tester.generate_random_inputs())

    assert generated[0].shape == (19, 304)


@pytest.mark.parametrize("hint", [Dim.AUTO, Dim.DYNAMIC, Dim.STATIC, None, 2])
def test_generate_random_inputs_keeps_example_size_for_shape_hints(hint) -> None:
    inputs = (torch.randn(2, 3),)
    tester = HarnessTester(torch.nn.Identity(), inputs, dynamic_shapes=({0: hint},))

    generated = next(tester.generate_random_inputs())

    assert generated[0].shape == inputs[0].shape


def test_generated_shapes_share_roots_across_inputs() -> None:
    root = Dim("size", min=2, max=20)

    shapes = _generate_random_input_shapes(
        [torch.Size((224,)), torch.Size((14,))],
        ({0: root * 16}, {0: root}),
    )

    assert shapes == [torch.Size((240,)), torch.Size((15,))]


def test_generated_shapes_sample_when_example_exceeds_sampling_cap() -> None:
    root = Dim("size", min=2, max=2000)

    shapes = _generate_random_input_shapes(
        [torch.Size((24000, 1500))], ({0: root * 16, 1: root},)
    )

    assert 2 <= shapes[0][1] <= 1000
    assert shapes[0][0] == shapes[0][1] * 16


def test_static_quantization_preserves_custom_run_signature() -> None:
    class StaticQuantize(Quantize):
        def run(self, artifact, inputs):
            self.received_inputs = inputs

    inputs = (torch.randn(2, 3),)
    tester = HarnessTester(torch.nn.Identity(), inputs)
    stage = StaticQuantize()

    tester.quantize(stage)

    assert stage.received_inputs is inputs
