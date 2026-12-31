# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-unsafe

import unittest

import torch
from executorch.exir import to_edge

from executorch.extension.training import (
    _load_for_executorch_for_training_from_buffer,
    get_sgd_optimizer,
)
from torch.export.experimental import _export_forward_backward


class TestTraining(unittest.TestCase):
    class ModuleSimpleTrain(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(3, 3)
            self.loss = torch.nn.CrossEntropyLoss()

        def forward(self, x, y):
            return self.loss(self.linear(x).softmax(dim=0), y)

        def get_inputs(self):
            return (torch.ones(3, dtype=torch.float32), torch.tensor([1.0, 0.0, 0.0]))

    def test_named_parameters_follow_the_last_method(self):
        modules = {"a": self.ModuleSimpleTrain(), "b": self.ModuleSimpleTrain()}
        inputs = modules["a"].get_inputs()
        programs = {
            name: _export_forward_backward(torch.export.export(m, inputs, strict=True))
            for name, m in modules.items()
        }
        tm = _load_for_executorch_for_training_from_buffer(
            to_edge(programs).to_executorch().buffer
        )
        for name, m in modules.items():
            tm.forward_backward(name, inputs)
            for fqn, param in tm.named_parameters().items():
                self.assertTrue(torch.equal(param, m.get_parameter(fqn)))

        # A step with the gradients of b only changes the weights of b.
        loss_a = tm.forward_backward("a", inputs)[0]
        loss_b = tm.forward_backward("b", inputs)[0]
        get_sgd_optimizer(tm.named_parameters(), 0.1).step(tm.named_gradients())
        self.assertLess(tm.forward_backward("b", inputs)[0], loss_b)
        self.assertEqual(tm.forward_backward("a", inputs)[0], loss_a)

    def test(self):
        m = self.ModuleSimpleTrain()
        ep = torch.export.export(m, m.get_inputs(), strict=True)
        ep = _export_forward_backward(ep)
        ep = to_edge(ep)
        ep = ep.to_executorch()
        buffer = ep.buffer
        tm = _load_for_executorch_for_training_from_buffer(buffer)

        orig_loss = tm.forward_backward("forward", m.get_inputs())
        optimizer = get_sgd_optimizer(
            tm.named_parameters(),
            0.1,
            0,
            0,
            0,
            False,
        )

        cloned_params = list(tm.named_parameters().values())
        cloned_params = [p.clone() for p in cloned_params]

        optimizer.step(tm.named_gradients())

        # The python module returns the param tensors of the last inference.
        # So this doesn't test if the params are actually updated in cpp
        # world.
        for p, cloned_p in zip(tm.named_parameters().values(), cloned_params):
            self.assertFalse(torch.allclose(p, cloned_p))

        # Test that the params actually changed in cpp by running against
        # the same inputs again and seeing that the loss is different.
        second_loss = tm.forward_backward("forward", m.get_inputs())
        self.assertFalse(torch.allclose(orig_loss[0], second_loss[0]))
