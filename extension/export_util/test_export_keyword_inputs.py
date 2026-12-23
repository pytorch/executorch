# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.extension.export_util import export_to_exec_prog
from executorch.extension.pybindings.portable_lib import (
    _load_for_executorch_from_buffer,
)


class TestExportKeywordInputs(unittest.TestCase):
    def test_required_keyword_only_tensor(self):
        class Scale(torch.nn.Module):
            def forward(self, x, *, scale):
                return x * scale

        model = Scale()
        program = export_to_exec_prog(
            model,
            (torch.ones(2),),
            example_kwarg_inputs={"scale": torch.tensor(2.0)},
        )

        # Use new values to check that both inputs survive lowering.
        runtime = _load_for_executorch_from_buffer(program.buffer)
        x, scale = torch.tensor([2.0, 3.0]), torch.tensor(4.0)
        torch.testing.assert_close(
            runtime.forward((x, scale))[0], model(x, scale=scale)
        )
