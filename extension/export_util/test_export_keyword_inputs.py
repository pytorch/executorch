# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license in LICENSE.
import unittest
from unittest.mock import patch

import torch
from executorch.extension.export_util import utils


class KeywordModel(torch.nn.Module):
    def forward(self, x, *, scale):
        return x * scale


class TestExportKeywordInputs(unittest.TestCase):
    def test_keyword_only_argument_reaches_initial_export(self):
        inputs = (torch.ones(2),)
        kwargs = {"scale": torch.tensor(2.0)}
        with patch.object(utils, "export", wraps=torch.export.export) as exporter:
            with patch.object(utils, "_core_aten_to_edge") as lower:
                result = utils.export_to_exec_prog(
                    KeywordModel(), inputs, example_kwarg_inputs=kwargs
                )
        self.assertEqual(exporter.call_count, 2)
        self.assertIs(exporter.call_args_list[0].args[2], kwargs)
        self.assertIs(exporter.call_args_list[1].args[2], kwargs)
        self.assertIs(result, lower.return_value.to_executorch.return_value)
