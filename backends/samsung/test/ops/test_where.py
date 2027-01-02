# Copyright (c) Samsung Electronics Co. LTD
# All rights reserved
#
# Licensed under the BSD License (the "License"); you may not use this file
# except in compliance with the License. See the license file in the root
# directory of this source tree for more details.


import unittest

import torch

from executorch.backends.samsung.serialization.compile_options import (
    gen_samsung_backend_compile_spec,
)
from executorch.backends.samsung.test.tester import SamsungTester
from executorch.backends.samsung.test.utils.utils import TestConfig


class Where(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(
        self, cond: torch.Tensor, x: torch.Tensor, y: torch.Tensor
    ) -> torch.Tensor:
        return torch.where(cond, x, y)


class WhereConstant(torch.nn.Module):
    def forward(self, cond: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return torch.where(cond, x * 2, torch.tensor(0.5))


class TestWhere(unittest.TestCase):
    def _test(self, module: torch.nn.Module, inputs, quantize: bool = False):
        tester = SamsungTester(
            module,
            inputs,
            [gen_samsung_backend_compile_spec(TestConfig.chipset)],
        )
        if quantize:
            tester.quantize()
        (
            tester.export()
            .check_count({"torch.ops.aten.where.self": 1})
            .to_edge_transform_and_lower()
            .check_not(["executorch_exir_dialects_edge__ops_aten_where_self"])
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
            .to_executorch()
            .run_method_and_compare_outputs(
                inputs=inputs, atol=0.2 if quantize else 1e-5
            )
        )

    def test_fp32_where(self):
        cond = torch.randint(0, 2, (1, 3, 8, 8)).bool()
        inputs = (cond, torch.randn(1, 3, 8, 8), torch.randn(1, 3, 8, 8))
        self._test(Where(), inputs)

    def test_fp32_where_constant_branch(self):
        cond = torch.randint(0, 2, (1, 3, 8, 8)).bool()
        self._test(WhereConstant(), (cond, torch.randn(1, 3, 8, 8)))

    def test_a8w8_where_constant_branch(self):
        cond = torch.randint(0, 2, (1, 3, 8, 8)).bool()
        self._test(WhereConstant(), (cond, torch.randn(1, 3, 8, 8)), quantize=True)

    def test_fp32_where_broadcast(self):
        cond = torch.randint(0, 2, (1, 1, 8, 8)).bool()
        inputs = (cond, torch.randn(1, 3, 8, 8), torch.randn(1, 3, 8, 8))
        self._test(Where(), inputs)
