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


class Eq(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.eq(x, y)


class EqScalar(torch.nn.Module):
    def __init__(self, other) -> None:
        super().__init__()
        self.other = other

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.eq(x, self.other)


class TestEq(unittest.TestCase):
    def _test(
        self,
        module: torch.nn.Module,
        inputs,
        overload: str = "Tensor",
        quantize: bool = False,
    ):
        tester = SamsungTester(
            module,
            inputs,
            [gen_samsung_backend_compile_spec(TestConfig.chipset)],
        )
        if quantize:
            tester.quantize()
        (
            tester.export()
            .check_count({f"torch.ops.aten.eq.{overload}": 1})
            .to_edge_transform_and_lower()
            .check_not([f"executorch_exir_dialects_edge__ops_aten_eq_{overload}"])
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
            .to_executorch()
            .run_method_and_compare_outputs(inputs=inputs)
        )

    def test_fp32_eq(self):
        x = torch.randn(1, 3, 8, 8)
        y = x.clone()
        y[..., ::2] += 1
        self._test(Eq(), (x, y))

    def test_a8w8_eq(self):
        x = torch.randn(1, 3, 8, 8)
        y = x.clone()
        y[..., ::2] += 1
        self._test(Eq(), (x, y), quantize=True)

    def test_fp32_eq_broadcast(self):
        x = torch.randn(1, 3, 8, 8)
        y = x[:, :1].clone()
        y[..., ::2] += 1
        self._test(Eq(), (x, y))

    def test_fp32_eq_scalar(self):
        x = torch.randn(1, 3, 8, 8)
        x[..., ::2] = 0.0
        self._test(EqScalar(0.0), (x,), overload="Scalar")

    def test_int64_eq_scalar(self):
        x = torch.randint(0, 4, (1, 3, 8, 8))
        self._test(EqScalar(2), (x,), overload="Scalar")

    def test_eq_scalar_not_held_by_input_dtype_stays_on_cpu(self):
        inputs = (torch.randint(0, 4, (1, 3, 8, 8)),)
        tester = SamsungTester(
            EqScalar(0.5),
            inputs,
            [gen_samsung_backend_compile_spec(TestConfig.chipset)],
        )
        (
            tester.export()
            .to_edge_transform_and_lower()
            .check(["executorch_exir_dialects_edge__ops_aten_eq_Scalar"])
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 0})
        )
