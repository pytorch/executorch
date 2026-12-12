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


class Clamp(torch.nn.Module):
    def __init__(
        self,
        minimum=0.0,
        maximum=0.0,
    ) -> None:
        super().__init__()
        self.minimum = minimum
        self.maximum = maximum

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x, self.minimum, self.maximum)


class ClampTensor(torch.nn.Module):
    def __init__(self, minimum: float, maximum: float) -> None:
        super().__init__()
        self.register_buffer("minimum", torch.tensor(minimum))
        self.register_buffer("maximum", torch.tensor(maximum))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x, self.minimum, self.maximum)


class TestClamp(unittest.TestCase):
    def _test(self, module: torch.nn.Module, inputs, overload: str = "default"):
        tester = SamsungTester(
            module, inputs, [gen_samsung_backend_compile_spec(TestConfig.chipset)]
        )
        (
            tester.export()
            .check_count({f"torch.ops.aten.clamp.{overload}": 1})
            .to_edge_transform_and_lower()
            .check_not([f"executorch_exir_dialects_edge__ops_aten_clamp_{overload}"])
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
            .to_executorch()
            .run_method_and_compare_outputs(inputs=inputs)
        )

    def _test_a8w8(self, module: torch.nn.Module, inputs, overload: str = "default"):
        tester = SamsungTester(
            module, inputs, [gen_samsung_backend_compile_spec(TestConfig.chipset)]
        )
        (
            tester.quantize()
            .export()
            .check_count({f"torch.ops.aten.clamp.{overload}": 1})
            .to_edge_transform_and_lower()
            .check_not([f"executorch_exir_dialects_edge__ops_aten_clamp_{overload}"])
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
            .to_executorch()
            .run_method_and_compare_outputs(inputs=inputs, atol=0.2)
        )

    def test_fp32_clamp(self):
        inputs = (torch.randn(1, 16, 8, 8),)
        self._test(Clamp(minimum=0, maximum=2.0), inputs)

    def test_fp32_clamp_tensor(self):
        inputs = (torch.randn(1, 16, 8, 8),)
        self._test(ClampTensor(minimum=-0.5, maximum=0.5), inputs, overload="Tensor")

    def test_a8w8_clamp(self):
        inputs = (torch.randn(1, 16, 8, 8),)
        self._test_a8w8(Clamp(minimum=0, maximum=2.0), inputs)

    def test_a8w8_clamp_tensor(self):
        inputs = (torch.randn(1, 16, 8, 8),)
        self._test_a8w8(
            ClampTensor(minimum=-0.5, maximum=0.5), inputs, overload="Tensor"
        )

    def test_int64_clamp_stays_on_cpu(self):
        inputs = (torch.randint(-20, 20, (1, 16, 8, 8)),)
        tester = SamsungTester(
            Clamp(minimum=0, maximum=10),
            inputs,
            [gen_samsung_backend_compile_spec(TestConfig.chipset)],
        )
        (
            tester.export()
            .to_edge_transform_and_lower()
            .check(["executorch_exir_dialects_edge__ops_aten_clamp_default"])
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 0})
        )
