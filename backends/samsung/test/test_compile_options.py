# Copyright (c) 2026 Samsung Electronics Co. LTD
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from itertools import product

from executorch.backends.samsung.serialization.compile_options import (
    deserialize_compile_options,
    ENN_COMPILE_OPTION_TITLE,
    gen_samsung_backend_compile_spec,
    PerformanceMode,
    SamsungChipset,
    WeightSharingFlag,
)


class CompileOptionsTest(unittest.TestCase):
    def test_chipsets_round_trip_with_default_options(self) -> None:
        for chipset, expected_chipset in (
            ("E9945", 9945),
            ("E9955", 9955),
            ("E9965", 9965),
        ):
            with self.subTest(chipset=chipset):
                compile_spec = gen_samsung_backend_compile_spec(chipset)
                self.assertEqual(compile_spec.key, ENN_COMPILE_OPTION_TITLE)
                self.assertEqual(compile_spec.value[4:8], b"EETO")
                options = deserialize_compile_options(compile_spec.value)
                self.assertIsInstance(options.chipset, SamsungChipset)
                self.assertEqual(options.chipset, expected_chipset)
                self.assertEqual(options.perf_mode, 0)
                self.assertEqual(options.weight_sharing_flag, 0)

    def test_explicit_options_round_trip(self) -> None:
        for chipset, (weight_sharing_flag, expected_flag) in product(
            ("E9945", "E9955", "E9965"),
            (
                (WeightSharingFlag.WEIGHT_SHARING_GEN, 1),
                (WeightSharingFlag.WEIGHT_SHARING_USE, 2),
            ),
        ):
            with self.subTest(chipset=chipset, weight_sharing_flag=weight_sharing_flag):
                compile_spec = gen_samsung_backend_compile_spec(
                    chipset, PerformanceMode.HIGH_PERFORMANCE, weight_sharing_flag
                )
                options = deserialize_compile_options(compile_spec.value)
                self.assertIsInstance(options.perf_mode, PerformanceMode)
                self.assertIsInstance(options.weight_sharing_flag, WeightSharingFlag)
                self.assertEqual(options.perf_mode, 1)
                self.assertEqual(options.weight_sharing_flag, expected_flag)

    def test_chipset_name_is_case_insensitive(self) -> None:
        self.assertEqual(
            gen_samsung_backend_compile_spec("E9945"),
            gen_samsung_backend_compile_spec("e9945"),
        )
