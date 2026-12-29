# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The q4_zpf16_a8 dynamic-M kernels' M-range tables (no GPU needed)."""

import unittest

try:
    from executorch.backends.cuda.helion.kernels import q4_zpf16_a8
except ImportError as error:
    raise unittest.SkipTest(f"Helion is not installed: {error}")


def _tables():
    for (gated, n, k), table in q4_zpf16_a8.M_RANGE_CONFIGS.items():
        yield (gated, n, k), table
    for gated, table in q4_zpf16_a8._DEFAULT_M_RANGES.items():
        yield (gated, None, None), table


class MRangeTableTest(unittest.TestCase):
    def test_tables_ascend_and_end_open(self) -> None:
        for key, table in _tables():
            with self.subTest(key=key):
                lasts = [last for last, _config in table]
                self.assertIsNone(lasts[-1])
                bounded = lasts[:-1]
                self.assertEqual(bounded, sorted(set(bounded)))
                self.assertGreaterEqual(bounded[0], q4_zpf16_a8.DYNAMIC_MIN_M)

    def test_ranges_cover_every_m_and_merge_neighbours(self) -> None:
        for (gated, n, k), table in q4_zpf16_a8.M_RANGE_CONFIGS.items():
            with self.subTest(key=(gated, n, k)):
                ranges = q4_zpf16_a8.m_ranges(gated, n, k, 256)
                self.assertEqual(ranges[0][0], q4_zpf16_a8.DYNAMIC_MIN_M)
                self.assertIsNone(ranges[-1][1])
                for (_f, last, config), (first, _l, next_config) in zip(
                    ranges, ranges[1:]
                ):
                    self.assertEqual(first, last + 1)
                    self.assertNotEqual(config, next_config)
                # Every M takes the config of the table's entry it falls in.
                for m in range(q4_zpf16_a8.DYNAMIC_MIN_M, 4097):
                    expected = next(c for e, c in table if e is None or m <= e)
                    served = next(
                        c for f, e, c in ranges if f <= m and (e is None or m <= e)
                    )
                    self.assertEqual(served, expected, m)

    def test_ranges_meet_the_program_bounds(self) -> None:
        ranges = q4_zpf16_a8.m_ranges(False, 8704, 6656, 256, low=300, high=700)
        self.assertLessEqual(ranges[0][0], 300)
        self.assertTrue(ranges[0][1] is None or ranges[0][1] >= 300)
        self.assertLessEqual(ranges[-1][0], 700)
        self.assertTrue(ranges[-1][1] is None or ranges[-1][1] >= 700)
        self.assertIsNone(q4_zpf16_a8.m_ranges(False, 8704, 6656, 256, low=1))
        self.assertIsNone(q4_zpf16_a8.m_ranges(False, 8704, 6656, 32))

    def test_dynamic_kernel_has_one_config_per_range(self) -> None:
        for (gated, n, k), _table in _tables():
            n, k = (n, k) if n is not None else (264, 1280)
            with self.subTest(key=(gated, n, k)):
                kernel, ranges = q4_zpf16_a8.make_dynamic_kernel(gated, n, k, 256)
                expected = q4_zpf16_a8.m_ranges(gated, n, k, 256)
                self.assertEqual(ranges, tuple((f, last) for f, last, _c in expected))
                self.assertEqual(len(kernel.configs), len(expected))


class Sm89TableTest(unittest.TestCase):
    def test_the_swap_holds_the_cutoffs(self) -> None:
        # the opt-in kernel target imports, and decides with the swap's table
        from executorch.backends.cuda.helion import q4_zpf16_a8_swap

        self.assertIs(q4_zpf16_a8.SM89_MAX_M, q4_zpf16_a8_swap.SM89_MAX_M)

    def test_every_table_has_a_cutoff_inside_its_ranges(self) -> None:
        self.assertEqual(
            set(q4_zpf16_a8.M_RANGE_CONFIGS_SM89), set(q4_zpf16_a8.SM89_MAX_M)
        )
        for key, table in q4_zpf16_a8.M_RANGE_CONFIGS_SM89.items():
            with self.subTest(key=key):
                lasts = [last for last, _config in table]
                self.assertIsNone(lasts[-1])
                self.assertEqual(lasts[:-1], sorted(set(lasts[:-1])))
                # the last bounded range ends below the cutoff: the open range
                # serves the M up to it that the routing sends to Helion
                bounded = [last for last in lasts if last is not None]
                self.assertTrue(
                    not bounded or bounded[-1] < q4_zpf16_a8.SM89_MAX_M[key]
                )
                for _last, config in table:
                    self.assertEqual(config["cute_mma_dag_loads"], "lane")
                    self.assertEqual(config["cute_mma_dag_slot_release"], "barrier")

    def test_ranges_by_arch(self) -> None:
        for (gated, n, k), table in q4_zpf16_a8.M_RANGE_CONFIGS_SM89.items():
            with self.subTest(key=(gated, n, k)):
                ranges = q4_zpf16_a8.m_ranges(gated, n, k, 256, arch=q4_zpf16_a8.SM89)
                self.assertIsNone(ranges[-1][1])
                for m in range(q4_zpf16_a8.DYNAMIC_MIN_M, 4097):
                    expected = next(c for e, c in table if e is None or m <= e)
                    served = next(
                        c for f, e, c in ranges if f <= m and (e is None or m <= e)
                    )
                    self.assertEqual(served, expected, m)
        # a weight without SM89 configs has no SM89 kernel
        self.assertIsNone(
            q4_zpf16_a8.m_ranges(False, 264, 1280, 256, arch=q4_zpf16_a8.SM89)
        )
        self.assertIsNone(
            q4_zpf16_a8.make_dynamic_kernel(
                False, 264, 1280, 256, arch=q4_zpf16_a8.SM89
            )
        )

    def test_sm89_kernels_are_the_flat_k_ones(self) -> None:
        (gated, n, k), _table = next(iter(q4_zpf16_a8.M_RANGE_CONFIGS_SM89.items()))
        kernel, _ranges = q4_zpf16_a8.make_dynamic_kernel(
            gated, n, k, 256, arch=q4_zpf16_a8.SM89
        )
        self.assertIn(
            kernel.fn,
            (
                q4_zpf16_a8._q4_zpf16_a8_prefill_flat_k,
                q4_zpf16_a8._q4_zpf16_a8_gate_up_prefill_flat_k,
            ),
        )


if __name__ == "__main__":
    unittest.main()
