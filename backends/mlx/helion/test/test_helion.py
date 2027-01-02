# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for pinned Helion targets and the reference attention
(backends/mlx/helion), without Helion.

    python -m pytest backends/mlx/helion/test/test_helion.py
"""

import dataclasses
import unittest

import torch
import torch.nn.functional as F
from executorch.backends.mlx.helion import (
    Dim,
    helion_target,
    HelionOp,
    HelionTarget,
    KernelRef,
    PinnedLaunch,
    register_helion_target,
    TensorSpec,
    Variant,
)
from executorch.backends.mlx.helion.interfaces import cache_attention
from executorch.backends.mlx.helion.registry import Arg, IntRange, Output

D = 64


def triple_variant(rows: int, start=None) -> Variant:
    call = (("x", TensorSpec((1, rows, D), "float16")),)
    if start is not None:
        call = call + (("start", start),)
    launch = PinnedLaunch(
        KernelRef("test", "triple"),
        {},
        (TensorSpec((rows * D,), "float16"),),
        (("x", Arg("x")),),
    )
    return Variant(call, (launch,), (Output(0, "out"),))


@torch.library.custom_op("mlx_helion_test::double", mutates_args=())
def double(x: torch.Tensor) -> torch.Tensor:
    return 2 * x


@double.register_fake
def _(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


@torch.library.custom_op("mlx_helion_test::double_at", mutates_args=())
def double_at(x: torch.Tensor, start: int) -> torch.Tensor:
    return 2 * x


@double_at.register_fake
def _(x: torch.Tensor, start: int) -> torch.Tensor:
    return torch.empty_like(x)


DOUBLE = torch.ops.mlx_helion_test.double.default
DOUBLE_AT = torch.ops.mlx_helion_test.double_at.default


def target(name: str, op, variants) -> HelionTarget:
    register_helion_target(
        HelionTarget(name, "test-chip", (HelionOp(op, tuple(variants)),))
    )
    return helion_target(name)


class TestRegistry(unittest.TestCase):
    def test_refuses_a_chip_named_twice(self) -> None:
        ops = (HelionOp(DOUBLE, ()),)
        for also in (("test-chip",), ("test-chip-pro", "test-chip-pro")):
            with self.subTest(also_runs_on=also):
                with self.assertRaisesRegex(ValueError, "a chip named twice"):
                    register_helion_target(
                        HelionTarget("test-also-twice", "test-chip", ops, also)
                    )

    def test_variants_by_op(self) -> None:
        t = target("test-round-trip", DOUBLE, [triple_variant(4), triple_variant(8)])
        self.assertEqual(len(t.variants_for(DOUBLE)), 2)
        self.assertEqual(t.variants_for(DOUBLE_AT), ())

    def test_overlapping_variants_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "overlap"):
            target("test-overlap", DOUBLE, [triple_variant(4), triple_variant(4)])
        with self.assertRaisesRegex(ValueError, "overlap"):
            target(
                "test-overlap-ranges",
                DOUBLE_AT,
                [
                    triple_variant(4, IntRange(0, 10)),
                    triple_variant(4, IntRange(10, 20)),
                ],
            )
        target(
            "test-disjoint-ranges",
            DOUBLE_AT,
            [triple_variant(4, IntRange(0, 9)), triple_variant(4, IntRange(10, 20))],
        )

    def test_call_must_name_every_argument(self) -> None:
        with self.assertRaisesRegex(ValueError, "pins"):
            target("test-partial-call", DOUBLE_AT, [triple_variant(4)])

    def test_size_ranges_are_dims(self) -> None:
        """A size that ranges is a Dim, not an IntRange."""
        v = triple_variant(4)
        call = (("x", TensorSpec((1, IntRange(1, 8), D), "float16")),)
        with self.assertRaisesRegex(ValueError, "an int or a Dim"):
            target("test-size-range", DOUBLE, [Variant(call, v.launches, v.results)])

    def test_dim_variants_overlap_by_range(self) -> None:
        low, high = Dim("rows", 1, 4), Dim("rows", 5, 8)
        target(
            "test-dims-disjoint", DOUBLE, [triple_variant(low), triple_variant(high)]
        )
        target(
            "test-dims-exact-beside", DOUBLE, [triple_variant(low), triple_variant(5)]
        )
        with self.assertRaisesRegex(ValueError, "overlap"):
            target(
                "test-dims-overlap",
                DOUBLE,
                [triple_variant(low), triple_variant(Dim("rows", 4, 8))],
            )
        with self.assertRaisesRegex(ValueError, "overlap"):
            target(
                "test-dims-exact-inside",
                DOUBLE,
                [triple_variant(low), triple_variant(3)],
            )

    def test_dims_are_consistent_positive_ranges_of_the_call(self) -> None:
        v = triple_variant(Dim("rows", 1, 4))
        launch = v.launches[0]
        other = dataclasses.replace(
            launch, args=(TensorSpec((Dim("rows", 1, 8) * D,), "float16"),)
        )
        with self.assertRaisesRegex(ValueError, "ranges over both"):
            target(
                "test-dims-two-ranges", DOUBLE, [Variant(v.call, (other,), v.results)]
            )
        with self.assertRaisesRegex(ValueError, "positive sizes"):
            target("test-dims-zero", DOUBLE, [triple_variant(Dim("rows", 0, 4))])
        unknown = dataclasses.replace(
            launch, args=(TensorSpec((Dim("slots", 1, 8),), "float16"),)
        )
        with self.assertRaisesRegex(ValueError, "size no argument of the call"):
            target(
                "test-dims-unknown", DOUBLE, [Variant(v.call, (unknown,), v.results)]
            )

    def test_unknown_target(self) -> None:
        with self.assertRaisesRegex(ValueError, "not registered"):
            helion_target("test-missing")

    def test_frozen(self) -> None:
        v = triple_variant(4)
        config = {"block_sizes": [16]}
        launch = PinnedLaunch(
            v.launches[0].kernel, config, v.launches[0].args, v.launches[0].inputs
        )
        target("test-frozen", DOUBLE, [Variant(v.call, (launch,), v.results)])
        config["block_sizes"].append(32)
        pinned = helion_target("test-frozen").variants_for(DOUBLE)[0].launches[0]
        self.assertEqual(tuple(pinned.config["block_sizes"]), (16,))

    def test_shapes_frozen_as_tuples(self) -> None:
        v = triple_variant(4)
        call = (("x", TensorSpec([1, 4, D], "float16")),)
        (variant,) = target(
            "test-list-shapes", DOUBLE, [Variant(call, v.launches, v.results)]
        ).variants_for(DOUBLE)
        self.assertEqual(variant.call, triple_variant(4).call)


class TestReference(unittest.TestCase):
    def test_cache_attention_is_attention_over_logical_keys(self) -> None:
        """Over a staged buffer (position p in slot p, or p % slots for a
        ring), cache_attention is SDPA over the keys each query sees."""
        gen = torch.Generator().manual_seed(0)
        heads, groups, dim, scale = 4, 2, 8, 0.3
        for window, slots, start, t in [
            (0, 16, 0, 1),
            (0, 16, 5, 3),
            (4, 6, 0, 1),
            (4, 6, 3, 3),
            (4, 6, 9, 2),
        ]:
            with self.subTest(window=window, slots=slots, start=start, t=t):
                end = start + t
                keys = torch.randn(1, groups, end, dim, generator=gen)
                values = torch.randn(1, groups, end, dim, generator=gen)
                q = torch.randn(1, heads, t, dim, generator=gen)
                k = torch.zeros(1, groups, slots, dim)
                v = torch.zeros(1, groups, slots, dim)
                for p in range(end):
                    k[:, :, p % slots if window else p] = keys[:, :, p]
                    v[:, :, p % slots if window else p] = values[:, :, p]
                qpos = torch.arange(start, end)[:, None]
                kpos = torch.arange(end)[None, :]
                mask = kpos <= qpos
                if window:
                    mask &= kpos > qpos - window
                expected = F.scaled_dot_product_attention(
                    q,
                    keys.repeat_interleave(heads // groups, 1),
                    values.repeat_interleave(heads // groups, 1),
                    attn_mask=mask,
                    scale=scale,
                )
                torch.testing.assert_close(
                    cache_attention(q, k, v, start, window, scale), expected
                )


if __name__ == "__main__":
    unittest.main()
