# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for pinned Helion targets (backends/mlx/helion), without Helion.

    python -m pytest backends/mlx/helion/test/test_helion.py
"""

import unittest

import torch
from executorch.backends.mlx.helion import (
    helion_target,
    HelionOp,
    HelionTarget,
    KernelRef,
    PinnedLaunch,
    register_helion_target,
    TensorSpec,
    Variant,
)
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

    def test_size_ranges_rejected(self) -> None:
        """A launch's grid is fixed at capture, so a variant pins exact sizes."""
        v = triple_variant(4)
        call = (("x", TensorSpec((1, IntRange(1, 8), D), "float16")),)
        with self.assertRaisesRegex(ValueError, "tensor sizes must be exact"):
            target("test-size-range", DOUBLE, [Variant(call, v.launches, v.results)])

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


if __name__ == "__main__":
    unittest.main()
