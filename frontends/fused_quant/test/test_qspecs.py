# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.frontends.fused_quant.quantizer.qspecs import (
    make_blockwise_qspec,
    make_per_channel_qspec,
    make_per_tensor_qspec,
)
from parameterized import parameterized
from torchao.quantization.pt2e import HistogramObserver, MinMaxObserver


class MakePerTensorQSpecTest(unittest.TestCase):
    @parameterized.expand(
        [
            ("affine_minmax", False, False, torch.per_tensor_affine, MinMaxObserver),
            (
                "symmetric_histogram",
                True,
                True,
                torch.per_tensor_symmetric,
                HistogramObserver,
            ),
        ]
    )
    def test_qscheme_and_observer(
        self,
        _name: str,
        symmetric: bool,
        histogram_observer: bool,
        qscheme: torch.qscheme,
        observer_type: type,
    ) -> None:
        qspec = make_per_tensor_qspec(
            torch.int8,
            -128,
            127,
            symmetric=symmetric,
            histogram_observer=histogram_observer,
        )

        self.assertEqual(qspec.qscheme, qscheme)
        self.assertEqual((qspec.quant_min, qspec.quant_max), (-128, 127))
        self.assertIsInstance(qspec.observer_or_fake_quant_ctr(), observer_type)

    def test_eps_floors_the_scale(self) -> None:
        observer = make_per_tensor_qspec(
            torch.int8, -128, 127, eps=2**-12
        ).observer_or_fake_quant_ctr()

        observer(torch.full((4,), 1e-6))

        scale, _ = observer.calculate_qparams()
        self.assertGreaterEqual(scale.item(), 2**-12)


class MakePerChannelQSpecTest(unittest.TestCase):
    def test_qscheme_and_axis(self) -> None:
        qspec = make_per_channel_qspec(torch.int8, -127, 127, ch_axis=1, symmetric=True)

        self.assertEqual(qspec.qscheme, torch.per_channel_symmetric)
        self.assertEqual(qspec.ch_axis, 1)

    def test_channel_groups_share_qparams(self) -> None:
        observer = make_per_channel_qspec(
            torch.int8, -127, 127, symmetric=True, channel_group_size=2
        ).observer_or_fake_quant_ctr()

        observer(torch.tensor([[1.0], [2.0], [4.0], [8.0]]))

        scale, _ = observer.calculate_qparams()
        self.assertEqual(scale[0], scale[1])
        self.assertEqual(scale[2], scale[3])
        self.assertLess(scale[1], scale[2])

    def test_channels_must_split_into_groups(self) -> None:
        observer = make_per_channel_qspec(
            torch.int8, -127, 127, channel_group_size=2
        ).observer_or_fake_quant_ctr()

        observer(torch.randn(3, 1))

        with self.assertRaisesRegex(ValueError, "groups of 2"):
            observer.calculate_qparams()

    @parameterized.expand([("zero", 0), ("negative", -2)])
    def test_channel_group_size_must_be_positive(
        self, _name: str, channel_group_size: int
    ) -> None:
        with self.assertRaisesRegex(ValueError, "must be positive"):
            make_per_channel_qspec(
                torch.int8, -127, 127, channel_group_size=channel_group_size
            )


class MakeBlockwiseQSpecTest(unittest.TestCase):
    def test_one_scale_per_block(self) -> None:
        qspec = make_blockwise_qspec(torch.int8, -8, 7, block_size=(1, 4))
        observer = qspec.observer_or_fake_quant_ctr()

        observer(torch.randn(3, 8))

        scale, _ = observer.calculate_qparams()
        self.assertIsNone(qspec.qscheme)
        self.assertEqual(scale.numel(), 3 * 2)
