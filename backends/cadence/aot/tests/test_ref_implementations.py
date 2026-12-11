# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
import typing
import unittest

import executorch.backends.cadence.aot.ops_registrations  # noqa
import executorch.backends.cadence.aot.ref_implementations  # noqa

import numpy as np
import torch
from executorch.backends.cadence.aot.quantizer.utils import quantize_tensor_multiplier
from executorch.backends.cadence.aot.typing_stubs import expand
from executorch.backends.cadence.aot.utils import is_depthwise_conv

from executorch.exir.scalar_type import ScalarType
from torch._subclasses.fake_tensor import FakeTensorMode


class TestRefImplementations(unittest.TestCase):
    def test_sdpa_bitwise_ring_mask_matches_visible_slots(self) -> None:
        for dtype in (torch.int32, torch.int64):
            for capacity in (8, 16, 24, 2048, 4096):
                positions = torch.tensor(
                    [0, 1, 7, 8, capacity - 1, capacity, 3 * capacity + 5],
                    dtype=dtype,
                )
                for window in (1, min(9, capacity), capacity):
                    with self.subTest(dtype=dtype, capacity=capacity, window=window):
                        expected = torch.full(
                            (positions.numel(), capacity // 8), 255, dtype=torch.uint8
                        )
                        for row, position in enumerate(positions.tolist()):
                            for key in range(
                                max(0, position - window + 1), position + 1
                            ):
                                slot = key % capacity
                                expected[row, slot // 8] &= 255 ^ (1 << (slot % 8))
                        actual = torch.ops.cadence.sdpa_bitwise_ring_mask_gen.default(
                            positions, window, capacity
                        )
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                        meta = torch.ops.cadence.sdpa_bitwise_ring_mask_gen.default(
                            positions.to("meta"), window, capacity
                        )
                        self.assertEqual(meta.shape, expected.shape)
                        self.assertEqual(meta.dtype, torch.uint8)

    def test_sdpa_bitwise_ring_mask_empty_and_large_positions(self) -> None:
        empty = torch.ops.cadence.sdpa_bitwise_ring_mask_gen.default(
            torch.empty(0, dtype=torch.int64), 4, 16
        )
        self.assertEqual(tuple(empty.shape), (0, 2))
        actual = torch.ops.cadence.sdpa_bitwise_ring_mask_gen.default(
            torch.tensor([torch.iinfo(torch.int64).max]), 4, 16
        )
        torch.testing.assert_close(
            actual, torch.tensor([[255, 15]], dtype=torch.uint8), rtol=0, atol=0
        )

    def test_sdpa_bitwise_causal_mask_bounded_returns_full_mask(self) -> None:
        # The kernel writes only the first 32 keys; the keys past them stay
        # masked in the reference.
        actual = torch.ops.cadence.sdpa_bitwise_causal_mask_gen_bounded.default(
            torch.tensor([0, 16], dtype=torch.int32), 48, 16
        )
        torch.testing.assert_close(
            actual,
            torch.tensor(
                [[254, 255, 255, 255, 255, 255], [0, 0, 254, 255, 255, 255]],
                dtype=torch.uint8,
            ),
            rtol=0,
            atol=0,
        )
        large = torch.ops.cadence.sdpa_bitwise_causal_mask_gen_bounded.default(
            torch.tensor([torch.iinfo(torch.int64).max]), 16, 64
        )
        torch.testing.assert_close(
            large, torch.tensor([[0, 0]], dtype=torch.uint8), rtol=0, atol=0
        )
        empty = torch.ops.cadence.sdpa_bitwise_causal_mask_gen_bounded.default(
            torch.empty(0, dtype=torch.int64), 48, 16
        )
        self.assertEqual(tuple(empty.shape), (0, 6))

    def test_sdpa_bitwise_ring_mask_rejects_invalid_inputs(self) -> None:
        for device in ("cpu", "meta"):
            cases = [
                (torch.zeros(1, dtype=torch.float32, device=device), 4, 16),
                (torch.zeros((1, 1), dtype=torch.int64, device=device), 4, 16),
                (torch.zeros(1, dtype=torch.int64, device=device), 0, 16),
                (torch.zeros(1, dtype=torch.int64, device=device), 17, 16),
                (torch.zeros(1, dtype=torch.int64, device=device), 4, 0),
                (torch.zeros(1, dtype=torch.int64, device=device), 4, 15),
            ]
            for positions, window, capacity in cases:
                with self.subTest(device=device, window=window, capacity=capacity):
                    with self.assertRaises((AssertionError, RuntimeError)):
                        torch.ops.cadence.sdpa_bitwise_ring_mask_gen.default(
                            positions, window, capacity
                        )
        with self.assertRaises(AssertionError):
            torch.ops.cadence.sdpa_bitwise_ring_mask_gen.default(
                torch.tensor([-1], dtype=torch.int64), 4, 16
            )

    @expand(
        [
            ("basic_int8", 0.42, -1.0, 2.0, -7, 7, torch.int8, 0),
            ("basic_int16", 0.42, -1.0, 5.0, -6, 7, torch.int16, -3),
        ]
    )
    def test_quantize_per_tensor(
        self,
        name: str,
        input_value: float,
        f_min: float,
        f_max: float,
        q_min: int,
        q_max: int,
        target_dtype: torch.dtype,
        expected_value: int,
    ) -> None:
        input_tensor = torch.tensor([input_value])
        scale = (f_max - f_min) / (q_max - q_min)
        zero_point = round(-f_min * 1 / scale) + q_min
        expected_output = torch.tensor([expected_value], dtype=target_dtype)

        output = torch.ops.cadence.quantize_per_tensor(
            input_tensor, scale, zero_point, q_min, q_max, target_dtype
        )

        self.assertEqual(
            output.dtype, expected_output.dtype, f"Dtype mismatch in {name}"
        )
        self.assertTrue(
            torch.equal(output, expected_output),
            f"Values don't match in {name}: got {output}, expected {expected_output}",
        )

    @expand(
        [
            # Signed quantization ranges
            ("signed_range0_int8", 0, -1.0, 2.0, -7, 7, torch.int8, 0.428),
            ("signed_range0_int16", 0, -1.0, 2.0, -7, 7, torch.int16, 0.428),
            ("signed_range0_int32", 0, -1.0, 2.0, -7, 7, torch.int32, 0.428),
            ("signed_range1_int8", -3, -1.0, 5.0, -6, 7, torch.int8, 0.461),
            ("signed_range1_int16", -3, -1.0, 5.0, -6, 7, torch.int16, 0.461),
            ("signed_range1_int32", -3, -1.0, 5.0, -6, 7, torch.int32, 0.461),
            # Unsigned quantization ranges
            ("unsigned_range0_uint8", 3, -1.0, 2.0, 0, 7, torch.uint8, 0.428),
            ("unsigned_range0_uint16", 3, -1.0, 2.0, 0, 7, torch.uint16, 0.428),
            ("unsigned_range1_uint8", 4, -1.0, 5.0, 3, 7, torch.uint8, 0.0),
            ("unsigned_range1_uint16", 4, -1.0, 5.0, 3, 7, torch.uint16, 0.0),
        ]
    )
    def test_dequantize_per_tensor(
        self,
        name: str,
        input_value: int,
        f_min: float,
        f_max: float,
        q_min: int,
        q_max: int,
        input_dtype: torch.dtype,
        expected_value: int,
    ) -> None:
        input_tensor = torch.tensor([input_value], dtype=input_dtype)
        scale = (f_max - f_min) / (q_max - q_min)
        zero_point = round(-f_min / scale) + q_min
        expected_output = torch.tensor([expected_value], dtype=torch.float32)

        output = torch.ops.cadence.dequantize_per_tensor(
            input_tensor, scale, zero_point, q_min, q_max, input_tensor.dtype
        )

        self.assertEqual(
            output.dtype, expected_output.dtype, f"Dtype mismatch in {name}"
        )
        self.assertTrue(
            torch.allclose(output, expected_output, rtol=0.001, atol=0.001),
            f"Values don't match in {name}: got {output}, expected {expected_output}",
        )

    @expand(
        [
            ("int8", 5, 0.8, 4, 5, 0.8, 4, 0.8, 4, 6, torch.int8),
            ("int16", 5, 0.8, 4, 5, 0.8, 4, 0.8, 4, 6, torch.int16),
            ("uint8", 5, 0.8, 4, 5, 0.8, 4, 0.8, 4, 6, torch.uint8),
        ]
    )
    def test_quantized_add_per_tensor(
        self,
        name: str,
        X: int,
        X_scale: float,
        X_zero_point: int,
        Y: int,
        Y_scale: float,
        Y_zero_point: int,
        out_scale: float,
        out_zero_point: int,
        expected_value: int,
        dtype: torch.dtype,
    ) -> None:
        X_tensor = torch.tensor([X], dtype=dtype)
        Y_tensor = torch.tensor([Y], dtype=dtype)
        expected_output = torch.tensor([expected_value], dtype=dtype)

        if dtype == torch.int8:
            quantized_add_per_tensor = (
                torch.ops.cadence.quantized_add_asym8sxasym8s_asym8s.per_tensor
            )
        elif dtype == torch.uint8:
            quantized_add_per_tensor = (
                torch.ops.cadence.quantized_add_asym8uxasym8u_asym8u.per_tensor
            )
        else:
            quantized_add_per_tensor = torch.ops.cadence.quantized_add.per_tensor
        output = quantized_add_per_tensor(
            X_tensor,
            X_scale,
            X_zero_point,
            Y_tensor,
            Y_scale,
            Y_zero_point,
            out_scale,
            out_zero_point,
        )

        self.assertTrue(
            torch.equal(output, expected_output),
            f"Values don't match in {name}: got {output}, expected {expected_output}",
        )

    @expand(
        [
            # Test case 1: 1x2 input, 1x2 weight (1 output feature)
            *[
                (
                    torch.Size([1, 2]),  # src_shape: 1 sample, 2 input features
                    torch.Size(
                        [1, 2]
                    ),  # weight_shape: 1 output feature, 2 input features
                    0,  # in_zero_point
                    torch.tensor([0, 0], dtype=dtype),  # weight_zero_point
                    torch.tensor(
                        [1073741824], dtype=torch.int32
                    ),  # out_multiplier (0.5 * 2^31)
                    torch.tensor([0], dtype=torch.int32),  # out_shift
                    0,  # out_zero_point
                    torch.tensor([[0]], dtype=dtype),  # expected_output
                    per_tensor,
                    False,
                    False,
                )
                for (per_tensor, dtype) in (
                    (False, torch.int8),
                    (True, torch.int8),
                    (True, torch.uint8),
                    (True, torch.int16),
                    (False, torch.int16),
                )
            ],
            # Test case 2: 1x3 input, 2x3 weight (2 output features)
            *[
                (
                    torch.Size([1, 3]),  # src_shape: 1 sample, 3 input features
                    torch.Size(
                        [2, 3]
                    ),  # weight_shape: 2 output features, 3 input features
                    0,  # in_zero_point
                    torch.tensor([0, 0, 0], dtype=dtype),  # weight_zero_point
                    torch.tensor(
                        [1073741824], dtype=torch.int32
                    ),  # out_multiplier (0.5 * 2^31)
                    torch.tensor([0], dtype=torch.int32),  # out_shift
                    0,  # out_zero_point
                    torch.tensor([[2, 8]], dtype=dtype),  # expected_output
                    per_tensor,
                    False,
                    False,
                )
                for (per_tensor, dtype) in (
                    (False, torch.int8),
                    (True, torch.int8),
                    (False, torch.int16),
                    (True, torch.int16),
                )
            ],
            *[
                (
                    torch.Size([1, 3]),  # src_shape: 1 sample, 3 input features
                    torch.Size(
                        [2, 3]
                    ),  # weight_shape: 2 output features, 3 input features
                    0,  # in_zero_point
                    torch.tensor([0, 0, 0], dtype=dtype),  # weight_zero_point
                    torch.tensor(
                        [1073741824], dtype=torch.int32
                    ),  # out_multiplier (0.5 * 2^31)
                    torch.tensor([0], dtype=torch.int32),  # out_shift
                    0,  # out_zero_point
                    torch.tensor([[2, 8]], dtype=dtype),  # expected_output
                    per_tensor,
                    False,
                    False,
                )
                for (per_tensor, dtype) in (
                    (False, torch.uint8),
                    (True, torch.uint8),
                )
            ],
            # Test case 3: Batch case with different dimensions
            *[
                (
                    torch.Size([1, 2, 2]),  # src_shape: batch=1, seq=2, features=2
                    torch.Size(
                        [3, 2]
                    ),  # weight_shape: 3 output features, 2 input features
                    0,  # in_zero_point
                    torch.tensor([0, 0], dtype=dtype),  # weight_zero_point
                    torch.tensor(
                        [1073741824], dtype=torch.int32
                    ),  # out_multiplier (0.5 * 2^31)
                    torch.tensor([0], dtype=torch.int32),  # out_shift
                    0,  # out_zero_point
                    torch.tensor(
                        [[[0, 2, 4], [2, 7, 12]]], dtype=dtype
                    ),  # expected_output
                    per_tensor,
                    False,
                    False,
                )
                for (per_tensor, dtype) in (
                    (False, torch.int8),
                    (True, torch.int8),
                    (False, torch.int16),
                    (True, torch.int16),
                )
            ],
            # Test case 4: Non-zero zero points
            *[
                (
                    torch.Size([1, 2]),  # src_shape: 1 sample, 2 input features
                    torch.Size(
                        [2, 2]
                    ),  # weight_shape: 2 output feature, 1 input feature
                    2,  # in_zero_point
                    torch.tensor([1, 1], dtype=dtype),  # weight_zero_point
                    torch.tensor(
                        [268435456], dtype=torch.int32
                    ),  # out_multiplier (0.125 * 2^31)
                    torch.tensor([0], dtype=torch.int32),  # out_shift
                    1,  # out_zero_point
                    torch.tensor([[1, 1]], dtype=dtype),  # expected_output
                    per_tensor,
                    False,
                    False,
                )
                for (per_tensor, dtype) in (
                    (False, torch.int8),
                    (True, torch.int8),
                    (False, torch.int16),
                    (True, torch.int16),
                    # (True, torch.uint8),
                )
            ],
            # Test case 5: Non-uniform weight zero points
            *[
                (
                    torch.Size([1, 2]),  # src_shape: 1 sample, 2 input features
                    torch.Size(
                        [2, 2]
                    ),  # weight_shape: 2 output feature, 1 input feature
                    2,  # in_zero_point
                    torch.tensor([1, 2], dtype=dtype),  # weight_zero_point
                    torch.tensor(
                        [268435456], dtype=torch.int32
                    ),  # out_multiplier (0.125 * 2^31)
                    torch.tensor([0], dtype=torch.int32),  # out_shift
                    1,  # out_zero_point
                    torch.tensor([[1, 1]], dtype=dtype),  # expected_output
                    False,
                    False,
                    False,
                )
                for dtype in (
                    torch.int8,
                    torch.int16,
                )
            ],
            # Test case 6: Non-zero out_shift (shift=1)
            *[
                (
                    torch.Size([1, 2]),  # src_shape: 1 sample, 2 input features
                    torch.Size(
                        [2, 2]
                    ),  # weight_shape: 2 output features, 2 input features
                    2,  # in_zero_point
                    torch.tensor([1, 1], dtype=dtype),  # weight_zero_point
                    torch.tensor(
                        [268435456], dtype=torch.int32
                    ),  # out_multiplier (0.125 * 2^31)
                    torch.tensor(
                        [1], dtype=torch.int32
                    ),  # out_shift (shift=1, doubles the scale)
                    1,  # out_zero_point
                    torch.tensor([[1, 0]], dtype=dtype),  # expected_output
                    per_tensor,
                    False,
                    False,
                )
                for (per_tensor, dtype) in (
                    (False, torch.int8),
                    (True, torch.int8),
                    (False, torch.int16),
                    (True, torch.int16),
                )
            ],
            *[
                (
                    torch.Size([1, 2]),  # src_shape: 1 sample, 2 input features
                    torch.Size(
                        [2, 2]
                    ),  # weight_shape: 2 output features, 2 input features
                    2,  # in_zero_point
                    torch.tensor([1, 1], dtype=dtype),  # weight_zero_point
                    torch.tensor(
                        [268435456], dtype=torch.int32
                    ),  # out_multiplier (0.125 * 2^31)
                    torch.tensor(
                        [1], dtype=torch.int32
                    ),  # out_shift (shift=1, doubles the scale)
                    1,  # out_zero_point
                    torch.tensor([[1, 0]], dtype=dtype),  # expected_output
                    per_tensor,
                    matmul,
                    transposed_matmul,
                )
                for (matmul, transposed_matmul) in ((True, False), (True, True))
                for (per_tensor, dtype) in ((True, torch.int8), (True, torch.int16))
            ],
            *[
                (
                    torch.Size([2, 1, 2]),  # src_shape: 1 sample, 2 input features
                    torch.Size(
                        [2, 2, 2]
                    ),  # weight_shape: 2 output features, 2 input features
                    2,  # in_zero_point
                    torch.tensor([1, 1], dtype=dtype),  # weight_zero_point
                    torch.tensor(
                        [268435456], dtype=torch.int32
                    ),  # out_multiplier (0.125 * 2^31)
                    torch.tensor(
                        [1], dtype=torch.int32
                    ),  # out_shift (shift=1, doubles the scale)
                    1,  # out_zero_point
                    torch.tensor([[[1, 0]], [[2, 3]]], dtype=dtype),  # expected_output
                    per_tensor,
                    matmul,
                    transposed_matmul,
                )
                for (matmul, transposed_matmul) in ((True, False), (True, True))
                for (per_tensor, dtype) in ((True, torch.int8),)
            ],
        ]
    )
    def test_quantized_linear(
        self,
        src_shape: torch.Size,
        weight_shape: torch.Size,
        in_zero_point: int,
        weight_zero_point: torch.Tensor,
        out_multiplier: torch.Tensor,
        out_shift: torch.Tensor,
        out_zero_point: int,
        expected_output: torch.Tensor,
        per_tensor: bool,
        matmul: bool,
        transposed_matmul: bool,
    ) -> None:
        if not per_tensor and matmul:
            self.skipTest("Only per_tensor supported for matmul")

        src = (
            torch.arange(np.prod(src_shape))
            .reshape(src_shape)
            .to(expected_output.dtype)
        )
        weight = (
            torch.arange(np.prod(weight_shape))
            .reshape(weight_shape)
            .to(expected_output.dtype)
        )
        if matmul and not transposed_matmul:
            weight = weight.transpose(-1, -2)

        if per_tensor:
            weight_zero_point = weight_zero_point[0]
            out_multiplier = out_multiplier[0]
            out_shift = out_shift[0]

        if per_tensor:
            match expected_output.dtype:
                case torch.int8:
                    if matmul:
                        linear_ops = (
                            # Doesn't have per tensor name, but it is per tensor
                            torch.ops.cadence.quantized_matmul_asym8sxasym8s_asym8s,
                        )
                    else:
                        linear_ops = (
                            torch.ops.cadence.quantized_linear_asym8sxasym8s_asym8s.per_tensor,
                            torch.ops.cadence.quantized_fully_connected_asym8sxasym8s_asym8s.per_tensor,
                        )
                case torch.uint8:
                    if matmul:
                        linear_ops = (
                            torch.ops.cadence.quantized_matmul_asym8uxasym8u_asym8u,
                        )
                    else:
                        linear_ops = (
                            torch.ops.cadence.quantized_linear_asym8uxasym8u_asym8u.per_tensor,
                            torch.ops.cadence.quantized_fully_connected_asym8uxasym8u_asym8u.per_tensor,
                        )
                case _:
                    if matmul:
                        linear_ops = (torch.ops.cadence.quantized_matmul,)
                    else:
                        linear_ops = (
                            torch.ops.cadence.quantized_linear.per_tensor,
                            torch.ops.cadence.quantized_fully_connected.per_tensor,
                        )
        else:
            linear_ops = (
                torch.ops.cadence.quantized_linear,
                torch.ops.cadence.quantized_fully_connected,
            )

        for linear_op in linear_ops:
            # Get the function name for linear_op for debugging
            op_name = (
                linear_op.__name__ if hasattr(linear_op, "__name__") else str(linear_op)
            )
            if matmul:
                assert "quantized_matmul" in op_name
                output = linear_op(
                    src,
                    in_zero_point,
                    weight,
                    weight_zero_point,
                    None,
                    out_multiplier,
                    out_shift,
                    out_zero_point,
                    transposed_matmul,
                )
            else:
                assert (
                    "quantized_linear" in op_name
                    or "quantized_fully_connected" in op_name
                )
                bias = torch.arange(weight_shape[0]).to(torch.int32)
                output = linear_op(
                    src,
                    weight,
                    bias,
                    in_zero_point,
                    weight_zero_point,
                    out_multiplier,
                    out_shift,
                    out_zero_point,
                    typing.cast(torch.Tensor, None),
                )

            self.assertTrue(output.dtype == expected_output.dtype, "Dtype mismatch")

            self.assertTrue(
                torch.equal(output, expected_output),
                f"Values don't match: got {output}, expected {expected_output}",
            )

    def test_quantized_linear_per_channel(self) -> None:
        """Per-channel requant applies a distinct scale to each output row.

        Two output channels are given deliberately different multipliers, so a
        per-tensor implementation (which would apply channel 0's scale to both)
        cannot produce this result.
        """
        src = torch.tensor([[4, 8]], dtype=torch.int8)
        weight = torch.tensor([[2, 0], [0, 2]], dtype=torch.int8)
        bias = torch.zeros(2, dtype=torch.int32)
        # channel 0 requantizes at half the rate of channel 1
        out_multiplier = torch.tensor([1 << 30, 1 << 30], dtype=torch.int32)
        out_shift = torch.tensor([0, 1], dtype=torch.int32)
        weight_zero_point = torch.zeros(2, dtype=torch.int32)

        output = torch.ops.cadence.quantized_linear(
            src,
            weight,
            bias,
            0,  # in_zero_point
            weight_zero_point,
            out_multiplier,
            out_shift,
            0,  # out_zero_point
            typing.cast(torch.Tensor, None),
        )

        # accumulators are [8, 16]; requant scale is m/2^31 * 2^shift, so
        # channel 0 scales by 0.5 and channel 1 by 1.0
        expected = torch.tensor([[4, 16]], dtype=torch.int8)
        self.assertEqual(output.dtype, torch.int8)
        self.assertTrue(
            torch.equal(output, expected),
            f"Values don't match: got {output}, expected {expected}",
        )

    def test_quantized_linear_per_channel_zero_point(self) -> None:
        """A per-channel weight zero point is applied down output rows."""
        src = torch.tensor([[1, 1]], dtype=torch.int8)
        weight = torch.zeros((2, 2), dtype=torch.int8)
        bias = torch.zeros(2, dtype=torch.int32)
        # subtracting these zero points turns the zero weights into -1 and -2
        weight_zero_point = torch.tensor([1, 2], dtype=torch.int32)
        out_multiplier = torch.tensor([1 << 30, 1 << 30], dtype=torch.int32)
        out_shift = torch.tensor([1, 1], dtype=torch.int32)

        output = torch.ops.cadence.quantized_linear(
            src,
            weight,
            bias,
            0,
            weight_zero_point,
            out_multiplier,
            out_shift,
            0,
            typing.cast(torch.Tensor, None),
        )

        # accumulators are [-2, -4], requant scale is 1.0 for both channels
        expected = torch.tensor([[-2, -4]], dtype=torch.int8)
        self.assertTrue(
            torch.equal(output, expected),
            f"Values don't match: got {output}, expected {expected}",
        )

    def test_quantized_conv2d_nchw_per_channel_bias_scale(self) -> None:
        """A per-output-channel bias_scale is applied down the channel axis.

        Both output channels share an accumulator but are given different bias
        scales, so a per-tensor implementation (which would use channel 0's
        scale for both) cannot produce this result.
        """
        # [N, C, H, W] = [1, 1, 1, 3]
        input_tensor = torch.tensor([[[[1, 2, 3]]]], dtype=torch.int8)
        # [OC, IC, KH, KW] = [2, 1, 1, 2], both channels sum two neighbours
        weight = torch.tensor([[[[1, 1]]], [[[1, 1]]]], dtype=torch.int8)
        bias = torch.zeros(2, dtype=torch.int32)
        weight_zero_point = torch.zeros(2, dtype=torch.int32)
        bias_scale = torch.tensor([1.0, 2.0])
        out_multiplier = torch.tensor([1 << 30, 1 << 30], dtype=torch.int32)
        out_shift = torch.zeros(2, dtype=torch.int32)

        output = torch.ops.cadence.quantized_conv2d_nchw(
            input_tensor,
            weight,
            bias,
            (1, 1),
            (0, 0),
            (1, 1),
            1,  # groups
            0,  # in_zero_point
            weight_zero_point,
            bias_scale,
            1.0,  # output_scale
            0,  # output_zero_point
            out_multiplier,
            out_shift,
        )

        # accumulators are [3, 5] on both channels; channel 1 is scaled by 2
        expected = torch.tensor([[[[3, 5]], [[6, 10]]]], dtype=torch.int8)
        self.assertEqual(output.dtype, torch.int8)
        self.assertTrue(
            torch.equal(output, expected),
            f"Values don't match: got {output}, expected {expected}",
        )

    def test_quantized_conv1d_ncl_per_channel_weight_zero_point(self) -> None:
        """A per-channel weight zero point is subtracted per output channel."""
        # [N, C, L] = [1, 1, 2]
        input_tensor = torch.tensor([[[1, 1]]], dtype=torch.int8)
        # [OC, IC, K] = [2, 1, 2], all-zero weights so only the zero point acts
        weight = torch.zeros((2, 1, 2), dtype=torch.int8)
        bias = torch.zeros(2, dtype=torch.int32)
        weight_zero_point = torch.tensor([1, 2], dtype=torch.int32)
        bias_scale = torch.ones(2)
        out_multiplier = torch.tensor([1 << 30, 1 << 30], dtype=torch.int32)
        out_shift = torch.zeros(2, dtype=torch.int32)

        output = torch.ops.cadence.quantized_conv1d_ncl(
            input_tensor,
            weight,
            bias,
            (1,),
            (0,),
            (1,),
            1,
            0,
            weight_zero_point,
            bias_scale,
            1.0,
            0,
            out_multiplier,
            out_shift,
        )

        # weights become -1 and -2 after subtracting the zero points
        expected = torch.tensor([[[-2], [-4]]], dtype=torch.int8)
        self.assertTrue(
            torch.equal(output, expected),
            f"Values don't match: got {output}, expected {expected}",
        )

    def test_quantized_conv1d_nlc_per_channel_matches_ncl(self) -> None:
        """The channel-last variant must agree with NCL on the same data."""
        input_ncl = torch.randint(-8, 8, (1, 3, 5), dtype=torch.int8)
        weight_ncl = torch.randint(-4, 4, (2, 3, 2), dtype=torch.int8)
        bias = torch.zeros(2, dtype=torch.int32)
        weight_zero_point = torch.tensor([1, -1], dtype=torch.int32)
        bias_scale = torch.tensor([0.02, 0.05])
        out_multiplier = torch.tensor([1 << 30, 1 << 30], dtype=torch.int32)
        out_shift = torch.zeros(2, dtype=torch.int32)
        common = (bias, (1,), (0,), (1,), 1, 0, weight_zero_point, bias_scale, 0.1, 0)

        out_ncl = torch.ops.cadence.quantized_conv1d_ncl(
            input_ncl, weight_ncl, *common, out_multiplier, out_shift
        )
        out_nlc = torch.ops.cadence.quantized_conv1d_nlc(
            input_ncl.permute(0, 2, 1).contiguous(),
            weight_ncl.permute(0, 2, 1).contiguous(),
            *common,
            out_multiplier,
            out_shift,
        )

        self.assertTrue(
            torch.equal(out_nlc.permute(0, 2, 1).contiguous(), out_ncl),
            f"NLC and NCL disagree: {out_nlc} vs {out_ncl}",
        )

    def test_quantized_conv_per_channel_beats_flattened_qparams(self) -> None:
        """Per-channel must actually track a channel-skewed weight distribution.

        One output channel has a far larger dynamic range than the other. Reusing
        channel 0's scale for both loses the small channel, so this fails if the
        qparam vectors are ever collapsed to a scalar.
        """
        torch.manual_seed(0)
        in_channels, out_channels, length, kernel = 3, 2, 8, 3
        input_scale = 0.05
        out_scale = 0.05

        input_q = torch.randint(-32, 32, (1, in_channels, length), dtype=torch.int8)
        weight_q = torch.randint(
            -100, 100, (out_channels, in_channels, kernel), dtype=torch.int8
        )
        bias = torch.zeros(out_channels, dtype=torch.int32)
        # channel 1's weights are 50x smaller in real terms than channel 0's
        weight_scales = torch.tensor([0.5, 0.01])
        bias_scales = weight_scales * input_scale
        weight_zero_point = torch.zeros(out_channels, dtype=torch.int32)
        multiplier, shift = quantize_tensor_multiplier(bias_scales / out_scale)

        reference = torch.nn.functional.conv1d(
            input_q.float() * input_scale,
            weight_q.float() * weight_scales.view(-1, 1, 1),
        )
        conv_args = ((1,), (0,), (1,), 1, 0)

        per_channel = torch.ops.cadence.quantized_conv1d_ncl(
            input_q,
            weight_q,
            bias,
            *conv_args,
            weight_zero_point,
            bias_scales,
            out_scale,
            0,
            multiplier.to(torch.int32),
            shift.to(torch.int32),
        )
        flattened = bias_scales[0].expand(out_channels).contiguous()
        per_tensor = torch.ops.cadence.quantized_conv1d_ncl(
            input_q,
            weight_q,
            bias,
            *conv_args,
            weight_zero_point,
            flattened,
            out_scale,
            0,
            multiplier.to(torch.int32),
            shift.to(torch.int32),
        )

        pc_err = (per_channel.float() * out_scale - reference).abs().mean()
        pt_err = (per_tensor.float() * out_scale - reference).abs().mean()
        self.assertLess(
            pc_err, pt_err, f"per-channel ({pc_err}) should beat flattened ({pt_err})"
        )

    def test_quantized_conv_per_channel_rejects_mismatched_length(self) -> None:
        """A qparam vector that does not match the output channels is a bug."""
        with self.assertRaisesRegex(ValueError, "expected 1 or 2"):
            torch.ops.cadence.quantized_conv1d_ncl(
                torch.zeros((1, 1, 4), dtype=torch.int8),
                torch.zeros((2, 1, 2), dtype=torch.int8),
                torch.zeros(2, dtype=torch.int32),
                (1,),
                (0,),
                (1,),
                1,
                0,
                torch.zeros(2, dtype=torch.int32),
                torch.ones(3),  # three scales for two output channels
                1.0,
                0,
                torch.tensor([1 << 30, 1 << 30], dtype=torch.int32),
                torch.zeros(2, dtype=torch.int32),
            )

    def test_quantized_conv2d_nhwc_per_channel_bias_scale(self) -> None:
        """Channel-last convs have to broadcast bias_scale over the channel axis.

        The NHWC accumulator is [N, H, W, C], not [N, C, H, W], so a helper that
        reshapes bias_scale for NCHW would pick the wrong axis and either raise
        or silently apply the wrong scale to every channel. Distinct scales per
        output channel make that visible.
        """
        # NHWC: [N=1, H=1, W=3, C=1]; single input channel so accumulators are
        # trivially equal across the two output channels, and any per-channel
        # scale difference in the result must come from bias_scale.
        input_nhwc = torch.tensor([[[[1], [2], [3]]]], dtype=torch.int8)
        # NHWC weight layout is [OC, KH, KW, IC] = [2, 1, 2, 1], all-ones so
        # each output position sums two neighbouring input positions.
        weight = torch.tensor([[[[1], [1]]], [[[1], [1]]]], dtype=torch.int8)
        bias = torch.zeros(2, dtype=torch.int32)
        weight_zero_point = torch.zeros(2, dtype=torch.int32)
        bias_scale = torch.tensor([1.0, 3.0])
        out_multiplier = torch.tensor([1 << 30, 1 << 30], dtype=torch.int32)
        out_shift = torch.zeros(2, dtype=torch.int32)

        output = torch.ops.cadence.quantized_conv2d_nhwc(
            input_nhwc,
            weight,
            bias,
            (1, 1),
            (0, 0),
            (1, 1),
            1,  # groups
            0,  # in_zero_point
            weight_zero_point,
            bias_scale,
            1.0,  # output_scale
            0,  # output_zero_point
            out_multiplier,
            out_shift,
        )

        # Per position accumulators are [3, 5]; channel 1 is scaled by 3.
        # Expected NHWC layout [N=1, H=1, W=2, C=2]:
        #   pos 0 -> [3*1, 3*3] = [3, 9]
        #   pos 1 -> [5*1, 5*3] = [5, 15]
        expected = torch.tensor([[[[3, 9], [5, 15]]]], dtype=torch.int8)
        self.assertEqual(output.dtype, torch.int8)
        self.assertTrue(
            torch.equal(output, expected),
            f"Values don't match: got {output}, expected {expected}",
        )

    def test_quantized_depthwise_conv1d_ncl_per_channel(self) -> None:
        """The new ``.default`` overload for depthwise NCL takes per-channel qparams.

        Depthwise means groups == channels, so each output channel has its own
        (weight_zero_point, bias_scale). Distinct values per channel means a
        broadcast of channel 0 would give the wrong answer for channels 1..N.
        """
        channels = 3
        # NCL: [N=1, C=3, L=2]
        input_tensor = torch.tensor([[[1, 1], [1, 1], [1, 1]]], dtype=torch.int8)
        # Depthwise weights: [OC=3, IC/groups=1, K=2], all-zero so only the
        # weight_zero_point drives the accumulator.
        weight = torch.zeros((channels, 1, 2), dtype=torch.int8)
        bias = torch.zeros(channels, dtype=torch.int32)
        # Subtracting these zero points turns 0-valued weights into -1, -2, -3.
        weight_zero_point = torch.tensor([1, 2, 3], dtype=torch.int32)
        bias_scale = torch.tensor([1.0, 2.0, 3.0])
        out_multiplier = torch.tensor([1 << 30, 1 << 30, 1 << 30], dtype=torch.int32)
        out_shift = torch.zeros(channels, dtype=torch.int32)

        output = torch.ops.cadence.quantized_depthwise_conv1d_ncl(
            input_tensor,
            weight,
            bias,
            (1,),
            (0,),
            (1,),
            channels,  # groups == channels for depthwise
            0,
            weight_zero_point,
            bias_scale,
            1.0,
            0,
            out_multiplier,
            out_shift,
        )

        # Each output channel c contributes acc = sum(-wzp[c] * input) = -2*wzp[c],
        # then times bias_scale[c]. Channels: [-2*1*1, -2*2*2, -2*3*3] = [-2, -8, -18]
        expected = torch.tensor([[[-2], [-8], [-18]]], dtype=torch.int8)
        self.assertEqual(output.dtype, torch.int8)
        self.assertTrue(
            torch.equal(output, expected),
            f"Values don't match: got {output}, expected {expected}",
        )

    def test_quantized_depthwise_conv1d_nlc_per_channel_matches_ncl(self) -> None:
        """NLC depthwise must agree with NCL depthwise on the same data."""
        torch.manual_seed(0)
        channels = 3
        length = 5
        kernel = 2

        input_ncl = torch.randint(-4, 4, (1, channels, length), dtype=torch.int8)
        # [OC, IC/groups=1, K]
        weight_ncl = torch.randint(-3, 3, (channels, 1, kernel), dtype=torch.int8)
        bias = torch.zeros(channels, dtype=torch.int32)
        weight_zero_point = torch.tensor([1, -1, 2], dtype=torch.int32)
        bias_scale = torch.tensor([0.02, 0.05, 0.1])
        out_multiplier = torch.tensor([1 << 30, 1 << 30, 1 << 30], dtype=torch.int32)
        out_shift = torch.zeros(channels, dtype=torch.int32)
        common = (
            bias,
            (1,),
            (0,),
            (1,),
            channels,  # groups
            0,
            weight_zero_point,
            bias_scale,
            0.1,
            0,
        )

        out_ncl = torch.ops.cadence.quantized_depthwise_conv1d_ncl(
            input_ncl, weight_ncl, *common, out_multiplier, out_shift
        )
        # NLC layouts: input [N, L, C], weight [OC, K, IC/groups].
        out_nlc = torch.ops.cadence.quantized_depthwise_conv1d_nlc(
            input_ncl.permute(0, 2, 1).contiguous(),
            weight_ncl.permute(0, 2, 1).contiguous(),
            *common,
            out_multiplier,
            out_shift,
        )

        self.assertTrue(
            torch.equal(out_nlc.permute(0, 2, 1).contiguous(), out_ncl),
            f"NLC and NCL depthwise disagree: {out_nlc} vs {out_ncl}",
        )

    def test_quantized_conv2d_nhwc_per_channel_beats_flattened_qparams(self) -> None:
        """The whole point of per-channel: a channel-skewed conv2d needs it.

        Same reasoning as the per-channel-beats-flattened conv1d test, but along
        the NHWC path so both channel-first and channel-last go through the
        per-channel branch of _broadcast_over_channels with distinct scales.
        """
        torch.manual_seed(0)
        in_channels, out_channels = 3, 2
        input_scale = 0.05
        out_scale = 0.05

        input_nchw = torch.randint(-32, 32, (1, in_channels, 5, 5), dtype=torch.int8)
        weight = torch.randint(
            -100, 100, (out_channels, in_channels, 3, 3), dtype=torch.int8
        )
        bias = torch.zeros(out_channels, dtype=torch.int32)
        weight_scales = torch.tensor([0.5, 0.01])
        bias_scales = weight_scales * input_scale
        weight_zero_point = torch.zeros(out_channels, dtype=torch.int32)
        multiplier, shift = quantize_tensor_multiplier(bias_scales / out_scale)

        reference = torch.nn.functional.conv2d(
            input_nchw.float() * input_scale,
            weight.float() * weight_scales.view(-1, 1, 1, 1),
        )
        # NHWC needs input [N, H, W, C] and weight [OC, H, W, IC].
        input_nhwc = input_nchw.permute(0, 2, 3, 1).contiguous()
        weight_nhwc = weight.permute(0, 2, 3, 1).contiguous()

        per_channel = torch.ops.cadence.quantized_conv2d_nhwc(
            input_nhwc,
            weight_nhwc,
            bias,
            (1, 1),
            (0, 0),
            (1, 1),
            1,
            0,
            weight_zero_point,
            bias_scales,
            out_scale,
            0,
            multiplier.to(torch.int32),
            shift.to(torch.int32),
        )
        flattened = bias_scales[0].expand(out_channels).contiguous()
        per_tensor = torch.ops.cadence.quantized_conv2d_nhwc(
            input_nhwc,
            weight_nhwc,
            bias,
            (1, 1),
            (0, 0),
            (1, 1),
            1,
            0,
            weight_zero_point,
            flattened,
            out_scale,
            0,
            multiplier.to(torch.int32),
            shift.to(torch.int32),
        )

        # NHWC output is [N, H, W, C]; the reference is NCHW, so bring both to
        # NCHW before comparing.
        per_channel_nchw = per_channel.permute(0, 3, 1, 2).contiguous()
        per_tensor_nchw = per_tensor.permute(0, 3, 1, 2).contiguous()
        pc_err = (per_channel_nchw.float() * out_scale - reference).abs().mean()
        pt_err = (per_tensor_nchw.float() * out_scale - reference).abs().mean()
        self.assertLess(
            pc_err,
            pt_err,
            f"per-channel ({pc_err}) should beat flattened ({pt_err})",
        )

    @expand(
        [
            # Test case 1: Simple case with int8, zero mean input
            (
                torch.tensor(
                    [[-1, 1]], dtype=torch.int8
                ),  # input: dequantized to [-0.1, 0.1]
                0.1,  # X_scale
                0,  # X_zero_point
                [2],  # normalized_shape (last dimension)
                torch.tensor([1.0, 1.0]),  # weight
                torch.tensor([0.0, 0.0]),  # bias
                1e-5,  # eps
                0.1,  # output_scale
                0,  # output_zero_point
                torch.int8,  # dtype
                torch.tensor([[-10, 10]], dtype=torch.int8),  # expected_output
            ),
            # Test case 2: uint8 with zero_point offset
            (
                torch.tensor(
                    [[127, 129]], dtype=torch.uint8
                ),  # input: dequantized to [-0.05, 0.05]
                0.05,  # X_scale
                128,  # X_zero_point
                [2],  # normalized_shape (last dimension)
                torch.tensor([1.0, 1.0]),  # weight
                torch.tensor([0.0, 0.0]),  # bias
                1e-5,  # eps
                0.05,  # output_scale
                128,  # output_zero_point
                torch.uint8,  # dtype
                torch.tensor([[108, 148]], dtype=torch.uint8),  # expected_output
            ),
            # Test case 3: Test with weight and bias scaling
            (
                torch.tensor(
                    [[-2, 2]], dtype=torch.int8
                ),  # input: dequantized to [-0.2, 0.2]
                0.1,  # X_scale
                0,  # X_zero_point
                [2],  # normalized_shape (last dimension)
                torch.tensor(
                    [2.0, 0.5]
                ),  # weight: scale first element by 2, second by 0.5
                torch.tensor(
                    [0.1, -0.1]
                ),  # bias: add 0.1 to first, subtract 0.1 from second
                1e-5,  # eps
                0.1,  # output_scale
                0,  # output_zero_point
                torch.int8,  # dtype
                torch.tensor([[-19, 4]], dtype=torch.int8),  # expected_output
            ),
            # Test case 4: int16 input and output values outside the int8 range
            (
                torch.tensor([[-2, 2]], dtype=torch.int16),
                0.1,  # X_scale
                0,  # X_zero_point
                [2],  # normalized_shape (last dimension)
                torch.tensor([1.0, 1.0]),  # weight
                torch.tensor([0.0, 0.0]),  # bias
                1e-5,  # eps
                0.001,  # output_scale
                0,  # output_zero_point
                torch.int16,  # dtype
                torch.tensor([[-1000, 1000]], dtype=torch.int16),
            ),
        ]
    )
    def test_quantized_layer_norm_per_tensor(
        self,
        input_tensor: torch.Tensor,
        X_scale: float,
        X_zero_point: int,
        normalized_shape: list[int],
        weight: torch.Tensor,
        bias: torch.Tensor,
        eps: float,
        output_scale: float,
        output_zero_point: int,
        dtype: torch.dtype,
        expected_output: torch.Tensor,
    ) -> None:
        output = torch.ops.cadence.quantized_layer_norm.per_tensor(
            input_tensor,
            X_scale,
            X_zero_point,
            normalized_shape,
            weight,
            bias,
            eps,
            output_scale,
            output_zero_point,
        )

        # Verify output properties
        self.assertEqual(output.dtype, dtype, f"Output dtype should be {dtype}")
        self.assertEqual(
            output.shape, input_tensor.shape, "Output shape should match input shape"
        )

        # Verify output matches expected values
        self.assertTrue(
            torch.equal(output, expected_output),
            f"Output values don't match expected. Got {output}, expected {expected_output}",
        )

    @expand(
        [
            # Test case 1: Basic 2D convolution with int8
            *[
                (
                    torch.tensor(
                        [[[[1, 2], [3, 4]]]], dtype=torch.int8
                    ),  # input: 1x1x2x2
                    torch.tensor(
                        [[[[1, 0], [0, 1]]]], dtype=torch.int8
                    ),  # weight: 1x1x2x2 (identity-like)
                    torch.tensor([0], dtype=torch.int32),  # bias
                    (1, 1),  # stride
                    (0, 0),  # padding
                    (1, 1),  # dilation
                    1,  # groups
                    0,  # in_zero_point
                    0,  # weight_zero_point
                    1.0,  # bias_scale
                    0.1,  # output_scale
                    0,  # output_zero_point
                    0,  # unused out_multiplier
                    0,  # unused out_shift
                    torch.int8,  # dtype
                    torch.tensor(
                        [[[[50]]]], dtype=torch.int8
                    ),  # expected_output: (1*1 + 4*1) / 0.1 = 50
                    memory_format,
                )
                for memory_format in [torch.contiguous_format, torch.channels_last]
            ],
            # Test case 2: 2D convolution with stride and padding
            *[
                (
                    torch.tensor(
                        [[[[1, 2, 3], [4, 5, 6], [7, 8, 9]]]], dtype=torch.int8
                    ),  # input: 1x1x3x3
                    torch.tensor(
                        [[[[1, 1], [1, 1]]]], dtype=torch.int8
                    ),  # weight: 1x1x2x2 (sum filter)
                    torch.tensor([0], dtype=torch.int32),  # bias
                    (1, 1),  # stride
                    (0, 0),  # padding
                    (1, 1),  # dilation
                    1,  # groups
                    0,  # in_zero_point
                    0,  # weight_zero_point
                    1.0,  # bias_scale
                    0.25,  # output_scale
                    0,  # output_zero_point
                    0,  # unused out_multiplier
                    0,  # unused out_shift
                    torch.int8,  # dtype
                    torch.tensor(
                        [[[[48, 64], [96, 112]]]], dtype=torch.int8
                    ),  # expected_output: convolution results with output_scale=0.25
                    memory_format,
                )
                for memory_format in [torch.contiguous_format, torch.channels_last]
            ],
            # Test case 3: uint8 with non-zero zero points
            *[
                (
                    torch.tensor(
                        [[[[130, 132], [134, 136]]]], dtype=torch.uint8
                    ),  # input: 1x1x2x2
                    torch.tensor(
                        [[[[129, 128], [128, 129]]]], dtype=torch.uint8
                    ),  # weight: 1x1x2x2 (values close to zero_point)
                    torch.tensor([10], dtype=torch.int32),  # bias
                    (1, 1),  # stride
                    (0, 0),  # padding
                    (1, 1),  # dilation
                    1,  # groups
                    128,  # in_zero_point
                    128,  # weight_zero_point
                    0.1,  # bias_scale
                    0.1,  # output_scale
                    128,  # output_zero_point
                    0,  # unused out_multiplier
                    0,  # unused out_shift
                    torch.uint8,  # dtype
                    torch.tensor(
                        [[[[148]]]], dtype=torch.uint8
                    ),  # conv_acc = sum((input - 128) * (weight - 128))
                    #          = 2*1 + 4*0 + 6*0 + 8*1 = 10
                    # float_out = bias_scale * (conv_acc + bias) = 0.1 * (10 + 10) = 2.0
                    # round(2.0 / 0.1 + 128) = 148
                    memory_format,
                )
                for memory_format in [torch.contiguous_format, torch.channels_last]
            ],
            # Test case 4: 1D convolution (3D input tensor)
            *[
                (
                    torch.tensor(
                        [[[1, 2, 3, 4]]], dtype=torch.int8
                    ),  # input: 1x1x4 (N, C, W)
                    torch.tensor(
                        [[[1, 1]]], dtype=torch.int8
                    ),  # weight: 1x1x2 (OC, IC, KW)
                    torch.tensor([0], dtype=torch.int32),  # bias
                    (1, 1),  # stride (padding for 2D, actual stride is stride[1])
                    (0, 0),  # padding (padding for 2D, actual padding is padding[1])
                    (1, 1),  # dilation (padding for 2D, actual dilation is dilation[1])
                    1,  # groups
                    0,  # in_zero_point
                    0,  # weight_zero_point
                    1.0,  # bias_scale
                    0.5,  # output_scale
                    0,  # output_zero_point
                    0,  # unused out_multiplier
                    0,  # unused out_shift
                    torch.int8,  # dtype
                    torch.tensor(
                        [[[6, 10, 14]]], dtype=torch.int8
                    ),  # expected_output: [1+2, 2+3, 3+4] / 0.5 = [6, 10, 14]
                    memory_format,
                )
                for memory_format in [torch.contiguous_format, torch.channels_last]
            ],
            # Test case 5: Multiple output channels
            *[
                (
                    torch.tensor(
                        [[[[1, 2], [3, 4]]]], dtype=torch.int8
                    ),  # input: 1x1x2x2
                    torch.tensor(
                        [
                            [[[1, 0], [0, 1]]],  # first output channel
                            [[[0, 1], [1, 0]]],  # second output channel
                        ],
                        dtype=torch.int8,
                    ),  # weight: 2x1x2x2
                    torch.tensor(
                        [0, 5], dtype=torch.int32
                    ),  # bias for each output channel
                    (1, 1),  # stride
                    (0, 0),  # padding
                    (1, 1),  # dilation
                    1,  # groups
                    0,  # in_zero_point
                    0,  # weight_zero_point
                    1.0,  # bias_scale
                    0.2,  # output_scale
                    0,  # output_zero_point
                    0,  # unused out_multiplier
                    0,  # unused out_shift
                    torch.int8,  # dtype
                    torch.tensor(
                        [[[[25]], [[50]]]], dtype=torch.int8
                    ),  # expected_output: [5/0.2, 10/0.2] = [25, 50]
                    memory_format,
                )
                for memory_format in [torch.contiguous_format, torch.channels_last]
            ],
            # Test case 6: Multiple input channels
            *[
                (
                    torch.tensor(
                        [
                            [
                                [[1, 2], [3, 4]],  # first input channel
                                [[5, 6], [7, 8]],
                            ]  # second input channel
                        ],
                        dtype=torch.int16,
                    ),  # input: 1x2x2x2
                    torch.tensor(
                        [
                            [
                                [[1, 0], [0, 1]],  # weights for first input channel
                                [[0, 1], [1, 0]],
                            ]  # weights for second input channel
                        ],
                        dtype=torch.int16,
                    ),  # weight: 1x2x2x2 (1 output channel, 2 input channels)
                    torch.tensor([0], dtype=torch.int32),  # bias
                    (1, 1),  # stride
                    (0, 0),  # padding
                    (1, 1),  # dilation
                    1,  # groups
                    0,  # in_zero_point
                    0,  # weight_zero_point
                    1.0,  # bias_scale
                    0.1,  # output_scale
                    0,  # output_zero_point
                    0,  # unused out_multiplier
                    0,  # unused out_shift
                    torch.int16,  # dtype
                    torch.tensor(
                        [[[[180]]]], dtype=torch.int16
                    ),  # expected_output: (1 + 4 + 6 + 7) / 0.1 = 180
                    memory_format,
                )
                for memory_format in [torch.contiguous_format, torch.channels_last]
            ],
            # Test case 7: Multiple input and output channels
            *[
                (
                    torch.tensor(
                        [
                            [
                                [[1, 2], [3, 4]],  # first input channel
                                [[2, 1], [4, 3]],
                            ]  # second input channel
                        ],
                        dtype=torch.int16,
                    ),  # input: 1x2x2x2
                    torch.tensor(
                        [
                            [
                                [
                                    [1, 1],
                                    [1, 1],
                                ],  # first output channel, first input channel
                                [[1, 1], [1, 1]],
                            ],  # first output channel, second input channel
                            [
                                [
                                    [1, 0],
                                    [0, 1],
                                ],  # second output channel, first input channel
                                [[0, 1], [1, 0]],
                            ],  # second output channel, second input channel
                        ],
                        dtype=torch.int16,
                    ),  # weight: 2x2x2x2 (2 output channels, 2 input channels)
                    torch.tensor(
                        [0, 0], dtype=torch.int32
                    ),  # bias for each output channel
                    (1, 1),  # stride
                    (0, 0),  # padding
                    (1, 1),  # dilation
                    1,  # groups
                    0,  # in_zero_point
                    0,  # weight_zero_point
                    1.0,  # bias_scale
                    0.05,  # output_scale
                    0,  # output_zero_point
                    0,  # unused out_multiplier
                    0,  # unused out_shift
                    torch.int16,  # dtype
                    torch.tensor([[[[400]], [[200]]]], dtype=torch.int16),
                    memory_format,
                )
                for memory_format in [torch.contiguous_format, torch.channels_last]
            ],
            # Test case 8: Grouped convolution (groups=2)
            *[
                (
                    torch.tensor(
                        [
                            [
                                [[1, 2], [3, 4]],  # first input channel (group 1)
                                [[5, 6], [7, 8]],
                            ]  # second input channel (group 2)
                        ],
                        dtype=torch.int8,
                    ),  # input: 1x2x2x2
                    torch.tensor(
                        [
                            [
                                [[1, 1], [1, 1]]
                            ],  # first output channel (processes first input channel)
                            [
                                [[1, 0], [0, 1]]
                            ],  # second output channel (processes second input channel)
                        ],
                        dtype=torch.int8,
                    ),  # weight: 2x1x2x2 (2 output channels, 1 input channel each due to groups=2)
                    torch.tensor(
                        [0, 0], dtype=torch.int32
                    ),  # bias for each output channel
                    (1, 1),  # stride
                    (0, 0),  # padding
                    (1, 1),  # dilation
                    2,  # groups (grouped convolution)
                    0,  # in_zero_point
                    0,  # weight_zero_point
                    1.0,  # bias_scale
                    0.2,  # output_scale
                    0,  # output_zero_point
                    0,  # unused out_multiplier
                    0,  # unused out_shift
                    torch.int8,  # dtype
                    torch.tensor(
                        [[[[50]], [[65]]]], dtype=torch.int8
                    ),  # expected_output: [(1+2+3+4)/0.2, (5+8)/0.2] = [50, 65]
                    memory_format,
                )
                for memory_format in [torch.contiguous_format, torch.channels_last]
            ],
            # Test case 9: Convolution with stride=2 and padding=1
            *[
                (
                    torch.tensor(
                        [
                            [
                                [
                                    [1, 2, 3, 4],
                                    [5, 6, 7, 8],
                                    [9, 10, 11, 12],
                                    [13, 14, 15, 16],
                                ]
                            ]
                        ],
                        dtype=torch.int8,
                    ),  # input: 1x1x4x4
                    torch.tensor(
                        [[[[1, 1], [1, 1]]]], dtype=torch.int8
                    ),  # weight: 1x1x2x2 (sum filter)
                    torch.tensor([0], dtype=torch.int32),  # bias
                    (2, 2),  # stride=2
                    (1, 1),  # padding=1
                    (1, 1),  # dilation
                    1,  # groups
                    0,  # in_zero_point
                    0,  # weight_zero_point
                    1.0,  # bias_scale
                    0.5,  # output_scale
                    0,  # output_zero_point
                    0,  # unused out_multiplier
                    0,  # unused out_shift
                    torch.int8,  # dtype
                    torch.tensor(
                        [[[[2, 10, 8], [28, 68, 40], [26, 58, 32]]]], dtype=torch.int8
                    ),
                    memory_format,
                )
                for memory_format in [torch.contiguous_format, torch.channels_last]
            ],
            # Zero-point overflow: int8 input minus a negative zero point exceeds
            # the int8 range and wraps unless the subtraction is upcast first.
            *[
                (
                    torch.tensor(
                        [[[[120, 120], [120, 120]]]], dtype=torch.int8
                    ),  # input
                    torch.tensor([[[[1, 0], [0, 1]]]], dtype=torch.int8),  # weight
                    torch.tensor([0], dtype=torch.int32),  # bias
                    (1, 1),  # stride
                    (0, 0),  # padding
                    (1, 1),  # dilation
                    1,  # groups
                    -20,  # in_zero_point (120 - (-20) = 140 wraps to -116 in int8)
                    0,  # weight_zero_point
                    1.0,  # bias_scale
                    4.0,  # output_scale
                    0,  # output_zero_point
                    0,  # unused out_multiplier
                    0,  # unused out_shift
                    torch.int8,  # dtype
                    torch.tensor(
                        [[[[70]]]], dtype=torch.int8
                    ),  # (120 + 20) * 2 / 4 = 70
                    memory_format,
                )
                for memory_format in [torch.contiguous_format, torch.channels_last]
            ],
        ]
    )
    def test_quantized_conv_per_tensor(
        self,
        input_tensor: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        stride: tuple[int, int],
        padding: tuple[int, int],
        dilation: tuple[int, int],
        groups: int,
        in_zero_point: int,
        weight_zero_point: int,
        bias_scale: float,
        output_scale: float,
        output_zero_point: int,
        out_multiplier: int,
        out_shift: int,
        dtype: torch.dtype,
        expected_output: torch.Tensor,
        memory_format: torch.memory_format,
    ) -> None:
        assert memory_format in [torch.contiguous_format, torch.channels_last]

        if memory_format == torch.channels_last:
            in_channels = input_tensor.shape[1]  # NCHW still at this point
            depthwise = is_depthwise_conv(groups, in_channels)
            if input_tensor.ndim == 3:
                input_tensor = input_tensor.movedim(1, -1)
                if depthwise:
                    # [OC, 1, K] -> [K, OC] (squeeze IC, move OC to end)
                    weight = weight.squeeze(1).movedim(0, -1)
                else:
                    weight = weight.movedim(1, -1)
            else:
                input_tensor = input_tensor.movedim(-3, -1)
                if depthwise:
                    # [OC, 1, KH, KW] -> [KH, KW, OC] (squeeze IC, move OC to end)
                    weight = weight.squeeze(1).movedim(0, -1)
                else:
                    weight = weight.movedim(-3, -1)

        convs = [
            (
                torch.ops.cadence.quantized_conv2d_nchw.per_tensor
                if memory_format == torch.contiguous_format
                else torch.ops.cadence.quantized_conv2d_nhwc.per_tensor
            )
        ]

        optimized_convs = []
        if input_tensor.dtype == torch.int8 and weight.dtype == torch.int8:
            if memory_format == torch.contiguous_format:
                optimized_convs = [
                    torch.ops.cadence.quantized_conv2d_nchw_asym8sxsym8s_asym8s.per_tensor,
                    torch.ops.cadence.quantized_conv2d_nchw_dilated_asym8sxsym8s_asym8s.per_tensor,
                    torch.ops.cadence.quantized_conv2d_nchw_depthwise_asym8sxsym8s_asym8s.per_tensor,
                ]

            else:
                optimized_convs = [
                    torch.ops.cadence.quantized_conv2d_nhwc_asym8sxsym8s_asym8s.per_tensor,
                    torch.ops.cadence.quantized_conv2d_nhwc_dilated_asym8sxsym8s_asym8s.per_tensor,
                    torch.ops.cadence.quantized_conv2d_nhwc_depthwise_asym8sxsym8s_asym8s.per_tensor,
                ]
        elif input_tensor.dtype == torch.uint8 and weight.dtype == torch.uint8:
            if memory_format == torch.contiguous_format:
                optimized_convs = [
                    torch.ops.cadence.quantized_conv2d_nchw_asym8uxsym8u_asym8u.per_tensor,
                    torch.ops.cadence.quantized_conv2d_nchw_dilated_asym8uxsym8u_asym8u.per_tensor,
                    torch.ops.cadence.quantized_conv2d_nchw_depthwise_asym8uxsym8u_asym8u.per_tensor,
                ]

            else:
                optimized_convs = [
                    torch.ops.cadence.quantized_conv2d_nhwc_asym8uxsym8u_asym8u.per_tensor,
                    torch.ops.cadence.quantized_conv2d_nhwc_dilated_asym8uxsym8u_asym8u.per_tensor,
                    torch.ops.cadence.quantized_conv2d_nhwc_depthwise_asym8uxsym8u_asym8u.per_tensor,
                ]

        convs.extend(optimized_convs)
        for conv in convs:
            output = conv(
                input_tensor,
                weight,
                bias,
                stride,
                padding,
                dilation,
                groups,
                in_zero_point,
                weight_zero_point,
                bias_scale,
                output_scale,
                output_zero_point,
                out_multiplier,
                out_shift,
            )

            if memory_format == torch.channels_last:
                if input_tensor.ndim == 3:
                    output = output.movedim(-1, 1)
                else:
                    output = output.movedim(-1, -3)

            # Verify output properties
            self.assertEqual(output.dtype, dtype, f"Output dtype should be {dtype}")
            self.assertEqual(
                output.shape,
                expected_output.shape,
                "Output shape should match expected shape",
            )

            # Verify output matches expected values
            self.assertTrue(
                torch.equal(output, expected_output),
                f"Output values don't match expected. Got {output}, expected {expected_output}",
            )

    @expand(
        [
            (
                "basic_int8_weights",
                torch.tensor(
                    [
                        [
                            [1.0, 2.0, 3.0, 4.0, 5.0],
                            [1.0, 2.0, 3.0, 4.0, 5.0],
                            [1.0, 2.0, 3.0, 4.0, 5.0],
                            [1.0, 2.0, 3.0, 4.0, 5.0],
                        ]
                    ],
                    dtype=torch.float32,
                ),  # src: 1x4x5
                torch.tensor(
                    [
                        [[1, -1, 2], [1, -1, 2], [1, -1, 2], [1, -1, 2]],
                        [[1, -1, 2], [1, -1, 2], [1, -1, 2], [1, -1, 2]],
                        [[1, -1, 2], [1, -1, 2], [1, -1, 2], [1, -1, 2]],
                        [[1, -1, 2], [1, -1, 2], [1, -1, 2], [1, -1, 2]],
                    ],
                    dtype=torch.int8,
                ),  # weight: 4x4x3
                0.1,  # w_scale
                torch.tensor([1, 1, 1, 1], dtype=torch.int8),  # bias: 4
                0.2,  # b_scale
                torch.tensor(
                    [
                        [
                            [2.2, 3.0, 3.8],
                            [2.2, 3.0, 3.8],
                            [2.2, 3.0, 3.8],
                            [2.2, 3.0, 3.8],
                        ]
                    ],
                    dtype=torch.float32,
                ),  # expected: conv1d result
            ),
            (
                "batch_size_2",
                torch.tensor(
                    [
                        [
                            [1.0, 2.0, 3.0, 4.0, 5.0],
                            [1.0, 2.0, 3.0, 4.0, 5.0],
                            [1.0, 2.0, 3.0, 4.0, 5.0],
                            [1.0, 2.0, 3.0, 4.0, 5.0],
                        ],
                        [
                            [2.0, 3.0, 4.0, 5.0, 6.0],
                            [2.0, 3.0, 4.0, 5.0, 6.0],
                            [2.0, 3.0, 4.0, 5.0, 6.0],
                            [2.0, 3.0, 4.0, 5.0, 6.0],
                        ],
                    ],
                    dtype=torch.float32,
                ),  # src: 2x4x5
                torch.tensor(
                    [
                        [[1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1]],
                        [[1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1]],
                        [[1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1]],
                        [[1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1]],
                    ],
                    dtype=torch.int8,
                ),  # weight: 4x4x3
                1.0,  # w_scale
                torch.tensor([0, 0, 0, 0], dtype=torch.int8),  # bias: 4
                1.0,  # b_scale
                torch.tensor(
                    [
                        [
                            [24.0, 36.0, 48.0],
                            [24.0, 36.0, 48.0],
                            [24.0, 36.0, 48.0],
                            [24.0, 36.0, 48.0],
                        ],
                        [
                            [36.0, 48.0, 60.0],
                            [36.0, 48.0, 60.0],
                            [36.0, 48.0, 60.0],
                            [36.0, 48.0, 60.0],
                        ],
                    ],
                    dtype=torch.float32,
                ),  # expected
            ),
            (
                "zero_weights_bias",
                torch.tensor(
                    [
                        [
                            [1.0, 2.0, 3.0, 4.0, 5.0],
                            [1.0, 2.0, 3.0, 4.0, 5.0],
                            [1.0, 2.0, 3.0, 4.0, 5.0],
                            [1.0, 2.0, 3.0, 4.0, 5.0],
                        ]
                    ],
                    dtype=torch.float32,
                ),  # src: 1x4x5
                torch.tensor(
                    [
                        [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
                        [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
                        [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
                        [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
                    ],
                    dtype=torch.int8,
                ),  # weight: 4x4x3
                0.1,  # w_scale
                torch.tensor([0, 0, 0, 0], dtype=torch.int8),  # bias: 4
                1.0,  # b_scale
                torch.tensor(
                    [
                        [
                            [0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.0],
                        ]
                    ],
                    dtype=torch.float32,
                ),  # expected
            ),
            (
                "negative_weights",
                torch.tensor(
                    [
                        [
                            [2.0, 4.0, 6.0, 8.0, 10.0],
                            [2.0, 4.0, 6.0, 8.0, 10.0],
                            [2.0, 4.0, 6.0, 8.0, 10.0],
                            [2.0, 4.0, 6.0, 8.0, 10.0],
                        ]
                    ],
                    dtype=torch.float32,
                ),  # src: 1x4x5
                torch.tensor(
                    [
                        [[-2, -1, 0], [-2, -1, 0], [-2, -1, 0], [-2, -1, 0]],
                        [[-2, -1, 0], [-2, -1, 0], [-2, -1, 0], [-2, -1, 0]],
                        [[-2, -1, 0], [-2, -1, 0], [-2, -1, 0], [-2, -1, 0]],
                        [[-2, -1, 0], [-2, -1, 0], [-2, -1, 0], [-2, -1, 0]],
                    ],
                    dtype=torch.int8,
                ),  # weight: 4x4x3
                0.5,  # w_scale
                torch.tensor([2, 2, 2, 2], dtype=torch.int8),  # bias: 4
                1.0,  # b_scale
                torch.tensor(
                    [
                        [
                            [-14.0, -26.0, -38.0],
                            [-14.0, -26.0, -38.0],
                            [-14.0, -26.0, -38.0],
                            [-14.0, -26.0, -38.0],
                        ]
                    ],
                    dtype=torch.float32,
                ),  # expected
            ),
        ]
    )
    def test_quantized_w8a32_conv(
        self,
        name: str,
        src: torch.Tensor,
        weight: torch.Tensor,
        w_scale: float,
        bias: torch.Tensor,
        b_scale: float,
        expected_output: torch.Tensor,
    ) -> None:

        # This op takes in channels last src
        src = src.permute(0, 2, 1)

        # This op takes in LNC format for weights
        weight = weight.permute(2, 0, 1)
        output = torch.ops.cadence.quantized_w8a32_conv(
            src, weight, w_scale, bias, b_scale
        )

        # Verify output properties
        self.assertEqual(
            output.dtype,
            torch.float32,
            f"Output dtype should be float32 in {name}",
        )
        self.assertEqual(
            output.shape,
            expected_output.shape,
            f"Output shape should match expected shape in {name}",
        )

        # Verify output matches expected values
        self.assertTrue(
            torch.allclose(output, expected_output, rtol=1e-4, atol=1e-4),
            f"Output values don't match expected in {name}. Got {output}, expected {expected_output}",
        )

    @expand(
        [
            (
                "multi_input_features",
                torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32),  # src: 1x3
                torch.tensor([[2, 1], [1, 2], [1, 1]], dtype=torch.int8),  # weight: 3x2
                0.5,  # w_scale
                torch.tensor([0, 1], dtype=torch.int8),  # bias: 2
                1.0,  # b_scale
                torch.tensor([[3.5, 5.0]], dtype=torch.float32),  # expected
            ),
            (
                "batch_size_2",
                torch.tensor(
                    [[[1.0, 2.0]], [[3.0, 4.0]]], dtype=torch.float32
                ),  # src: 2x2
                torch.tensor([[1, 2], [1, -1]], dtype=torch.int8),  # weight: 2x2
                1.0,  # w_scale
                torch.tensor([0, 0], dtype=torch.int8),  # bias: 2
                1.0,  # b_scale
                torch.tensor(
                    [[[3.0, 0.0]], [[7.0, 2.0]]], dtype=torch.float32
                ),  # expected
            ),
            (
                "shape_assertion_error",
                torch.tensor(
                    [[[1.0, 2.0], [3.0, 4.0]]], dtype=torch.float32
                ),  # src: 1x2x2
                torch.tensor([[1, 2], [1, -1]], dtype=torch.int8),  # weight: 2x2
                1.0,  # w_scale
                torch.tensor([0, 1], dtype=torch.int8),  # bias: 2
                1.0,  # b_scale
                torch.tensor(
                    [[[3.0, 1.0], [7.0, 3.0]]], dtype=torch.float32
                ),  # expected
            ),
            (
                "negative_weights",
                torch.tensor([[2.0, 4.0]], dtype=torch.float32),  # src: 1x2
                torch.tensor([[-2, -3], [-1, -2]], dtype=torch.int8),  # weight: 2x2
                0.5,  # w_scale
                torch.tensor([2, 1], dtype=torch.int8),  # bias: 2
                1.0,  # b_scale
                torch.tensor([[-2.0, -6.0]], dtype=torch.float32),  # expected
            ),
        ]
    )
    def test_quantized_w8a32_linear(
        self,
        name: str,
        src: torch.Tensor,
        weight: torch.Tensor,
        w_scale: float,
        bias: torch.Tensor,
        b_scale: float,
        expected_output: torch.Tensor,
    ) -> None:
        if name == "shape_assertion_error":
            with self.assertRaisesRegex(
                AssertionError, "Only supporting vector-matrix multiplication"
            ):
                torch.ops.cadence.quantized_w8a32_linear(
                    src, weight, w_scale, bias, b_scale
                )
            return

        output = torch.ops.cadence.quantized_w8a32_linear(
            src, weight, w_scale, bias, b_scale
        )

        # Verify output properties
        self.assertEqual(
            output.dtype,
            torch.float32,
            f"Output dtype should be float32 in {name}",
        )
        self.assertEqual(
            output.shape,
            expected_output.shape,
            f"Output shape should match expected shape in {name}",
        )

        # Verify output matches expected values
        self.assertTrue(
            torch.allclose(output, expected_output, rtol=1e-4, atol=1e-4),
            f"Output values don't match expected in {name}. Got {output}, expected {expected_output}",
        )

    @expand(
        [
            ("stride2", 1, 2, 4),
            ("stride1", 1, 1, 4),
            ("batch2", 2, 2, 4),
            ("out_channels1", 1, 2, 1),
        ]
    )
    def test_quantized_w8a32_transpose_conv2d_matches_float(
        self, name: str, batch: int, stride_w: int, out_channels: int
    ) -> None:
        # NHWC input and OHWI weights against aten conv_transpose2d on the
        # dequantized weights in NCHW.
        torch.manual_seed(0)
        in_channels, kernel_w = 8, 3
        x = torch.randn(batch, 1, 5, in_channels)
        weight = torch.randint(
            -127, 128, (out_channels, 1, kernel_w, in_channels), dtype=torch.int8
        )
        bias = torch.randint(-127, 128, (out_channels,), dtype=torch.int8)
        w_scale, b_scale = 0.01, 0.005

        output = torch.ops.cadence.quantized_w8a32_transpose_conv2d(
            x, weight, w_scale, bias, b_scale, stride_w
        )

        expected = torch.nn.functional.conv_transpose2d(
            x.permute(0, 3, 1, 2),
            weight.float().permute(3, 0, 1, 2) * w_scale,
            bias.float() * b_scale,
            stride=(1, stride_w),
        ).permute(0, 2, 3, 1)
        torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-5)

    def test_quantized_w8a32_transpose_conv2d_invalid_in_channels(self) -> None:
        input_tensor = torch.zeros((1, 1, 4, 3), dtype=torch.float32)
        weight = torch.zeros((4, 1, 2, 3), dtype=torch.int8)
        bias = torch.zeros(4, dtype=torch.int8)
        with self.assertRaisesRegex(
            AssertionError, "in_channels must be multiple of 4"
        ):
            torch.ops.cadence.quantized_w8a32_transpose_conv2d(
                input_tensor, weight, 1.0, bias, 1.0, 2
            )

    @expand(
        [
            # Test case 1: Basic int8 case
            *[
                (
                    "basic_int8",
                    torch.tensor([-1, 0, 1, 3], dtype=dtype),  # input
                    0,  # X_zero_point (scalar broadcast)
                    0,  # out_zero_point
                    1073741824,  # out_multiplier (0.5 * 2^31)
                    0,  # out_shift
                    dtype,  # dtype
                    torch.tensor(
                        [0, 0, 0, 2], dtype=dtype
                    ),  # expected: relu(-1,0,1,3) = (0,0,1,3) * 0.5 + 0 = (0,0,0.5,1.5) -> (0,0,0,2)
                )
                for dtype in [torch.int8]
            ],
            # Test case 2: uint8 with non-zero zero point
            *[
                (
                    "uint8_with_zp",
                    torch.tensor([126, 128, 130, 132], dtype=dtype),  # input
                    128,  # X_zero_point
                    64,  # out_zero_point
                    536870912,  # out_multiplier (0.25 * 2^31)
                    0,  # out_shift
                    dtype,  # dtype
                    torch.tensor(
                        [64, 64, 64, 65], dtype=dtype
                    ),  # expected: relu(-2,0,2,4) = (0,0,2,4) * 0.25 + 64 = (64,64,64.5,65) -> (64,64,64,65)
                )
                for dtype in [torch.uint8]
            ],
            # Test case 3: All negative values (should all become zero after ReLU)
            *[
                (
                    "all_negative_int8",
                    torch.tensor([-5, -3, -1], dtype=dtype),  # input
                    0,  # X_zero_point
                    10,  # out_zero_point
                    1073741824,  # out_multiplier (0.5 * 2^31)
                    0,  # out_shift
                    dtype,  # dtype
                    torch.tensor(
                        [10, 10, 10], dtype=dtype
                    ),  # expected: relu(-5,-3,-1) = (0,0,0) * 0.5 + 10 = (10,10,10)
                )
                for dtype in [torch.int8]
            ],
            # Test case 4: All positive values with shift (scale becomes 1.0)
            *[
                (
                    "positive_with_shift",
                    torch.tensor([2, 4, 6, 8], dtype=dtype),  # input
                    1,  # X_zero_point
                    5,  # out_zero_point
                    1073741824,  # out_multiplier (0.5 * 2^31)
                    1,  # out_shift (multiply by 2^1 = 2)
                    dtype,  # dtype
                    torch.tensor(
                        [6, 8, 10, 12], dtype=dtype
                    ),  # expected: relu(1,3,5,7) = (1,3,5,7) * 1.0 + 5 = (6,8,10,12)
                )
                for dtype in [torch.int8]
            ],
            *[
                (
                    "positive_with_shift_unsigned",
                    torch.tensor([2, 4, 6, 8], dtype=dtype),  # input
                    1,  # X_zero_point
                    5,  # out_zero_point
                    1073741824,  # out_multiplier (0.5 * 2^31)
                    1,  # out_shift (multiply by 2^1 = 2)
                    dtype,  # dtype
                    torch.tensor([6, 8, 10, 12], dtype=dtype),
                )
                for dtype in [torch.uint8]
            ],
            # Zero-point overflow: int8 X minus a negative zero point exceeds the
            # int8 range and wraps unless the subtraction is upcast first.
            *[
                (
                    "int8_negative_zp_overflow",
                    torch.tensor([120], dtype=dtype),  # input
                    -20,  # X_zero_point (120 - (-20) = 140 wraps to -116 in int8)
                    0,  # out_zero_point
                    1073741824,  # out_multiplier (0.5 * 2^31)
                    0,  # out_shift
                    dtype,  # dtype
                    torch.tensor([70], dtype=dtype),  # shifted = 140; 140 * 0.5 = 70
                )
                for dtype in [torch.int8]
            ],
        ]
    )
    def test_quantized_relu_per_tensor(
        self,
        name: str,
        X: torch.Tensor,
        X_zero_point: int,
        out_zero_point: int,
        out_multiplier: int,
        out_shift: int,
        dtype: torch.dtype,
        expected_output: torch.Tensor,
    ) -> None:

        match dtype:
            case torch.int8:
                quantized_relu_per_tensor = (
                    torch.ops.cadence.quantized_relu_asym8s_asym8s.per_tensor
                )
            case torch.uint8:
                quantized_relu_per_tensor = (
                    torch.ops.cadence.quantized_relu_asym8u_asym8u.per_tensor
                )
            case _:
                quantized_relu_per_tensor = torch.ops.cadence.quantized_relu_per_tensor

        output = quantized_relu_per_tensor(
            X,
            X_zero_point,
            out_zero_point,
            out_multiplier,
            out_shift,
        )

        # Verify output properties
        self.assertEqual(output.dtype, dtype, f"Output dtype should be {dtype}")
        self.assertEqual(output.shape, X.shape, "Output shape should match input shape")

        # Verify output matches expected values
        self.assertTrue(
            torch.equal(output, expected_output),
            f"Output values don't match expected in {name}. Got {output}, expected {expected_output}",
        )

    def test_where_Scalar(self) -> None:
        input_tensor = torch.tensor([1, 2, 3, 4], dtype=torch.int8)
        out = torch.ops.cadence.where_Scalar(input_tensor > 2, 1.0, 0.0)
        self.assertTrue(
            torch.equal(out, torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=torch.float32))
        )
        with self.assertRaises(ValueError) as context:
            torch.ops.cadence.where_Scalar(input_tensor, 1.0, 0.0)

        self.assertIn("condition must be a bool tensor", str(context.exception))

    @expand(
        [
            (
                "h1xhd4",
                torch.tensor([[[[1.0, 2.0, 3.0, 4.0]]]], dtype=torch.float32),
                torch.tensor([[0.0, 0.0]], dtype=torch.float32),
                torch.tensor([[1.0, 1.0]], dtype=torch.float32),
                torch.tensor([[[[1.0, 2.0, 3.0, 4.0]]]], dtype=torch.float32),
            ),
            (
                "h2xhd4",
                torch.tensor(
                    [[[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]]],
                    dtype=torch.float32,
                ),
                torch.tensor([[0.0, 1.0]], dtype=torch.float32),
                torch.tensor([[1.0, 0.0]], dtype=torch.float32),
                torch.tensor(
                    [[[[1.0, 2.0, -4.0, 3.0], [5, 6.0, -8.0, 7.0]]]],
                    dtype=torch.float32,
                ),
            ),
            (
                "s2xh2xhd4",
                torch.tensor(
                    [
                        [
                            [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]],
                            [[9.0, 10.0, 11.0, 12.0], [13.0, 14.0, 15.0, 16.0]],
                        ]
                    ],
                    dtype=torch.float32,
                ),
                torch.tensor([[0.0, 1.0], [0.0, 1.0]], dtype=torch.float32),
                torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float32),
                torch.tensor(
                    [
                        [
                            [[1.0, 2.0, -4.0, 3.0], [5.0, 6.0, -8.0, 7.0]],
                            [[9.0, 10.0, -12.0, 11.0], [13.0, 14.0, -16.0, 15.0]],
                        ]
                    ],
                    dtype=torch.float32,
                ),
            ),
            (
                "pos_not_none",
                torch.tensor(
                    [
                        [
                            [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]],
                            [[9.0, 10.0, 11.0, 12.0], [13.0, 14.0, 15.0, 16.0]],
                        ]
                    ],
                    dtype=torch.float32,
                ),
                torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32),
                torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float32),
                torch.tensor(
                    [
                        [
                            [[1.0, 2.0, -4.0, 3.0], [5.0, 6.0, -8.0, 7.0]],
                            [[-10.0, 9.0, 11.0, 12.0], [-14.0, 13.0, 15.0, 16.0]],
                        ]
                    ],
                    dtype=torch.float32,
                ),
                torch.tensor([1, 0]),
            ),
        ]
    )
    def test_rope(
        self,
        name: str,
        input_tensor: torch.Tensor,
        sin_tensor: torch.Tensor,
        cos_tensor: torch.Tensor,
        expected_output: torch.Tensor,
        pos: torch.Tensor | None = None,
    ) -> None:
        output = torch.ops.cadence.rope(input_tensor, sin_tensor, cos_tensor, pos)

        # Verify output properties
        self.assertEqual(
            output.dtype,
            input_tensor.dtype,
            f"Output dtype should match input dtype in {name}",
        )
        self.assertEqual(
            output.shape,
            input_tensor.shape,
            f"Output shape should match input shape in {name}",
        )

        # Verify output matches expected values
        self.assertTrue(
            torch.allclose(output, expected_output, rtol=1e-4, atol=1e-4),
            f"Output values don't match expected in {name}. Got {output}, expected {expected_output}",
        )

    @expand(
        [
            # Test case 1: Basic 2D convolution (NCHW format)
            (
                "basic_2d_nchw",
                torch.tensor(
                    [[[[1.0, 2.0], [3.0, 4.0]]]], dtype=torch.float32
                ),  # input: 1x1x2x2
                torch.tensor(
                    [[[[1.0, 0.0], [0.0, 1.0]]]], dtype=torch.float32
                ),  # weight: 1x1x2x2 (identity-like filter)
                torch.tensor([0.0], dtype=torch.float32),  # bias
                (1, 1),  # stride
                (0, 0),  # padding
                (1, 1),  # dilation
                1,  # groups
                False,  # channel_last
                torch.tensor(
                    [[[[5.0]]]], dtype=torch.float32
                ),  # expected: 1*1 + 4*1 = 5
            ),
            # Test case 3: 2D convolution with stride=2
            (
                "conv2d_stride2",
                torch.tensor(
                    [
                        [
                            [
                                [1.0, 2.0, 3.0, 4.0],
                                [5.0, 6.0, 7.0, 8.0],
                                [9.0, 10.0, 11.0, 12.0],
                                [13.0, 14.0, 15.0, 16.0],
                            ]
                        ]
                    ],
                    dtype=torch.float32,
                ),  # input: 1x1x4x4
                torch.tensor(
                    [[[[1.0, 1.0], [1.0, 1.0]]]], dtype=torch.float32
                ),  # weight: 1x1x2x2 (sum filter)
                torch.tensor([0.0], dtype=torch.float32),  # bias
                (2, 2),  # stride=2
                (0, 0),  # padding
                (1, 1),  # dilation
                1,  # groups
                False,  # channel_last
                torch.tensor([[[[14.0, 22.0], [46.0, 54.0]]]], dtype=torch.float32),
            ),
            # Test case 4: 2D convolution with padding=1
            (
                "conv2d_padding1",
                torch.tensor(
                    [[[[1.0, 2.0], [3.0, 4.0]]]], dtype=torch.float32
                ),  # input: 1x1x2x2
                torch.tensor(
                    [[[[1.0, 0.0], [0.0, 1.0]]]], dtype=torch.float32
                ),  # weight: 1x1x2x2
                torch.tensor([0.0], dtype=torch.float32),  # bias
                (1, 1),  # stride
                (1, 1),  # padding=1
                (1, 1),  # dilation
                1,  # groups
                False,  # channel_last
                torch.tensor(
                    [[[[1.0, 2.0, 0.0], [3.0, 5.0, 2.0], [0.0, 3.0, 4.0]]]],
                    dtype=torch.float32,
                ),  # expected with padding
            ),
            # Test case 5: 2D convolution with dilation=2
            (
                "conv2d_dilation2",
                torch.tensor(
                    [
                        [
                            [
                                [1.0, 2.0, 3.0, 4.0],
                                [5.0, 6.0, 7.0, 8.0],
                                [9.0, 10.0, 11.0, 12.0],
                                [13.0, 14.0, 15.0, 16.0],
                            ]
                        ]
                    ],
                    dtype=torch.float32,
                ),  # input: 1x1x4x4
                torch.tensor(
                    [[[[1.0, 1.0], [1.0, 1.0]]]], dtype=torch.float32
                ),  # weight: 1x1x2x2
                torch.tensor([0.0], dtype=torch.float32),  # bias
                (1, 1),  # stride
                (0, 0),  # padding
                (2, 2),  # dilation=2
                1,  # groups
                False,  # channel_last
                torch.tensor([[[[24.0, 28.0], [40.0, 44.0]]]], dtype=torch.float32),
            ),
            # Test case 6: 2D grouped convolution (groups=2)
            (
                "conv2d_groups2",
                torch.tensor(
                    [
                        [
                            [[1.0, 2.0], [3.0, 4.0]],  # first input channel
                            [[5.0, 6.0], [7.0, 8.0]],  # second input channel
                        ]
                    ],
                    dtype=torch.float32,
                ),  # input: 1x2x2x2
                torch.tensor(
                    [
                        [[[1.0, 1.0], [1.0, 1.0]]],  # first group weight
                        [[[0.5, 0.5], [0.5, 0.5]]],  # second group weight
                    ],
                    dtype=torch.float32,
                ),  # weight: 2x1x2x2
                torch.tensor([0.0, 1.0], dtype=torch.float32),  # bias
                (1, 1),  # stride
                (0, 0),  # padding
                (1, 1),  # dilation
                2,  # groups=2
                False,  # channel_last
                torch.tensor([[[[10.0]], [[14.0]]]], dtype=torch.float32),
            ),
            # Test case 7: 1D convolution (NCL format)
            (
                "conv1d_ncl",
                torch.tensor(
                    [[[1.0, 2.0, 3.0, 4.0]]], dtype=torch.float32
                ),  # input: 1x1x4
                torch.tensor([[[1.0, 1.0]]], dtype=torch.float32),  # weight: 1x1x2
                torch.tensor([0.0], dtype=torch.float32),  # bias
                (1, 1),  # stride (only stride[1] is used for 1D)
                (0, 0),  # padding (only padding[1] is used for 1D)
                (1, 1),  # dilation (only dilation[1] is used for 1D)
                1,  # groups
                False,  # channel_last
                torch.tensor(
                    [[[3.0, 5.0, 7.0]]], dtype=torch.float32
                ),  # expected: [1+2, 2+3, 3+4]
            ),
            # Test case 9: Multi-channel input and output
            (
                "multi_channel",
                torch.tensor(
                    [
                        [
                            [[1.0, 2.0], [3.0, 4.0]],  # first input channel
                            [[0.5, 1.0], [1.5, 2.0]],  # second input channel
                        ]
                    ],
                    dtype=torch.float32,
                ),  # input: 1x2x2x2
                torch.tensor(
                    [
                        [  # first output channel
                            [[1.0, 0.0], [0.0, 1.0]],  # weights for first input channel
                            [
                                [2.0, 0.0],
                                [0.0, 2.0],
                            ],  # weights for second input channel
                        ],
                        [  # second output channel
                            [[0.5, 0.5], [0.5, 0.5]],  # weights for first input channel
                            [
                                [1.0, 1.0],
                                [1.0, 1.0],
                            ],  # weights for second input channel
                        ],
                    ],
                    dtype=torch.float32,
                ),  # weight: 2x2x2x2
                torch.tensor([0.0, 1.0], dtype=torch.float32),  # bias
                (1, 1),  # stride
                (0, 0),  # padding
                (1, 1),  # dilation
                1,  # groups
                False,  # channel_last
                torch.tensor([[[[10.0]], [[11.0]]]], dtype=torch.float32),
            ),
            # Test case 10: Convolution with non-zero bias
            (
                "conv2d_with_bias",
                torch.tensor(
                    [[[[1.0, 2.0], [3.0, 4.0]]]], dtype=torch.float32
                ),  # input: 1x1x2x2
                torch.tensor(
                    [[[[1.0, 0.0], [0.0, 1.0]]]], dtype=torch.float32
                ),  # weight: 1x1x2x2
                torch.tensor([10.0], dtype=torch.float32),  # bias=10
                (1, 1),  # stride
                (0, 0),  # padding
                (1, 1),  # dilation
                1,  # groups
                False,  # channel_last
                torch.tensor(
                    [[[[15.0]]]], dtype=torch.float32
                ),  # expected: 5 + 10 = 15
            ),
        ]
    )
    def test_convolution(
        self,
        name: str,
        input_tensor: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        stride: tuple[int, int],
        padding: tuple[int, int],
        dilation: tuple[int, int],
        groups: int,
        channel_last: bool,  # Keep for backward compatibility with test data, but won't use
        expected_output: torch.Tensor,
    ) -> None:
        # Determine if 1D or 2D based on input shape
        is_conv1d = len(input_tensor.shape) == 3
        if is_conv1d:
            output = torch.ops.cadence.conv1d(
                input_tensor,
                weight,
                bias,
                (stride[0],),
                (padding[0],),
                (dilation[0],),
                groups,
            )
        else:
            output = torch.ops.cadence.conv2d(
                input_tensor,
                weight,
                bias,
                stride,
                padding,
                dilation,
                groups,
            )

        # Verify output properties
        self.assertEqual(
            output.dtype,
            input_tensor.dtype,
            f"Output dtype should match input dtype in {name}",
        )
        self.assertEqual(
            output.shape,
            expected_output.shape,
            f"Output shape should match expected shape in {name}",
        )

        # Verify output matches expected values
        self.assertTrue(
            torch.equal(output, expected_output),
            f"Output values don't match expected in {name}. Got {output}, expected {expected_output}",
        )

    @expand(
        [
            (
                "basic_2d_stride1",
                torch.tensor(
                    [[[[1.0, 2.0], [3.0, 4.0]]]], dtype=torch.float32
                ),  # input: 1x1x2x2
                torch.tensor(
                    [[[[1.0, 1.0], [1.0, 1.0]]]], dtype=torch.float32
                ),  # weight: 1x1x2x2 (in PyTorch format, will be transformed to Cadence format)
                torch.tensor([0.0], dtype=torch.float32),  # bias
                (1, 1),  # stride
                (0, 0),  # padding
                (1, 1),  # dilation
                1,  # groups
                (0, 0),  # output_padding
                False,  # channel_last
                torch.tensor(
                    [[[[1.0, 3.0, 2.0], [4.0, 10.0, 6.0], [3.0, 7.0, 4.0]]]],
                    dtype=torch.float32,
                ),
            ),
            # 2D transposed convolution with non-zero bias
            (
                "with_bias",
                torch.tensor(
                    [[[[1.0, 2.0], [3.0, 4.0]]]], dtype=torch.float32
                ),  # input: 1x1x2x2
                torch.tensor(
                    [[[[1.0, 0.0], [0.0, 1.0]]]], dtype=torch.float32
                ),  # weight: 1x1x2x2 (in PyTorch format, will be transformed to Cadence format)
                torch.tensor([5.0], dtype=torch.float32),  # bias=5.0
                (1, 1),  # stride
                (0, 0),  # padding
                (1, 1),  # dilation
                1,  # groups
                (0, 0),  # output_padding
                False,  # channel_last
                torch.tensor(
                    [[[[6.0, 7.0, 5.0], [8.0, 10.0, 7.0], [5.0, 8.0, 9.0]]]],
                    dtype=torch.float32,
                ),
            ),
        ]
    )
    def test_transposed_convolution(
        self,
        name: str,
        input_tensor: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        stride: tuple[int, int],
        padding: tuple[int, int],
        dilation: tuple[int, int],
        groups: int,
        output_padding: tuple[int, int],
        channel_last: bool,
        expected_output: torch.Tensor,
    ) -> None:
        # Apply the same transformations that ReplaceAtenConvolutionWithCadenceConvolutionPass
        # applies to weights: transpose(0,1) then flip spatial dimensions.
        # This converts weights from PyTorch format to Cadence format.
        weight_dim = len(weight.shape)
        flip_dims = [-1] if weight_dim == 3 else [-1, -2]

        # Transform: transpose dims 0 and 1, then flip spatial dimensions
        cadence_weight = weight.transpose(0, 1)
        cadence_weight = torch.flip(cadence_weight, dims=flip_dims)

        output = torch.ops.cadence.transposed_convolution(
            input_tensor,
            cadence_weight,
            bias,
            stride,
            padding,
            dilation,
            output_padding,
            groups,
            channel_last,
        )

        # Verify output properties
        self.assertEqual(
            output.dtype,
            input_tensor.dtype,
            f"Output dtype should match input dtype in {name}",
        )
        self.assertEqual(
            output.shape,
            expected_output.shape,
            f"Output shape should match expected shape in {name}",
        )

        # Verify output matches expected values
        self.assertTrue(
            torch.equal(output, expected_output),
            f"Output values don't match expected in {name}. Got {output}, expected {expected_output}",
        )

    @expand(
        [
            # Basic non-quantized average pooling
            (
                "basic_non_quantized",
                torch.tensor(
                    [
                        [
                            [
                                [1.0, 2.0, 3.0, 4.0],
                                [5.0, 6.0, 7.0, 8.0],
                                [9.0, 10.0, 11.0, 12.0],
                                [13.0, 14.0, 15.0, 16.0],
                            ]
                        ]
                    ],
                    dtype=torch.float32,
                ),  # input: 1x1x4x4
                (2, 2),  # kernel_size
                (2, 2),  # stride
                (0, 0),  # padding
                False,  # ceil_mode
                False,  # count_include_pad
                None,  # divisor_override
                None,  # in_zero_point (non-quantized)
                False,  # channel_last
                torch.tensor(
                    [[[[3.5, 5.5], [11.5, 13.5]]]], dtype=torch.float32
                ),  # expected: average of 2x2 blocks
            ),
            # Non-quantized with count_include_pad=True and padding
            (
                "non_quantized_count_include_pad",
                torch.tensor(
                    [[[[1.0, 2.0], [3.0, 4.0]]]], dtype=torch.float32
                ),  # input: 1x1x2x2
                (3, 3),  # kernel_size (larger than input)
                (1, 1),  # stride
                (1, 1),  # padding
                False,  # ceil_mode
                True,  # count_include_pad=True
                None,  # divisor_override
                None,  # in_zero_point (non-quantized)
                False,  # channel_last
                torch.tensor(
                    [[[[2.5, 2.5], [2.5, 2.5]]]],
                    dtype=torch.float32,
                ),
            ),
            # Non-quantized with divisor_override
            (
                "non_quantized_divisor_override",
                torch.tensor(
                    [[[[2.0, 4.0], [6.0, 8.0]]]], dtype=torch.float32
                ),  # input: 1x1x2x2
                (2, 2),  # kernel_size
                (1, 1),  # stride
                (0, 0),  # padding
                False,  # ceil_mode
                False,  # count_include_pad
                2,  # divisor_override (instead of 4)
                None,  # in_zero_point (non-quantized)
                False,  # channel_last
                torch.tensor(
                    [[[[10.0]]]], dtype=torch.float32
                ),  # expected: (2+4+6+8)/2 = 10
            ),
            # Quantized with non-zero zero_point and padding
            (
                "quantized_nonzero_zero_point",
                torch.tensor(
                    [[[[130, 132], [134, 136]]]], dtype=torch.uint8
                ),  # input: 1x1x2x2, values around zero_point=128
                (3, 3),  # kernel_size
                (1, 1),  # stride
                (1, 1),  # padding
                False,  # ceil_mode
                True,  # count_include_pad=True
                None,  # divisor_override
                128,  # in_zero_point=128 (padded areas will have this value)
                False,  # channel_last
                torch.tensor(
                    [[[[130, 130], [130, 130]]]], dtype=torch.uint8
                ),  # expected: averages including padded zero_point values
            ),
            # Quantized with divisor_override
            (
                "quantized_divisor_override",
                torch.tensor(
                    [[[[64, 96], [128, 160]]]], dtype=torch.float32
                ),  # input: 1x1x2x2
                (2, 2),  # kernel_size
                (1, 1),  # stride
                (0, 0),  # padding
                False,  # ceil_mode
                False,  # count_include_pad
                2,  # divisor_override (instead of 4)
                None,  # in_zero_point=None
                False,  # channel_last
                torch.tensor(
                    [[[[224]]]], dtype=torch.float32
                ),  # expected: (64+96+128+160)/2 = 224
            ),
            # Large values that need clamping
            (
                "quantized_clamping_test",
                torch.tensor(
                    [[[[120, 125], [125, 127]]]], dtype=torch.int8
                ),  # input: 1x1x2x2, large values for int8
                (2, 2),  # kernel_size
                (1, 1),  # stride
                (0, 0),  # padding
                False,  # ceil_mode
                False,  # count_include_pad
                None,  # divisor_override
                0,  # in_zero_point=0
                False,  # channel_last
                torch.tensor(
                    [[[[124]]]], dtype=torch.int8
                ),  # expected: (120+125+125+127)/4 = 124.25 -> 124, within int8 range
            ),
        ]
    )
    def test_avg_pool2d(
        self,
        name: str,
        input_tensor: torch.Tensor,
        kernel_size: tuple[int, int],
        stride: tuple[int, int],
        padding: tuple[int, int],
        ceil_mode: bool,
        count_include_pad: bool,
        divisor_override: int | None,
        in_zero_point: int | None,
        channel_last: bool,
        expected_output: torch.Tensor,
    ) -> None:
        output = torch.ops.cadence.avg_pool2d(
            input_tensor,
            kernel_size,
            stride,
            padding,
            ceil_mode,
            count_include_pad,
            divisor_override,
            in_zero_point if in_zero_point is None else torch.tensor([in_zero_point]),
            channel_last,
        )

        # Verify output properties
        self.assertEqual(
            output.dtype,
            input_tensor.dtype,
            f"Output dtype should match input dtype in {name}",
        )
        self.assertEqual(
            output.shape,
            expected_output.shape,
            f"Output shape should match expected shape in {name}",
        )

        # Verify output matches expected values
        if input_tensor.dtype.is_floating_point:
            self.assertTrue(
                torch.allclose(output, expected_output, rtol=1e-4, atol=1e-4),
                f"Output values don't match expected in {name}. Got {output}, expected {expected_output}",
            )
        else:
            self.assertTrue(
                torch.equal(output, expected_output),
                f"Output values don't match expected in {name}. Got {output}, expected {expected_output}",
            )

    @expand(
        [
            # Basic 2x2 kernel, stride 1, no padding, NCHW
            (
                "nchw_basic_2x2",
                torch.tensor(
                    [[[[1, 2, 3], [4, 5, 6], [7, 8, 9]]]], dtype=torch.float32
                ),  # (N=1, C=1, H=3, W=3)
                (2, 2),  # kernel_size
                (1, 1),  # dilation
                (0, 0),  # padding
                (1, 1),  # stride
                None,  # in_zero_point
                False,  # channel_last
                False,
                torch.tensor(
                    [
                        [[1, 2, 4, 5], [2, 3, 5, 6], [4, 5, 7, 8], [5, 6, 8, 9]],
                    ],
                    dtype=torch.float32,
                ),
            ),
            # 2x2 kernel, stride 2, no padding, NCHW
            (
                "nchw_stride2",
                torch.tensor(
                    [[[[1, 2, 3], [4, 5, 6], [7, 8, 9]]]], dtype=torch.float32
                ),
                (2, 2),
                (1, 1),
                (0, 0),
                (2, 2),
                None,
                False,
                False,
                torch.tensor(
                    [
                        [[1, 2, 4, 5]],
                    ],
                    dtype=torch.float32,  # Only every other patch in each dim
                ),
            ),
            # 2x2 kernel, stride 1, padding 1, NCHW
            (
                "nchw_padding1",
                torch.tensor([[[[1, 2], [3, 4]]]], dtype=torch.float32),  # (1,1,2,2)
                (2, 2),
                (1, 1),
                (1, 1),
                (1, 1),
                None,
                False,
                False,
                torch.tensor(
                    [
                        [
                            [0, 0, 0, 1],
                            [0, 0, 1, 2],
                            [0, 0, 2, 0],
                            [0, 1, 0, 3],
                            [1, 2, 3, 4],
                            [2, 0, 4, 0],
                            [0, 3, 0, 0],
                            [3, 4, 0, 0],
                            [4, 0, 0, 0],
                        ],
                    ],
                    dtype=torch.float32,
                ),
            ),
            # 2x2 kernel, stride 1, no padding, NHWC
            (
                "nhwc_basic_2x2",
                torch.tensor(
                    [[[[1], [2], [3]], [[4], [5], [6]], [[7], [8], [9]]]],
                    dtype=torch.float32,
                ),  # (N=1, H=3, W=3, C=1)
                (2, 2),
                (1, 1),
                (0, 0),
                (1, 1),
                None,
                True,
                False,
                torch.tensor(
                    [
                        [[1, 2, 4, 5], [2, 3, 5, 6], [4, 5, 7, 8], [5, 6, 8, 9]],
                    ],
                    dtype=torch.float32,
                ),
            ),
            # 2x2 kernel, stride 1, no padding, NCHW, in_zero_point=1
            (
                "nchw_in_zero_point_no_padding",
                torch.tensor([[[[2, 3, 4], [5, 6, 7], [8, 9, 10]]]], dtype=torch.int8),
                (2, 2),
                (1, 1),
                (0, 0),
                (1, 1),
                torch.tensor(1, dtype=torch.int32),
                False,
                False,
                torch.tensor(
                    [
                        [[2, 3, 5, 6], [3, 4, 6, 7], [5, 6, 8, 9], [6, 7, 9, 10]],
                    ],
                    dtype=torch.int8,
                ),
            ),
            (
                "nchw_in_zero_point_with_padding=1_and_stride=2",
                torch.tensor([[[[2, 3, 4], [5, 6, 7], [8, 9, 10]]]], dtype=torch.int8),
                (2, 2),
                (1, 1),
                (1, 1),
                (2, 2),
                torch.tensor(-1, dtype=torch.int32),
                False,
                False,
                torch.tensor(
                    [
                        [
                            [-1, -1, -1, 2],
                            [-1, -1, 3, 4],
                            [-1, 5, -1, 8],
                            [6, 7, 9, 10],
                        ],
                    ],
                    dtype=torch.int8,
                ),
            ),
            # 2x2 kernel, stride 1, no padding, NHWC, in_zero_point=2
            (
                "nhwc_in_zero_point",
                torch.tensor(
                    [[[[3], [4], [5]], [[6], [7], [8]], [[9], [10], [11]]]],
                    dtype=torch.int8,
                ),
                (2, 2),
                (1, 1),
                (0, 0),
                (1, 1),
                torch.tensor(2, dtype=torch.int32),
                True,
                False,
                torch.tensor(
                    [
                        [[3, 4, 6, 7], [4, 5, 7, 8], [6, 7, 9, 10], [7, 8, 10, 11]],
                    ],
                    dtype=torch.int8,
                ),
            ),
            # Multi-channel input, 2x2 kernel, stride 1, no padding, NCHW
            (
                "nchw_multi_channel",
                torch.tensor(
                    [
                        [
                            [[1, 2, 3], [4, 5, 6], [7, 8, 9]],  # channel 0
                            [[10, 11, 12], [13, 14, 15], [16, 17, 18]],  # channel 1
                        ]
                    ],
                    dtype=torch.float32,
                ),  # (1,2,3,3)
                (2, 2),
                (1, 1),
                (0, 0),
                (1, 1),
                None,
                False,
                False,
                torch.tensor(
                    [
                        [
                            [1, 2, 4, 5, 10, 11, 13, 14],
                            [2, 3, 5, 6, 11, 12, 14, 15],
                            [4, 5, 7, 8, 13, 14, 16, 17],
                            [5, 6, 8, 9, 14, 15, 17, 18],
                        ],
                    ],
                    dtype=torch.float32,
                ),
            ),
            # Multi-channel input, 2x2 kernel, stride 1, no padding, NHWC.
            # Same channel values as nchw_multi_channel above, just laid out
            # in NHWC order. Expected output is byte-for-byte identical to
            # the NCHW case — this asserts that NHWC im2row produces the
            # channel-major [c][kp] layout (matching torch.nn.functional.unfold
            # after NHWC->NCHW conversion). A [kp][c] layout (the prior bug)
            # would instead produce [1, 10, 2, 11, 4, 13, 5, 14, ...].
            (
                "nhwc_multi_channel",
                torch.tensor(
                    [
                        [
                            [[1, 10], [2, 11], [3, 12]],
                            [[4, 13], [5, 14], [6, 15]],
                            [[7, 16], [8, 17], [9, 18]],
                        ]
                    ],
                    dtype=torch.float32,
                ),  # (N=1, H=3, W=3, C=2)
                (2, 2),
                (1, 1),
                (0, 0),
                (1, 1),
                None,
                True,  # channel_last
                False,
                torch.tensor(
                    [
                        [
                            [1, 2, 4, 5, 10, 11, 13, 14],
                            [2, 3, 5, 6, 11, 12, 14, 15],
                            [4, 5, 7, 8, 13, 14, 16, 17],
                            [5, 6, 8, 9, 14, 15, 17, 18],
                        ],
                    ],
                    dtype=torch.float32,
                ),
            ),
            # Multi-channel input and multi-channel zero-point
            (
                "nchw_multi_channel_and_zero_point_no_padding",
                torch.tensor([[[1, 2, 3]], [[4, 5, 6]]], dtype=torch.int32),
                (1, 2),
                (1, 1),
                (0, 0),
                (1, 1),
                torch.tensor([-1, -2], dtype=torch.int32),
                False,
                False,
                torch.tensor([[[1, 2], [2, 3]], [[4, 5], [5, 6]]], dtype=torch.int32),
            ),
            (
                "nchw_multi_channel_and_zero_point_with_padding=1_and_stride=(2, 1)",
                torch.tensor([[[1, 2, 3]], [[4, 5, 6]]], dtype=torch.int32),
                (1, 2),
                (1, 1),
                (2, 1),
                (2, 2),
                torch.tensor([-1, -2], dtype=torch.int32),
                False,
                False,
                torch.tensor(
                    [
                        [
                            [-1, -1],
                            [-1, -1],
                            [-1, 1],
                            [2, 3],
                            [-1, -1],
                            [-1, -1],
                        ],
                        [
                            [-2, -2],
                            [-2, -2],
                            [-2, 4],
                            [5, 6],
                            [-2, -2],
                            [-2, -2],
                        ],
                    ],
                    dtype=torch.int32,
                ),
            ),
            (
                "per_tensor",
                torch.tensor(
                    [[[[3], [4], [5]], [[6], [7], [8]], [[9], [10], [11]]]],
                    dtype=torch.int8,
                ),
                (2, 2),
                (1, 1),
                (0, 0),
                (1, 1),
                2,
                True,
                True,
                torch.tensor(
                    [
                        [[3, 4, 6, 7], [4, 5, 7, 8], [6, 7, 9, 10], [7, 8, 10, 11]],
                    ],
                    dtype=torch.int8,
                ),
            ),
        ]
    )
    def test_im2row(
        self,
        name: str,
        input_tensor: torch.Tensor,
        kernel_size: tuple[int, int],
        dilation: tuple[int, int],
        padding: tuple[int, int],
        stride: tuple[int, int],
        in_zero_point: torch.Tensor | None,
        channel_last: bool,
        per_tensor: bool,
        expected_output: torch.Tensor,
    ) -> None:
        if per_tensor:
            output = torch.ops.cadence.im2row.per_tensor(
                input_tensor,
                kernel_size,
                dilation,
                padding,
                stride,
                in_zero_point,
                channel_last,
            )
        else:
            output = torch.ops.cadence.im2row(
                input_tensor,
                kernel_size,
                dilation,
                padding,
                stride,
                in_zero_point,
                channel_last,
            )
        self.assertEqual(
            output.shape,
            expected_output.shape,
            f"im2row output shape mismatch in {name}",
        )
        self.assertTrue(
            torch.equal(output, expected_output),
            f"im2row output mismatch in {name}: got {output}, expected {expected_output}",
        )

    @expand(
        [
            (
                "basic_2x2",
                torch.tensor([[[[1, 2], [3, 4]]]], dtype=torch.int32),
                (2, 2),
                (1, 1),
                (0, 0),
                (1, 1),
                (0, 0),
                None,
                False,
                torch.tensor(
                    [
                        [
                            [0, 0, 0, 1],
                            [0, 0, 1, 2],
                            [0, 0, 2, 0],
                            [0, 1, 0, 3],
                            [1, 2, 3, 4],
                            [2, 0, 4, 0],
                            [0, 3, 0, 0],
                            [3, 4, 0, 0],
                            [4, 0, 0, 0],
                        ]
                    ],
                    dtype=torch.int32,
                ),
            ),
            (
                "basic_2x2_with_zero_point",
                torch.tensor([[[[1, 2], [3, 4]]]], dtype=torch.int32),
                (2, 2),
                (1, 1),
                (0, 0),
                (1, 1),
                (0, 0),
                torch.tensor(100, dtype=torch.int32),
                False,
                torch.tensor(
                    [
                        [
                            [100, 100, 100, 1],
                            [100, 100, 1, 2],
                            [100, 100, 2, 100],
                            [100, 1, 100, 3],
                            [1, 2, 3, 4],
                            [2, 100, 4, 100],
                            [100, 3, 100, 100],
                            [3, 4, 100, 100],
                            [4, 100, 100, 100],
                        ]
                    ],
                    dtype=torch.int32,
                ),
            ),
            (
                "basic_2x2_with_stride_2",
                torch.tensor([[[[1, 2], [3, 4]]]], dtype=torch.int32),
                (2, 2),  # kernel size
                (1, 1),  # dilation
                (0, 0),  # padding
                (2, 2),  # stride
                (0, 0),  # output padding
                None,
                False,
                torch.tensor(
                    [
                        [
                            [0, 0, 0, 1],
                            [0, 0, 1, 0],
                            [0, 0, 0, 2],
                            [0, 0, 2, 0],
                            [0, 1, 0, 0],
                            [1, 0, 0, 0],
                            [0, 2, 0, 0],
                            [2, 0, 0, 0],
                            [0, 0, 0, 3],
                            [0, 0, 3, 0],
                            [0, 0, 0, 4],
                            [0, 0, 4, 0],
                            [0, 3, 0, 0],
                            [3, 0, 0, 0],
                            [0, 4, 0, 0],
                            [4, 0, 0, 0],
                        ]
                    ],
                    dtype=torch.int32,
                ),
            ),
            (
                "batch2_with_batch2_zero_point",
                torch.tensor(
                    [
                        [[[1, 2], [3, 4]]],
                        [[[5, 6], [7, 8]]],
                    ],
                    dtype=torch.int32,
                ),  # input: (2,1,2,2)
                (2, 2),  # kernel_size
                (1, 1),  # dilation
                (0, 0),  # padding
                (1, 1),  # stride
                (0, 0),  # output_padding
                torch.tensor([100, 200], dtype=torch.int32),  # in_zero_point per batch
                False,  # channel_last
                torch.tensor(
                    [
                        [
                            [100, 100, 100, 1],
                            [100, 100, 1, 2],
                            [100, 100, 2, 100],
                            [100, 1, 100, 3],
                            [1, 2, 3, 4],
                            [2, 100, 4, 100],
                            [100, 3, 100, 100],
                            [3, 4, 100, 100],
                            [4, 100, 100, 100],
                        ],
                        [
                            [200, 200, 200, 5],
                            [200, 200, 5, 6],
                            [200, 200, 6, 200],
                            [200, 5, 200, 7],
                            [5, 6, 7, 8],
                            [6, 200, 8, 200],
                            [200, 7, 200, 200],
                            [7, 8, 200, 200],
                            [8, 200, 200, 200],
                        ],
                    ],
                    dtype=torch.int32,
                ),
            ),
        ]
    )
    def test_transposed_im2row(
        self,
        name: str,
        input_tensor: torch.Tensor,
        kernel_size: tuple[int, int],
        dilation: tuple[int, int],
        padding: tuple[int, int],
        stride: tuple[int, int],
        output_padding: tuple[int, int],
        in_zero_point: torch.Tensor | int | None,
        channel_last: bool,
        expected_output: torch.Tensor,
    ) -> None:
        output = torch.ops.cadence.transposed_im2row(
            input_tensor,
            kernel_size,
            dilation,
            padding,
            stride,
            output_padding,
            in_zero_point,
            channel_last,
        )

        self.assertEqual(
            output.shape,
            expected_output.shape,
            f"transposed_im2row output shape mismatch in {name}: got {output.shape}, expected {expected_output.shape}",
        )
        self.assertTrue(
            torch.equal(output, expected_output),
            f"transposed_im2row output mismatch in {name}: got {output}, expected {expected_output}",
        )

    @expand(
        [
            (
                "1_group",
                torch.tensor([[0, 1, 2], [3, 4, 5], [6, 7, 8]], dtype=torch.int8),
                torch.tensor([1, 1, 1], dtype=torch.float32),
                torch.tensor([0, 0, 0], dtype=torch.int8),
                torch.tensor([0, 2, 1], dtype=torch.int64),
                torch.tensor(
                    [[0.0, 1.0, 2.0], [6.0, 7.0, 8.0], [3.0, 4.0, 5.0]],
                    dtype=torch.float32,
                ),
            ),
            (
                "2_groups",
                torch.tensor(
                    [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]], dtype=torch.int8
                ),
                torch.tensor([[0.5, 1.0], [1.5, 2.0], [2.5, 3.0]], dtype=torch.float32),
                torch.tensor([[0, 1], [2, 3], [4, 5]], dtype=torch.int8),
                torch.tensor([0, 2, 1], dtype=torch.int64),
                torch.tensor(
                    [
                        [0.0, 0.5, 1.0, 2.0],
                        [10.0, 12.5, 15.0, 18.0],
                        [3.0, 4.5, 6.0, 8.0],
                    ],
                    dtype=torch.float32,
                ),
            ),
            (
                "1_group_none_zero_point",
                torch.tensor([[0, 1, 2], [3, 4, 5], [6, 7, 8]], dtype=torch.int8),
                torch.tensor([1, 1, 1], dtype=torch.float32),
                None,
                torch.tensor([0, 2, 1], dtype=torch.int64),
                torch.tensor(
                    [[0.0, 1.0, 2.0], [6.0, 7.0, 8.0], [3.0, 4.0, 5.0]],
                    dtype=torch.float32,
                ),
            ),
            (
                "1_group_batch2",
                torch.tensor([[0, 1, 2], [3, 4, 5], [6, 7, 8]], dtype=torch.int8),
                torch.tensor([1, 1, 1], dtype=torch.float32),
                torch.tensor([0, 0, 0], dtype=torch.int8),
                torch.tensor([[0, 2, 1], [1, 0, 2]], dtype=torch.int64),
                torch.tensor(
                    [
                        [[0.0, 1.0, 2.0], [6.0, 7.0, 8.0], [3.0, 4.0, 5.0]],
                        [[3.0, 4.0, 5.0], [0.0, 1.0, 2.0], [6.0, 7.0, 8.0]],
                    ],
                    dtype=torch.float32,
                ),
            ),
            (
                "2_groups_batch2",
                torch.tensor(
                    [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]], dtype=torch.int8
                ),
                torch.tensor([[0.5, 1.0], [1.5, 2.0], [2.5, 3.0]], dtype=torch.float32),
                torch.tensor([[0, 1], [2, 3], [4, 5]], dtype=torch.int8),
                torch.tensor([[0, 2, 1], [2, 1, 0]], dtype=torch.int64),
                torch.tensor(
                    [
                        [
                            [0.0, 0.5, 1.0, 2.0],
                            [10.0, 12.5, 15.0, 18.0],
                            [3.0, 4.5, 6.0, 8.0],
                        ],
                        [
                            [10.0, 12.5, 15.0, 18.0],
                            [3.0, 4.5, 6.0, 8.0],
                            [0.0, 0.5, 1.0, 2.0],
                        ],
                    ],
                    dtype=torch.float32,
                ),
            ),
            (
                "1_group_none_zero_point_batch2",
                torch.tensor([[0, 1, 2], [3, 4, 5], [6, 7, 8]], dtype=torch.int8),
                torch.tensor([1, 1, 1], dtype=torch.float32),
                None,
                torch.tensor([[0, 2, 1], [1, 0, 2]], dtype=torch.int64),
                torch.tensor(
                    [
                        [[0.0, 1.0, 2.0], [6.0, 7.0, 8.0], [3.0, 4.0, 5.0]],
                        [[3.0, 4.0, 5.0], [0.0, 1.0, 2.0], [6.0, 7.0, 8.0]],
                    ],
                    dtype=torch.float32,
                ),
            ),
        ]
    )
    def test_quantized_embedding_byte(
        self,
        name: str,
        weight: torch.Tensor,
        weight_scales: torch.Tensor,
        weight_zero_points: torch.Tensor | None,
        indices: torch.Tensor,
        expected_out: torch.Tensor,
    ) -> None:
        self.assertTrue(
            torch.equal(
                torch.ops.cadence.quantized_embedding_byte(
                    weight, weight_scales, weight_zero_points, indices
                ),
                expected_out,
            )
        )

    @expand(
        [
            *[
                (
                    dtype,
                    (4, 4),
                    full_matrices,
                )
                for dtype in [torch.float32, torch.float64]
                for full_matrices in [True, False]
            ]
        ]
    )
    def test_linalg_svd_outputs_are_contiguous(
        self,
        dtype: torch.dtype,
        shape: tuple[int, int],
        full_matrices: bool,
    ) -> None:
        m, n = shape
        a = torch.eye(m, n, dtype=dtype)

        U, S, Vh = torch.ops.cadence.linalg_svd(a, full_matrices)

        self.assertTrue(U.is_contiguous(), "U not contiguous")
        self.assertTrue(S.is_contiguous(), "S not contiguous")
        self.assertTrue(Vh.is_contiguous(), "Vh not contiguous")
        self.assertTrue(U.dtype == dtype, "U dtype mismatch")
        self.assertTrue(S.dtype == dtype, "S dtype mismatch")
        self.assertTrue(Vh.dtype == dtype, "Vh dtype mismatch")

    def test_quantized_add(self) -> None:
        # Test quantized_add (default variant), just to make sure it runs since wrapper around per_tensor variant
        X = torch.tensor([[1, 2], [3, 4]], dtype=torch.int8)
        X_scale = torch.tensor([0.1])
        X_zero_point = torch.tensor([0])
        Y = torch.tensor([[5, 6], [7, 8]], dtype=torch.int8)
        Y_scale = torch.tensor([0.1])
        Y_zero_point = torch.tensor([0])
        out_scale = 0.1
        out_zero_point = 0
        torch.ops.cadence.quantized_add(
            X,
            X_scale,
            X_zero_point,
            Y,
            Y_scale,
            Y_zero_point,
            out_scale,
            out_zero_point,
        )

    @expand(
        [
            # X=5, zp=4 → dequant=0.8*(5-4)=0.8; Y=5, zp=4 → dequant=0.8
            # mul=0.64; quantize: round(0.64/0.8)+4=1+4=5
            ("int8", 5, 0.8, 4, 5, 0.8, 4, 0.8, 4, 5, torch.int8),
            ("int16", 5, 0.8, 4, 5, 0.8, 4, 0.8, 4, 5, torch.int16),
            ("uint8", 5, 0.8, 4, 5, 0.8, 4, 0.8, 4, 5, torch.uint8),
        ]
    )
    def test_quantized_mul(
        self,
        name: str,
        X: int,
        X_scale: float,
        X_zero_point: int,
        Y: int,
        Y_scale: float,
        Y_zero_point: int,
        out_scale: float,
        out_zero_point: int,
        expected_value: int,
        dtype: torch.dtype,
    ) -> None:
        X_tensor = torch.tensor([X], dtype=dtype)
        Y_tensor = torch.tensor([Y], dtype=dtype)
        expected_output = torch.tensor([expected_value], dtype=dtype)

        output = torch.ops.cadence.quantized_mul.per_tensor(
            X_tensor,
            X_scale,
            X_zero_point,
            Y_tensor,
            Y_scale,
            Y_zero_point,
            out_scale,
            out_zero_point,
        )

        self.assertTrue(
            torch.equal(output, expected_output),
            f"Values don't match in {name}: got {output}, expected {expected_output}",
        )

    def test_requantize(self) -> None:
        # Test requantize (default variant), just to make sure it runs since wrapper around per_tensor variant
        input_tensor = torch.tensor([[1, 2], [3, 4]], dtype=torch.int8)
        in_scale = torch.tensor([0.1])
        in_zero_point = torch.tensor([0])
        out_scale_tensor = torch.tensor([0.2])
        out_zero_point_tensor = torch.tensor([0])
        torch.ops.cadence.requantize(
            input_tensor,
            in_scale,
            in_zero_point,
            out_scale_tensor,
            out_zero_point_tensor,
            ScalarType.CHAR,
        )

    def test_quantized_conv2d_nchw(self) -> None:
        # Test quantized_conv2d_nchw (default variant), just to make sure it runs since wrapper around per_tensor variant
        input_conv = torch.tensor([[[[1, 2], [3, 4]]]], dtype=torch.int8)
        weight_conv = torch.tensor([[[[1, 0], [0, 1]]]], dtype=torch.int8)
        bias_conv = torch.tensor([0], dtype=torch.int32)
        stride = [1, 1]
        padding = [0, 0]
        dilation = [1, 1]
        groups = 1
        input_zero_point = 0
        weight_zero_point = torch.tensor([0])
        bias_scale = torch.tensor([1.0])
        conv_out_scale = 0.1
        conv_out_zero_point = 0
        out_multiplier = torch.tensor([1073741824], dtype=torch.int32)
        out_shift = torch.tensor([0], dtype=torch.int32)
        torch.ops.cadence.quantized_conv2d_nchw(
            input_conv,
            weight_conv,
            bias_conv,
            stride,
            padding,
            dilation,
            groups,
            input_zero_point,
            weight_zero_point,
            bias_scale,
            conv_out_scale,
            conv_out_zero_point,
            out_multiplier,
            out_shift,
        )

    def test_quantized_relu(self) -> None:
        # Test quantized_relu (default variant), just to make sure it runs since wrapper around per_tensor variant
        X_relu = torch.tensor([[-1, 0, 1, 3]], dtype=torch.int8)
        X_zero_point_relu = torch.tensor([0])
        relu_out_zero_point = 0
        out_multiplier_relu = torch.tensor([1073741824], dtype=torch.int32)
        out_shift_relu = torch.tensor([0], dtype=torch.int32)
        torch.ops.cadence.quantized_relu(
            X_relu,
            X_zero_point_relu,
            relu_out_zero_point,
            out_multiplier_relu,
            out_shift_relu,
        )

    def test_quantized_conv2d_nhwc(self) -> None:
        # Test quantized_conv2d_nhwc (default variant), just to make sure it runs since wrapper around per_tensor variant
        stride = [1, 1]
        padding = [0, 0]
        dilation = [1, 1]
        groups = 1
        input_zero_point = 0
        weight_zero_point = torch.tensor([0])
        bias_scale = torch.tensor([1.0])
        conv_out_scale = 0.1
        conv_out_zero_point = 0
        input_nhwc = torch.tensor([[[[1], [2]], [[3], [4]]]], dtype=torch.int8)
        weight_nhwc = torch.tensor([[[[1], [0]], [[0], [1]]]], dtype=torch.int8)
        bias_nhwc = torch.tensor([0], dtype=torch.int32)
        out_multiplier = torch.tensor([1073741824], dtype=torch.int32)
        out_shift = torch.tensor([0], dtype=torch.int32)
        torch.ops.cadence.quantized_conv2d_nhwc(
            input_nhwc,
            weight_nhwc,
            bias_nhwc,
            stride,
            padding,
            dilation,
            groups,
            input_zero_point,
            weight_zero_point,
            bias_scale,
            conv_out_scale,
            conv_out_zero_point,
            out_multiplier,
            out_shift,
        )

    def test_quantized_layer_norm(self) -> None:
        # Test quantized_layer_norm (default variant), just to make sure it runs since wrapper around per_tensor variant
        X_ln = torch.tensor([[-1, 1]], dtype=torch.int8)
        X_scale_ln = torch.tensor([0.1])
        X_zero_point_ln = torch.tensor([0])
        normalized_shape = [2]
        weight_ln = torch.tensor([1.0, 1.0])
        bias_ln = torch.tensor([0.0, 0.0])
        eps = 1e-5
        output_scale = 0.1
        output_zero_point = 0
        torch.ops.cadence.quantized_layer_norm(
            X_ln,
            X_scale_ln,
            X_zero_point_ln,
            normalized_shape,
            weight_ln,
            bias_ln,
            eps,
            output_scale,
            output_zero_point,
        )

    def test_softmax_f32_f32(self) -> None:
        # Just a wrapper around torch.nn.functional.softmax, so just ensure that it runs
        input_tensor = torch.tensor(
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32
        )
        output = torch.ops.cadence._softmax_f32_f32(input_tensor, dim=1)
        self.assertEqual(output.dtype, torch.float32)
        self.assertEqual(output.shape, input_tensor.shape)

    @expand(
        [
            (
                "basic_hidden_dim_4",
                torch.tensor([[1.0, 2.0]], dtype=torch.float32),  # inputs: 1x2
                torch.tensor(
                    [[0.5, 0.5, 0.5, 0.5]], dtype=torch.float32
                ),  # hidden: 1x4
                torch.ones(
                    (12, 2), dtype=torch.int8
                ),  # weights_inputs: 12x2 (3*4 x input_dim=2)
                0.1,  # w_i_scale
                torch.ones((12, 4), dtype=torch.int8),  # weights_hidden: 12x4 (3*4 x 4)
                0.1,  # w_h_scale
                torch.zeros(12, dtype=torch.int8),  # bias_inputs: 12
                0.1,  # b_scale
                torch.zeros(12, dtype=torch.int8),  # bias_hidden: 12
            ),
            (
                "invalid_batch_size_2",
                torch.tensor(
                    [[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]], dtype=torch.float32
                ),  # inputs: 2x3
                torch.tensor(
                    [[0.5, 0.5, 0.5, 0.5], [0.3, 0.3, 0.3, 0.3]], dtype=torch.float32
                ),  # hidden: 2x4
                torch.ones((12, 3), dtype=torch.int8),  # weights_inputs: 12x3
                0.1,  # w_i_scale
                torch.ones((12, 4), dtype=torch.int8),  # weights_hidden: 12x4
                0.1,  # w_h_scale
                torch.zeros(12, dtype=torch.int8),  # bias_inputs: 12
                0.1,  # b_scale
                torch.zeros(12, dtype=torch.int8),  # bias_hidden: 12
            ),
            (
                "non_zero_biases",
                torch.tensor([[1.0, 1.0]], dtype=torch.float32),  # inputs: 1x2
                torch.zeros((1, 4), dtype=torch.float32),  # hidden: 1x4
                torch.ones((12, 2), dtype=torch.int8),  # weights_inputs: 12x2
                0.2,  # w_i_scale
                torch.ones((12, 4), dtype=torch.int8),  # weights_hidden: 12x4
                0.1,  # w_h_scale
                torch.tensor(
                    [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3], dtype=torch.int8
                ),  # bias_inputs: 12
                0.1,  # b_scale
                torch.tensor(
                    [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3], dtype=torch.int8
                ),  # bias_hidden: 12
            ),
            (
                "negative_weights",
                torch.tensor([[1.0, -1.0]], dtype=torch.float32),  # inputs: 1x2
                torch.tensor(
                    [[0.5, -0.5, 0.5, -0.5]], dtype=torch.float32
                ),  # hidden: 1x4
                torch.tensor(
                    [[1, -1], [-1, 1]] * 6, dtype=torch.int8
                ),  # weights_inputs: 12x2 (alternating pattern)
                0.1,  # w_i_scale
                torch.tensor(
                    [[1, -1, 1, -1], [-1, 1, -1, 1]] * 6, dtype=torch.int8
                ),  # weights_hidden: 12x4 (alternating pattern)
                0.1,  # w_h_scale
                torch.zeros(12, dtype=torch.int8),  # bias_inputs: 12
                0.1,  # b_scale
                torch.zeros(12, dtype=torch.int8),  # bias_hidden: 12
            ),
            (
                "hidden_dim_8",
                torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32),  # inputs: 1x3
                torch.tensor(
                    [[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]], dtype=torch.float32
                ),  # hidden: 1x8
                torch.ones((24, 3), dtype=torch.int8),  # weights_inputs: 24x3 (3*8 x 3)
                0.1,  # w_i_scale
                torch.ones((24, 8), dtype=torch.int8),  # weights_hidden: 24x8 (3*8 x 8)
                0.1,  # w_h_scale
                torch.zeros(24, dtype=torch.int8),  # bias_inputs: 24
                0.1,  # b_scale
                torch.zeros(24, dtype=torch.int8),  # bias_hidden: 24
            ),
        ]
    )
    def test_quantized_w8a32_gru(
        self,
        name: str,
        inputs: torch.Tensor,
        hidden: torch.Tensor,
        weights_inputs: torch.Tensor,
        w_i_scale: float,
        weights_hidden: torch.Tensor,
        w_h_scale: float,
        bias_inputs: torch.Tensor,
        b_scale: float,
        bias_hidden: torch.Tensor,
    ) -> None:

        if name == "invalid_batch_size_2":
            with self.assertRaises(ValueError) as context:
                torch.ops.cadence.quantized_w8a32_gru(
                    inputs,
                    hidden,
                    weights_inputs,
                    w_i_scale,
                    weights_hidden,
                    w_h_scale,
                    bias_inputs,
                    b_scale,
                    bias_hidden,
                )
            self.assertIn(
                "Leading dimension 0 of hidden state must be 1", str(context.exception)
            )
            return

        output = torch.ops.cadence.quantized_w8a32_gru(
            inputs,
            hidden,
            weights_inputs,
            w_i_scale,
            weights_hidden,
            w_h_scale,
            bias_inputs,
            b_scale,
            bias_hidden,
        )

        # Verify output properties
        self.assertEqual(
            output.dtype,
            torch.float32,
            f"Output dtype should be float32 in {name}",
        )
        expected_shape = (2, inputs.shape[0], inputs.shape[1], hidden.shape[-1])
        self.assertEqual(
            output.shape,
            expected_shape,
            f"Output shape should match {expected_shape} in {name}",
        )
        assert isinstance(output, torch.Tensor)

        # Verify output is bounded: GRU hidden state is a convex combination of
        # tanh([-1,1]) and previous hidden([-1,1]), so output should be in [-1,1]
        self.assertTrue(
            torch.all(output >= -1.0) and torch.all(output <= 1.0),
            f"Output values should be in [-1.1, 1.1] in {name}. Got min={output.min():.4f}, max={output.max():.4f}",
        )

    def test_quantized_w8a32_gru_single_step_matches_float_gru(self) -> None:
        # One [batch, seq_len=1, input] step with a [1, 1, hidden] hidden, the
        # layout the fake kernel and the HiFi kernel use, against nn.GRU on the
        # dequantized weights.
        torch.manual_seed(0)
        input_size, hidden_size = 6, 8
        w_ih = torch.randint(-127, 128, (3 * hidden_size, input_size), dtype=torch.int8)
        w_hh = torch.randint(
            -127, 128, (3 * hidden_size, hidden_size), dtype=torch.int8
        )
        b_ih = torch.randint(-127, 128, (3 * hidden_size,), dtype=torch.int8)
        b_hh = torch.randint(-127, 128, (3 * hidden_size,), dtype=torch.int8)
        w_scale, h_scale, b_scale = 0.01, 0.02, 0.005
        x = torch.randn(1, 1, input_size)
        h = torch.randn(1, 1, hidden_size) * 0.5

        output = torch.ops.cadence.quantized_w8a32_gru(
            x, h, w_ih, w_scale, w_hh, h_scale, b_ih, b_scale, b_hh
        )

        gru = torch.nn.GRU(input_size, hidden_size, batch_first=True)
        with torch.no_grad():
            gru.weight_ih_l0.copy_(w_ih.float() * w_scale)
            gru.weight_hh_l0.copy_(w_hh.float() * h_scale)
            gru.bias_ih_l0.copy_(b_ih.float() * b_scale)
            gru.bias_hh_l0.copy_(b_hh.float() * b_scale)
            _, expected = gru(x, h)
        self.assertEqual(tuple(output.shape), (2, 1, 1, hidden_size))
        torch.testing.assert_close(output[0], expected, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(output[1], expected, rtol=1e-5, atol=1e-6)

    def test_quantized_w8a32_gru_single_step_rejects_batch_2(self) -> None:
        w_ih = torch.ones((12, 2), dtype=torch.int8)
        w_hh = torch.ones((12, 4), dtype=torch.int8)
        bias = torch.zeros(12, dtype=torch.int8)
        with self.assertRaisesRegex(ValueError, "Leading dimension of hidden"):
            torch.ops.cadence.quantized_w8a32_gru(
                torch.ones(2, 1, 2),
                torch.zeros(1, 1, 4),
                w_ih,
                0.1,
                w_hh,
                0.1,
                bias,
                0.1,
                bias,
            )

    def test_quantized_w8a32_gru_invalid_hidden_dim(self) -> None:
        # Test that non-multiple of 4 hidden dimension raises error
        inputs = torch.tensor([[1.0, 2.0]], dtype=torch.float32)  # 1x2
        hidden = torch.tensor(
            [[0.5, 0.5, 0.5]], dtype=torch.float32
        )  # 1x3 (not divisible by 4)
        weights_inputs = torch.zeros((9, 2), dtype=torch.int8)  # 9x2
        weights_hidden = torch.zeros((9, 3), dtype=torch.int8)  # 9x3
        bias_inputs = torch.zeros(9, dtype=torch.int8)
        bias_hidden = torch.zeros(9, dtype=torch.int8)

        with self.assertRaises(ValueError) as context:
            torch.ops.cadence.quantized_w8a32_gru(
                inputs,
                hidden,
                weights_inputs,
                0.1,
                weights_hidden,
                0.1,
                bias_inputs,
                0.1,
                bias_hidden,
            )

        self.assertIn(
            "Hidden dimension must be a multiple of 4", str(context.exception)
        )

    @expand(
        [
            (
                "basic_int8_dim_1",
                torch.tensor([[10, 20, 30]], dtype=torch.int8),
                None,
                1,
                0.1,
                0,
                0.004,
                0,
                torch.int8,
                torch.tensor([[23, 61, 127]], dtype=torch.int8),
            ),
            (
                "uint8_with_zero_points",
                torch.tensor([[128, 130, 132]], dtype=torch.uint8),
                None,
                1,
                0.1,
                128,
                0.004,
                128,
                torch.uint8,
                torch.tensor([[195, 210, 228]], dtype=torch.uint8),
            ),
            (
                "basic_int16",
                torch.tensor([[100, 200, 300]], dtype=torch.int16),
                None,
                1,
                0.01,
                0,
                0.004,
                0,
                torch.int16,
                torch.tensor([[23, 61, 166]], dtype=torch.int16),
            ),
            (
                "multi_row_int8",
                torch.tensor([[10, 20, 30], [5, 10, 15]], dtype=torch.int8),
                None,
                1,
                0.1,
                0,
                0.004,
                0,
                torch.int8,
                torch.tensor([[23, 61, 127], [47, 77, 127]], dtype=torch.int8),
            ),
            (
                "softmax_dim_0",
                torch.tensor([[10, 20], [30, 40]], dtype=torch.int8),
                None,
                0,
                0.1,
                0,
                0.004,
                0,
                torch.int8,
                torch.tensor([[30, 30], [127, 127]], dtype=torch.int8),
            ),
        ]
    )
    def test_quantized_softmax_per_tensor(
        self,
        name: str,
        input_tensor: torch.Tensor,
        mask: torch.Tensor | None,
        dim: int,
        in_scale: float,
        in_zero_point: int,
        out_scale: float,
        out_zero_point: int,
        dtype: torch.dtype,
        expected_output: torch.Tensor,
    ) -> None:
        output = torch.ops.cadence.quantized_softmax.per_tensor(
            input_tensor,
            mask,
            dim,
            0,  # mask_type (no masking)
            torch.zeros(1, dtype=torch.int64),  # pos
            in_scale,
            in_zero_point,
            out_scale,
            out_zero_point,
        )

        # Verify output properties
        self.assertEqual(
            output.dtype, dtype, f"Output dtype should be {dtype} in {name}"
        )
        self.assertEqual(
            output.shape,
            input_tensor.shape,
            f"Output shape should match input shape in {name}",
        )

        # Verify output matches expected values (allowing for small quantization errors)
        # For softmax, we expect outputs to be in [0, 1] range when dequantized
        self.assertTrue(
            torch.allclose(
                output.to(torch.float32),
                expected_output.to(torch.float32),
                rtol=0.05,
                atol=5.0,
            ),
            f"Output values don't match expected in {name}. Got {output}, expected {expected_output}",
        )

    def test_quantized_softmax(self) -> None:
        # Test quantized_softmax (default variant with tensor scale/zero_point)
        input_tensor = torch.tensor([[10, 20, 30]], dtype=torch.int8)
        in_scale = torch.tensor([0.1])
        in_zero_point = torch.tensor([0])
        output = torch.ops.cadence.quantized_softmax(
            input_tensor,
            None,  # mask
            1,  # dim
            0,  # mask_type (no masking)
            torch.zeros(1, dtype=torch.int64),  # pos
            in_scale,
            in_zero_point,
            0.004,  # out_scale
            0,  # out_zero_point
        )

        # Verify output properties
        self.assertEqual(output.dtype, torch.int8, "Output dtype should be int8")
        self.assertEqual(
            output.shape,
            input_tensor.shape,
            "Output shape should match input shape",
        )

    @expand(
        [
            (
                "stride2_with_bias",
                # input: [1, 1, 4, 4] NHWC, all ones
                torch.ones((1, 1, 4, 4), dtype=torch.float32),
                # weight: [4, 1, 2, 4] OHWI, all ones int8
                torch.ones((4, 1, 2, 4), dtype=torch.int8),
                0.5,  # w_scale
                torch.tensor([1, 2, 3, 4], dtype=torch.int8),  # bias
                0.5,  # b_scale
                2,  # stride_w
                # output_length = (4 - 2) / 2 + 1 = 2
                # conv sum per position = 8 * 1.0 * 0.5 = 4.0
                # + dequant bias = [0.5, 1.0, 1.5, 2.0]
                torch.tensor(
                    [[[[4.5, 5.0, 5.5, 6.0], [4.5, 5.0, 5.5, 6.0]]]],
                    dtype=torch.float32,
                ),
            ),
            (
                "stride2_batch_size_2",
                # input: [2, 1, 4, 4] NHWC, batch 0 = 1.0, batch 1 = 2.0
                torch.cat(
                    [
                        torch.ones((1, 1, 4, 4), dtype=torch.float32),
                        torch.full((1, 1, 4, 4), 2.0, dtype=torch.float32),
                    ]
                ),
                torch.ones((4, 1, 2, 4), dtype=torch.int8),
                1.0,  # w_scale
                torch.zeros(4, dtype=torch.int8),
                1.0,  # b_scale
                2,  # stride_w
                # batch 0: 8 * 1.0 = 8.0; batch 1: 8 * 2.0 = 16.0
                torch.tensor(
                    [
                        [[[8.0, 8.0, 8.0, 8.0], [8.0, 8.0, 8.0, 8.0]]],
                        [[[16.0, 16.0, 16.0, 16.0], [16.0, 16.0, 16.0, 16.0]]],
                    ],
                    dtype=torch.float32,
                ),
            ),
            (
                "stride2_negative_weights",
                torch.ones((1, 1, 4, 4), dtype=torch.float32),
                # weight all -1 int8
                -torch.ones((4, 1, 2, 4), dtype=torch.int8),
                0.5,  # w_scale
                torch.tensor([2, 2, 2, 2], dtype=torch.int8),  # bias
                1.0,  # b_scale
                2,  # stride_w
                # conv sum per position = 8 * 1.0 * (-0.5) = -4.0; + bias 2.0 = -2.0
                torch.full((1, 1, 2, 4), -2.0, dtype=torch.float32),
            ),
            (
                "stride1_with_bias",
                # input: [1, 1, 4, 4] NHWC, all ones
                torch.ones((1, 1, 4, 4), dtype=torch.float32),
                # weight: [4, 1, 2, 4] OHWI, all ones int8
                torch.ones((4, 1, 2, 4), dtype=torch.int8),
                0.5,  # w_scale
                torch.tensor([1, 2, 3, 4], dtype=torch.int8),  # bias
                0.5,  # b_scale
                1,  # stride_w
                # output_length = (4 - 2) / 1 + 1 = 3
                # conv sum per position = 8 * 1.0 * 0.5 = 4.0
                # + dequant bias = [0.5, 1.0, 1.5, 2.0]
                torch.tensor(
                    [
                        [
                            [
                                [4.5, 5.0, 5.5, 6.0],
                                [4.5, 5.0, 5.5, 6.0],
                                [4.5, 5.0, 5.5, 6.0],
                            ]
                        ]
                    ],
                    dtype=torch.float32,
                ),
            ),
        ]
    )
    def test_quantized_w8a32_conv2d(
        self,
        name: str,
        input_tensor: torch.Tensor,
        weight: torch.Tensor,
        w_scale: float,
        bias: torch.Tensor,
        b_scale: float,
        stride_w: int,
        expected_output: torch.Tensor,
    ) -> None:
        output = torch.ops.cadence.quantized_w8a32_conv2d(
            input_tensor, weight, w_scale, bias, b_scale, stride_w
        )

        self.assertEqual(
            output.dtype,
            torch.float32,
            f"Output dtype should be float32 in {name}",
        )
        self.assertEqual(
            output.shape,
            expected_output.shape,
            f"Output shape should match expected shape in {name}",
        )
        self.assertTrue(
            torch.allclose(output, expected_output, rtol=1e-4, atol=1e-4),
            f"Output values don't match expected in {name}. Got {output}, expected {expected_output}",
        )

    def test_quantized_w8a32_conv2d_matches_float(self) -> None:
        # NHWC input and OHWI weights against aten conv2d on the dequantized
        # weights in NCHW.
        torch.manual_seed(0)
        in_channels, out_channels, kernel_w, stride_w = 8, 4, 3, 2
        x = torch.randn(1, 1, 9, in_channels)
        weight = torch.randint(
            -127, 128, (out_channels, 1, kernel_w, in_channels), dtype=torch.int8
        )
        bias = torch.randint(-127, 128, (out_channels,), dtype=torch.int8)
        w_scale, b_scale = 0.01, 0.005

        output = torch.ops.cadence.quantized_w8a32_conv2d(
            x, weight, w_scale, bias, b_scale, stride_w
        )

        expected = torch.nn.functional.conv2d(
            x.permute(0, 3, 1, 2),
            weight.float().permute(0, 3, 1, 2) * w_scale,
            bias.float() * b_scale,
            stride=(1, stride_w),
        ).permute(0, 2, 3, 1)
        torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-5)

    @expand(
        [
            # IC = 3 -> weight.shape[3] = 3 trips the in_channels assert.
            (
                "invalid_in_channels",
                torch.zeros((1, 1, 4, 3), dtype=torch.float32),
                torch.zeros((4, 1, 2, 3), dtype=torch.int8),
                "in_channels must be multiple of 4",
            ),
            # OC = 3 -> weight.shape[0] = 3 trips the out_channels assert.
            (
                "invalid_out_channels",
                torch.zeros((1, 1, 4, 4), dtype=torch.float32),
                torch.zeros((3, 1, 2, 4), dtype=torch.int8),
                "out_channels must be multiple of 4",
            ),
        ]
    )
    def test_quantized_w8a32_conv2d_invalid_alignment(
        self,
        name: str,
        input_tensor: torch.Tensor,
        weight: torch.Tensor,
        expected_msg: str,
    ) -> None:
        bias = torch.zeros(weight.shape[0], dtype=torch.int8)
        with self.assertRaisesRegex(AssertionError, expected_msg):
            torch.ops.cadence.quantized_w8a32_conv2d(
                input_tensor, weight, 1.0, bias, 1.0, 2
            )

    @expand(
        [
            # Basic 1D slice_scatter tests
            ("1d_basic", (10,), (3,), 0, 2, 5, 1),
            ("1d_with_step", (10,), (2,), 0, 0, 6, 3),
            ("1d_end_slice", (10,), (3,), 0, 7, 10, 1),
            # 2D slice_scatter tests
            ("2d_dim0", (4, 5), (2, 5), 0, 1, 3, 1),
            ("2d_dim1", (4, 5), (4, 2), 1, 2, 4, 1),
            ("2d_dim1_with_step", (4, 6), (4, 2), 1, 0, 6, 3),
            # 3D slice_scatter tests
            ("3d_dim0", (3, 4, 5), (1, 4, 5), 0, 1, 2, 1),
            ("3d_dim1", (3, 4, 5), (3, 2, 5), 1, 1, 3, 1),
            ("3d_dim2", (3, 4, 5), (3, 4, 2), 2, 2, 4, 1),
        ]
    )
    def test_slice_scatter_(
        self,
        name: str,
        self_shape: typing.Tuple[int, ...],
        src_shape: typing.Tuple[int, ...],
        dim: int,
        start: int,
        end: int,
        step: int,
    ) -> None:
        self_tensor = torch.randn(self_shape)
        src_tensor = torch.randn(src_shape)
        self_tensor_copy = self_tensor.clone()

        # Call the in-place slice_scatter_ op
        torch.ops.cadence.slice_scatter_(self_tensor, src_tensor, dim, start, end, step)

        # Compute expected result using aten slice_scatter
        expected = torch.ops.aten.slice_scatter.default(
            self_tensor_copy, src_tensor, dim, start, end, step
        )

        self.assertEqual(
            self_tensor.shape,
            expected.shape,
            f"Shape mismatch in {name}",
        )
        self.assertTrue(
            torch.allclose(self_tensor, expected, rtol=1e-5, atol=1e-5),
            f"Values don't match in {name}: got {self_tensor}, expected {expected}",
        )

    def test_slice_scatter_inplace_mutation(self) -> None:
        self_tensor = torch.zeros(10)
        src_tensor = torch.ones(3)

        ref = self_tensor

        torch.ops.cadence.slice_scatter_(self_tensor, src_tensor, 0, 2, 5, 1)

        self.assertTrue(ref is self_tensor)

        expected = torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertTrue(
            torch.equal(self_tensor, expected),
            f"Values don't match: got {self_tensor}, expected {expected}",
        )

    def test_slice_scatter_with_none_start_end(self) -> None:
        self_tensor = torch.zeros(10)
        src_tensor = torch.ones(10)

        # When start=None and end=None, the entire slice should be replaced
        torch.ops.cadence.slice_scatter_(self_tensor, src_tensor, 0, None, None, 1)

        expected = torch.ones(10)
        self.assertTrue(
            torch.equal(self_tensor, expected),
            f"Values don't match: got {self_tensor}, expected {expected}",
        )

    def test_quantized_conv1d_ncl_per_tensor_basic(self) -> None:
        """Test quantized_conv1d_ncl.per_tensor with basic NCL format input."""
        # NCL format: input is [N, C, L]
        # Create simple 1D convolution input
        batch_size = 1
        length = 4
        out_channels = 1
        kernel_size = 2

        input_tensor = torch.tensor([[[1, 2, 3, 4], [5, 6, 7, 8]]], dtype=torch.int8)
        # Weight shape: [OC, IC/groups, K]
        weight = torch.tensor([[[1, 1], [1, 1]]], dtype=torch.int8)
        bias = torch.tensor([0], dtype=torch.int32)

        stride = (1,)
        padding = (0,)
        dilation = (1,)
        groups = 1
        in_zero_point = 0
        weight_zero_point = 0
        bias_scale = 1.0
        output_scale = 1.0
        output_zero_point = 0
        out_multiplier = 0
        out_shift = 0

        output = torch.ops.cadence.quantized_conv1d_ncl.per_tensor(
            input_tensor,
            weight,
            bias,
            stride,
            padding,
            dilation,
            groups,
            in_zero_point,
            weight_zero_point,
            bias_scale,
            output_scale,
            output_zero_point,
            out_multiplier,
            out_shift,
        )

        # Verify output shape: [N, OC, OL] where OL = (L + 2*padding - kernel) / stride + 1
        expected_length = (length + 2 * padding[0] - kernel_size) // stride[0] + 1
        self.assertEqual(output.shape, (batch_size, out_channels, expected_length))
        self.assertEqual(output.dtype, torch.int8)

    def test_quantized_conv1d_ncl_default_variant(self) -> None:
        """Test quantized_conv1d_ncl (default variant with tensor params)."""
        input_tensor = torch.tensor([[[1, 2, 3, 4]]], dtype=torch.int8)
        weight = torch.tensor([[[1, 1]]], dtype=torch.int8)
        bias = torch.tensor([0], dtype=torch.int32)

        stride = (1,)
        padding = (0,)
        dilation = (1,)
        groups = 1
        in_zero_point = 0
        weight_zero_point = torch.tensor([0], dtype=torch.int32)
        bias_scale = torch.tensor([1.0], dtype=torch.float32)
        output_scale = 1.0
        output_zero_point = 0
        out_multiplier = torch.tensor([1073741824], dtype=torch.int32)
        out_shift = torch.tensor([0], dtype=torch.int32)

        output = torch.ops.cadence.quantized_conv1d_ncl(
            input_tensor,
            weight,
            bias,
            stride,
            padding,
            dilation,
            groups,
            in_zero_point,
            weight_zero_point,
            bias_scale,
            output_scale,
            output_zero_point,
            out_multiplier,
            out_shift,
        )

        self.assertEqual(output.shape, (1, 1, 3))
        self.assertEqual(output.dtype, torch.int8)

    def test_quantized_conv1d_nlc_per_tensor_basic(self) -> None:
        """Test quantized_conv1d_nlc.per_tensor with basic NLC format input."""
        # NLC format: input is [N, L, C]
        batch_size = 1
        length = 4
        out_channels = 1
        kernel_size = 2

        # Input in NLC format
        input_tensor = torch.tensor(
            [[[1, 5], [2, 6], [3, 7], [4, 8]]], dtype=torch.int8
        )
        # Weight shape: [OC, K, IC/groups]
        weight = torch.tensor([[[1, 1], [1, 1]]], dtype=torch.int8)
        bias = torch.tensor([0], dtype=torch.int32)

        stride = (1,)
        padding = (0,)
        dilation = (1,)
        groups = 1
        in_zero_point = 0
        weight_zero_point = 0
        bias_scale = 1.0
        output_scale = 1.0
        output_zero_point = 0
        out_multiplier = 0
        out_shift = 0

        output = torch.ops.cadence.quantized_conv1d_nlc.per_tensor(
            input_tensor,
            weight,
            bias,
            stride,
            padding,
            dilation,
            groups,
            in_zero_point,
            weight_zero_point,
            bias_scale,
            output_scale,
            output_zero_point,
            out_multiplier,
            out_shift,
        )

        # Verify output shape: [N, OL, OC]
        expected_length = (length + 2 * padding[0] - kernel_size) // stride[0] + 1
        self.assertEqual(output.shape, (batch_size, expected_length, out_channels))
        self.assertEqual(output.dtype, torch.int8)

    def test_quantized_conv1d_nlc_default_variant(self) -> None:
        """Test quantized_conv1d_nlc (default variant with tensor params)."""
        # Input in NLC format: [N, L, C]
        input_tensor = torch.tensor([[[1], [2], [3], [4]]], dtype=torch.int8)
        # Weight shape: [OC, K, IC/groups]
        weight = torch.tensor([[[1], [1]]], dtype=torch.int8)
        bias = torch.tensor([0], dtype=torch.int32)

        stride = (1,)
        padding = (0,)
        dilation = (1,)
        groups = 1
        in_zero_point = 0
        weight_zero_point = torch.tensor([0], dtype=torch.int32)
        bias_scale = torch.tensor([1.0], dtype=torch.float32)
        output_scale = 1.0
        output_zero_point = 0
        out_multiplier = torch.tensor([1073741824], dtype=torch.int32)
        out_shift = torch.tensor([0], dtype=torch.int32)

        output = torch.ops.cadence.quantized_conv1d_nlc(
            input_tensor,
            weight,
            bias,
            stride,
            padding,
            dilation,
            groups,
            in_zero_point,
            weight_zero_point,
            bias_scale,
            output_scale,
            output_zero_point,
            out_multiplier,
            out_shift,
        )

        # Output should be [N, OL, OC] = [1, 3, 1]
        self.assertEqual(output.shape, (1, 3, 1))
        self.assertEqual(output.dtype, torch.int8)

    def test_quantized_conv1d_ncl_with_groups(self) -> None:
        """Test quantized_conv1d_ncl.per_tensor with groups > 1."""
        batch_size = 1
        in_channels = 4
        length = 4
        out_channels = 4
        kernel_size = 2
        groups = 2

        input_tensor = torch.randint(
            -5, 5, (batch_size, in_channels, length), dtype=torch.int8
        )
        # Weight shape: [OC, IC/groups, K]
        weight = torch.randint(
            -2, 2, (out_channels, in_channels // groups, kernel_size), dtype=torch.int8
        )
        bias = torch.zeros(out_channels, dtype=torch.int32)

        stride = (1,)
        padding = (0,)
        dilation = (1,)
        in_zero_point = 0
        weight_zero_point = 0
        bias_scale = 1.0
        output_scale = 0.1
        output_zero_point = 0
        out_multiplier = 0
        out_shift = 0

        output = torch.ops.cadence.quantized_conv1d_ncl.per_tensor(
            input_tensor,
            weight,
            bias,
            stride,
            padding,
            dilation,
            groups,
            in_zero_point,
            weight_zero_point,
            bias_scale,
            output_scale,
            output_zero_point,
            out_multiplier,
            out_shift,
        )

        expected_length = (length + 2 * padding[0] - kernel_size) // stride[0] + 1
        self.assertEqual(output.shape, (batch_size, out_channels, expected_length))
        self.assertEqual(output.dtype, torch.int8)

    def test_quantized_conv1d_nlc_with_padding(self) -> None:
        """Test quantized_conv1d_nlc.per_tensor with padding."""
        batch_size = 1
        length = 3
        out_channels = 1

        # Input in NLC format: [N, L, C]
        input_tensor = torch.tensor([[[1], [2], [3]]], dtype=torch.int8)
        # Weight shape: [OC, K, IC/groups]
        weight = torch.tensor([[[1], [1], [1]]], dtype=torch.int8)
        bias = torch.tensor([0], dtype=torch.int32)

        stride = (1,)
        padding = (1,)  # Add padding
        dilation = (1,)
        groups = 1
        in_zero_point = 0
        weight_zero_point = 0
        bias_scale = 1.0
        output_scale = 1.0
        output_zero_point = 0
        out_multiplier = 0
        out_shift = 0

        output = torch.ops.cadence.quantized_conv1d_nlc.per_tensor(
            input_tensor,
            weight,
            bias,
            stride,
            padding,
            dilation,
            groups,
            in_zero_point,
            weight_zero_point,
            bias_scale,
            output_scale,
            output_zero_point,
            out_multiplier,
            out_shift,
        )

        # With padding=1, output length = (3 + 2*1 - 3) / 1 + 1 = 3
        self.assertEqual(output.shape, (batch_size, length, out_channels))
        self.assertEqual(output.dtype, torch.int8)

    @expand(
        [
            (
                "basic_3d",
                # input [1, 4, 8] deterministic
                torch.arange(32, dtype=torch.float32).reshape(1, 4, 8),
                torch.ones(8, dtype=torch.int8),
                0.5,  # w_scale
                torch.zeros(8, dtype=torch.int8),
                0.1,  # b_scale
            ),
            (
                "basic_2d",
                torch.arange(32, dtype=torch.float32).reshape(4, 8),
                torch.ones(8, dtype=torch.int8),
                0.5,  # w_scale
                torch.zeros(8, dtype=torch.int8),
                0.1,  # b_scale
            ),
            (
                "basic_4d",
                # input [1, 2, 3, 8] deterministic — exercises 4D path
                torch.arange(48, dtype=torch.float32).reshape(1, 2, 3, 8),
                torch.ones(8, dtype=torch.int8),
                1.0,  # w_scale
                torch.zeros(8, dtype=torch.int8),
                1.0,  # b_scale
            ),
            (
                "non_uniform_weight_bias",
                # input [1, 4, 8] deterministic, non-uniform weight and bias
                torch.arange(32, dtype=torch.float32).reshape(1, 4, 8),
                # weight varies in sign and magnitude
                torch.arange(-4, 4, dtype=torch.int8),
                0.25,  # w_scale
                torch.arange(8, dtype=torch.int8),  # bias varies per channel
                0.5,  # b_scale
            ),
        ]
    )
    def test_quantized_w8a32_layernorm(
        self,
        name: str,
        input_tensor: torch.Tensor,
        weight: torch.Tensor,
        w_scale: float,
        bias: torch.Tensor,
        b_scale: float,
    ) -> None:
        output = torch.ops.cadence.quantized_w8a32_layernorm(
            input_tensor, weight, w_scale, bias, b_scale
        )

        self.assertEqual(
            output.dtype,
            torch.float32,
            f"Output dtype should be float32 in {name}",
        )
        self.assertEqual(
            output.shape,
            input_tensor.shape,
            f"Output shape should match input shape in {name}",
        )

        mean = input_tensor.mean(dim=-1, keepdim=True)
        var = input_tensor.var(dim=-1, unbiased=False, keepdim=True)
        expected = (input_tensor - mean) / torch.sqrt(var + 1e-5) * (
            weight.float() * w_scale
        ) + bias.float() * b_scale
        self.assertTrue(
            torch.allclose(output, expected, rtol=1e-4, atol=1e-4),
            f"Output values don't match expected in {name}",
        )

    @expand(
        [
            # weight size must match input channels.
            (
                "channel_mismatch",
                torch.ones(1, 4, 8, dtype=torch.float32),
                torch.ones(4, dtype=torch.int8),
                torch.zeros(8, dtype=torch.int8),
            ),
        ]
    )
    def test_quantized_w8a32_layernorm_invalid_inputs(
        self,
        name: str,
        input_tensor: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
    ) -> None:
        with self.assertRaises(AssertionError):
            torch.ops.cadence.quantized_w8a32_layernorm(
                input_tensor, weight, 1.0, bias, 1.0
            )

    @expand(
        [
            # uniform: same weights/scales for both splits
            (
                "uniform_weights",
                torch.arange(8, dtype=torch.float32).reshape(1, 1, 8) * 0.1,
                torch.arange(8, dtype=torch.float32).reshape(1, 1, 8) * 0.05,
                # split 0
                torch.ones((12, 4), dtype=torch.int8),
                0.1,
                torch.ones((12, 4), dtype=torch.int8),
                0.1,
                torch.ones(12, dtype=torch.int8),
                0.1,
                torch.ones(12, dtype=torch.int8),
                0.1,
                # split 1: same as split 0
                torch.ones((12, 4), dtype=torch.int8),
                0.1,
                torch.ones((12, 4), dtype=torch.int8),
                0.1,
                torch.ones(12, dtype=torch.int8),
                0.1,
                torch.ones(12, dtype=torch.int8),
                0.1,
            ),
            # non-uniform: different weights & scales per split — exercises
            # per-split routing (split 0 must not leak into split 1's output).
            (
                "non_uniform_per_split",
                torch.arange(8, dtype=torch.float32).reshape(1, 1, 8) * 0.1,
                torch.arange(8, dtype=torch.float32).reshape(1, 1, 8) * 0.05,
                # split 0: positive weights
                torch.full((12, 4), 2, dtype=torch.int8),
                0.25,
                torch.full((12, 4), 1, dtype=torch.int8),
                0.5,
                torch.full((12,), 1, dtype=torch.int8),
                0.1,
                torch.full((12,), 2, dtype=torch.int8),
                0.1,
                # split 1: negative weights, different scales
                torch.full((12, 4), -1, dtype=torch.int8),
                0.5,
                torch.full((12, 4), -2, dtype=torch.int8),
                0.25,
                torch.full((12,), -1, dtype=torch.int8),
                0.2,
                torch.full((12,), 0, dtype=torch.int8),
                0.1,
            ),
        ]
    )
    def test_quantized_w8a32_split_gru(
        self,
        name: str,
        inputs: torch.Tensor,
        hidden: torch.Tensor,
        w_i_0: torch.Tensor,
        w_i_0_scale: float,
        w_h_0: torch.Tensor,
        w_h_0_scale: float,
        b_i_0: torch.Tensor,
        b_i_0_scale: float,
        b_h_0: torch.Tensor,
        b_h_0_scale: float,
        w_i_1: torch.Tensor,
        w_i_1_scale: float,
        w_h_1: torch.Tensor,
        w_h_1_scale: float,
        b_i_1: torch.Tensor,
        b_i_1_scale: float,
        b_h_1: torch.Tensor,
        b_h_1_scale: float,
    ) -> None:
        num_splits = 2
        hidden_dim_per_split = hidden.shape[-1] // num_splits

        output = torch.ops.cadence.quantized_w8a32_split_gru(
            inputs,
            hidden,
            w_i_0,
            w_i_0_scale,
            w_h_0,
            w_h_0_scale,
            b_i_0,
            b_i_0_scale,
            b_h_0,
            b_h_0_scale,
            w_i_1,
            w_i_1_scale,
            w_h_1,
            w_h_1_scale,
            b_i_1,
            b_i_1_scale,
            b_h_1,
            b_h_1_scale,
            num_splits,
        )

        # Oracle: one nn.GRU per split on the dequantized weights, fed the
        # strided input features and its contiguous slice of the hidden state.
        splits = [
            (w_i_0, w_i_0_scale, w_h_0, w_h_0_scale),
            (w_i_1, w_i_1_scale, w_h_1, w_h_1_scale),
        ]
        biases = [
            (b_i_0, b_i_0_scale, b_h_0, b_h_0_scale),
            (b_i_1, b_i_1_scale, b_h_1, b_h_1_scale),
        ]
        new_hiddens = []
        for split in range(num_splits):
            w_i, w_i_scale, w_h, w_h_scale = splits[split]
            b_i, b_i_scale, b_h, b_h_scale = biases[split]
            gru = torch.nn.GRU(w_i.shape[1], w_h.shape[1], batch_first=True)
            start = split * hidden_dim_per_split
            h0 = hidden[..., start : start + hidden_dim_per_split]
            with torch.no_grad():
                gru.weight_ih_l0.copy_(w_i.float() * w_i_scale)
                gru.weight_hh_l0.copy_(w_h.float() * w_h_scale)
                gru.bias_ih_l0.copy_(b_i.float() * b_i_scale)
                gru.bias_hh_l0.copy_(b_h.float() * b_h_scale)
                _, new_hidden = gru(inputs[..., split::num_splits], h0)
            new_hiddens.append(new_hidden)
        # One frame (batch 1, seq 1): the op returns the new hidden state.
        expected = torch.cat(new_hiddens, dim=-1)

        self.assertEqual(
            output.dtype,
            torch.float32,
            f"Output dtype should be float32 in {name}",
        )
        self.assertEqual(
            output.shape,
            expected.shape,
            f"Output shape mismatch in {name}",
        )
        self.assertTrue(
            torch.allclose(output, expected, rtol=1e-4, atol=1e-4),
            f"Output values don't match expected in {name}",
        )

    @expand(
        [
            ("single_frame", 1, 1, 16, 16),
            ("batch_and_sequence", 2, 3, 16, 16),
            ("unaligned_split_sizes", 2, 3, 6, 10),
        ]
    )
    def test_split_gru_matches_two_grus(
        self, name: str, batch: int, seq: int, input_size: int, hidden_size: int
    ) -> None:
        torch.manual_seed(0)
        half = hidden_size // 2
        grus = [torch.nn.GRU(input_size // 2, half, batch_first=True) for _ in range(2)]
        inputs = torch.randn(batch, seq, input_size)
        hidden = torch.randn(1, batch, hidden_size)
        params = [
            p
            for gru in grus
            for p in (
                gru.weight_ih_l0,
                gru.weight_hh_l0,
                gru.bias_ih_l0,
                gru.bias_hh_l0,
            )
        ]

        with torch.no_grad():
            output = torch.ops.cadence.split_gru(inputs, hidden, *params)
            new_hidden = torch.cat(
                [
                    gru(
                        inputs[..., i::2],
                        hidden[..., i * half : (i + 1) * half].contiguous(),
                    )[1]
                    for i, gru in enumerate(grus)
                ],
                dim=-1,
            )

        torch.testing.assert_close(
            output, new_hidden[0].unsqueeze(1).expand(batch, seq, hidden_size)
        )

    def test_quantized_w8a32_split_gru_num_splits_assertion(self) -> None:
        # Op signature only carries weights/biases for 2 splits.
        inputs = torch.zeros((1, 1, 8), dtype=torch.float32)
        hidden = torch.zeros((1, 1, 8), dtype=torch.float32)
        w_i = torch.ones((12, 4), dtype=torch.int8)
        w_h = torch.ones((12, 4), dtype=torch.int8)
        b_i = torch.ones(12, dtype=torch.int8)
        b_h = torch.ones(12, dtype=torch.int8)
        split_weights = (w_i, 0.1, w_h, 0.1, b_i, 0.1, b_h, 0.1)
        args = (inputs, hidden, *split_weights, *split_weights, 3)
        with self.assertRaises(AssertionError):
            torch.ops.cadence.quantized_w8a32_split_gru(*args)

        fake_mode = FakeTensorMode()
        fake_args = [
            fake_mode.from_tensor(a) if isinstance(a, torch.Tensor) else a for a in args
        ]
        with fake_mode, self.assertRaises(AssertionError):
            torch.ops.cadence.quantized_w8a32_split_gru(*fake_args)
