# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
# pyre-ignore-all-errors[6]
# pyre-ignore-all-errors[16]
import unittest

from typing import List, Optional

import executorch.exir.schema as schema

import torch
from executorch.exir.tensor import (
    contiguous_stride_from_shape,
    dim_order_from_stride,
    make_allocation_info,
    make_tensor_value,
    num_bytes_from_shape_and_dtype,
    scalar_type_enum,
    stride_from_dim_order,
    TensorSpec,
    without_zero_strides,
)


class TestTensor(unittest.TestCase):
    def compare_tensors(
        self,
        torch_tensor: torch.Tensor,
        flatbuffer_tensor: schema.Tensor,
        dim_order: Optional[List[int]] = None,
    ) -> None:
        """Checks if the given normal torch tensor is equivalent to the
        flatbuffer tensor.
        """
        self.assertEqual(
            flatbuffer_tensor.scalar_type, scalar_type_enum(torch_tensor.dtype)
        )
        # The runtime currently only supports tensors with offset 0.
        self.assertEqual(flatbuffer_tensor.storage_offset, 0)
        self.assertEqual(flatbuffer_tensor.sizes, list(torch_tensor.size()))
        self.assertEqual(flatbuffer_tensor.requires_grad, torch_tensor.requires_grad)
        if dim_order is not None:
            self.assertEqual(flatbuffer_tensor.dim_order, dim_order)

    def test_normal_tensor_conversion(self) -> None:
        """Testing a normal tensor"""

        normal_tensor = torch.randn(2, 2, 3)
        flatbuffer_tensor = make_tensor_value(
            1, 0, TensorSpec.from_tensor(normal_tensor)
        )
        self.compare_tensors(normal_tensor, flatbuffer_tensor)

        # Test zero size tensor
        normal_tensor = torch.randn(2, 2, 0)
        flatbuffer_tensor = make_tensor_value(
            1, 0, TensorSpec.from_tensor(normal_tensor)
        )
        self.compare_tensors(normal_tensor, flatbuffer_tensor)

        # Test zero size tensor
        normal_tensor = torch.randn(2, 0, 3)
        flatbuffer_tensor = make_tensor_value(
            1, 0, TensorSpec.from_tensor(normal_tensor)
        )
        self.compare_tensors(normal_tensor, flatbuffer_tensor)

        # Test zero size tensor
        normal_tensor = torch.randn(0, 2, 3)
        flatbuffer_tensor = make_tensor_value(
            1, 0, TensorSpec.from_tensor(normal_tensor)
        )
        self.compare_tensors(normal_tensor, flatbuffer_tensor)

        # Compare dim order
        normal_tensor = torch.rand((2, 2, 3, 4))
        flatbuffer_tensor = make_tensor_value(
            1, 0, TensorSpec.from_tensor(normal_tensor)
        )
        self.compare_tensors(normal_tensor, flatbuffer_tensor, dim_order=[0, 1, 2, 3])
        # cannot compare torch.memory_format = torch.channels_last because make_tensor_value
        # infers strides from sizes assuming tensor dimensions are laid out in memory
        # in the same order as indicated by dimension order of sizes array.
        # e.g. for sizes = (2, 3, 4, 5), it assumes dimension order is (0, 1, 2, 3) and
        # thus strides = (3*4*5, 4*5, 5, 1)
        # whereas strides for torch.memory_format = torch.channels_last is
        # (3*4*5, 1, 5*3, 3))

    def test_fp8_tensor_conversion(self) -> None:
        for dtype in (torch.float8_e5m2, torch.float8_e4m3fn):
            normal_tensor = torch.randn(2, 2, 3, dtype=torch.float32).to(dtype)
            flatbuffer_tensor = make_tensor_value(
                1, 0, TensorSpec.from_tensor(normal_tensor)
            )
            self.compare_tensors(normal_tensor, flatbuffer_tensor)

    def test_allocation_info_succeeds(self) -> None:
        test_cases = (
            (
                {"mem_id": 0, "mem_offset": 0},
                schema.AllocationDetails(
                    memory_id=0, memory_offset_low=0, memory_offset_high=0
                ),
            ),
            (
                # Easily fits in 32 bits
                {"mem_id": 1, "mem_offset": 55555},
                schema.AllocationDetails(
                    memory_id=1, memory_offset_low=55555, memory_offset_high=0
                ),
            ),
            (
                # Just fits in 32 bits
                {"mem_id": 1, "mem_offset": (1 << 32) - 1},
                schema.AllocationDetails(
                    memory_id=1, memory_offset_low=0xFFFFFFFF, memory_offset_high=0
                ),
            ),
            (
                # Smallest 32-bit overflow.
                {"mem_id": 1, "mem_offset": 1 << 32},
                schema.AllocationDetails(
                    memory_id=1, memory_offset_low=0, memory_offset_high=1
                ),
            ),
            (
                # Easily fits in 64 bits.
                {"mem_id": 1, "mem_offset": (1 << 64) - 55555555},
                schema.AllocationDetails(
                    memory_id=1,
                    memory_offset_low=4239411741,
                    memory_offset_high=4294967295,
                ),
            ),
            (
                # Just fits in 64 bits
                {"mem_id": 1, "mem_offset": (1 << 64) - 1},
                schema.AllocationDetails(
                    memory_id=1,
                    memory_offset_low=0xFFFFFFFF,
                    memory_offset_high=0xFFFFFFFF,
                ),
            ),
        )
        for test_case in test_cases:
            allocation_info = make_allocation_info(**(test_case[0]))
            self.assertEqual(allocation_info, test_case[1])

    def test_allocation_info_fails(self) -> None:
        test_cases = (
            (
                # Significant negative underflow.
                {"mem_id": 0, "mem_offset": -55555},
                # Error message should complain about the negative value.
                "negative",
            ),
            (
                # Smallest negative underflow.
                {"mem_id": 0, "mem_offset": -1},
                # Error message should complain about the negative value.
                "negative",
            ),
            (
                # Smallest 64-bit overflow.
                {"mem_id": 1, "mem_offset": 1 << 64},
                # Error message should complain that the value is too large.
                "64 bits",
            ),
            (
                # Significant 64-bit overflow.
                {"mem_id": 1, "mem_offset": (1 << 64) + 55555},
                # Error message should complain that the value is too large.
                "64 bits",
            ),
        )
        for test_case in test_cases:
            kwargs = test_case[0]
            with self.assertRaisesRegex(Exception, test_case[1], msg=f"{kwargs}"):
                make_allocation_info(**kwargs)

    def test_inplace_base_aliases_storage_base_at_offset_zero(self) -> None:
        base = TensorSpec.from_tensor(torch.empty(4))
        child = TensorSpec.from_tensor(torch.empty(4))

        child.inplace_base = base

        self.assertIs(child.storage_base, base)
        self.assertEqual(child.storage_base_offset, 0)
        self.assertIs(child.inplace_base, base)

        child.storage_base_offset = 4
        with self.assertRaisesRegex(Exception, "offset 0"):
            child.inplace_base
        with self.assertRaisesRegex(Exception, "storage_base_offset is 0"):
            child.inplace_base = base
        self.assertEqual(child.storage_base_offset, 4)

    def test_contiguous_stride_from_shape(self) -> None:
        shape = (2, 3, 4)
        stride = contiguous_stride_from_shape(torch.Size(shape))
        self.assertEqual((12, 4, 1), stride)

    def test_dim_order_from_stride(self) -> None:
        # shape = (4)
        strides = (1,)
        dim_order = dim_order_from_stride(strides)
        print(dim_order)
        self.assertEqual((0,), dim_order)

        # Test contiguous, a.k.a NCHW format
        # shape = (2, 3, 4)
        strides = (3 * 4, 4, 1)
        dim_order = dim_order_from_stride(strides)
        self.assertEqual((0, 1, 2), dim_order)

        # shape = (2, 3, 4, 5)
        strides = (3 * 4 * 5, 4 * 5, 5, 1)
        dim_order = dim_order_from_stride(strides)
        self.assertEqual((0, 1, 2, 3), dim_order)

        # shape = (2, 3, 4, 5, 6)
        strides = (3 * 4 * 5 * 6, 4 * 5 * 6, 5 * 6, 6, 1)
        dim_order = dim_order_from_stride(strides)
        self.assertEqual((0, 1, 2, 3, 4), dim_order)

        # Test channels last format
        # shape = (2, 3, 4)
        strides = (3 * 4, 1, 3)
        dim_order = dim_order_from_stride(strides)
        self.assertEqual((0, 2, 1), dim_order)

        # shape = (2, 3, 4, 5)
        strides = (3 * 4 * 5, 1, 5 * 3, 3)
        dim_order = dim_order_from_stride(strides)
        self.assertEqual((0, 2, 3, 1), dim_order)

        # shape = (2, 3, 4, 5, 6)
        strides = (3 * 4 * 5 * 6, 1, 5 * 6 * 3, 6 * 3, 3)
        dim_order = dim_order_from_stride(strides)
        self.assertEqual((0, 2, 3, 4, 1), dim_order)

        # test ambiguous strides
        # shape = (1, 3, 3, 1)
        strides = (9, 3, 1, 1)
        dim_order = dim_order_from_stride(strides)
        self.assertEqual((0, 1, 2, 3), dim_order)

        # test ambiguous strides
        # shape = (1, 3, 1, 1)
        strides = (3, 1, 3, 3)
        dim_order = dim_order_from_stride(strides)
        self.assertEqual((0, 2, 3, 1), dim_order)

        # test ambiguous strides
        # shape = (1, 3, 1, 1)
        strides = (3, 1, 1, 1)
        dim_order = dim_order_from_stride(strides)
        self.assertEqual((0, 1, 2, 3), dim_order)

        # test ambiguous strides
        # shape = (1, 1, 1, 1)
        strides = (1, 1, 1, 1)
        dim_order = dim_order_from_stride(strides)
        self.assertEqual((0, 1, 2, 3), dim_order)

        # test 0 in strides
        # dim[2] is broadcasting dim
        # shape = (5, 1, 15, 10)
        strides = (10, 10, 0, 1)
        # torch._check raises RuntimeError on concrete 0.
        with self.assertRaises(RuntimeError):
            dim_order = dim_order_from_stride(strides)

    def test_dim_order_from_stride_unbacked(self) -> None:
        """
        dim_order_from_stride should produce a sane permutation even when the
        strides contain unbacked SymInts. The comparator falls back to
        divisibility-based reasoning so common cases like (1, u0) and
        (u0, 2 * u0) order correctly.
        """
        from torch.fx.experimental.symbolic_shapes import (
            GuardOnDataDependentSymNode,
            ShapeEnv,
        )

        shape_env = ShapeEnv()
        u0 = shape_env.create_unbacked_symint()
        u1 = shape_env.create_unbacked_symint()

        # 1 < u0 should be True via divisibility (u0 % 1 == 0) + optimistic
        # `1 != u0`. Descending sort puts u0 outer, stride 1 inner.
        dim_order = dim_order_from_stride((1, u0))
        self.assertEqual((1, 0), dim_order)

        # u0 < 1 should be False via divisibility (u0 % 1 == 0)
        dim_order = dim_order_from_stride((u0, 1))
        self.assertEqual((0, 1), dim_order)

        # 2 * u0 < u0 should be False via divisibility ((2*u0) % u0 == 0)
        dim_order = dim_order_from_stride((2 * u0, u0))
        self.assertEqual((0, 1), dim_order)

        # (3 * u0, 3, 1): 3 * u0 < 3 should be False
        # via divisibility ((3*u0) % 3 == 0)
        dim_order = dim_order_from_stride((3 * u0, 3, 1))
        self.assertEqual((0, 1, 2), dim_order)

        # Two unbacked factors: u0 * u1 is a multiple of u1, and u1 of 1
        dim_order = dim_order_from_stride((u0 * u1, u1, 1))
        self.assertEqual((0, 1, 2), dim_order)

        # Permuted: mixes the new False answers with the old True ones
        dim_order = dim_order_from_stride((u0, 2 * u0, 1))
        self.assertEqual((1, 0, 2), dim_order)

        # u0 < 2 * u0 should be True via divisibility ((2*u0) % u0 == 0) and
        # provable inequality (u0 != 0 after torch._check).
        dim_order = dim_order_from_stride((u0, 2 * u0))
        self.assertEqual((1, 0), dim_order)

        # Mixed concrete + symbolic: (1, u0, 2 * u0). Descending stride order
        # is (2*u0, u0, 1) -> indices (2, 1, 0).
        dim_order = dim_order_from_stride((1, u0, 2 * u0))
        self.assertEqual((2, 1, 0), dim_order)

        # u0 < u1 (independent unbackeds) is genuinely ambiguous, so the
        # comparator must fall back to the raw `<` and raise DDE.
        with self.assertRaises(GuardOnDataDependentSymNode):
            dim_order_from_stride((u0, u1))

        # u0 < u0 is False both ways (symmetric); stable sort preserves order.
        dim_order = dim_order_from_stride((u0, u0))
        self.assertEqual((0, 1), dim_order)

        # Unbacked stride of 0 (concrete 0 mixed with unbacked) -> RuntimeError
        # via torch._check.
        with self.assertRaises(RuntimeError):
            dim_order_from_stride((u0, 0, 1))

    def test_tensor_spec_unbacked_size(self) -> None:
        # TensorSpec builds contiguous strides from the shape and sorts them.
        # An unbacked size used to crash that sort.
        from torch.fx.experimental.symbolic_shapes import (
            ShapeEnv,
            statically_known_true,
        )

        shape_env = ShapeEnv()
        u0 = shape_env.create_unbacked_symint()
        u1 = shape_env.create_unbacked_symint()
        torch._check(u0 >= 0)
        torch._check(u1 >= 0)

        spec = TensorSpec(torch.float32, torch.Size([3, u0]))
        self.assertEqual((0, 1), spec.dim_order)
        # Strides use Max(1, u0) like core PyTorch, so u0 != 0 is not recorded.
        self.assertTrue(statically_known_true(spec.stride[0] == torch.sym_max(u0, 1)))
        self.assertFalse(statically_known_true(u0 != 0))

        spec = TensorSpec(torch.float32, torch.Size([2, u0, 3]))
        self.assertEqual((0, 1, 2), spec.dim_order)

        # Two unbacked sizes: Max(1, u0) * Max(1, u1) vs Max(1, u1) needs divisibility.
        spec = TensorSpec(torch.float32, torch.Size([2, u0, u1]))
        self.assertEqual((0, 1, 2), spec.dim_order)

    def test_dim_order_from_stride_with_sizes(self) -> None:
        dim_order = dim_order_from_stride((490, 1, 10, 1), (1, 1, 49, 10))
        self.assertEqual((0, 2, 3, 1), dim_order)
        self.assertEqual(
            [490, 1, 10, 1],
            stride_from_dim_order([1, 1, 49, 10], [0, 2, 3, 1]),
        )

        self.assertEqual(
            (0, 1, 2, 3),
            dim_order_from_stride((490, 490, 10, 1), (1, 1, 49, 10)),
        )

        self.assertEqual(
            (0, 1, 2, 3), dim_order_from_stride((1, 1, 1, 1), (2, 1, 1, 1))
        )

        self.assertEqual(
            (0, 2, 3, 4, 1),
            dim_order_from_stride((120, 1, 30, 6, 1), (1, 1, 4, 5, 6)),
        )

        self.assertEqual(
            (3, 1, 2, 0),
            dim_order_from_stride((1, 20, 5, 60), (2, 3, 4, 5)),
        )

        self.assertEqual((0, 2, 1, 3), dim_order_from_stride((490, 1, 10, 1)))

        t = torch.empty(1, 1, 49, 10).to(memory_format=torch.channels_last)
        spec = TensorSpec.from_tensor(t)
        self.assertEqual((0, 2, 3, 1), spec.dim_order)

    def test_dim_order_from_stride_preserves_supported_orders(self) -> None:
        for sizes, strides in (
            ((2, 1, 3, 1), (3, 1, 1, 1)),
            ((2, 1, 3, 1, 1), (3, 1, 1, 1, 1)),
            ((2, 3, 4, 5), (60, 1, 15, 3)),
            ((2, 3, 4, 5, 6), (360, 1, 90, 18, 3)),
        ):
            with self.subTest(sizes=sizes):
                self.assertEqual(
                    dim_order_from_stride(strides),
                    dim_order_from_stride(strides, sizes),
                )

    def test_dim_order_from_stride_with_symbolic_sizes(self) -> None:
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        shape_env = ShapeEnv()
        height = shape_env.create_unbacked_symint()
        torch._check_is_size(height)
        torch._check(height >= 2)
        self.assertEqual(
            (0, 2, 3, 1),
            dim_order_from_stride((10 * height, 1, 10, 1), (2, 1, height, 10)),
        )
        self.assertEqual(
            (0, 2, 1, 3),
            dim_order_from_stride((490, 1, 10, 1), (2, 1, height, 10)),
        )
        self.assertEqual(shape_env.guards, [])

    def test_without_zero_strides(self) -> None:
        dense = torch.arange(4.0)
        self.assertIs(without_zero_strides(dense), dense)

        for tensor, stride in [
            (torch.tensor(2.0).expand(1), (1,)),
            (torch.zeros(3).expand(0, 3), (3, 1)),
            (
                torch.randn(1, 3, 4, 4).as_strided((1, 3, 4, 4), (0, 1, 12, 3)),
                (48, 1, 12, 3),
            ),
        ]:
            self.assertIn(0, tensor.stride())
            copy = without_zero_strides(tensor)
            self.assertEqual(copy.stride(), stride)
            self.assertTrue(torch.equal(copy, tensor))

    def test_strides_from_dim_order(self) -> None:
        sizes = []
        dim_order = []
        strides = stride_from_dim_order(sizes, dim_order)
        self.assertEqual([], strides)

        sizes = [
            4,
        ]
        dim_order = [
            0,
        ]
        expected_strides = [
            1,
        ]
        strides = stride_from_dim_order(sizes, dim_order)
        self.assertEqual(expected_strides, strides)

        # Test contiguous, a.k.a NCHW format
        sizes = [2, 3, 4]
        dim_order = [0, 1, 2]
        expected_strides = [3 * 4, 4, 1]
        strides = stride_from_dim_order(sizes, dim_order)
        self.assertEqual(expected_strides, strides)

        sizes = [2, 3, 4, 5]
        dim_order = [0, 1, 2, 3]
        expected_strides = [3 * 4 * 5, 4 * 5, 5, 1]
        strides = stride_from_dim_order(sizes, dim_order)
        self.assertEqual(expected_strides, strides)

        sizes = [2, 3, 4, 5, 6]
        dim_order = [0, 1, 2, 3, 4]
        expected_strides = [3 * 4 * 5 * 6, 4 * 5 * 6, 5 * 6, 6, 1]
        strides = stride_from_dim_order(sizes, dim_order)
        self.assertEqual(expected_strides, strides)

        # Test channels last format
        sizes = [2, 3, 4]
        dim_order = [0, 2, 1]
        expected_strides = [3 * 4, 1, 3]
        strides = stride_from_dim_order(sizes, dim_order)
        self.assertEqual(expected_strides, strides)

        sizes = [2, 3, 4, 5]
        dim_order = [0, 2, 3, 1]
        expected_strides = [3 * 4 * 5, 1, 5 * 3, 3]
        strides = stride_from_dim_order(sizes, dim_order)
        self.assertEqual(expected_strides, strides)

        sizes = [2, 3, 4, 5, 6]
        dim_order = [0, 2, 3, 4, 1]
        expected_strides = [3 * 4 * 5 * 6, 1, 5 * 6 * 3, 6 * 3, 3]
        strides = stride_from_dim_order(sizes, dim_order)
        self.assertEqual(expected_strides, strides)

        # test ambiguous strides
        sizes = [1, 3, 3, 1]
        dim_order = [0, 1, 2, 3]
        expected_strides = [9, 3, 1, 1]
        strides = stride_from_dim_order(sizes, dim_order)
        self.assertEqual(expected_strides, strides)

        # test ambiguous strides
        sizes = [1, 3, 1, 1]
        dim_order = [0, 2, 3, 1]
        expected_strides = [3, 1, 3, 3]
        strides = stride_from_dim_order(sizes, dim_order)
        self.assertEqual(expected_strides, strides)

        # test ambiguous strides
        sizes = [1, 3, 1, 1]
        dim_order = [0, 1, 2, 3]
        expected_strides = [3, 1, 1, 1]
        strides = stride_from_dim_order(sizes, dim_order)
        self.assertEqual(expected_strides, strides)

        # test ambiguous strides
        sizes = [1, 1, 1, 1]
        dim_order = [0, 1, 2, 3]
        expected_strides = [1, 1, 1, 1]
        strides = stride_from_dim_order(sizes, dim_order)
        self.assertEqual(expected_strides, strides)

    def test_strides_from_dim_order_with_symbolic_sizes(self) -> None:
        class ViewModule(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x.view(x.shape[0], -1)

        exported_program = torch.export.export(
            ViewModule(),
            (torch.randn(2, 3, 4),),
            dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=8)}},
        )
        placeholder = next(
            node
            for node in exported_program.graph_module.graph.nodes
            if node.op == "placeholder"
        )
        sizes = list(placeholder.meta["val"].shape)

        self.assertIsInstance(sizes[0], torch.SymInt)
        self.assertEqual([12, 4, 1], stride_from_dim_order(sizes, [0, 1, 2]))

    def test_strides_from_dim_order_with_unbacked_size(self) -> None:
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        size = ShapeEnv().create_unbacked_symint()
        self.assertEqual(
            [torch.sym_max(size, 1), 1], stride_from_dim_order([2, size], [0, 1])
        )

    def test_num_bytes_from_shape_and_dtype(self) -> None:
        shape = (2, 3, 4)
        self.assertEqual(24, num_bytes_from_shape_and_dtype(shape, torch.int8))
        self.assertEqual(48, num_bytes_from_shape_and_dtype(shape, torch.half))
        self.assertEqual(96, num_bytes_from_shape_and_dtype(shape, torch.float))
        self.assertEqual(192, num_bytes_from_shape_and_dtype(shape, torch.float64))
