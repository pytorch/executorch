#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Tests for the MLX partitioner.
"""

import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
from executorch.backends.mlx.builder.op_helpers import torch_dtype_to_scalar_type
from executorch.backends.mlx.builder.program_builder import MLXProgramBuilder
from executorch.backends.mlx.partitioner import MLXPartitioner
from executorch.backends.mlx.passes import get_default_passes
from executorch.backends.mlx.test.test_utils import (
    get_mlx_node_counts,
    inspect_pte_file,
)
from executorch.exir import (
    EdgeCompileConfig,
    ExecutorchBackendConfig,
    to_edge,
    to_edge_transform_and_lower,
)
from executorch.exir.lowered_backend_module import LoweredBackendModule
from executorch.exir.passes import MemoryPlanningPass
from executorch.exir.program import get_fake_program
from executorch.runtime import Runtime
from torch.export import Dim, export
from torch.export.graph_signature import InputKind, InputSpec, TensorArgument


class TestPackedInt4SupportCheck(unittest.TestCase):
    def test_check_only_does_not_repack_constant_weights(self):
        from executorch.backends.mlx.custom_kernel_ops.packed_int4_linear import (
            packed_8da4w_linear,
        )

        class Packed(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("codes", torch.zeros(64, 128, dtype=torch.uint8))
                self.register_buffer("scale", torch.ones(64, 1, dtype=torch.float16))
                self.register_buffer("offset", torch.zeros_like(self.scale))

            def forward(self, x):
                return packed_8da4w_linear(x, self.codes, self.scale, self.offset)

        ep = export(
            Packed(), (torch.ones(17, 256, dtype=torch.bfloat16),), strict=False
        )
        op = next(
            n
            for n in ep.graph.nodes
            if n.target == torch.ops.mlx.packed_8da4w_linear.default
        )
        builder = MLXProgramBuilder(ep)
        builder.check_support_only()
        self.assertTrue(builder.node_info[op].supported)
        self.assertFalse(builder.extra_constants)


class TestMLXPartitionerRejectsToEdge(unittest.TestCase):
    """MLXPartitioner must only be used via to_edge_transform_and_lower."""

    def test_to_edge_then_to_backend_raises(self):
        class M(nn.Module):
            def forward(self, x):
                return x + 1

        ep = export(M(), (torch.randn(4),), strict=False)
        edge = to_edge(
            ep,
            compile_config=EdgeCompileConfig(
                _check_ir_validity=False,
                _skip_dim_order=True,
            ),
        )

        with self.assertRaises(RuntimeError) as ctx:
            edge.to_backend(MLXPartitioner())

        self.assertIn("to_edge_transform_and_lower", str(ctx.exception))


def _lower(model, inputs, transform_passes=None, compile_config=None):
    return to_edge_transform_and_lower(
        export(model, inputs, strict=False),
        transform_passes=transform_passes,
        compile_config=compile_config,
        partitioner=[MLXPartitioner()],
    ).to_executorch()


def _delegate_count(program) -> int:
    return sum(
        1
        for node in program.exported_program().graph_module.graph.nodes
        if node.op == "call_function" and "executorch_call_delegate" in str(node.target)
    )


def _cpu_ops(program) -> set:
    """The ATen ops left outside every delegate, which run on the CPU."""
    return {
        str(node.target)
        for node in program.exported_program().graph_module.graph.nodes
        if node.op == "call_function" and str(node.target).startswith("aten.")
    }


def _cast_targets(program) -> list:
    """The scalar_type of every AsTypeNode in the program, in order."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.pte"
        path.write_bytes(program.buffer)
        chains = inspect_pte_file(path)["graph"]["instruction_chains"]
    return [
        instr["scalar_type"]
        for chain in chains
        for instr in chain["instructions"]
        if instr["op_name"] == "AsTypeNode"
    ]


def _run(model, inputs, transform_passes=None, compile_config=None):
    """Lower, execute, and return the node counts, the delegate count and the error.

    The delegate count is returned so a test can tell "decomposed onto this backend"
    apart from "not lowered here at all", which a node count alone cannot show.
    """
    with torch.no_grad():
        ref = model(*inputs)
    program = _lower(model, inputs, transform_passes, compile_config)
    delegates = _delegate_count(program)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.pte"
        path.write_bytes(program.buffer)
        counts = get_mlx_node_counts(path)
        method = Runtime.get().load_program(path).load_method("forward")
        out = method.execute(list(inputs))[0]
    assert out.shape == ref.shape, (out.shape, ref.shape)
    diff = (out - ref).abs()
    return counts, delegates, diff.max().item() if diff.numel() else 0.0


class TestMLXPoolingPartitioner(unittest.TestCase):
    def test_unbatched_pooling_stays_on_cpu(self):
        for pool in (nn.MaxPool2d(2), nn.AvgPool2d(2)):
            with self.subTest(pool=pool):
                program = _lower(pool, (torch.randn(3, 8, 10),))
                self.assertEqual(_delegate_count(program), 0)


class TestMLXPartitionerConstantInputs(unittest.TestCase):
    class OptionalInput(nn.Module):
        def forward(self, x, optional, y):
            return x + y

    def test_unused_constants_preserve_signature(self):
        for value in (None, True, 3, 1.5, "unused"):
            with self.subTest(value=value):
                ep = export(
                    self.OptionalInput(),
                    (torch.randn(4), value, torch.randn(4)),
                    strict=False,
                )
                signature = str(ep.graph_signature)
                placeholder = next(n for n in ep.graph.nodes if n.name == "optional")
                self.assertFalse(placeholder.users)

                builder = MLXProgramBuilder(ep)
                builder.check_support_only()
                self.assertTrue(
                    all(info.supported for info in builder.node_info.values())
                )
                built = MLXProgramBuilder(ep).build()
                self.assertEqual(built.num_input_tensors, 2)
                self.assertEqual(len(built.input_map), 2)
                self.assertEqual(str(ep.graph_signature), signature)

    def test_unused_constants_lower_and_execute(self):
        # The Python runtime does not accept string inputs; cover those above.
        for value in (None, True, 3, 1.5):
            with self.subTest(value=value):
                _, delegates, error = _run(
                    self.OptionalInput(),
                    (torch.randn(4), value, torch.randn(4)),
                )
                self.assertGreater(delegates, 0)
                self.assertLess(error, 1e-6)

    def test_string_constant_lowers(self):
        program = _lower(
            self.OptionalInput(),
            (torch.randn(4), "unused", torch.randn(4)),
        )
        self.assertGreater(_delegate_count(program), 0)

    def test_consumed_constant_still_raises(self):
        ep = export(
            self.OptionalInput(),
            (torch.randn(4), 3, torch.randn(4)),
            strict=False,
        )
        placeholder = next(n for n in ep.graph.nodes if n.name == "optional")
        add = next(n for n in ep.graph.nodes if n.op == "call_function")
        add.target = torch.ops.aten.add.Scalar
        add.args = (add.args[0], placeholder)
        ep.graph_module.recompile()
        ep.validate()

        for check_only in (True, False):
            with self.subTest(check_only=check_only):
                builder = MLXProgramBuilder(ep)
                with self.assertRaisesRegex(NotImplementedError, "ConstantArgument"):
                    if check_only:
                        builder.check_support_only()
                    else:
                        builder.build()


class TestMLXPartitionerUnsupportedDtypes(unittest.TestCase):
    def test_float64_tensor_list_stays_off_the_delegate(self):
        class Float64Cat(nn.Module):
            def forward(self, x, y):
                return x + torch.cat([y.sin(), y.cos()]).float()

        _, delegates, err = _run(
            Float64Cat().eval(),
            (torch.randn(8), torch.randn(4, dtype=torch.float64)),
        )
        self.assertGreater(delegates, 0)
        self.assertLess(err, 1e-6)

    def test_int64_scatter_add_stays_off_the_delegate(self):
        class ScatterAdd(nn.Module):
            def forward(self, base, index, src):
                return base.scatter_add(0, index, src) + 1

        index = torch.tensor([0, 2, 2, 7])
        for dtype, scatters in ((torch.float32, 1), (torch.int64, 0)):
            with self.subTest(dtype=dtype):
                counts, delegates, err = _run(
                    ScatterAdd(),
                    (torch.zeros(8, dtype=dtype), index, torch.ones(4, dtype=dtype)),
                )
                self.assertEqual(counts.get("ScatterAddNode", 0), scatters)
                self.assertGreater(delegates, 0)
                self.assertEqual(err, 0)

    def test_float64_elu_stays_functional_on_the_cpu(self):
        # The MLX delegate has no float64, and the CPU has no in-place elu, so
        # elu must not be reinplaced. The passes and config match the MLX
        # export scripts. x * 2 gives elu a temporary input, because
        # reinplacing never writes into an immutable program input such as x.
        class Model(nn.Module):
            def forward(self, x):
                return torch.nn.functional.elu(x * 2)

        x = torch.linspace(-4.0, 4.0, 32, dtype=torch.float64)
        config = EdgeCompileConfig(_check_ir_validity=False, _skip_dim_order=True)
        _, delegates, err = _run(
            Model(), (x,), transform_passes=get_default_passes(), compile_config=config
        )
        self.assertEqual(delegates, 0)
        self.assertLess(err, 1e-12)


class TestMLXPartitionerIntFill(unittest.TestCase):
    def test_size_fills_an_int_tensor_exactly(self):
        # big is 16777217 at size 3, which float32 would round to 16777216.
        # & lifts it with a FullNode, and full_like fills with it.
        class SizeFills(nn.Module):
            def forward(self, x, i):
                big = x.shape[0] + 16777214
                return i & big, torch.full_like(i, big)

        model, i = SizeFills(), torch.arange(4)
        ep = export(
            model,
            (torch.randn(3), i),
            dynamic_shapes={"x": {0: Dim("n", max=16)}, "i": None},
            strict=False,
        )
        program = to_edge_transform_and_lower(
            ep, partitioner=[MLXPartitioner()]
        ).to_executorch()
        self.assertEqual(_cpu_ops(program), set())
        method = Runtime.get().load_program(program.buffer).load_method("forward")
        for size in (2, 3):
            x = torch.randn(size)
            for out, ref in zip(method.execute([x, i]), model(x, i), strict=True):
                self.assertTrue(torch.equal(out, ref))

    def test_big_fill_with_a_dynamic_size(self):
        # A FullNode holds its fill as a double, which rounds 2^53 + 2^29 + 1
        # to 2^53 + 2^29. Eager fills int64 with the exact int and float32
        # with the int rounded once, to 2^53 + 2^30. A full left on the CPU
        # would not lower here, with a dynamic size. A broadcast instead of the
        # FullNode would skip its 4 GB size check.
        class BigFill(nn.Module):
            def forward(self, x):
                big = 2**53 + 2**29 + 1
                return x + torch.full((x.shape[0],), big, dtype=x.dtype)

        model = BigFill()
        for dtype in (torch.int64, torch.float32):
            with self.subTest(dtype=dtype):
                ep = export(
                    model,
                    (torch.arange(3, dtype=dtype),),
                    dynamic_shapes={"x": {0: Dim("n", max=16)}},
                    strict=False,
                )
                program = to_edge_transform_and_lower(
                    ep, partitioner=[MLXPartitioner()]
                ).to_executorch()
                self.assertEqual(_cpu_ops(program), set())
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "model.pte"
                    path.write_bytes(program.buffer)
                    counts = get_mlx_node_counts(path)
                self.assertEqual(counts.get("FullNode", 0), 1)
                self.assertEqual(counts.get("BroadcastToNode", 0), 0)
                method = (
                    Runtime.get().load_program(program.buffer).load_method("forward")
                )
                for size in (2, 5):
                    x = torch.arange(size, dtype=dtype) - 1
                    self.assertTrue(torch.equal(method.execute([x])[0], model(x)))

    def test_int_fill_a_double_cannot_hold_stays_on_mlx(self):
        # FullLikeNode and FullNode hold the fill as a double, which cannot
        # hold 2^53 + 2^29 + 1. As in full, an int64 fill like that fills
        # zeros and adds the int as an int64 constant, and a float32 fill
        # takes the int converted as in eager, also at 2^63 and above. The
        # output dtype decides, not the input's.
        class BigFill(nn.Module):
            def forward(self, x, i):
                big = 2**53 + 2**29 + 1
                ints = torch.full_like(x, -big, dtype=i.dtype)
                floats = torch.full_like(i, big, dtype=x.dtype)
                big_i = torch.scalar_tensor(big, dtype=i.dtype)
                above = torch.full_like(x, 2**63 + 2**39 + 1)
                return x + floats + torch.scalar_tensor(big), i + ints, big_i, above

        model, inputs = BigFill(), (torch.zeros(4), torch.arange(4))
        program = _lower(model, inputs)
        self.assertEqual(_cpu_ops(program), set())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pte"
            path.write_bytes(program.buffer)
            counts = get_mlx_node_counts(path)
        self.assertEqual(counts.get("FullLikeNode", 0), 3)
        self.assertEqual(counts.get("FullNode", 0), 2)
        method = Runtime.get().load_program(program.buffer).load_method("forward")
        for out, ref in zip(method.execute(list(inputs)), model(*inputs), strict=True):
            self.assertTrue(torch.equal(out, ref))

        # masked_fill and where with an int64 fill call scalar_tensor. A
        # full_like on the CPU between MLX ops would split the delegate.
        class Fill(nn.Module):
            def __init__(self, fill):
                super().__init__()
                self.fill = fill

            def forward(self, i):
                return self.fill(i)

        big = torch.iinfo(torch.int64).max
        i = torch.arange(4)
        for name, fill in (
            ("masked_fill", lambda i: (i * 2).masked_fill(i > 1, big)),
            ("where", lambda i: torch.where(i > 1, i * 2, big)),
            ("full_like", lambda i: torch.full_like(i * 2, big) - i),
        ):
            with self.subTest(op=name):
                model = Fill(fill)
                program = _lower(model, (i,))
                self.assertEqual(_cpu_ops(program), set())
                self.assertEqual(_delegate_count(program), 1)
                method = (
                    Runtime.get().load_program(program.buffer).load_method("forward")
                )
                self.assertTrue(torch.equal(method.execute([i])[0], model(i)))

    def test_bool_fill_of_a_big_int_stays_on_mlx(self):
        # A bool fill needs only v != 0, which a double keeps, so torch.full
        # needs no constant. On the CPU, an int of 2^63 or more would not even
        # fit the program.
        class BoolFill(nn.Module):
            def forward(self, mask):
                ones = torch.full_like(mask, 2**64 - 1)
                full = torch.full((2,), 2**64 - 1, dtype=mask.dtype)
                big = torch.scalar_tensor(2**63 + 1, dtype=mask.dtype)
                return mask & ones & full, big

        model, mask = BoolFill(), torch.tensor([True, False])
        program = _lower(model, (mask,))
        self.assertEqual(_cpu_ops(program), set())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pte"
            path.write_bytes(program.buffer)
            counts = get_mlx_node_counts(path)
        self.assertEqual(counts.get("FullNode", 0), 2)
        self.assertEqual(counts.get("AddNode", 0), 0)
        method = Runtime.get().load_program(program.buffer).load_method("forward")
        for out, ref in zip(method.execute([mask]), model(mask), strict=True):
            self.assertTrue(torch.equal(out, ref))

    def test_int_fill_that_does_not_fit_int64_raises(self):
        # Eager raises for these. Casting them to int64 is undefined in C++.
        class Fill(nn.Module):
            def __init__(self, v, like=False):
                super().__init__()
                self.v, self.like = v, like

            def forward(self, i):
                if self.like:
                    return i + torch.full_like(i, self.v)
                return i + torch.full((2,), self.v, dtype=i.dtype)

        for v in (float("nan"), float("inf"), -float("inf"), 2.0**63):
            for like in (False, True):
                with self.subTest(v=v, like=like):
                    program = _lower(Fill(v, like), (torch.arange(2),))
                    self.assertEqual(_cpu_ops(program), set())
                    method = (
                        Runtime.get()
                        .load_program(program.buffer)
                        .load_method("forward")
                    )
                    with self.assertRaisesRegex(RuntimeError, "does not fit int64"):
                        method.execute([torch.arange(2)])
        # -2^63 is the smallest int64, so it fits.
        i = torch.arange(2)
        for like in (False, True):
            with self.subTest(v=-(2.0**63), like=like):
                model = Fill(-(2.0**63), like)
                program = _lower(model, (i,))
                self.assertEqual(_cpu_ops(program), set())
                method = (
                    Runtime.get().load_program(program.buffer).load_method("forward")
                )
                self.assertTrue(torch.equal(method.execute([i])[0], model(i)))
        # 2^53 + 1 is out of range for int32, and a double cannot hold it, so the
        # fill stays on the CPU, which raises. A double holds every int32, so a
        # valid int32 fill stays on MLX.
        i = torch.zeros(2, dtype=torch.int32)
        program = _lower(Fill(2**53 + 1), (i,))
        self.assertEqual(_cpu_ops(program), {"aten.full.out"})
        method = Runtime.get().load_program(program.buffer).load_method("forward")
        with self.assertRaises(RuntimeError):
            method.execute([i])
        for v in (-(2**31), 0, 2**31 - 1):
            with self.subTest(v=v, dtype=i.dtype):
                model = Fill(v)
                program = _lower(model, (i,))
                self.assertEqual(_cpu_ops(program), set())
                method = (
                    Runtime.get().load_program(program.buffer).load_method("forward")
                )
                self.assertTrue(torch.equal(method.execute([i])[0], model(i)))

    def test_fills_take_the_default_dtype(self):
        # Eager makes both float32, which holds them as the same number.
        class Diff(nn.Module):
            def forward(self, x):
                return x + (
                    torch.scalar_tensor(16777217) - torch.scalar_tensor(16777216)
                )

        counts, _, err = _run(Diff(), (torch.zeros(4),))
        self.assertEqual(counts["FullNode"], 2)
        self.assertEqual(err, 0)

        # A bool fill gives a bool tensor, which xor needs.
        class Xor(nn.Module):
            def forward(self, i):
                return i ^ torch.full((4,), True)

        _, delegates, err = _run(Xor(), (torch.arange(4),))
        self.assertEqual((delegates, err), (1, 0))

        # Under a bfloat16 default, zeros and ones are bfloat16, so each add
        # rounds: 1 + 2^-8 + 2^-8 stays 1, where float32 would give 1 + 2^-7.
        class Ones(nn.Module):
            def forward(self, x):
                return x * torch.ones(4) + torch.zeros(4) + 2**-8 + 2**-8

        default = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            _, delegates, err = _run(Ones(), (torch.ones(4),))
        finally:
            torch.set_default_dtype(default)
        self.assertEqual((delegates, err), (1, 0))

        # Under a float64 default they are float64, which this delegate cannot
        # hold.
        class Add(nn.Module):
            def forward(self, i):
                return i + torch.scalar_tensor(1.5) + torch.full((4,), 1.5)

        default = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        try:
            program = _lower(Add(), (torch.arange(4),))
        finally:
            torch.set_default_dtype(default)
        self.assertEqual(_delegate_count(program), 0)


class TestMLXPartitionerLiftedScalars(unittest.TestCase):
    def test_same_value_in_two_dtypes(self):
        # If the clamp reused relu's float32 zero, its output would be float32
        # and could not index the table.
        class ReluThenClamp(nn.Module):
            def __init__(self):
                super().__init__()
                self.table = nn.Embedding(8, 4)

            def forward(self, x, idx):
                y = x.relu()
                return self.table((idx - 3).clamp(min=0)) + y

        _, delegates, err = _run(ReluThenClamp(), (torch.randn(4), torch.arange(8)))
        self.assertEqual(delegates, 1)
        self.assertEqual(err, 0)

    def test_int_tensor_and_fractional_scalar(self):
        # Eager computes an int tensor and 0.75 in float32. Python's + - * /
        # reach MLX as tensor ops after a cast, so these call the Scalar ops.
        class ScalarOp(nn.Module):
            def __init__(self, op_fn):
                super().__init__()
                self.op_fn = op_fn

            def forward(self, i):
                return self.op_fn(i, 0.75)

        for op_fn in (
            torch.ops.aten.add.Scalar,
            torch.ops.aten.sub.Scalar,
            torch.ops.aten.mul.Scalar,
            torch.ops.aten.div.Scalar,
            torch.remainder,
            torch.pow,
        ):
            with self.subTest(op=op_fn.__name__):
                _, delegates, err = _run(ScalarOp(op_fn), (torch.arange(8),))
                self.assertEqual(delegates, 1)
                # Metal's pow need not round exactly like eager's.
                self.assertLess(err, 1e-5)

    def test_half_tensor_and_scalar(self):
        # Eager multiplies and divides float16 and bfloat16 by a float32 scalar
        # and rounds each result once. In float16, 65536 is inf, and 2 * 65536
        # overflows to inf before the division. 0.1 is not exact in bfloat16.
        # Eager rounds 3 * 2049 = 6147 to 6148, but float16 holds 2049 as 2048.
        class MulDiv(nn.Module):
            def forward(self, h, b, x):
                y = torch.ops.aten.mul.Scalar(h, 65536.0)
                return (
                    y,
                    torch.ops.aten.div.Scalar(y, 65536.0),
                    torch.ops.aten.mul.Scalar(b, 0.1),
                    torch.ops.aten.mul.Scalar(h, x.shape[0] + 2046),
                )

        model = MulDiv()
        inputs = (
            torch.tensor([0.125, 2.0, 3.0], dtype=torch.float16),
            torch.tensor([33.5, -1.5], dtype=torch.bfloat16),
            torch.randn(3),
        )
        ep = export(
            model,
            inputs,
            dynamic_shapes={"h": None, "b": None, "x": {0: Dim("n", max=16)}},
            strict=False,
        )
        program = to_edge_transform_and_lower(
            ep, partitioner=[MLXPartitioner()]
        ).to_executorch()
        self.assertEqual(_cpu_ops(program), set())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pte"
            path.write_bytes(program.buffer)
            # The boundary casts the outputs anyway, so count the casts back.
            self.assertEqual(get_mlx_node_counts(path).get("AsTypeNode", 0), 4)
        method = Runtime.get().load_program(program.buffer).load_method("forward")
        for out, ref in zip(method.execute(list(inputs)), model(*inputs), strict=True):
            self.assertTrue(torch.equal(out, ref))

    def test_int_tensor_and_scalar_under_a_half_default(self):
        # Eager rounds the int input to the default dtype first: 257 is 256 in
        # bfloat16, so 257 * 0.1 gives 25.625, and 65536 is inf in float16.
        # Dividing by the int 3 gives a float too. The IR checks reject this
        # graph, so turn them off, as the MLX export scripts do.
        class MulDiv(nn.Module):
            def forward(self, i):
                return (
                    torch.ops.aten.mul.Scalar(i, 0.1),
                    torch.ops.aten.div.Scalar(i, 0.1),
                    torch.ops.aten.div.Scalar(i, 3),
                )

        model = MulDiv()
        default = torch.get_default_dtype()
        for dtype, i in (
            (torch.bfloat16, torch.tensor([257, 70001, -3])),
            (torch.float16, torch.tensor([65536, 2049, -3])),
        ):
            with self.subTest(dtype=dtype):
                torch.set_default_dtype(dtype)
                try:
                    program = to_edge_transform_and_lower(
                        export(model, (i,), strict=False),
                        compile_config=EdgeCompileConfig(_check_ir_validity=False),
                        partitioner=[MLXPartitioner()],
                    ).to_executorch()
                    refs = model(i)
                finally:
                    torch.set_default_dtype(default)
                self.assertEqual(_cpu_ops(program), set())
                method = (
                    Runtime.get().load_program(program.buffer).load_method("forward")
                )
                for out, ref in zip(method.execute([i]), refs, strict=True):
                    self.assertTrue(torch.equal(out, ref))

    def test_bool_and_int_tensors_take_the_promoted_dtype(self):
        # Eager promotes before it compares or multiplies. A bool tensor and 2
        # meet as int64, so True == 2 is False and True * 2 is 2. True == 0.5
        # compares in float32 and is False. Under the float32 default, an int
        # tensor and 16777217.0 compare in float32, which holds 16777217 as
        # 16777216.
        class Ops(nn.Module):
            def forward(self, mask, i):
                return (
                    torch.ops.aten.eq.Scalar(mask, 2),
                    torch.ops.aten.mul.Scalar(mask, 2),
                    torch.ops.aten.eq.Scalar(mask, 0.5),
                    torch.ops.aten.eq.Scalar(i, 16777217.0),
                )

        model = Ops()
        inputs = (
            torch.tensor([True, False, True]),
            torch.tensor([16777216, 16777217, 16777218]),
        )
        program = _lower(model, inputs)
        self.assertEqual(_cpu_ops(program), set())
        method = Runtime.get().load_program(program.buffer).load_method("forward")
        for out, ref in zip(method.execute(list(inputs)), model(*inputs), strict=True):
            self.assertTrue(torch.equal(out, ref))

    def test_half_scaled_add_and_sub(self):
        # Like eager's vectorized x86 kernel, the delegate rounds alpha to
        # float16, computes a + alpha * b in float32 and rounds once. Eager's
        # Arm kernel computes this in float16, so the expected values are
        # computed here. In float16, 2 * 40000 alone is inf, but
        # -65504 + 2 * 40000 = 14496. Adding 5 to 14496 gives 14504 in float16,
        # so a sum left in float32 would show. bfloat16 has float32's range,
        # so it rounds alpha * b to bfloat16 and then adds, as eager on Arm
        # does. The export scripts' passes turn the sub into an in-place sub_,
        # which must compute the same.
        class ScaledAdd(nn.Module):
            def forward(self, h, g, k, b):
                return (
                    torch.add(h, g, alpha=2) + 5 - 14496,
                    torch.sub(-h, g, alpha=2),
                    torch.add(k, k, alpha=0.1),
                    torch.add(b, b, alpha=0.1),
                )

        def scaled(a, b, alpha):
            alpha = torch.tensor(alpha, dtype=a.dtype).float()
            return (a.float() + alpha * b.float()).to(a.dtype)

        h = torch.full((64,), -65504.0, dtype=torch.float16)
        g = torch.full((64,), 40000.0, dtype=torch.float16)
        k = torch.linspace(-100, 100, 64, dtype=torch.float16)
        b = torch.linspace(-100, 100, 64, dtype=torch.bfloat16)
        expected = (
            scaled(h, g, 2) + 5 - 14496,
            scaled(-h, g, -2),
            scaled(k, k, 0.1),
            b + torch.tensor(0.1, dtype=torch.bfloat16) * b,
        )
        for passes in (None, get_default_passes()):
            with self.subTest(default_passes=passes is not None):
                program = to_edge_transform_and_lower(
                    export(ScaledAdd(), (h, g, k, b), strict=False),
                    transform_passes=passes,
                    partitioner=[MLXPartitioner()],
                    compile_config=EdgeCompileConfig(
                        _check_ir_validity=False, _skip_dim_order=True
                    ),
                ).to_executorch()
                self.assertEqual(_cpu_ops(program), set())
                method = (
                    Runtime.get().load_program(program.buffer).load_method("forward")
                )
                for out, ref in zip(
                    method.execute([h, g, k, b]), expected, strict=True
                ):
                    torch.testing.assert_close(out, ref, rtol=0, atol=0)

        # A symbolic alpha stays on MLX, lifted in float16 as before, which
        # rounds 2049 to 2048. 1 + 2048 rounds to 2048 too.
        class SymAlpha(nn.Module):
            def forward(self, h, x):
                return torch.add(h, h, alpha=x.shape[0])

        model, h = SymAlpha(), torch.ones(4, dtype=torch.float16)
        ep = export(
            model,
            (h, torch.zeros(3)),
            dynamic_shapes={"h": None, "x": {0: Dim("n", min=2, max=4096)}},
            strict=False,
        )
        program = to_edge_transform_and_lower(
            ep, partitioner=[MLXPartitioner()]
        ).to_executorch()
        self.assertEqual(_cpu_ops(program), set())
        method = Runtime.get().load_program(program.buffer).load_method("forward")
        x = torch.zeros(2049)
        expected = torch.full_like(h, 2048)
        self.assertTrue(torch.equal(method.execute([h, x])[0], expected))

    def test_float64_default_dtype_compares_a_fractional_scalar_exactly(self):
        # Eager compares in float64 here. The CPU kernel compares in float32,
        # which rounds 0.99999999 to 1 and 16777216.25 to 16777216. A negative
        # b needs floor, not truncation: 0 > -0.5 is True.
        class Compare(nn.Module):
            def forward(self, i):
                return (
                    i > 0.99999999,
                    i <= 0.99999999,
                    i > -0.5,
                    i <= -0.5,
                    i < 1.00000001,
                    i >= 1.00000001,
                    i > 16777216.25,
                    i >= 0.5,
                    i == 0.99999999,
                    i != 16777216.25,
                )

        model = Compare()
        inputs = (torch.tensor([-1, 0, 1, 2, 16777216, 16777217]),)
        default = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        try:
            program = _lower(model, inputs)
            refs = model(*inputs)
        finally:
            torch.set_default_dtype(default)
        self.assertEqual(_cpu_ops(program), set())
        method = Runtime.get().load_program(program.buffer).load_method("forward")
        for out, ref in zip(method.execute(list(inputs)), refs, strict=True):
            self.assertTrue(torch.equal(out, ref))

    def test_float64_default_dtype_compares_a_whole_scalar_exactly(self):
        # Eager compares in float64, where 16777217 and 16777216 differ. A
        # float32 compare on the CPU would hold them as the same number. A
        # bool tensor compares with 2.0 as a number too, so True == 2.0 is False.
        class Compare(nn.Module):
            def forward(self, i):
                return (
                    i == 16777217.0,
                    i > 16777216.0,
                    i <= -16777217.0,
                    (i > 0) == 2.0,
                )

        model = Compare()
        inputs = (torch.tensor([16777216, 16777217, -16777216, -16777218]),)
        default = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        try:
            program = _lower(model, inputs)
            refs = model(*inputs)
        finally:
            torch.set_default_dtype(default)
        self.assertEqual(_cpu_ops(program), set())
        method = Runtime.get().load_program(program.buffer).load_method("forward")
        for out, ref in zip(method.execute(list(inputs)), refs, strict=True):
            self.assertTrue(torch.equal(out, ref))

        # i ** 2.0 gives float64, so it stays on the CPU, also with the IR
        # checks off, as in the MLX export scripts.
        class Pow(nn.Module):
            def forward(self, i):
                return i**2.0

        small = (torch.tensor([3, 0, -5]),)
        torch.set_default_dtype(torch.float64)
        try:
            program = to_edge_transform_and_lower(
                export(Pow(), small, strict=False),
                compile_config=EdgeCompileConfig(_check_ir_validity=False),
                partitioner=[MLXPartitioner()],
            ).to_executorch()
            ref = Pow()(*small)
        finally:
            torch.set_default_dtype(default)
        self.assertEqual(_delegate_count(program), 0)
        method = Runtime.get().load_program(program.buffer).load_method("forward")
        self.assertTrue(torch.equal(method.execute(list(small))[0], ref))

    def test_bool_tensor_and_size(self):
        # Eager compares a bool tensor with a size in int64, so True >= 2 is
        # False.
        class Compare(nn.Module):
            def forward(self, x, mask):
                return mask >= x.shape[0]

        model, mask = Compare(), torch.tensor([True, False, True, False])
        ep = export(
            model,
            (torch.randn(3), mask),
            dynamic_shapes={"x": {0: Dim("n", max=16)}, "mask": None},
            strict=False,
        )
        program = to_edge_transform_and_lower(
            ep, partitioner=[MLXPartitioner()]
        ).to_executorch()
        self.assertEqual(_cpu_ops(program), set())
        method = Runtime.get().load_program(program.buffer).load_method("forward")
        for size in (1, 2, 3):
            x = torch.randn(size)
            self.assertTrue(torch.equal(method.execute([x, mask])[0], model(x, mask)))


class TestMLXPartitionerEmptyArgReduce(unittest.TestCase):
    def test_empty_input_gives_empty_results(self):
        # MLX rejects argmax and argmin on an empty array. The max.dim and
        # min.dim results check MaxNode and MinNode too. Every dynamic dim
        # here accepts 0 at run time, even though export records a min of 2
        # for Dim.AUTO and Dim.DYNAMIC. argmin uses keepdim and a negative dim,
        # which each take their own path in empty_arg_reduce. The reductions of
        # x.t() reduce dim 0, so a helper that always drops the last dim fails.
        class ArgMaxMin(nn.Module):
            def forward(self, x):
                return (
                    x.argmax(1),
                    x.argmin(-1, keepdim=True),
                    x.t().argmax(0),
                    x.t().argmin(0, keepdim=True),
                    *torch.max(x, 1),
                    *torch.min(x, 1),
                )

        model = ArgMaxMin()
        for size, dim in (
            ((0, 3), None),
            ((4, 3), Dim("batch", max=16)),
            ((4, 3), Dim.AUTO(max=16)),
            ((4, 3), Dim.DYNAMIC(max=16)),
        ):
            with self.subTest(size=size, dim=dim):
                ep = export(
                    model,
                    (torch.randn(size),),
                    dynamic_shapes=None if dim is None else {"x": {0: dim}},
                    strict=False,
                )
                program = to_edge_transform_and_lower(
                    ep, partitioner=[MLXPartitioner()]
                ).to_executorch()
                self.assertEqual(_cpu_ops(program), set())
                method = (
                    Runtime.get().load_program(program.buffer).load_method("forward")
                )
                for run_size in sorted({(0, 3), size}):
                    x = torch.randn(run_size)
                    # Each result is its own output, so a wrong shape from any op fails.
                    for out, ref in zip(method.execute([x]), model(x), strict=True):
                        self.assertTrue(torch.equal(out, ref))

    def test_empty_reduced_dim_raises(self):
        # Eager raises when the reduced dim is 0, so the delegate must too.
        # One op per program, so an op cannot pass because another one raised.
        class Op(nn.Module):
            def __init__(self, op_fn):
                super().__init__()
                self.op_fn = op_fn

            def forward(self, x):
                return self.op_fn(x)

        for name, op_fn in (
            ("argmax", lambda x: x.argmax(1)),
            ("argmin", lambda x: x.argmin(-1, keepdim=True)),
            ("max.dim", lambda x: torch.max(x, 1)[0]),
            ("min.dim", lambda x: torch.min(x, -1, keepdim=True)[0]),
        ):
            with self.subTest(op=name):
                model = Op(op_fn)
                ep = export(
                    model,
                    (torch.randn(4, 3),),
                    dynamic_shapes={"x": {1: Dim("n", max=16)}},
                    strict=False,
                )
                program = to_edge_transform_and_lower(
                    ep, partitioner=[MLXPartitioner()]
                ).to_executorch()
                self.assertEqual(_cpu_ops(program), set())
                method = (
                    Runtime.get().load_program(program.buffer).load_method("forward")
                )
                for size in ((4, 1), (4, 3)):
                    x = torch.randn(size)
                    self.assertTrue(torch.equal(method.execute([x])[0], model(x)))
                with self.assertRaisesRegex(RuntimeError, "Cannot .* reduce"):
                    method.execute([torch.randn(4, 0)])


class TestMLXPartitionerCasts(unittest.TestCase):
    def test_indices_are_cast_to_int64(self):
        # Small indices give the same results with a narrower cast, so check it.
        class MaxMin(nn.Module):
            def forward(self, x):
                return torch.max(x, 1)[1], torch.min(x, 1)[1]

        program = _lower(MaxMin(), (torch.randn(4, 6),))
        self.assertEqual(
            _cast_targets(program), [torch_dtype_to_scalar_type(torch.int64)] * 2
        )

    def test_half_elu_casts_back_to_the_input_dtype(self):
        # The output conversion would hide a final cast to float32, so check it.
        class Elu(nn.Module):
            def forward(self, x):
                return torch.nn.functional.elu(x)

        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                program = _lower(Elu(), (torch.randn(4, 6, dtype=dtype),))
                self.assertEqual(
                    _cast_targets(program),
                    [torch_dtype_to_scalar_type(t) for t in (torch.float32, dtype)],
                )


class TestMLXPartitionerCpuFallback(unittest.TestCase):
    def test_descending_sort_runs_on_the_cpu(self):
        class Sort(nn.Module):
            def forward(self, x):
                x = x + 1
                values, indices = torch.sort(x, 1, descending=True)
                return values + indices + torch.argsort(x, 1, descending=True)

        model, inputs = Sort(), (torch.randn(3, 8),)
        program = _lower(model, inputs)
        self.assertEqual(_cpu_ops(program), {"aten.sort.values"})
        method = Runtime.get().load_program(program.buffer).load_method("forward")
        self.assertTrue(torch.equal(method.execute(list(inputs))[0], model(*inputs)))

    def test_0d_input_runs_on_the_cpu(self):
        # MLX rejects any axis on a 0-D array.
        class ArgAndSort(nn.Module):
            def forward(self, x):
                x = x + 1
                indices = torch.argmax(x, 0) + torch.argmin(x, 0, True)
                indices = indices + torch.max(x, 0)[1] + torch.min(x, 0)[1]
                values = torch.max(x, 0)[0] + torch.min(x, 0)[0] + torch.sort(x)[0]
                return indices + torch.sort(x)[1] + torch.argsort(x) + values

        model, inputs = ArgAndSort(), (torch.tensor(2.0),)
        program = _lower(model, inputs)
        self.assertEqual(
            _cpu_ops(program),
            {
                "aten.argmax.out",
                "aten.argmin.out",
                "aten.max.dim_max",
                "aten.min.dim_min",
                "aten.sort.values",
            },
        )
        method = Runtime.get().load_program(program.buffer).load_method("forward")
        self.assertTrue(torch.equal(method.execute(list(inputs))[0], model(*inputs)))

    def test_int_elu_stays_on_the_cpu(self):
        # Eager rejects an integer ELU. aten.elu with integer parameters still
        # exports, and reaches the partitioner when the IR check is off.
        class Elu(nn.Module):
            def forward(self, x):
                return torch.ops.aten.elu.default(x + 1, 2, 2, 2)

        config = EdgeCompileConfig(_check_ir_validity=False)
        program = _lower(Elu(), (torch.arange(-2, 3),), compile_config=config)
        self.assertEqual(_cpu_ops(program), {"aten.elu.out"})


class MoeDispatch(nn.Module):
    """The static dispatch of a mixture-of-experts block.

    Routing weights come from gather, an int64 histogram counts tokens per
    expert, tokens are scattered into expert slots, and index_add_ (which
    becomes index_put with accumulate) brings the results back.
    """

    def __init__(self, experts=4, hidden=8, top_k=2):
        super().__init__()
        self.top_k = top_k
        self.router = nn.Linear(hidden, experts, bias=False)
        self.weight = nn.Parameter(torch.randn(experts, hidden, hidden))

    def forward(self, x):
        tokens, hidden = x.shape
        experts = self.weight.shape[0]
        scores = self.router(x).softmax(-1)
        _, selected = torch.topk(scores, self.top_k, dim=-1)
        weights = scores.gather(1, selected)
        expert = selected.reshape(-1)
        order = torch.argsort(expert)
        token = torch.arange(tokens).repeat_interleave(self.top_k)[order]
        expert = expert[order]
        counts = torch.zeros(experts, dtype=torch.long).scatter_add(
            0, expert, torch.ones_like(expert)
        )
        slot = torch.arange(tokens * self.top_k) - (counts.cumsum(0) - counts)[expert]
        slots = torch.zeros(experts, tokens, hidden)
        slots[expert, slot] = x[token]
        y = torch.bmm(slots, self.weight)[expert, slot]
        out = torch.zeros(tokens, hidden)
        out.index_add_(0, token, weights.reshape(-1, 1)[order] * y)
        return x + out


class TestMLXPartitionerIndexPutAndGather(unittest.TestCase):
    def test_moe_dispatch_is_lowered(self):
        model, inputs = MoeDispatch().eval(), (torch.randn(6, 8),)
        program = _lower(model, inputs)
        # Only the int64 histogram stays on the CPU, between two delegates.
        self.assertEqual(_cpu_ops(program), {"aten.scatter_add.out"})
        self.assertEqual(_delegate_count(program), 2)
        method = Runtime.get().load_program(program.buffer).load_method("forward")
        err = (method.execute(list(inputs))[0] - model(*inputs)).abs().max()
        self.assertLess(err.item(), 1e-5)

    def test_cache_write_into_a_buffer(self):
        class Cache(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("k", torch.zeros(2, 8, 4))

            def forward(self, pos, v):
                self.k[:, pos] = v
                return self.k * 1

        program = _lower(Cache().eval(), (torch.tensor([0]), torch.randn(2, 1, 4)))
        self.assertEqual(_cpu_ops(program), set())
        method = Runtime.get().load_program(program.buffer).load_method("forward")
        reference = Cache()
        # Each call must see the writes of the calls before it.
        for pos in (0, 3, 5):
            inputs = (torch.tensor([pos]), torch.randn(2, 1, 4))
            out = method.execute(list(inputs))[0]
            self.assertTrue(torch.equal(out, reference(*inputs)))
        # Eager raises on a position outside the cache; the delegate clamps it
        # to the nearest end, so the write stays inside the buffer.
        for pos, clamped in ((8, 7), (-9, 0)):
            v = torch.randn(2, 1, 4)
            out = method.execute([torch.tensor([pos]), v])[0]
            self.assertTrue(torch.equal(out, reference(torch.tensor([clamped]), v)))

    def test_gather_clamps_out_of_range_indices(self):
        class Gather(nn.Module):
            def forward(self, x, index):
                return torch.gather(x, 1, index)

        x = torch.arange(12.0).reshape(3, 4)
        program = _lower(Gather(), (x, torch.zeros(3, 2, dtype=torch.long)))
        method = Runtime.get().load_program(program.buffer).load_method("forward")
        # Eager raises on 9, -1 and -7. The delegate counts -1 from the end and
        # clamps 9 and -7 to the nearest end instead of reading outside x.
        out = method.execute([x, torch.tensor([[9, -1], [-7, 1], [3, 2]])])[0]
        clamped = torch.tensor([[3, 3], [0, 1], [3, 2]])
        self.assertTrue(torch.equal(out, torch.gather(x, 1, clamped)))

    def test_index_add_clamps_out_of_range_indices(self):
        class IndexAdd(nn.Module):
            def forward(self, x, index, values):
                return x.index_add(0, index, values)

        x, values = torch.randn(8, 4), torch.randn(3, 4)
        program = _lower(IndexAdd(), (x, torch.tensor([0, 1, 2]), values))
        self.assertEqual(_cpu_ops(program), set())
        method = Runtime.get().load_program(program.buffer).load_method("forward")
        # Eager raises on 9, -1 and -9. The delegate counts -1 from the end,
        # clamps 9 and -9 to the nearest end, and adds both rows aimed at row 7.
        out = method.execute([x, torch.tensor([9, -1, -9]), values])[0]
        expected = IndexAdd()(x, torch.tensor([7, 7, 0]), values)
        self.assertTrue(torch.allclose(out, expected))

    def test_index_clamps_out_of_range_indices(self):
        class Index(nn.Module):
            def forward(self, x, rows, cols, y):
                return (
                    x[rows],
                    torch.index_select(x, 0, rows),
                    torch.index_select(x, 1, cols),
                    x[rows, cols],
                    torch.nn.functional.embedding(rows, x),
                    # Indexed axes 1 and 2 catch a clamp to the wrong axis.
                    y[:, rows, cols],
                )

        x, y = torch.arange(32.0).reshape(8, 4), torch.arange(64.0).reshape(2, 8, 4)
        program = _lower(Index(), (x, torch.arange(4), torch.arange(4), y))
        self.assertEqual(_cpu_ops(program), set())
        method = Runtime.get().load_program(program.buffer).load_method("forward")
        # Eager raises on 8, 2**32, -9, 9 and -(2**32) - 1, and index_select and
        # embedding also on -1. The delegate counts -1 from the end and clamps
        # the others to the nearest end instead of reading outside x. An index
        # cut to 32 bits would pick the wrong end for 2**32 and -(2**32) - 1.
        rows = torch.tensor([8, 2**32, -9, -1])
        cols = torch.tensor([9, -(2**32) - 1, 2, -1])
        out = method.execute([x, rows, cols, y])
        expected = Index()(x, torch.tensor([7, 7, 0, 7]), torch.tensor([3, 0, 2, 3]), y)
        self.assertEqual(len(out), len(expected))
        for got, want in zip(out, expected):
            self.assertTrue(torch.equal(got, want))

    def test_scatter_add_clamps_out_of_range_indices(self):
        class ScatterAdd(nn.Module):
            def forward(self, x, rows, cols, src):
                return (
                    x.scatter_add(0, rows, src[:4]),
                    x.scatter_add(-1, cols, src[:, :2]),
                )

        x, src = torch.zeros(8, 4), torch.ones(8, 4)
        rows = torch.zeros(4, 4, dtype=torch.long)
        cols = torch.zeros(8, 2, dtype=torch.long)
        program = _lower(ScatterAdd(), (x, rows, cols, src))
        self.assertEqual(_cpu_ops(program), set())
        method = Runtime.get().load_program(program.buffer).load_method("forward")
        # Eager raises on 8, 2**32, -9, 5, -(2**32) - 1 and -1. The delegate
        # counts -1 from the end and clamps the others to the nearest end
        # instead of writing outside x.
        rows = torch.tensor([[8], [2**32], [-9], [-1]]).repeat(1, 4)
        cols = torch.tensor([[5, -1], [-(2**32) - 1, 1]]).repeat(4, 1)
        out = method.execute([x, rows, cols, src])
        expected = ScatterAdd()(
            x,
            torch.tensor([[7], [7], [0], [7]]).repeat(1, 4),
            torch.tensor([[3, 3], [0, 1]]).repeat(4, 1),
            src,
        )
        self.assertEqual(len(out), len(expected))
        for got, want in zip(out, expected):
            self.assertTrue(torch.equal(got, want))

    def test_empty_axis(self):
        class IndexPut(nn.Module):
            def forward(self, x, index, values):
                return torch.ops.aten.index_put.default(x, [index], values)

        class Gather(nn.Module):
            def forward(self, x, index):
                return torch.gather(x, 1, index)

        class ScatterAdd(nn.Module):
            def forward(self, x, index, src):
                return x.scatter_add(0, index, src)

        class Take(nn.Module):
            def __init__(self, take):
                super().__init__()
                self.take = take

            def forward(self, x, index):
                return self.take(x, index)

        takes = (
            lambda x, index: torch.index_select(x, 0, index),
            lambda x, index: x[index],
            lambda x, index: torch.nn.functional.embedding(index, x),
        )

        class Index(nn.Module):
            def forward(self, x, rows, cols):
                return x[rows, cols]

        def run(model, *inputs):
            program = _lower(model, inputs)
            self.assertEqual(_cpu_ops(program), set())
            method = Runtime.get().load_program(program.buffer).load_method("forward")
            return method.execute(list(inputs))[0]

        # Writing or reading nothing on an empty axis works, as in eager.
        empty, no_index = torch.zeros(0, 4), torch.zeros(0, dtype=torch.long)
        out = run(IndexPut(), empty, no_index, empty)
        self.assertTrue(torch.equal(out, empty))
        out = run(Gather(), torch.zeros(3, 0), torch.zeros(3, 0, dtype=torch.long))
        self.assertTrue(torch.equal(out, torch.zeros(3, 0)))
        out = run(Index(), empty, no_index, no_index.clone())
        self.assertTrue(torch.equal(out, torch.zeros(0)))
        out = run(Index(), empty, torch.tensor([0]), no_index)
        self.assertTrue(torch.equal(out, torch.zeros(0)))
        for take in takes:
            out = run(Take(take), empty, no_index)
            self.assertTrue(torch.equal(out, empty))
            # An empty dim that is not indexed gives an empty result, as in eager.
            out = run(Take(take), torch.zeros(2, 0), torch.tensor([1]))
            self.assertTrue(torch.equal(out, torch.zeros(1, 0)))
        # Eager raises on a non-empty write, but there is nowhere to write,
        # so the delegate returns the input.
        out = run(IndexPut(), empty, torch.tensor([0]), torch.ones(1, 4))
        self.assertTrue(torch.equal(out, empty))
        # MLX itself returns an empty x unchanged, before the clamp matters.
        index = torch.zeros(1, 4, dtype=torch.long)
        out = run(ScatterAdd(), empty, index, torch.ones(1, 4))
        self.assertTrue(torch.equal(out, empty))
        # Eager raises; with no element to clamp to, the delegate must too.
        with self.assertRaisesRegex(RuntimeError, "empty axis"):
            run(Gather(), torch.zeros(3, 0), torch.zeros(3, 2, dtype=torch.long))
        # MLX raises these. The clamp relies on that, as it gives -1 on an empty axis.
        for take in takes:
            with self.assertRaisesRegex(RuntimeError, "non-empty take"):
                run(Take(take), empty, torch.tensor([0]))
        with self.assertRaisesRegex(RuntimeError, "input is empty"):
            run(Index(), empty, torch.tensor([0]), torch.tensor([0]))
        # Eager returns an empty result, but the delegate refuses a slice of
        # size 0 on a dim that is not indexed.
        with self.assertRaisesRegex(RuntimeError, "gather: invalid dimension 0"):
            run(Index(), torch.zeros(2, 3, 0), torch.tensor([0]), torch.tensor([0]))

    def test_unsupported_forms_run_on_the_cpu(self):
        class IndexPut(nn.Module):
            def __init__(self, accumulate=False):
                super().__init__()
                self.accumulate = accumulate

            def forward(self, x, index, values):
                # Some work before the refused op, so the program has a delegate.
                x = x.logical_not() if x.dtype == torch.bool else x + 1
                return torch.ops.aten.index_put.default(
                    x, [index], values, self.accumulate
                )

        class Gather(nn.Module):
            def forward(self, x, index):
                return torch.gather(x + 1, 0, index)

        index = torch.tensor([4, 1, 4])
        cases = {
            "int64": (
                IndexPut(),
                (torch.zeros(6, dtype=torch.long), index[1:], torch.tensor([7, 9])),
                "on torch.int64 is not supported",
            ),
            "bool_accumulate": (
                IndexPut(True),
                (
                    torch.ones(6, dtype=torch.bool),
                    index,
                    torch.ones(3, dtype=torch.bool),
                ),
                "accumulate on bool",
            ),
            "bool_mask": (
                IndexPut(),
                (
                    torch.zeros(6),
                    torch.tensor([1, 0, 1, 0, 0, 1]) == 1,
                    torch.tensor(2.0),
                ),
                "only int32 and int64 index tensors",
            ),
            # PyTorch lets a 0-d index gather from a 1-d input.
            "gather_0d_index": (
                Gather(),
                (torch.arange(5.0), torch.tensor(2)),
                "index of rank 0",
            ),
        }
        refused_ops = (torch.ops.aten.index_put.default, torch.ops.aten.gather.default)
        for name, (model, inputs, reason) in cases.items():
            with self.subTest(name):
                # Refused on purpose, not by a handler that crashed.
                builder = MLXProgramBuilder(get_fake_program(export(model, inputs)))
                builder.check_support_only()
                [info] = [
                    info
                    for node, info in builder.node_info.items()
                    if node.target in refused_ops
                ]
                self.assertFalse(info.supported)
                self.assertIn(reason, info.unsupported_reason)

                program = _lower(model, inputs)
                self.assertEqual(_delegate_count(program), 1)
                op = "gather" if isinstance(model, Gather) else "index_put"
                self.assertEqual(_cpu_ops(program), {f"aten.{op}.out"})
                method = (
                    Runtime.get().load_program(program.buffer).load_method("forward")
                )
                # Exact, and bool outputs cannot be subtracted.
                self.assertTrue(
                    torch.equal(method.execute(list(inputs))[0], model(*inputs))
                )


class Sdpa(nn.Module):
    def __init__(self, is_causal: bool = False):
        super().__init__()
        self.is_causal = is_causal

    def forward(self, q, k, v):
        return torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=self.is_causal
        )


class GroupedSdpa(nn.Module):
    """Grouped key/value attention, where the repeat is unwrapped before the kernel."""

    def __init__(self, dim: int, is_causal: bool = False):
        super().__init__()
        self.dim = dim
        self.is_causal = is_causal

    def forward(self, q, k, v):
        k = k.repeat_interleave(2, dim=self.dim)
        v = v.repeat_interleave(2, dim=self.dim)
        return torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=self.is_causal
        )


class TestMLXPartitionerSdpaShapes(unittest.TestCase):
    """The fused kernel takes rank 4, so other ranks are adapted or left alone."""

    def test_normalization_runs_before_preservation_check(self):
        observed_ranks = []

        class RankCheckingPartitioner(MLXPartitioner):
            def ops_to_not_decompose(self, ep):
                for node in ep.graph.nodes:
                    if (
                        node.op == "call_function"
                        and node.target
                        == torch.ops.aten.scaled_dot_product_attention.default
                    ):
                        observed_ranks.append(
                            tuple(arg.meta["val"].dim() for arg in node.args[:3])
                        )
                return super().ops_to_not_decompose(ep)

        for shape in ((16, 64), (2, 16, 64), (1, 2, 16, 64)):
            with self.subTest(rank=len(shape)):
                observed_ranks.clear()
                inputs = tuple(torch.randn(shape) for _ in range(3))
                program = to_edge_transform_and_lower(
                    export(Sdpa(), inputs, strict=False),
                    partitioner=[RankCheckingPartitioner()],
                )
                self.assertTrue(observed_ranks)
                self.assertTrue(all(ranks == (4, 4, 4) for ranks in observed_ranks))
                self.assertEqual(_delegate_count(program), 1)

    def test_handler_requires_normalized_rank4_inputs(self):
        for shape in ((16, 64), (2, 16, 64), (1, 2, 16, 64)):
            with self.subTest(rank=len(shape)):
                ep = export(Sdpa(), tuple(torch.randn(shape) for _ in range(3)))
                sdpa = next(
                    node
                    for node in ep.graph.nodes
                    if node.target
                    == torch.ops.aten.scaled_dot_product_attention.default
                )
                builder = MLXProgramBuilder(ep)
                builder.check_support_only()
                info = builder.node_info[sdpa]
                self.assertEqual(info.supported, len(shape) == 4)
                if len(shape) < 4:
                    self.assertIn("rank-4", info.unsupported_reason)

    def test_handler_keyword_options(self):
        inputs = tuple(torch.randn(1, 2, 3, 8) for _ in range(3))
        for scale in (None, 0.0, 0.25):
            with self.subTest(scale=scale):
                ep = export(Sdpa(), inputs)
                sdpa = next(
                    node
                    for node in ep.graph.nodes
                    if node.target
                    == torch.ops.aten.scaled_dot_product_attention.default
                )
                sdpa.kwargs = {
                    "query": sdpa.args[0],
                    "key": sdpa.args[1],
                    "value": sdpa.args[2],
                    "dropout_p": 0.0,
                    "is_causal": False,
                    "scale": scale,
                    "enable_gqa": False,
                }
                sdpa.args = ()
                ep.graph_module.recompile()
                built = MLXProgramBuilder(ep).build()
                instructions = [
                    instr.op
                    for chain in built.instruction_chains
                    for instr in chain.instructions
                    if type(instr.op).__name__ == "SdpaNode"
                ]
                self.assertEqual(len(instructions), 1)
                self.assertEqual(
                    instructions[0].scale, 8**-0.5 if scale is None else scale
                )

    def test_rank4_is_unchanged(self):
        counts, _, err = _run(
            Sdpa(), tuple(torch.randn(2, 4, 16, 64) for _ in range(3))
        )
        self.assertEqual(counts.get("SdpaNode", 0), 1)
        self.assertEqual(counts.get("ExpandDimsNode", 0), 0)
        self.assertEqual(counts.get("SqueezeNode", 0), 0)
        self.assertLess(err, 1e-4)

    def test_rank3_is_lifted_once(self):
        counts, _, err = _run(Sdpa(), tuple(torch.randn(2, 16, 64) for _ in range(3)))
        self.assertEqual(counts.get("SdpaNode", 0), 1)
        self.assertEqual(counts.get("ExpandDimsNode", 0), 3)
        self.assertEqual(counts.get("SqueezeNode", 0), 1)
        self.assertLess(err, 1e-4)

    def test_rank2_is_lifted_twice(self):
        counts, _, err = _run(Sdpa(), tuple(torch.randn(16, 64) for _ in range(3)))
        self.assertEqual(counts.get("SdpaNode", 0), 1)
        self.assertEqual(counts.get("ExpandDimsNode", 0), 6)
        self.assertEqual(counts.get("SqueezeNode", 0), 1)
        self.assertLess(err, 1e-4)

    def test_rank5_is_decomposed_on_this_backend(self):
        # Folding the leading dimensions pairs the wrong operands once one of them
        # broadcasts a batch, so this decomposes rather than fusing.
        counts, delegates, err = _run(
            Sdpa(), tuple(torch.randn(2, 2, 4, 16, 64) for _ in range(3))
        )
        self.assertEqual(counts.get("SdpaNode", 0), 0)
        self.assertGreater(delegates, 0)
        self.assertLess(err, 1e-4)

    def test_unequal_batch_is_decomposed_on_this_backend(self):
        counts, delegates, err = _run(
            Sdpa(),
            (
                torch.randn(2, 4, 16, 64),
                torch.randn(1, 4, 16, 64),
                torch.randn(1, 4, 16, 64),
            ),
        )
        self.assertEqual(counts.get("SdpaNode", 0), 0)
        self.assertGreater(delegates, 0)
        self.assertLess(err, 1e-4)

    def test_zero_head_count_declines_instead_of_raising(self):
        # The head multiple test would divide by zero here, and raising from the
        # matcher aborts the whole export rather than declining this one node. Only
        # lowering is checked: a zero-size operand is not executable either way.
        program = _lower(
            Sdpa(),
            (
                torch.randn(1, 4, 8, 16),
                torch.randn(1, 0, 8, 16),
                torch.randn(1, 0, 8, 16),
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pte"
            path.write_bytes(program.buffer)
            self.assertEqual(get_mlx_node_counts(path).get("SdpaNode", 0), 0)


class TestMLXPartitionerSharedConstants(unittest.TestCase):
    def test_weight_used_twice_in_one_delegate_and_once_in_another(self):
        class SharedLinear(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(4, 4)

            def forward(self, x):
                y = self.linear(x) + self.linear(x * 2)
                # The MLX delegate has no float64, so the round trip runs on the
                # CPU and the last use lands in a second delegate. These tests
                # run no pass that folds the round trip away.
                return self.linear(y.double().float())

        _, delegates, err = _run(SharedLinear().eval(), (torch.randn(2, 4),))
        self.assertGreater(delegates, 1)
        self.assertLess(err, 1e-5)

    def test_second_placeholder_for_one_constant_raises(self):
        class TwoReads(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("c", torch.randn(4))

            def forward(self, x):
                return x + self.c, x * self.c

        ep = export(TwoReads(), (torch.randn(4),), strict=False)
        original = next(n for n in ep.graph.nodes if n.name == "b_c")
        with ep.graph.inserting_after(original):
            second = ep.graph.placeholder("b_c_second")
        second.meta = dict(original.meta)
        mul = next(n for n in ep.graph.nodes if n.target == torch.ops.aten.mul.Tensor)
        mul.replace_input_with(original, second)
        ep.graph_signature.input_specs.insert(
            1, InputSpec(InputKind.BUFFER, TensorArgument("b_c_second"), "c", True)
        )

        for check_only in (True, False):
            with self.subTest(check_only=check_only):
                builder = MLXProgramBuilder(ep)
                with self.assertRaisesRegex(ValueError, "more than one placeholder"):
                    if check_only:
                        builder.check_support_only()
                    else:
                        builder.build()

    def test_delegates_share_the_bytes_of_a_shared_weight(self):
        class SharedLinear(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(4, 4)

            def forward(self, x):
                # The MLX delegate has no float64, so the round trip runs on the
                # CPU and the second use lands in another delegate. These tests
                # run no pass that folds the round trip away.
                return self.linear(self.linear(x).double().float())

        model = SharedLinear().eval()
        weight = model.linear.weight.detach().clone()
        program = to_edge_transform_and_lower(
            export(model, (torch.randn(2, 4),), strict=False),
            partitioner=[MLXPartitioner()],
        ).exported_program()
        delegates = [
            module
            for module in program.graph_module.children()
            if isinstance(module, LoweredBackendModule)
        ]

        self.assertEqual(len(delegates), 2)
        first, second = (
            {id(buffer) for buffer in delegate.named_data_store_output.buffers}
            for delegate in delegates
        )
        self.assertEqual(len(first), 2)
        self.assertEqual(first, second)
        self.assertTrue(torch.equal(model.linear.weight, weight))


class TestMLXPartitionerGroupedKeys(unittest.TestCase):
    """Repeated KV heads are fused only when the caller enables the shared passes."""

    def test_rank4_head_repeat_fusion_is_opt_in(self):
        for use_default_passes in (False, True):
            with self.subTest(use_default_passes=use_default_passes):
                counts, _, err = _run(
                    GroupedSdpa(dim=1),
                    (
                        torch.randn(2, 4, 16, 64),
                        torch.randn(2, 2, 16, 64),
                        torch.randn(2, 2, 16, 64),
                    ),
                    transform_passes=(
                        get_default_passes() if use_default_passes else None
                    ),
                )
                self.assertEqual(counts.get("SdpaNode", 0), 1)
                self.assertEqual(
                    counts.get("RepeatNode", 0), 0 if use_default_passes else 2
                )
                self.assertLess(err, 1e-4)

    def test_rank3_sequence_repeat_is_kept(self):
        # At rank 3 dim 1 is the key sequence, so absorbing the repeat would drop
        # half the keys. Without a mask that still sums correctly, which is what
        # makes it easy to miss; with a causal mask it is wrong by whole units.
        counts, _, err = _run(
            GroupedSdpa(dim=1, is_causal=True),
            (torch.randn(2, 16, 64), torch.randn(2, 8, 64), torch.randn(2, 8, 64)),
            transform_passes=get_default_passes(),
        )
        self.assertEqual(counts.get("RepeatNode", 0), 2)
        self.assertLess(err, 1e-4)


class TestMLXPartitionerSdpaCausal(unittest.TestCase):
    """MLX anchors a causal mask at the bottom right and torch at the top left."""

    def test_equal_lengths_stay_fused(self):
        counts, _, err = _run(
            Sdpa(is_causal=True), tuple(torch.randn(1, 4, 16, 64) for _ in range(3))
        )
        self.assertEqual(counts.get("SdpaNode", 0), 1)
        self.assertLess(err, 1e-4)

    def test_rank3_equal_lengths_are_lifted(self):
        counts, _, err = _run(
            Sdpa(is_causal=True), tuple(torch.randn(2, 16, 64) for _ in range(3))
        )
        self.assertEqual(counts.get("SdpaNode", 0), 1)
        self.assertEqual(counts.get("ExpandDimsNode", 0), 3)
        self.assertLess(err, 1e-4)

    def test_rank3_unequal_lengths_use_causal_correction(self):
        counts, delegates, err = _run(
            Sdpa(is_causal=True),
            (torch.randn(2, 6, 64), torch.randn(2, 16, 64), torch.randn(2, 16, 64)),
        )
        self.assertEqual(counts.get("SdpaNode", 0), 1)
        self.assertEqual(counts.get("SliceNode", 0), 2)
        self.assertGreater(delegates, 0)
        self.assertLess(err, 1e-4)

    def test_rank2_unequal_lengths_use_causal_correction(self):
        counts, _, err = _run(
            Sdpa(is_causal=True),
            (torch.randn(6, 64), torch.randn(16, 64), torch.randn(16, 64)),
        )
        self.assertEqual(counts.get("SdpaNode", 0), 1)
        self.assertEqual(counts.get("SliceNode", 0), 2)
        self.assertLess(err, 1e-4)


class TestMLXPartitionerConstantBase(unittest.TestCase):
    def test_slice_scatter_into_a_buffer(self):
        class ScatterIntoBuffer(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("base", torch.zeros(4, 8))

            def forward(self, x):
                return torch.slice_scatter(self.base, x, 1, 0, 2) * 2

        counts, _, err = _run(ScatterIntoBuffer().eval(), (torch.randn(4, 2),))
        self.assertEqual(counts.get("SliceUpdateNode", 0), 1)
        self.assertLess(err, 1e-6)


class TestMLXPartitionerBoolIndex(unittest.TestCase):
    """The MLX runtime gathers only with integer indices."""

    class ConstantMask(nn.Module):
        def __init__(self, mask, persistent=None, axis=0, scale=True):
            super().__init__()
            if persistent is None:
                self.mask = mask
            else:
                self.register_buffer("mask", mask, persistent=persistent)
            self.axis = axis
            self.scale = scale

        def forward(self, x):
            y = (x + 1)[(slice(None),) * self.axis + (self.mask,)]
            if self.axis:
                # The leading dim's stride depends on how many elements the
                # mask selects, which exir spec propagation rejects, so keep it
                # in the delegate.
                y = y.sum(self.axis)
            return y * 2 if self.scale else y

    def test_constant_mask_becomes_positions(self):
        mask = torch.tensor([1, 0, 1, 1, 0, 1, 0, 1]) == 1
        cases = {
            "1d": (self.ConstantMask(mask), (8, 16)),
            "2d": (self.ConstantMask(mask.reshape(1, 8)), (1, 8, 16)),
            "3d": (self.ConstantMask(mask.reshape(2, 2, 2)), (2, 2, 2, 5)),
            "buffer": (self.ConstantMask(mask, persistent=False), (8, 16)),
            "axis_1": (self.ConstantMask(mask.reshape(2, 4), axis=1), (3, 2, 4, 5)),
        }
        for name, (model, shape) in cases.items():
            with self.subTest(name):
                _, delegates, err = _run(model.eval(), (torch.randn(shape),))
                self.assertEqual(delegates, 1)
                self.assertLess(err, 1e-5)

    def test_other_bool_indices_run_on_the_cpu(self):
        class ComputedMask(nn.Module):
            def __init__(self):
                super().__init__()
                self.ids = torch.tensor([[1, 7, 7, 2, 7, 3, 7, 4]])

            def forward(self, x):
                return (x + 1)[self.ids == 7] * 2

        class MaskInput(nn.Module):
            def forward(self, x, mask):
                return (x + 1)[mask] * 2

        class MaskWithIndex(nn.Module):
            def __init__(self, mask):
                super().__init__()
                self.mask = mask

            def forward(self, x, i):
                return (x + 1)[self.mask, i] * 2

        class MaskThenUpdate(nn.Module):
            def __init__(self, mask):
                super().__init__()
                self.register_buffer("mask", mask, persistent=False)

            def forward(self, x):
                y = (x + 1)[self.mask] * 2
                self.mask.copy_(x[:, :, 0] > 0)
                return y

        mask = torch.tensor([[1, 0, 1, 1, 0, 1, 0, 1]]) == 1
        x = torch.randn(1, 8, 16)
        # An all-false mask gives an empty result, so it is the graph output
        # here: an MLX op after it would have to write an empty output too.
        all_false = self.ConstantMask(torch.zeros(1, 8, dtype=torch.bool), scale=False)
        cases = {
            "computed_mask": (ComputedMask(), (x,), 2),
            "mask_input": (MaskInput(), (x, mask), 2),
            "mask_with_index": (MaskWithIndex(mask), (x, torch.tensor([3])), 2),
            "persistent_buffer": (self.ConstantMask(mask, persistent=True), (x,), 2),
            "all_false": (all_false, (x,), 1),
        }
        for name, (model, inputs, expected) in cases.items():
            with self.subTest(name):
                _, delegates, err = _run(model.eval(), inputs)
                self.assertEqual(delegates, expected)
                self.assertLess(err, 1e-6)

        with self.subTest("mutated_buffer"):
            # Not run: the eager reference call would overwrite the mask first.
            program = _lower(MaskThenUpdate(mask).eval(), (x,))
            self.assertEqual(_delegate_count(program), 2)

    def test_handler_refuses_masks_it_cannot_lower(self):
        mask = torch.tensor([1, 0, 1, 1, 0, 1, 0, 1]) == 1
        cases = {
            # A persistent buffer has no values in the fake copy, so the handler
            # must refuse it rather than fail reading it.
            "persistent_buffer": (
                self.ConstantMask(mask, persistent=True),
                "only a constant boolean mask",
            ),
            "all_false": (
                self.ConstantMask(torch.zeros(8, dtype=torch.bool)),
                "all-false",
            ),
        }
        for name, (model, reason) in cases.items():
            with self.subTest(name):
                # The same fake copy of the program that to_backend gives the
                # partitioner.
                ep = get_fake_program(export(model.eval(), (torch.randn(8, 16),)))
                index = next(
                    n for n in ep.graph.nodes if n.target == torch.ops.aten.index.Tensor
                )
                builder = MLXProgramBuilder(ep)
                builder.check_support_only()
                info = builder.node_info[index]
                self.assertFalse(info.supported)
                self.assertIn(reason, info.unsupported_reason)


class TestMLXPartitionerMixedSupport(unittest.TestCase):
    """An operator is preserved from decomposition per operator, not per call."""

    def test_supported_and_unsupported_calls_in_one_graph(self):
        class Mixed(nn.Module):
            def forward(self, a, b):
                x = torch.nn.functional.scaled_dot_product_attention(a, a, a)
                y = torch.nn.functional.scaled_dot_product_attention(b, b, b)
                return x.sum() + y.sum()

        # Without giving the whole operator back, the rank-5 call would be neither
        # lowered nor decomposed and this would raise a missing out variant.
        counts, delegates, err = _run(
            Mixed().eval(),
            (torch.randn(1, 4, 16, 64), torch.randn(2, 2, 4, 16, 64)),
        )
        # The cost of the coarse choice: the supported call is unfused as well.
        self.assertEqual(counts.get("SdpaNode", 0), 0)
        self.assertGreater(delegates, 0)
        self.assertLess(err, 1e-3)

    def test_mixed_support_outside_attention(self):
        class TwoRolls(nn.Module):
            def forward(self, x):
                return torch.roll(x, 1, dims=0).sum() + torch.roll(x, 1).sum()

        _, delegates, err = _run(TwoRolls().eval(), (torch.randn(4, 8),))
        self.assertGreater(delegates, 0)
        self.assertLess(err, 1e-4)


class TestMLXPartitionerFunctionalIndexCopy(unittest.TestCase):
    """index_copy that returns a new tensor rather than updating one."""

    class ConstantDestination(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("table", torch.randn(16, 8))

        def forward(self, indices, update):
            return self.table.index_copy(0, indices, update)

    class StridedIndices(nn.Module):
        def forward(self, data, indices, update):
            return data.index_copy(0, indices[::2], update)

    def test_constant_destination(self):
        # The destination is a constant the delegate must read, not write.
        counts, delegates, err = _run(
            self.ConstantDestination().eval(),
            (torch.tensor([1, 5]), torch.randn(2, 8)),
        )
        self.assertEqual(delegates, 1)
        self.assertEqual(counts.get("IndexCopyNode", 0), 1)
        self.assertEqual(err, 0)

    def test_scalar_source_stays_off_the_delegate(self):
        # ATen copies a 0-d source into a 1-D destination; the delegate only
        # takes a source of the destination's rank.
        class ScalarSource(nn.Module):
            def forward(self, data, indices, update):
                return data.index_copy(0, indices, update)

        counts, _, err = _run(
            ScalarSource().eval(),
            (torch.zeros(4), torch.tensor([2]), torch.tensor(5.0)),
        )
        self.assertEqual(counts.get("IndexCopyNode", 0), 0)
        self.assertEqual(err, 0)

    def test_strided_indices(self):
        # Indices sliced in the graph are a strided view the delegate must
        # read in order.
        counts, delegates, err = _run(
            self.StridedIndices().eval(),
            (torch.randn(16, 8), torch.tensor([1, 4, 9, 7]), torch.randn(2, 8)),
        )
        self.assertEqual(delegates, 1)
        self.assertEqual(counts.get("IndexCopyNode", 0), 1)
        self.assertEqual(err, 0)


class TestMLXPartitionerMutatedUserInput(unittest.TestCase):
    """index_copy_ into a user input: the delegate writes the input itself."""

    class IndexCopyInput(nn.Module):
        def __init__(self, axis):
            super().__init__()
            self.axis = axis

        def forward(self, data, indices, update):
            data.index_copy_(self.axis, indices, update)
            return data.sum(self.axis)

    def _assert_written_by_delegate(self, program, n_inputs=1):
        # No write-back copy_, and the method returns each mutated input as
        # its own value.
        graph = program.exported_program().graph
        self.assertFalse(
            any(n.target == torch.ops.aten.copy_.default for n in graph.nodes)
        )
        plan = program.executorch_program.execution_plan[0]
        self.assertEqual(plan.outputs[:n_inputs], plan.inputs[:n_inputs])

    def test_index_copy_into_input_lowers_and_executes(self):
        for axis, shape, update_shape in (
            (0, (16, 8), (4, 8)),
            (1, (8, 16), (8, 4)),
        ):
            with self.subTest(axis=axis):
                model = self.IndexCopyInput(axis).eval()
                inputs = (
                    torch.randn(shape),
                    torch.tensor([1, 5, 9, 12]),
                    torch.randn(update_shape),
                )
                expected = inputs[0].clone()
                with torch.no_grad():
                    expected_sum = model(expected, *inputs[1:])
                program = _lower(model, inputs)
                self._assert_written_by_delegate(program)
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "model.pte"
                    path.write_bytes(program.buffer)
                    counts = get_mlx_node_counts(path)
                    method = Runtime.get().load_program(path).load_method("forward")
                    data, summed = method.execute(list(inputs))
                self.assertEqual(_delegate_count(program), 1)
                self.assertEqual(counts.get("IndexCopyNode", 0), 1)
                self.assertTrue(torch.allclose(data, expected))
                self.assertTrue(torch.allclose(summed, expected_sum, atol=1e-5))

    def test_index_copy_into_input_across_calls(self):
        model = self.IndexCopyInput(0).eval()
        cache = torch.zeros(16, 8)
        program = _lower(model, (cache, torch.tensor([1]), torch.randn(1, 8)))
        self._assert_written_by_delegate(program)

        method = Runtime.get().load_program(program.buffer).load_method("forward")
        expected = cache.clone()
        for row in (3, 7, 11):
            indices, update = torch.tensor([row]), torch.randn(1, 8)
            expected.index_copy_(0, indices, update)
            cache, summed = method.execute([cache, indices, update])
            self.assertTrue(torch.equal(cache, expected))
            self.assertTrue(torch.allclose(summed, expected.sum(0), atol=1e-5))

    class IndexCopyInputOnly(nn.Module):
        def forward(self, cache, indices, update):
            cache.index_copy_(0, indices, update)
            return cache

    def test_delegate_whose_only_effect_is_the_input_write(self):
        # The method returns the input itself, so nothing reads the delegate's
        # outputs; dead code elimination must still keep it.
        model = self.IndexCopyInputOnly().eval()
        cache = torch.zeros(16, 8)
        program = _lower(model, (cache.clone(), torch.tensor([1]), torch.randn(1, 8)))
        self._assert_written_by_delegate(program)
        self.assertEqual(_delegate_count(program), 1)

        method = Runtime.get().load_program(program.buffer).load_method("forward")
        expected = cache.clone()
        for row in (3, 7):
            indices, update = torch.tensor([row]), torch.randn(1, 8)
            expected.index_copy_(0, indices, update)
            cache, _ = method.execute([cache, indices, update])
            self.assertTrue(torch.equal(cache, expected))

    def test_schema_version_marks_programs_that_write_inputs(self):
        # A runtime that predates mutated_inputs would skip the write-back, so
        # only a program that writes inputs requires schema version 2.
        class ReadOnly(nn.Module):
            def forward(self, data, indices, update):
                return data.index_copy(0, indices, update).sum(0)

        inputs = (torch.randn(16, 8), torch.tensor([1]), torch.randn(1, 8))
        for model, version in ((self.IndexCopyInput(0), "2"), (ReadOnly(), "1")):
            with self.subTest(model=type(model).__name__):
                program = _lower(model.eval(), tuple(t.clone() for t in inputs))
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "model.pte"
                    path.write_bytes(program.buffer)
                    self.assertEqual(
                        inspect_pte_file(path)["graph"]["version"], version
                    )
                    method = Runtime.get().load_program(path).load_method("forward")
                    method.execute([t.clone() for t in inputs])

    class ReadThenIndexCopy(nn.Module):
        def forward(self, data, indices, update):
            before = data.sum(0)
            data.index_copy_(0, indices, update)
            return before, data.sum(0)

    def test_read_before_index_copy(self):
        # A value read from the input before it is updated must be computed
        # from the old contents, not race the write into the input.
        model = self.ReadThenIndexCopy().eval()
        cache = torch.randn(16, 8)
        program = _lower(model, (cache, torch.tensor([1]), torch.randn(1, 8)))
        self._assert_written_by_delegate(program)

        method = Runtime.get().load_program(program.buffer).load_method("forward")
        expected = cache.clone()
        for row in (3, 7, 11):
            indices, update = torch.tensor([row]), torch.randn(1, 8)
            expected_before = expected.sum(0)
            expected.index_copy_(0, indices, update)
            cache, before, after = method.execute([cache, indices, update])
            self.assertTrue(torch.allclose(before, expected_before, atol=1e-5))
            self.assertTrue(torch.equal(cache, expected))
            self.assertTrue(torch.allclose(after, expected.sum(0), atol=1e-5))

    def test_unplanned_input_updated_in_callers_tensor(self):
        # An unplanned input is the caller's own tensor, so the update lands
        # there. A large cache is page-aligned, so MLX wraps it without a copy.
        model = self.IndexCopyInput(0).eval()
        cache = torch.zeros(1024, 1024)
        program = to_edge_transform_and_lower(
            export(
                model,
                (cache.clone(), torch.tensor([1]), torch.randn(1, 1024)),
                strict=False,
            ),
            partitioner=[MLXPartitioner()],
        ).to_executorch(
            ExecutorchBackendConfig(
                memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False),
            )
        )
        self._assert_written_by_delegate(program)
        method = Runtime.get().load_program(program.buffer).load_method("forward")
        expected = cache.clone()
        for row in (3, 700):
            indices, update = torch.tensor([row]), torch.randn(1, 1024)
            expected.index_copy_(0, indices, update)
            _, summed = method.execute([cache, indices, update])
            self.assertTrue(torch.equal(cache, expected))
            self.assertTrue(torch.allclose(summed, expected.sum(0), atol=1e-3))

    class TwoCaches(nn.Module):
        def forward(self, k_cache, v_cache, indices, k, v):
            k_cache.index_copy_(0, indices, k)
            v_cache.index_copy_(0, indices, v)
            return k_cache.sum(0) + v_cache.sum(0)

    def test_two_inputs_written_by_delegate(self):
        model = self.TwoCaches().eval()
        k_cache, v_cache = torch.zeros(16, 8), torch.zeros(16, 8)
        example = (
            k_cache,
            v_cache,
            torch.tensor([1]),
            torch.randn(1, 8),
            torch.randn(1, 8),
        )
        program = _lower(model, tuple(t.clone() for t in example))
        self._assert_written_by_delegate(program, n_inputs=2)

        method = Runtime.get().load_program(program.buffer).load_method("forward")
        expected_k, expected_v = k_cache.clone(), v_cache.clone()
        for row in (3, 7):
            indices, k, v = torch.tensor([row]), torch.randn(1, 8), torch.randn(1, 8)
            expected_k.index_copy_(0, indices, k)
            expected_v.index_copy_(0, indices, v)
            k_cache, v_cache, summed = method.execute([k_cache, v_cache, indices, k, v])
            self.assertTrue(torch.equal(k_cache, expected_k))
            self.assertTrue(torch.equal(v_cache, expected_v))
            expected = expected_k.sum(0) + expected_v.sum(0)
            self.assertTrue(torch.allclose(summed, expected, atol=1e-5))

    class SnapshotBeforeMutation(nn.Module):
        def forward(self, cache, indices, update):
            before = cache.clone()
            cache.index_copy_(0, indices, update)
            return before, cache

    class ViewOfSnapshotBeforeMutation(nn.Module):
        def forward(self, cache, indices, update):
            before = cache.clone()
            cache.index_copy_(0, indices, update)
            return before.view(2, 2), cache

    def test_snapshot_before_index_copy(self):
        # MLX can return the clone as the input's own memory, so it must be
        # read out before the update is written into that memory.
        for model in (
            self.SnapshotBeforeMutation().eval(),
            self.ViewOfSnapshotBeforeMutation().eval(),
        ):
            with self.subTest(model=type(model).__name__):
                cache = torch.tensor([1.0, 2.0, 3.0, 4.0])
                indices = torch.tensor([1, 3], dtype=torch.int64)
                update = torch.tensor([20.0, 40.0])
                program = _lower(model, (cache.clone(), indices, update))
                self._assert_written_by_delegate(program)

                method = (
                    Runtime.get().load_program(program.buffer).load_method("forward")
                )
                expected = cache.clone()
                for step in range(3):
                    update = torch.tensor([20.0, 40.0]) * (step + 1)
                    expected_before = expected.clone()
                    expected.index_copy_(0, indices, update)
                    cache, before, after = method.execute([cache, indices, update])
                    self.assertTrue(torch.equal(before.flatten(), expected_before))
                    self.assertTrue(torch.equal(cache, expected))
                    self.assertTrue(torch.equal(after, expected))

    def test_scalar_source_into_input(self):
        # The delegate's IndexCopyNode rejects a 0-d source; the update must
        # still reach the input, whichever path then lowers it.
        model = self.IndexCopyInput(0).eval()
        data = torch.zeros(4)
        program = _lower(model, (data.clone(), torch.tensor([2]), torch.tensor(5.0)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pte"
            path.write_bytes(program.buffer)
            self.assertEqual(get_mlx_node_counts(path).get("IndexCopyNode", 0), 0)
            method = Runtime.get().load_program(path).load_method("forward")
            expected = data.clone()
            for row, value in ((2, 5.0), (0, 7.0)):
                indices, update = torch.tensor([row]), torch.tensor(value)
                expected.index_copy_(0, indices, update)
                data, summed = method.execute([data, indices, update])
                self.assertTrue(torch.equal(data, expected))
                self.assertTrue(torch.equal(summed, expected.sum(0)))

    def test_index_copy_accepts_int32_indices(self):
        # Export accepts int32 indices for index_copy, so the delegate must too.
        # Eager ATen does not, so the reference uses int64 indices.
        model = self.IndexCopyInput(0).eval()
        data, update = torch.randn(16, 8), torch.randn(2, 8)
        indices = torch.tensor([2, 9], dtype=torch.int32)
        expected = data.clone().index_copy_(0, indices.long(), update)
        program = _lower(model, (data.clone(), indices, update))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pte"
            path.write_bytes(program.buffer)
            method = Runtime.get().load_program(path).load_method("forward")
            result, summed = method.execute([data.clone(), indices, update])
        self.assertTrue(torch.equal(result, expected))
        self.assertTrue(torch.allclose(summed, expected.sum(0), atol=1e-5))

    def test_index_copy_rejects_negative_index(self):
        # ATen raises on negative indices, so the delegate must not wrap them.
        model = self.IndexCopyInput(0).eval()
        inputs = (torch.randn(4, 8), torch.tensor([1]), torch.randn(1, 8))
        program = _lower(model, inputs)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pte"
            path.write_bytes(program.buffer)
            method = Runtime.get().load_program(path).load_method("forward")
            with self.assertRaises(RuntimeError):
                method.execute([inputs[0], torch.tensor([-1]), inputs[2]])


if __name__ == "__main__":
    unittest.main()
