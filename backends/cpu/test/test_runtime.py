# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import json
import os
import re
import tempfile
import unittest
from contextlib import contextmanager

import torch
from executorch.backends.cpu.partitioner import CPUPartitioner
from executorch.exir import to_edge_transform_and_lower
from executorch.exir.dialects.fused_quant import ops  # noqa: F401
from executorch.extension.pybindings.portable_lib import (
    _load_for_executorch_from_buffer,
)


def _run_capturing_stderr(fn):
    with tempfile.TemporaryFile() as capture:
        saved = os.dup(2)
        os.dup2(capture.fileno(), 2)
        try:
            result = fn()
        finally:
            os.dup2(saved, 2)
            os.close(saved)
        capture.seek(0)
        return result, capture.read().decode()


def _plan_report(log: str) -> dict:
    chunks = []
    for index, _, encoded in re.findall(r"CPU_PLAN_CHUNK (\d+) (\d+) ([0-9a-f]+)", log):
        if index == "0":
            chunks = []
        chunks.append(encoded)
    return json.loads(bytes.fromhex("".join(chunks)))


class CPURuntimeTest(unittest.TestCase):
    @contextmanager
    def _lower(self, model, inputs):
        edge = to_edge_transform_and_lower(
            torch.export.export(model, inputs), partitioner=[CPUPartitioner()]
        )
        program = edge.to_executorch()
        plan = program.executorch_program.execution_plan[0]
        self.assertEqual([delegate.id for delegate in plan.delegates], ["CpuBackend"])
        self.assertEqual(plan.operators, [])
        # The runtime borrows the serialized program buffer.
        yield _load_for_executorch_from_buffer(program.buffer)

    def test_embedding_bag_all_outputs(self):
        class EmbeddingBag(torch.nn.Module):
            def __init__(self, mode, weighted, last, padding):
                super().__init__()
                self.mode = mode
                self.weighted = weighted
                self.last = last
                self.padding = padding

            def forward(self, weight, indices, offsets, scales):
                return torch.ops.aten._embedding_bag.default(
                    weight,
                    indices,
                    offsets,
                    False,
                    self.mode,
                    False,
                    scales if self.weighted else None,
                    self.last,
                    self.padding,
                )

        weight = torch.arange(4 * 17, dtype=torch.float32).reshape(4, 17) - 20
        scales = torch.tensor([0.5, -1.0, 2.0, 3.0])
        i32, i64 = torch.int32, torch.int64
        cases = (
            # indices dtype, offsets dtype, mode, weighted, offsets, last, padding
            (i64, i64, 0, False, [0, 2, 2], False, -1),
            (i64, i64, 0, True, [0, 2, 2, 4], True, 1),
            (i64, i64, 0, False, [0, 2, 2, 3], True, -1),
            (i64, i64, 1, False, [0, 2, 2, 3], True, -1),
            (i64, i64, 1, False, [0, 2, 2], False, 1),
            (i64, i64, 2, False, [0, 2, 2, 4], True, 1),
            (i32, i64, 2, False, [0, 2, 2], False, -1),
            (i64, i32, 0, True, [0, 2, 2], False, -1),
            (i32, i32, 1, False, [0, 2, 2, 4], True, 1),
        )
        for case in cases:
            index_dtype, offset_dtype, mode, weighted, offsets, last, padding = case
            with self.subTest(case=case):
                model = EmbeddingBag(mode, weighted, last, padding)
                indices = torch.tensor([1, 2, 1, 3], dtype=index_dtype)
                offsets = torch.tensor(offsets, dtype=offset_dtype)
                inputs = (weight, indices, offsets, scales)
                with self._lower(model, inputs) as runtime:
                    for current in (indices, indices.flip(0)):
                        inputs = (weight, current, offsets, scales)
                        actual = runtime.forward(inputs)
                        for position, (output, expected) in enumerate(
                            zip(actual, model(*inputs), strict=True)
                        ):
                            # Export types the three index outputs like
                            # offsets; eager promotes them.
                            if position > 0:
                                self.assertEqual(output.dtype, offset_dtype)
                            torch.testing.assert_close(
                                output, expected, check_dtype=position == 0
                            )

    def test_integer_inputs_and_outputs_preserve_precision(self):
        class Add(torch.nn.Module):
            def forward(self, x, y):
                return x + y

        for dtype, values in (
            (torch.uint8, [0, 128, 250]),
            (torch.int8, [-100, 0, 100]),
            (torch.int16, [-30000, 0, 30000]),
            (torch.int32, [-(2**24 + 1), 0, 2**24 + 1]),
            (torch.int64, [-(2**40 + 3), 0, 2**40 + 3]),
        ):
            with self.subTest(dtype=dtype):
                model = Add()
                x = torch.tensor(values, dtype=dtype)
                y = torch.ones_like(x)
                with self._lower(model, (x, y)) as runtime:
                    for inputs in ((x, y), (y, x)):
                        actual = runtime.forward(inputs)[0]
                        torch.testing.assert_close(
                            actual, model(*inputs), rtol=0, atol=0
                        )

    def test_integer_indices_and_mixed_outputs(self):
        class Select(torch.nn.Module):
            def forward(self, x, indices):
                selected = torch.index_select(x, 1, indices)
                positive = selected > 0
                return (
                    torch.where(positive, selected, -selected),
                    selected.argmax(dim=1),
                    positive,
                )

        model = Select()
        x = torch.tensor([[-3.0, 5.0, 2.0], [7.0, -2.0, -4.0]])
        for dtype in (torch.int32, torch.int64):
            with self.subTest(dtype=dtype):
                indices = torch.tensor([2, 0], dtype=dtype)
                with self._lower(model, (x, indices)) as runtime:
                    for current in (indices, indices.flip(0)):
                        actual = runtime.forward((x, current))
                        for output, expected in zip(
                            actual, model(x, current), strict=True
                        ):
                            torch.testing.assert_close(output, expected, rtol=0, atol=0)

    def test_boolean_inputs_and_integer_constants(self):
        class MaskedAdd(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("offset", torch.tensor([2**40 + 3, -7]))

            def forward(self, x, mask):
                return torch.where(mask, x + self.offset, x), torch.logical_not(mask)

        model = MaskedAdd()
        x = torch.tensor([2**40 + 1, -(2**40 + 5)])
        mask = torch.tensor([True, False])
        with self._lower(model, (x, mask)) as runtime:
            for current in (mask, ~mask):
                actual = runtime.forward((x, current))
                for output, expected in zip(actual, model(x, current), strict=True):
                    torch.testing.assert_close(output, expected, rtol=0, atol=0)

    def test_fp64_constant_chain_stays_outside_delegate(self):
        class AddConstant(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "constant", torch.arange(6, dtype=torch.float64).reshape(2, 3)
                )

            def forward(self, x):
                return x + self.constant.sin().float()

        model = AddConstant()
        x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        edge = to_edge_transform_and_lower(
            torch.export.export(model, (x,)), partitioner=[CPUPartitioner()]
        )
        program = edge.to_executorch()
        plan = program.executorch_program.execution_plan[0]
        self.assertEqual([delegate.id for delegate in plan.delegates], ["CpuBackend"])
        runtime = _load_for_executorch_from_buffer(program.buffer)
        for current in (x, -x):
            torch.testing.assert_close(runtime.forward((current,))[0], model(current))

    def test_hard_activations_execute_with_folded_constants(self):
        x = torch.tensor([-4.0, -3.0, -1.0, 0.0, 1.0, 3.0, 4.0])
        for model in (torch.nn.Hardsigmoid(), torch.nn.Hardswish()):
            with self.subTest(activation=type(model).__name__):
                with self._lower(model, (x,)) as runtime:
                    torch.testing.assert_close(runtime.forward((x,))[0], model(x))

    def test_empty_tensors_execute(self):
        class Add(torch.nn.Module):
            def forward(self, x):
                return x + 1

        model = Add()
        x = torch.empty(2, 0, 3)
        with self._lower(model, (x,)) as runtime:
            actual = runtime.forward((x,))[0]
            torch.testing.assert_close(actual, model(x))

    def test_1d_linear_reference_fallback(self):
        class Linear(torch.nn.Module):
            def forward(self, *args):
                return torch.nn.functional.linear(*args)

        model = Linear()
        for inputs in (
            (torch.randn(4), torch.randn(3, 4), torch.randn(3)),
            (torch.randn(4), torch.randn(4)),
            (torch.randn(2, 4), torch.randn(4)),
            (torch.randn(4), torch.randn(4), torch.randn(())),
            (torch.randn(2, 3, 4), torch.randn(4), torch.randn(())),
        ):
            with self.subTest(shapes=[x.shape for x in inputs]):
                with self._lower(model, inputs) as runtime:
                    torch.testing.assert_close(
                        runtime.forward(inputs)[0], model(*inputs)
                    )

    def test_maxpool2d_reference_fallback(self):
        model = torch.nn.MaxPool2d(2)
        for x in (
            torch.arange(16, dtype=torch.int64).reshape(1, 1, 4, 4) + 2**40,
            torch.empty(0, 1, 4, 4),
            torch.randn(2, 4, 4),
        ):
            with self.subTest(dtype=x.dtype, shape=x.shape):
                with self._lower(model, (x,)) as runtime:
                    torch.testing.assert_close(
                        runtime.forward((x,))[0], model(x), rtol=0, atol=0
                    )

    def test_maxpool2d_consumed_indices(self):
        model = torch.nn.MaxPool2d(3, stride=2, padding=1, return_indices=True)
        x = torch.randn(1, 2, 8, 8)
        with self._lower(model, (x,)) as runtime:
            for actual, expected in zip(runtime.forward((x,)), model(x), strict=True):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_maxpool2d_dilated_padding(self):
        for shape, stride, dilation, ceil_mode in (
            ((1, 1, 1, 1), 1, 2, False),
            ((2, 3, 1, 4), 1, 2, False),
            ((2, 3, 4, 1), 1, 2, False),
            ((1, 2, 1, 1), 2, 3, True),
        ):
            with self.subTest(
                shape=shape, stride=stride, dilation=dilation, ceil_mode=ceil_mode
            ):
                model = torch.nn.MaxPool2d(
                    2, stride=stride, padding=1, dilation=dilation, ceil_mode=ceil_mode
                )
                x = torch.randn(shape)
                with self._lower(model, (x,)) as runtime:
                    torch.testing.assert_close(
                        runtime.forward((x,))[0], model(x), rtol=0, atol=0
                    )

    def test_neg_view_copy_routes_to_neg(self):
        class NegView(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten._neg_view_copy.default(x)

        model = NegView()
        x = torch.randn(2, 3)
        with self._lower(model, (x,)) as runtime:
            actual = runtime.forward((x,))[0]
            torch.testing.assert_close(actual, model(x))

    def test_neg_view_copy_empty_bool(self):
        class NegView(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten._neg_view_copy.default(x)

        model = NegView()
        x = torch.empty(0, dtype=torch.bool)
        expected = model(x)
        with self._lower(model, (x,)) as runtime:
            actual = runtime.forward((x,))[0]
            torch.testing.assert_close(actual, expected)

    def test_optional_integer_index_lists(self):
        class Index(torch.nn.Module):
            def __init__(self, accumulate):
                super().__init__()
                self.accumulate = accumulate

            def forward(self, x, indices, values):
                updated = torch.index_put(x, (indices,), values, self.accumulate)
                return updated, updated[indices], updated[:, indices]

        x = torch.arange(9, dtype=torch.float32).reshape(3, 3)
        indices = torch.tensor([0, 2])
        values = torch.tensor([[10.0, 20.0, 30.0], [-1.0, -2.0, -3.0]])
        inputs = (x, indices, values)
        for accumulate in (False, True):
            with self.subTest(accumulate=accumulate):
                model = Index(accumulate)
                with self._lower(model, inputs) as runtime:
                    actual = runtime.forward(inputs)
                    for output, expected in zip(actual, model(*inputs), strict=True):
                        torch.testing.assert_close(output, expected, rtol=0, atol=0)

    def test_batch_norm_fused_into_conv_and_linear(self):
        class ConvBnLinearBn(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(4, 4, 3, padding=1)
                self.bn1 = torch.nn.BatchNorm2d(4)
                self.linear = torch.nn.Linear(4, 8)
                self.bn2 = torch.nn.BatchNorm1d(8)

            def forward(self, x):
                y = self.bn1(self.conv(x))
                return self.bn2(self.linear(y.mean(dim=(2, 3))))

        torch.manual_seed(0)
        model = ConvBnLinearBn().eval()
        for bn in (model.bn1, model.bn2):
            bn.running_mean.uniform_(-1, 1)
            bn.running_var.uniform_(0.5, 2)
            bn.weight.data.uniform_(0.5, 2)
            bn.bias.data.uniform_(-1, 1)
        inputs = (torch.randn(2, 4, 8, 8),)
        with self._lower(model, inputs) as runtime:
            torch.testing.assert_close(
                runtime.forward(inputs)[0], model(*inputs), rtol=1e-5, atol=1e-5
            )

    def test_plan_report_counts_released_constants(self):
        class AddParameter(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.p = torch.nn.Parameter(torch.randn(16))

            def forward(self, x):
                return x + self.p

        cases = (
            (torch.nn.Linear(16, 8), (torch.randn(2, 16),), True),
            (torch.nn.Conv2d(3, 4, 3), (torch.randn(1, 3, 8, 8),), True),
            (torch.nn.Conv2d(3, 3, 3, groups=3), (torch.randn(1, 3, 8, 8),), True),
            (AddParameter(), (torch.randn(2, 16),), False),
        )
        for model, inputs, packed in cases:
            with self.subTest(model=type(model).__name__, packed=packed):
                model.eval()
                # Named constants carry a 64-byte readable tail.
                released = (
                    sum(t.numel() * t.element_size() + 64 for t in model.parameters())
                    if packed
                    else 0
                )

                def run(model=model, inputs=inputs):
                    with self._lower(model, inputs) as runtime:
                        return runtime.forward(inputs)[0]

                actual, log = _run_capturing_stderr(run)
                report = _plan_report(log)
                self.assertEqual(report["released_constant_bytes"], released)
                torch.testing.assert_close(actual, model(*inputs), rtol=1e-5, atol=1e-5)

    def test_plan_report_counts_released_weight_conversions(self):
        model = torch.nn.Conv2d(3, 4, 3).eval()
        inputs = (torch.randn(1, 3, 8, 8),)

        def run():
            with self._lower(model, inputs) as runtime:
                return runtime.forward(inputs)[0]

        actual, log = _run_capturing_stderr(run)
        report = _plan_report(log)
        # The 4x3x3x3 weight and its readable tail, converted to XNNPACK's layout.
        self.assertEqual(report["released_private_constant_bytes"], 432 + 64)
        self.assertEqual(report["private_constant_bytes"], 0)
        torch.testing.assert_close(actual, model(*inputs), rtol=1e-5, atol=1e-5)

    def test_plan_report_releases_only_constant_bmm_rhs(self):
        class BmmConstant(torch.nn.Module):
            def __init__(self, rhs):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(2, 3, 3))
                self.rhs = rhs

            def forward(self, x):
                return (
                    torch.bmm(x, self.weight) if self.rhs else torch.bmm(self.weight, x)
                )

        inputs = (torch.randn(2, 3, 3),)
        for rhs in (False, True):
            with self.subTest(rhs=rhs):
                model = BmmConstant(rhs).eval()

                def run(model=model):
                    with self._lower(model, inputs) as runtime:
                        return runtime.forward(inputs)[0]

                actual, log = _run_capturing_stderr(run)
                report = _plan_report(log)
                released = (
                    model.weight.numel() * model.weight.element_size() + 64
                    if rhs
                    else 0
                )
                self.assertEqual(report["released_constant_bytes"], released)
                torch.testing.assert_close(actual, model(*inputs), rtol=1e-5, atol=1e-5)

    def test_convolution_provider_selection_without_recipe(self):
        class ChannelsLast(torch.nn.Module):
            def __init__(self, conv):
                super().__init__()
                self.register_buffer(
                    "weight", conv.weight.detach().movedim(1, -1).contiguous()
                )
                self.bias = conv.bias
                self.attrs = (
                    conv.stride,
                    conv.padding,
                    conv.dilation,
                    conv.transposed,
                    conv.output_padding,
                    conv.groups,
                )

            def forward(self, x, weight=None):
                qparams = (None, None, torch.float32, 0, 0) * 4
                return torch.ops.fused_quant.convolution_channels_last.default(
                    x,
                    self.weight if weight is None else weight,
                    self.bias,
                    *qparams,
                    *self.attrs,
                )

        def check(model, inputs, provider):
            def run():
                with self._lower(model, inputs) as runtime:
                    for current in (inputs, tuple(-v for v in inputs)):
                        torch.testing.assert_close(
                            runtime.forward(current)[0], model(*current)
                        )

            _, log = _run_capturing_stderr(run)
            self.assertEqual(
                [r["provider"] for r in _plan_report(log)["regions"]], [provider]
            )

        x1 = torch.randn(2, 4, 17)
        grouped = torch.nn.Conv1d(4, 6, 3, stride=2, padding=2, dilation=2, groups=2)
        check(grouped, (x1,), "XNNPACK")
        for conv, shape, runtime_weight, provider in (
            (grouped, x1.shape, False, "XNNPACK"),
            (grouped, x1.shape, True, "Reference"),
            (
                torch.nn.Conv1d(4, 4, 3, groups=4, bias=False),
                x1.shape,
                False,
                "XNNPACK",
            ),
            (torch.nn.Conv1d(4, 8, 3, groups=4), x1.shape, False, "XNNPACK"),
            (
                torch.nn.Conv3d(4, 6, (2, 3, 1), groups=2),
                (1, 4, 5, 6, 7),
                False,
                "Reference",
            ),
            (
                torch.nn.ConvTranspose1d(4, 6, 3, stride=2, output_padding=1, groups=2),
                x1.shape,
                False,
                "Reference",
            ),
            (
                torch.nn.ConvTranspose2d(
                    4, 6, (2, 3), stride=2, output_padding=(1, 0), groups=2
                ),
                (2, 4, 5, 7),
                True,
                "Reference",
            ),
            (
                torch.nn.ConvTranspose3d(
                    4, 6, (2, 3, 1), stride=2, output_padding=(1, 0, 1), groups=2
                ),
                (1, 4, 5, 6, 7),
                False,
                "Reference",
            ),
        ):
            with self.subTest(conv=conv, runtime_weight=runtime_weight):
                model = ChannelsLast(conv)
                inputs = (torch.randn(shape).movedim(1, -1).contiguous(),)
                if runtime_weight:
                    inputs += (torch.randn_like(model.weight),)
                check(model, inputs, provider)
