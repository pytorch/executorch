# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import io
import logging
import os
import struct
import sys
import tempfile
import unittest

import torch
import torch.nn.functional as F

from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.exir import to_edge, to_edge_transform_and_lower
from executorch.export.utils import is_fbcode
from executorch.extension.pybindings.portable_lib import (
    _load_for_executorch_from_buffer,
)
from executorch.runtime import Runtime
from torch.export import export


def _saved_cache_entry_names(path):
    # Footer: [index_start:u64][entry_count:u32][magic:u32][version:u32]. Each
    # index entry: [name_len:u32][name][file_offset:u64][data_size:u64][seed:u32].
    if not os.path.exists(path) or os.path.getsize(path) < 20:
        return []
    with open(path, "rb") as f:
        data = f.read()
    index_start, count, magic, version = struct.unpack_from(
        "<QIII", data, len(data) - 20
    )
    if (magic, version) != (0x58505743, 4):
        raise ValueError(f"Not a version 4 cache file: {magic:#x}, {version}")
    names, cursor = [], index_start
    for _ in range(count):
        (length,) = struct.unpack_from("<I", data, cursor)
        names.append(data[cursor + 4 : cursor + 4 + length].decode())
        cursor += 4 + length + 20
    return names


def _bf16_gelu_linear():
    # XNNPACK has no bf16 GELU, so it runs the GELU in fp32. The Linear then
    # gets an fp32 input and packs an fp32 copy of its bf16 weight, on every
    # CPU, also on those with bf16 matrix multiply instructions.
    return (
        torch.nn.Sequential(torch.nn.GELU(), torch.nn.Linear(256, 256))
        .eval()
        .to(torch.bfloat16)
    )


def _ops_outside_delegates(program):
    return [
        node.target.__name__
        for node in program.exported_program().graph.nodes
        if node.op == "call_function" and hasattr(node.target, "__name__")
    ]


class TestXnnpackPartitioner(unittest.TestCase):
    """Test cases for XnnpackPartitioner functionality and deprecation warnings."""

    class SimpleModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(10, 5)

        def forward(self, x):
            return self.linear(x)

    def test_deprecation_warning_for_to_backend_workflow(self):
        """
        Test that the deprecated to_edge + to_backend workflow shows a deprecation warning.
        """
        model = self.SimpleModel()
        x = torch.randn(1, 10)

        exported_model = export(model, (x,))

        # Capture log output to check for deprecation warning
        log_capture_string = io.StringIO()
        ch = logging.StreamHandler(log_capture_string)
        ch.setLevel(logging.WARNING)

        logger = logging.getLogger(
            "executorch.backends.xnnpack.partition.xnnpack_partitioner"
        )
        logger.addHandler(ch)
        logger.setLevel(logging.WARNING)

        edge = to_edge(exported_model)
        partitioner = XnnpackPartitioner()

        edge.to_backend(partitioner)

        log_contents = log_capture_string.getvalue()
        self.assertIn("DEPRECATION WARNING", log_contents)
        self.assertIn("to_edge() + to_backend()", log_contents)
        self.assertIn("to_edge_transform_and_lower()", log_contents)

    def test_no_warning_for_to_edge_transform_and_lower_workflow(self):
        """
        Test that the recommended to_edge_transform_and_lower workflow does NOT show a deprecation warning.
        """

        model = self.SimpleModel()
        x = torch.randn(1, 10)

        exported_model = export(model, (x,))

        # Capture log output to check for deprecation warning
        log_capture_string = io.StringIO()
        ch = logging.StreamHandler(log_capture_string)
        ch.setLevel(logging.WARNING)

        logger = logging.getLogger(
            "executorch.backends.xnnpack.partition.xnnpack_partitioner"
        )
        logger.addHandler(ch)
        logger.setLevel(logging.WARNING)

        partitioner = XnnpackPartitioner()

        to_edge_transform_and_lower(exported_model, partitioner=[partitioner])

        log_contents = log_capture_string.getvalue()
        self.assertNotIn("DEPRECATION WARNING", log_contents)

    def test_multi_method_partitioning_with_shared_weights(self):
        """
        Test that multi-method models with shared weights are correctly partitioned.
        Verify that:
        1. Both methods are fully lowered to XNNPACK.
        2. Constants are not duplicated between named data and constant buffers.
        3. Program executes correctly.
        """

        class MultiMethodModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(8, 16)
                self.linear2 = torch.nn.Linear(16, 8)

            def forward(self, x):
                return self.linear2(F.sigmoid(self.linear(x)))

            def forward_2(self, x):
                return self.linear2(F.relu(self.linear(x)))

            def example_inputs(self):
                return (torch.randn(1, 8),)

        model = MultiMethodModel()

        # Get eager reference output.
        example_inputs = model.example_inputs()
        with torch.no_grad():
            fwd1_eager = model.forward(*example_inputs)
            fwd2_eager = model.forward_2(*example_inputs)

        # Export both methods
        ep_fwd = export(model, model.example_inputs(), strict=True)
        # Patch the forward, as export only traces the 'forward' method.
        model.forward = model.forward_2
        ep_fwd_2 = export(model, model.example_inputs(), strict=True)

        # Convert to edge and lower to executorch
        edge = to_edge({"forward": ep_fwd, "forward_2": ep_fwd_2})
        lowered = edge.to_backend(XnnpackPartitioner(force_fp32_dynamic_linear=True))
        executorch = lowered.to_executorch()

        # Check that graph is fully delegated.
        nodes_1 = list(lowered._edge_programs["forward"].graph.nodes)
        nodes_2 = list(lowered._edge_programs["forward_2"].graph.nodes)
        self.assertEqual(len(nodes_1), 5)
        self.assertEqual(len(nodes_2), 5)
        expected_node_names = [
            "x",
            "lowered_module_0",
            "executorch_call_delegate",
            "getitem",
            "output_1",
        ]
        for n in expected_node_names:
            self.assertTrue(any(node.name == n for node in nodes_1))
            self.assertTrue(any(node.name == n for node in nodes_2))

        # Check that weights are not duplicated.
        self.assertEqual(len(executorch._named_data.pte_data), 4)
        self.assertEqual(len(executorch._named_data.buffers), 4)
        self.assertEqual(len(executorch._named_data.external_data), 0)

        # Check that there are no constant buffers (besides the placeholder).
        self.assertEqual(len(executorch._emitter_output.program.constant_buffer), 1)

        # Check for model correctness.
        executorch_module = _load_for_executorch_from_buffer(executorch.buffer)
        fwd1_et = executorch_module.run_method("forward", example_inputs)
        fwd2_et = executorch_module.run_method("forward_2", example_inputs)
        self.assertTrue(torch.allclose(fwd1_eager, fwd1_et[0], 1e-3))
        self.assertTrue(torch.allclose(fwd2_eager, fwd2_et[0], 1e-3))

    def test_enable_bf16_delegates_gelu(self):
        x = torch.linspace(-4, 4, 257, dtype=torch.bfloat16)
        for approximate in ("none", "tanh"):
            with self.subTest(approximate=approximate):
                module = torch.nn.GELU(approximate=approximate)
                program = to_edge_transform_and_lower(
                    export(module, (x,)),
                    partitioner=[XnnpackPartitioner(enable_bf16=True)],
                )
                self.assertEqual(
                    _ops_outside_delegates(program),
                    ["executorch_call_delegate", "getitem"],
                )
                runtime = _load_for_executorch_from_buffer(
                    program.to_executorch().buffer
                )
                torch.testing.assert_close(runtime.forward((x,))[0], module(x))

    def test_enable_bf16_leaves_unsupported_ops_on_portable_kernels(self):
        """
        These ops run on the portable kernels in bf16 and delegate in fp32.
        """

        def lower(module, x):
            return to_edge_transform_and_lower(
                export(module, (x,)),
                partitioner=[XnnpackPartitioner(enable_bf16=True)],
            )

        modules = {
            "avg_pool2d": torch.nn.AvgPool2d(2),
            "batch_norm": torch.nn.BatchNorm2d(4),
            "max_pool2d": torch.nn.MaxPool2d(2),
            "upsample_bilinear2d": torch.nn.Upsample(scale_factor=2, mode="bilinear"),
        }
        x = torch.randn(1, 4, 8, 8)
        for name, module in modules.items():
            with self.subTest(name):
                module.eval()
                self.assertIn(
                    "executorch_call_delegate", _ops_outside_delegates(lower(module, x))
                )
                module, bf16_x = module.to(torch.bfloat16), x.to(torch.bfloat16)
                program = lower(module, bf16_x)
                self.assertNotIn(
                    "executorch_call_delegate", _ops_outside_delegates(program)
                )
                output = _load_for_executorch_from_buffer(
                    program.to_executorch().buffer
                ).forward((bf16_x,))[0]
                torch.testing.assert_close(output, module(bf16_x))

    @unittest.skipIf(is_fbcode(), "requires the XNNPACK BF16 convolution kernels")
    def test_bf16_conv_delegates_before_portable_batch_norm(self):
        model = (
            torch.nn.Sequential(
                torch.nn.Conv2d(3, 4, 3), torch.nn.BatchNorm2d(4, eps=0)
            )
            .eval()
            .bfloat16()
        )
        conv, bn = model
        with torch.no_grad():
            conv.weight.fill_(0.25)
            conv.bias.zero_()
            bn.running_mean.copy_(torch.tensor([-1, 2, 1, 0]))
            bn.running_var.copy_(torch.tensor([1, 4, 0.25, 1]))
            bn.weight.copy_(torch.tensor([0.5, -2, 1, 3]))
            bn.bias.copy_(torch.tensor([1, 0.5, -0.5, 2]))
        x = (torch.arange(210) % 5 - 2).reshape(2, 3, 5, 7).bfloat16()
        program = to_edge_transform_and_lower(
            export(model, (x,)), partitioner=[XnnpackPartitioner(enable_bf16=True)]
        )
        ops = _ops_outside_delegates(program)
        self.assertEqual(ops.count("executorch_call_delegate"), 1)
        self.assertNotIn("aten.convolution.default", ops)
        self.assertIn("aten._native_batch_norm_legit_no_training.default", ops)
        runtime = _load_for_executorch_from_buffer(program.to_executorch().buffer)
        torch.testing.assert_close(runtime.forward((x,))[0], model(x), atol=0, rtol=0)

    @unittest.skipIf(
        is_fbcode(),
        "skipping for fbcode",
    )
    def test_enable_bf16_fuses_batch_norm_into_a_linear(self):
        """
        XNNPACK cannot define a bf16 BatchNorm on its own, but one that follows a
        linear folds into it, so the whole bf16 block still runs in XNNPACK. It
        does not fold when the linear output has another user, so then it stays
        on the portable kernels.
        """

        class LinearBatchNorm(torch.nn.Module):
            def __init__(self, reuse_linear_output):
                super().__init__()
                self.linear = torch.nn.Linear(8, 4)
                self.batch_norm = torch.nn.BatchNorm1d(4)
                self.batch_norm.running_mean.uniform_(-1, 1)
                self.batch_norm.running_var.uniform_(0.5, 2)
                self.reuse_linear_output = reuse_linear_output

            def forward(self, x):
                y = self.linear(x)
                z = self.batch_norm(y)
                return z + y if self.reuse_linear_output else z

        x = torch.randn(2, 8, dtype=torch.bfloat16)
        delegated = {"executorch_call_delegate", "getitem"}
        for reuse_linear_output, ops_outside in (
            (False, delegated),
            (True, delegated | {"aten._native_batch_norm_legit_no_training.default"}),
        ):
            with self.subTest(reuse_linear_output=reuse_linear_output):
                module = LinearBatchNorm(reuse_linear_output).eval().to(torch.bfloat16)
                program = to_edge_transform_and_lower(
                    export(module, (x,)),
                    partitioner=[XnnpackPartitioner(enable_bf16=True)],
                )
                self.assertEqual(set(_ops_outside_delegates(program)), ops_outside)
                output = _load_for_executorch_from_buffer(
                    program.to_executorch().buffer
                ).forward((x,))[0]
                torch.testing.assert_close(output, module(x), atol=1e-2, rtol=1e-2)

    @unittest.skipIf(
        is_fbcode(),
        "skipping for fbcode",
    )
    def test_enable_bf16_runs_an_attention_block(self):
        """
        The linear layers, both batch matrix multiplications and the softmax
        of a bf16 attention block run in XNNPACK, and the program loads and
        matches eager bf16.
        """

        class Attention(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.q = torch.nn.Linear(16, 16)
                self.k = torch.nn.Linear(16, 16)
                self.v = torch.nn.Linear(16, 16)
                self.o = torch.nn.Linear(16, 16, bias=False)

            def forward(self, x):
                scores = self.q(x) @ self.k(x).transpose(1, 2) * 0.25
                return self.o(torch.softmax(scores, dim=-1) @ self.v(x))

        module = Attention().eval().to(torch.bfloat16)
        x = torch.randn(2, 8, 16, dtype=torch.bfloat16)
        program = to_edge_transform_and_lower(
            export(module, (x,)), partitioner=[XnnpackPartitioner(enable_bf16=True)]
        )
        ops = _ops_outside_delegates(program)
        # The expand copies that matmul adds split the block into 3 delegates.
        self.assertEqual(ops.count("executorch_call_delegate"), 3)
        self.assertNotIn("aten._softmax.default", ops)
        matmuls = {
            "aten.addmm.default",
            "aten.bmm.default",
            "aten.linear.default",
            "aten.mm.default",
        }
        self.assertEqual(set(ops) & matmuls, set())
        output = _load_for_executorch_from_buffer(
            program.to_executorch().buffer
        ).forward((x,))[0]
        torch.testing.assert_close(output, module(x), atol=1e-2, rtol=1e-2)

    @unittest.skipIf(
        is_fbcode(),
        "skipping for fbcode",
    )
    def test_enable_bf16_runs_with_the_weights_cache(self):
        """
        With the XNNPACK weights cache on, a bf16 program loads and matches
        eager bf16, also after another program that shared the cache is
        destroyed and a new one takes its place. For this bf16 program XNNPACK
        packs fp32 copies of the weights, and the cache has to keep those alive
        for as long as the bf16 program uses them.
        """

        def lower(module, x):
            program = to_edge_transform_and_lower(
                export(module, (x,)),
                partitioner=[XnnpackPartitioner(enable_bf16=True)],
            )
            # A GELU left outside the delegate would let XNNPACK skip the copy.
            self.assertNotIn("aten.gelu.default", _ops_outside_delegates(program))
            return program.to_executorch().buffer

        bf16_module = _bf16_gelu_linear()
        x_bf16 = torch.randn(4, 256, dtype=torch.bfloat16)
        first = torch.nn.Linear(256, 256).eval()
        second = torch.nn.Linear(256, 256).eval()
        x = torch.randn(4, 256)
        options = {"XnnpackBackend": {"weight_cache_enabled": True}}
        runtime = Runtime.get()

        def load(module, x):
            return runtime.load_program(
                lower(module, x), backend_options=options
            ).load_method("forward")

        bf16_method = load(bf16_module, x_bf16)
        first_method = load(first, x)
        del first_method
        second_method = load(second, x)
        torch.testing.assert_close(
            bf16_method.execute([x_bf16])[0],
            bf16_module(x_bf16),
            atol=1e-2,
            rtol=1e-2,
        )
        torch.testing.assert_close(
            second_method.execute([x])[0], second(x), atol=1e-3, rtol=1e-3
        )

    @unittest.skipIf(
        is_fbcode(),
        "skipping for fbcode",
    )
    @unittest.skipIf(
        sys.platform == "win32",
        "The packed weights cache file is not supported on Windows",
    )
    def test_enable_bf16_weights_are_saved_to_the_cache_file(self):
        """
        A file-backed weights cache saves the fp32 copies XNNPACK makes of the
        weights of a bf16 program, under the original weight's name plus
        ".fp32".
        """
        module = _bf16_gelu_linear()
        x = torch.randn(4, 256, dtype=torch.bfloat16)
        buffer = (
            to_edge_transform_and_lower(
                export(module, (x,)),
                partitioner=[XnnpackPartitioner(enable_bf16=True)],
            )
            .to_executorch()
            .buffer
        )
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "weights.bin")
            options = {
                "XnnpackBackend": {
                    "weight_cache_enabled": True,
                    "packed_cache_path": path,
                }
            }
            method = (
                Runtime.get()
                .load_program(buffer, backend_options=options)
                .load_method("forward")
            )
            torch.testing.assert_close(
                method.execute([x])[0], module(x), atol=1e-2, rtol=1e-2
            )
            names = _saved_cache_entry_names(path)
        # A weight packed with its bias is saved under both names joined.
        self.assertTrue(any(".fp32" in name for name in names), names)

    @unittest.skipIf(
        sys.platform == "win32",
        "The packed weights cache file is not supported on Windows",
    )
    def test_weights_cache_keeps_equal_float_filters_apart(self):
        """
        With the XNNPACK weights cache on, float filters with the same data
        match eager when XNNPACK packs them in different ways. For a program
        from a file, the next start finds each packing in the cache file.
        """

        def upsampled_conv2d(x, weight, **kwargs):
            x = F.interpolate(x, scale_factor=2, mode="bilinear")
            return F.conv2d(x, weight, **kwargs)

        a, b = torch.randn(4, 8), torch.randn(8, 2, 3, 3)
        c, d = torch.randn(8, 1, 3, 3).half(), torch.randn(8, 4, 3, 3)
        image, bias = (1, 8, 5, 5), torch.ones(8)
        # From a file, each clone has its own pointer, so it can have its own name.
        # Fp16 data is stored in fp32, so the 3 uses with a bias have equal data.
        uses = [
            (F.linear, (2, 8), a, {}),
            (F.linear, (2, 4), a.view(8, 4), {}),
            (F.conv2d, (1, 2, 5, 5), b, {}),
            (F.conv2d, (1, 16, 5, 5), b.clone(), {"groups": 8}),
            (F.conv2d, image, c, {"groups": 8, "bias": bias.half()}),
            (F.conv2d, image, c.float(), {"groups": 8, "bias": bias}),
            # XNNPACK runs this one in fp16 or in fp32, like one of the 2 above.
            (upsampled_conv2d, image, c.clone(), {"groups": 8, "bias": bias.half()}),
            (F.conv_transpose2d, image, d, {"stride": 2}),
            (F.conv_transpose2d, image, d.clone(), {"stride": (1, 2)}),
            (F.conv_transpose2d, image, d.clone(), {"stride": (2, 1)}),
        ]

        class EqualFilters(torch.nn.Module):
            def forward(self, *inputs):
                return [
                    op(x, weight, **kwargs)
                    for x, (op, _, weight, kwargs) in zip(inputs, uses)
                ]

        module = EqualFilters()
        inputs = tuple(torch.randn(shape, dtype=w.dtype) for _, shape, w, _ in uses)
        program = to_edge_transform_and_lower(
            export(module, inputs), partitioner=[XnnpackPartitioner()]
        )
        self.assertEqual(
            set(_ops_outside_delegates(program)),
            {"executorch_call_delegate", "getitem"},
        )
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "program.pte")
            cache_path = os.path.join(directory, "weights.bin")
            executorch_program = program.to_executorch()
            executorch_program.save(path)
            options = {
                "XnnpackBackend": {
                    "weight_cache_enabled": True,
                    "packed_cache_path": cache_path,
                }
            }

            def load(source):
                return (
                    Runtime.get()
                    .load_program(source, backend_options=options)
                    .load_method("forward")
                )

            methods = []
            for source in (executorch_program.buffer, path):
                methods.append(load(source))
                torch.testing.assert_close(
                    methods[-1].execute(inputs), module(*inputs), atol=1e-2, rtol=1e-2
                )
            # Without a loaded method the cache is gone, so the next load reads the file.
            methods.clear()
            # With zeros as packings, an output is zero unless its filter is packed again.
            with open(cache_path, "r+b") as cache:
                (index_start,) = struct.unpack("<Q", cache.read()[-20:-12])
                cache.seek(0)
                cache.write(bytes(index_start))
            for output in load(path).execute(inputs):
                self.assertFalse(output.any())
