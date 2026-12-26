# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Test that CUDA backend correctly handles output stride mismatches.

The AOTI delegate always produces contiguous output, but the .pte may
serialize a different dim_order (e.g., from SDPA's efficient attention
which returns a transposed view). The runtime must rearrange the output
data to match the ETensor's expected layout.

Fast path: strides match (raw byte copy).
Slow path: strides differ (element-by-element rearrange).

Usage:
    python -m pytest backends/cuda/tests/test_output_stride_rearrange.py -v
"""

import contextlib
import copy
import glob
import os
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EXECUTORCH_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "../../.."))
RUNNER_PATH = os.environ.get(
    "EXECUTORCH_EXECUTOR_RUNNER",
    os.path.join(EXECUTORCH_ROOT, "cmake-out", "executor_runner"),
)


def _save_tensor(tensor, path):
    tensor = tensor.cpu().contiguous().clone()
    with open(path, "wb") as f:
        f.write(bytes(tensor.untyped_storage()))


def _load_output(path, shape, strides, dtype):
    data = np.fromfile(path, dtype=np.uint8)
    flat = torch.frombuffer(bytearray(data), dtype=dtype)
    return torch.as_strided(flat, shape, strides).clone()


def _run_rocm_runner(module, inputs, output_strides, pte, ptd, tmpdir):
    if not os.path.exists(RUNNER_PATH):
        raise RuntimeError(
            f"executor_runner not found at {RUNNER_PATH}; set "
            "EXECUTORCH_EXECUTOR_RUNNER to the ROCm runner path"
        )

    input_files = []
    for index, tensor in enumerate(inputs):
        path = os.path.join(tmpdir, f"input-{index}.bin")
        _save_tensor(tensor, path)
        input_files.append(path)

    output_base = os.path.join(tmpdir, "output")
    command = [
        RUNNER_PATH,
        f"--model_path={pte}",
        f"--inputs={','.join(input_files)}",
        f"--output_file={output_base}",
    ]
    if ptd:
        command.append(f"--data_path={ptd}")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        filter(None, [os.path.join(sys.prefix, "lib"), env.get("LD_LIBRARY_PATH")])
    )
    result = subprocess.run(command, capture_output=True, text=True, env=env)
    if result.returncode != 0:
        details = (
            f"executor_runner failed:\nstdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )
        raise RuntimeError(details)

    with torch.no_grad():
        outputs = module(*inputs)
    if isinstance(outputs, torch.Tensor):
        outputs = (outputs,)
    return [
        _load_output(
            f"{output_base}-{index}.bin",
            output.shape,
            output_strides[index],
            output.dtype,
        )
        for index, output in enumerate(outputs)
    ]


def _run_et_aoti(module, inputs):
    """Export and run a model through the ExecuTorch CUDA AOTI backend."""
    from executorch.backends.cuda.cuda_backend import CudaBackend
    from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
    from executorch.exir import (
        EdgeCompileConfig,
        ExecutorchBackendConfig,
        to_edge_transform_and_lower,
    )
    from executorch.exir.passes import MemoryPlanningPass

    ep = torch.export.export(module, inputs, strict=True)
    compile_specs = [CudaBackend.generate_method_name_compile_spec("forward")]
    partitioner = {"forward": [CudaPartitioner(compile_specs)]}
    et_prog = to_edge_transform_and_lower(
        {"forward": ep},
        partitioner=partitioner,
        compile_config=EdgeCompileConfig(
            _check_ir_validity=False, _skip_dim_order=True
        ),
        constant_methods={"test": 1},
    )
    et = et_prog.to_executorch(
        config=ExecutorchBackendConfig(
            extract_delegate_segments=True,
            memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False),
        )
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        pte = os.path.join(tmpdir, "test.pte")
        with open(pte, "wb") as f:
            et.write_to_file(f)
        ptd = None
        if et._tensor_data:
            et.write_tensor_data_to_file(tmpdir)
            ptd_files = glob.glob(os.path.join(tmpdir, "*.ptd"))
            ptd = ptd_files[0] if ptd_files else None
        if torch.version.hip is not None:
            from executorch.exir.tensor import stride_from_dim_order

            execution_plan = et.executorch_program.execution_plan[0]
            output_strides = [
                stride_from_dim_order(
                    execution_plan.values[index].val.sizes,
                    execution_plan.values[index].val.dim_order,
                )
                for index in execution_plan.outputs
            ]
            return _run_rocm_runner(module, inputs, output_strides, pte, ptd, tmpdir)

        from executorch.extension.pybindings.portable_lib import _load_for_executorch

        mod = _load_for_executorch(pte, data_path=ptd)
        return mod.run_method("forward", [t.cpu() for t in inputs])


class TestOutputStrideRearrange(unittest.TestCase):
    """Test CUDA backend output copy with matching and mismatching strides."""

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA not available")
        if not torch.cuda.is_bf16_supported():
            raise unittest.SkipTest("BF16 not supported on this GPU")

    def _check_sdpa(self, module, inputs, label):
        """Run model through ExecuTorch AOTI and compare with eager."""
        with torch.no_grad():
            eager = module(*inputs).float().cpu()

        result = _run_et_aoti(module, inputs)[0].float()
        rel = (result - eager).abs() / eager.abs().clamp(min=1e-6)
        self.assertLess(
            rel.mean().item(), 0.2, f"{label} mean_rel={rel.mean():.4f} too large"
        )

    def test_fast_path_no_mask(self):
        """No mask SDPA — output strides match, uses fast byte copy path."""

        class SDPANoMask(nn.Module):
            def forward(self, q, k, v):
                return F.scaled_dot_product_attention(q, k, v, is_causal=False)

        D = 64
        q = torch.randn(1, 4, 4, D, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(1, 4, 200, D, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(1, 4, 200, D, dtype=torch.bfloat16, device="cuda")

        self._check_sdpa(SDPANoMask().eval(), (q, k, v), "no-mask")

    def test_slow_path_masked_sdpa(self):
        """Masked SDPA — output strides differ, uses rearrange path."""

        class SDPAWithMask(nn.Module):
            def forward(self, q, k, v, mask):
                return F.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask, is_causal=False
                )

        D = 64
        q = torch.randn(1, 4, 4, D, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(1, 4, 200, D, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(1, 4, 200, D, dtype=torch.bfloat16, device="cuda")
        mask = torch.ones(1, 1, 4, 200, dtype=torch.bool, device="cuda")

        self._check_sdpa(SDPAWithMask().eval(), (q, k, v, mask), "masked")

    def test_slow_path_sparse_bool_mask(self):
        """Sparse bool mask — exercises stride rearrange with real masking."""

        class SDPASparseMask(nn.Module):
            def forward(self, q, k, v):
                KV = k.shape[2]
                mask = (
                    (torch.arange(KV, device=q.device) < KV // 2)
                    .view(1, 1, 1, KV)
                    .expand(1, 1, q.shape[2], -1)
                )
                return F.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask, is_causal=False
                )

        D = 64
        q = torch.randn(1, 4, 4, D, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(1, 4, 200, D, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(1, 4, 200, D, dtype=torch.bfloat16, device="cuda")

        self._check_sdpa(SDPASparseMask().eval(), (q, k, v), "sparse-mask")

    def test_masked_sdpa_of_split_heads(self):
        """The values match eager, on ROCm too."""
        torch.manual_seed(0)
        module = _Attention(4, 64).cuda().eval()
        x = torch.randn(2, 8, 64, dtype=torch.bfloat16, device="cuda")
        mask = torch.ones(2, 1, 8, 8, dtype=torch.bool, device="cuda").tril()

        self._check_sdpa(module, (x, mask), "split-heads")

    def test_simple_add_no_rearrange(self):
        """Simple add — fast path, no stride mismatch."""

        class AddModule(nn.Module):
            def forward(self, a, b):
                return a + b

        a = torch.randn(4, 64, dtype=torch.bfloat16, device="cuda")
        b = torch.randn(4, 64, dtype=torch.bfloat16, device="cuda")

        module = AddModule().eval()
        with torch.no_grad():
            eager = module(a, b).float().cpu()

        result = _run_et_aoti(module, (a, b))[0].float()
        self.assertTrue(
            torch.allclose(result, eager, atol=1e-3),
            "simple add should match exactly",
        )

    def test_detached_output(self):
        """A method that returns y and y.detach() gets two separate outputs."""

        class DetachedOutputModule(nn.Module):
            def forward(self, x):
                y = x * 2
                return y, y.detach()

        x = torch.randn(4, 64, device="cuda")
        module = DetachedOutputModule().eval()
        outputs = _run_et_aoti(module, (x,))
        expected = module(x)
        self.assertEqual(len(outputs), len(expected))
        for output, reference in zip(outputs, expected):
            torch.testing.assert_close(output.cpu(), reference.cpu())


class _SlicedLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(64, 32)

    def forward(self, x):
        return self.proj(x)[:, :, :14]


class _MaskedRows(nn.Module):
    def forward(self, x, mask):
        return x[mask] * 2


class _MaskedAdd(nn.Module):
    def forward(self, x, mask):
        return x.index_put((mask,), torch.ones(4), accumulate=True)


class _ScaledByCount(nn.Module):
    def forward(self, x, mask):
        return x * mask.sum().item()


class _ScatterMax(nn.Module):
    def forward(self, x, index, src):
        return x.scatter_reduce(1, index, src, "amax")


class _MaskedCounter(nn.Module):
    """Counts its calls in a device buffer, and reads a mask's count. The
    buffer has one element, the case torch 2.14 can fold into a constant."""

    def __init__(self):
        super().__init__()
        self.register_buffer("calls", torch.zeros(1), persistent=False)

    def forward(self, x, mask):
        self.calls.add_(1)
        return self.calls.clone(), x[mask]


class _ConstantRow(nn.Module):
    """AOTI returns a part of a constant through aoti_torch_clone."""

    def __init__(self):
        super().__init__()
        self.register_buffer("table", torch.randn(3, 4))

    def forward(self, x):
        return self.table[1], x * 2


class _HostFlag(nn.Module):
    """A torch.cond on a flag the program keeps in host memory and updates on
    every call."""

    def __init__(self):
        super().__init__()
        self.register_buffer("flag", torch.tensor(False), persistent=False)

    def forward(self, x):
        picked = torch.cond(self.flag, lambda t: t + t, lambda t: t.neg(), (x,))
        self.flag.fill_(x.shape[1] > 1)
        return (picked,)


class _ShiftedKeys(nn.Module):
    """Attention reads a buffer through a transpose, then the call writes the
    buffer."""

    def __init__(self):
        super().__init__()
        keys = torch.randn(2, 8, 4, 16, dtype=torch.bfloat16)
        self.register_buffer("keys", keys, persistent=False)

    def forward(self, x):
        k = self.keys.transpose(1, 2)
        y = F.scaled_dot_product_attention(x.transpose(1, 2), k, k)
        self.keys.copy_(torch.cat((self.keys[:, 1:], x), 1))
        return y


class _Attention(nn.Module):
    """Heads split from one projection and joined again, or with ``decode`` the
    heads of the last token."""

    def __init__(self, heads, width, decode=False):
        super().__init__()
        self.qkv = nn.Linear(width, 3 * width, dtype=torch.bfloat16)
        self.heads = heads
        self.decode = decode

    def forward(self, x, mask=None):
        qkv = self.qkv(x).view(2, -1, 3, self.heads, x.shape[2] // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if self.decode:
            return F.scaled_dot_product_attention(q[:, :, -1:], k, v)
        y = F.scaled_dot_product_attention(q, k, v, mask)
        return y.transpose(1, 2).reshape(x.shape)


class _Double(nn.Module):
    def __init__(self, memory_format):
        super().__init__()
        self.memory_format = memory_format

    def forward(self, x):
        return (x * 2).contiguous(memory_format=self.memory_format)


class _RuntimeLog:
    """Collects the runtime's log lines. They go to sys.stderr while the
    caller holds the GIL, and straight to file descriptor 2 otherwise."""

    def __enter__(self):
        sys.stderr.flush()
        self._file = tempfile.TemporaryFile(mode="w+")
        self._saved = os.dup(2)
        os.dup2(self._file.fileno(), 2)
        self._redirect = contextlib.redirect_stderr(self._file)
        self._redirect.__enter__()
        return self

    def __exit__(self, *exc):
        self._redirect.__exit__(*exc)
        self._file.flush()
        os.dup2(self._saved, 2)
        os.close(self._saved)
        self._file.seek(0)
        self.text = self._file.read()
        self._file.close()


class TestStridedOutputWithCudaGraph(unittest.TestCase):
    """A CUDA graph replay copies raw bytes, so a strided output must not reach it."""

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA not available")
        if torch.version.hip is not None:
            raise unittest.SkipTest("CUDA graphs are not supported on ROCm")

    def _run_with_cuda_graph(self, module, example, inputs, dynamic_shapes=None):
        from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
        from executorch.backends.cuda.tests.routing_test_utils import (
            static_routing_compile_specs,
        )
        from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower
        from executorch.runtime import Runtime

        with torch.no_grad():
            ep = torch.export.export(module, example, dynamic_shapes=dynamic_shapes)
        program = to_edge_transform_and_lower(
            ep,
            partitioner=[CudaPartitioner(static_routing_compile_specs())],
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        ).to_executorch()
        runtime = Runtime.get()
        option = "enable_cuda_graph_for_method"
        results = []
        with tempfile.TemporaryDirectory() as tmpdir:
            pte = os.path.join(tmpdir, "model.pte")
            with open(pte, "wb") as f:
                program.write_to_file(f)
            self.kernels = set(re.findall(rb"(?:triton|_sdpa)_\w+", program.buffer))
            program.write_tensor_data_to_file(tmpdir)
            ptd = glob.glob(os.path.join(tmpdir, "*.ptd"))[0]
            runtime.backend_registry.set_option("CudaBackend", {option: "forward"})
            try:
                method = runtime.load_program(pte, data_path=ptd).load_method("forward")
            finally:
                # The option is process wide.
                runtime.backend_registry.set_option("CudaBackend", {option: ""})
            for x in inputs:
                args = x if isinstance(x, tuple) else (x,)
                try:
                    results.append(method.execute(list(args))[0])
                except RuntimeError as e:
                    results.append(e)
        return results

    def _assert_matches_eager(self, module, x, out):
        self.assertIsInstance(out, torch.Tensor)
        with torch.no_grad():
            expected = module(x.cuda()).cpu()
        torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-4)

    def test_sliced_output_matches_eager_past_warmup(self):
        torch.manual_seed(0)
        module = _SlicedLinear().cuda().eval()
        # Three warmup calls, the capture call, then replays.
        inputs = [torch.randn(1, 50, 64) for _ in range(6)]
        outputs = self._run_with_cuda_graph(module, (inputs[0].cuda(),), inputs)
        for i, (x, out) in enumerate(zip(inputs, outputs)):
            with self.subTest(call=i):
                self._assert_matches_eager(module, x, out)

    def test_strided_output_first_seen_at_capture(self):
        torch.manual_seed(0)
        module = _SlicedLinear().cuda().eval()
        # With one row the slice is contiguous, so only the capture call sees a
        # strided output.
        inputs = [torch.randn(1, rows, 64) for rows in (1, 1, 1, 50, 50, 50)]
        rows = torch.export.Dim("rows", min=1, max=64)
        outputs = self._run_with_cuda_graph(
            module, (inputs[3].cuda(),), inputs, dynamic_shapes=({1: rows},)
        )
        for i, (x, out) in enumerate(zip(inputs, outputs)):
            with self.subTest(call=i):
                self._assert_matches_eager(module, x, out)

    def test_input_shape_changes_after_capture(self):
        torch.manual_seed(0)
        # The last calls swap two dims, which keeps the byte count, so only the
        # shape tells them apart from the captured input.
        shapes = [(2, 3, 4, 4)] * 4 + [(2, 4, 3, 4)] * 2
        inputs = [torch.randn(shape) for shape in shapes]
        dims = {
            1: torch.export.Dim("c", min=2, max=8),
            2: torch.export.Dim("h", min=2, max=8),
        }
        for memory_format in (torch.contiguous_format, torch.channels_last):
            module = _Double(memory_format).eval()
            outputs = self._run_with_cuda_graph(
                module, (inputs[0].cuda(),), inputs, dynamic_shapes=(dims,)
            )
            for i, (x, out) in enumerate(zip(inputs, outputs)):
                with self.subTest(memory_format=memory_format, call=i):
                    if i < 4:
                        self._assert_matches_eager(module, x, out)
                    else:
                        # InvalidArgument, from the replay's input shape check.
                        self.assertIn("execute() failed with error 0x12", str(out))

    def test_host_state_runs_without_a_graph(self):
        # A graph would keep the branch of the capture call, and a failed
        # capture would already have updated the flag before running the call
        # again, so this method must not use a graph.
        torch.manual_seed(0)
        module = _HostFlag().cuda().eval()
        eager = _HostFlag().cuda().eval()
        inputs = [torch.randn(1, rows, 64) for rows in (1, 1, 1, 50, 50, 50)]
        rows = torch.export.Dim("rows", min=1, max=64)
        outputs = self._run_with_cuda_graph(
            module, (inputs[3].cuda(),), inputs, dynamic_shapes=({1: rows},)
        )
        for i, (x, out) in enumerate(zip(inputs, outputs)):
            with self.subTest(call=i):
                with torch.no_grad():
                    expected = eager(x.cuda())[0].cpu()
                torch.testing.assert_close(out, expected)

    def test_host_read_runs_without_a_graph(self):
        # A mask index reads its count back to the host, and .item() a value,
        # which a capture cannot record, so the capture call has to run
        # without a graph.
        torch.manual_seed(0)
        inputs = [(torch.randn(8, 4), torch.rand(8) > 0.5) for _ in range(6)]
        for module in (
            _MaskedRows().eval(),
            _MaskedAdd().eval(),
            _ScaledByCount().eval(),
        ):
            with _RuntimeLog() as log:
                outputs = self._run_with_cuda_graph(module, inputs[0], inputs)
            # Eager calls give the same values, so only the log shows the
            # capture was tried, and only once.
            self.assertEqual(log.text.count("capture failed for 'forward'"), 1)
            for i, (args, out) in enumerate(zip(inputs, outputs)):
                with self.subTest(module=type(module).__name__, call=i):
                    self.assertIsInstance(out, torch.Tensor)
                    torch.testing.assert_close(out, module(*args))

    def test_scatter_reduce_replays_in_a_graph(self):
        # The shim sorts its writes in scratch memory, which the capture has to
        # record as well.
        torch.manual_seed(0)
        index = torch.tensor([[0, 2, 2, 5], [1, 1, 1, 0], [5, 3, 0, 5]])
        inputs = [(torch.randn(5, 6), index, torch.randn(4, 5)) for _ in range(6)]
        module = _ScatterMax().eval()
        with _RuntimeLog() as log:
            outputs = self._run_with_cuda_graph(module, inputs[0], inputs)
        self.assertIn("captured and instantiated for 'forward'", log.text)
        for i, (args, out) in enumerate(zip(inputs, outputs)):
            with self.subTest(call=i):
                self.assertIsInstance(out, torch.Tensor)
                torch.testing.assert_close(out, module(*args))

    def test_attention_reads_views_in_a_graph(self):
        torch.manual_seed(0)
        tokens = ({1: torch.export.Dim("tokens", min=2, max=64)},)
        decoded, padded = _Attention(4, 64, decode=True), _Attention(3, 60)
        # A view of a buffer is read before the write. Inductor pads a projection to
        # 180 values, not one to 120. Views of a padded one would be wrong.
        for module, shape, dynamic_shapes in (
            (_ShiftedKeys(), (2, 1, 4, 16), None),
            (decoded, (2, 256, 64), None),
            (_Attention(20, 40), (2, 5, 40), tokens),
            (padded, (2, 5, 60), tokens),
        ):
            eager = copy.deepcopy(module.cuda().eval())
            inputs = [torch.randn(shape, dtype=torch.bfloat16) for _ in range(7)]
            if dynamic_shapes:
                # The capture is the first call with this length.
                inputs[:3] = [x[:, :3].contiguous() for x in inputs[:3]]
            padding = torch._inductor.config.patch(force_shape_pad=bool(dynamic_shapes))
            with _RuntimeLog() as log, padding:
                outputs = self._run_with_cuda_graph(
                    module, (inputs[-1].cuda(),), inputs, dynamic_shapes
                )
            self.assertIn("captured and instantiated for 'forward'", log.text)
            split_k = any(b"splitk" in k for k in self.kernels)
            self.assertEqual(split_k, module is decoded)
            copies = re.compile(rb"triton_poi_.*(permute|transpose)")
            copied = any(copies.match(k) for k in self.kernels)
            self.assertEqual(copied, module is padded)
            for i, (x, out) in enumerate(zip(inputs, outputs)):
                with self.subTest(shape=shape, call=i), torch.no_grad():
                    expected = eager(x.cuda()).cpu()
                    torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)

    def test_mask_retry_updates_state_once(self):
        # The capture call runs again without a graph, so its update to the
        # count must not land twice.
        torch.manual_seed(0)
        inputs = [(torch.randn(8, 4), torch.rand(8) > 0.5) for _ in range(6)]
        with _RuntimeLog() as log:
            outputs = self._run_with_cuda_graph(
                _MaskedCounter().eval(), inputs[0], inputs
            )
        self.assertEqual(log.text.count("capture failed for 'forward'"), 1)
        for i, out in enumerate(outputs):
            with self.subTest(call=i):
                self.assertIsInstance(out, torch.Tensor)
                torch.testing.assert_close(out, torch.tensor([i + 1.0]))

    def test_constant_copy_runs_without_a_graph(self):
        # A capture cannot record the copy that returns a part of a constant,
        # so the capture call has to run without a graph.
        torch.manual_seed(0)
        module = _ConstantRow().eval()
        inputs = [torch.randn(4) for _ in range(6)]
        with _RuntimeLog() as log:
            outputs = self._run_with_cuda_graph(module, (inputs[0],), inputs)
        self.assertEqual(log.text.count("capture failed for 'forward'"), 1)
        for i, out in enumerate(outputs):
            with self.subTest(call=i):
                self.assertIsInstance(out, torch.Tensor)
                torch.testing.assert_close(out, module.table[1])

    def test_output_shape_changes_at_capture(self):
        torch.manual_seed(0)
        # The capture call has a larger batch than the warmup calls before it.
        # The last call goes back to the warmup batch, which only a live graph
        # rejects, because a replay needs the captured input sizes.
        inputs = [torch.randn(batch, 3, 4, 4) for batch in (1, 1, 1, 2, 2, 2, 1)]
        batch = torch.export.Dim("batch", min=1, max=8)
        for memory_format in (torch.contiguous_format, torch.channels_last):
            module = _Double(memory_format).eval()
            outputs = self._run_with_cuda_graph(
                module, (inputs[3].cuda(),), inputs, dynamic_shapes=({0: batch},)
            )
            for i, (x, out) in enumerate(zip(inputs, outputs)):
                with self.subTest(memory_format=memory_format, call=i):
                    if i == 6:
                        # InvalidArgument, from the replay's input size check.
                        self.assertIn("execute() failed with error 0x12", str(out))
                    else:
                        self._assert_matches_eager(module, x, out)


if __name__ == "__main__":
    unittest.main()
