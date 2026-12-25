# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Export and validate topk triton kernel on CUDA backend.

Usage:
  python -m pytest backends/cuda/tests/test_topk.py -v

  # Standalone export (produces .pte + .ptd):
  python backends/cuda/tests/test_topk.py --output-dir /tmp/exports
"""

import argparse
import itertools
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn
from executorch.backends.cuda.cuda_backend import CudaBackend
from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
from executorch.backends.cuda.triton.kernels.topk import topk as triton_topk
from executorch.exir import (
    EdgeCompileConfig,
    ExecutorchBackendConfig,
    to_edge_transform_and_lower,
)
from executorch.exir.passes import MemoryPlanningPass
from executorch.exir.passes.sym_shape_eval_pass import ConstraintBasedSymShapeEvalPass
from torch.export import Dim, export

EXECUTORCH_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "../../.."))
RUNNER_PATH = os.environ.get(
    "EXECUTORCH_EXECUTOR_RUNNER",
    os.path.join(EXECUTORCH_ROOT, "cmake-out", "executor_runner"),
)

# Test configurations: (seed, rows, cols, k, dim, largest, description)
TEST_CONFIGS = [
    (42, 4, 8, 2, -1, True, "basic_4x8_k2"),
    (0, 1, 16, 3, -1, True, "single_row_k3"),
    (7, 8, 4, 1, -1, True, "8x4_k1"),
    (99, 4, 8, 2, -1, False, "smallest_k2"),
    (13, 2, 32, 5, -1, True, "wide_k5"),
    (55, 4, 8, 8, -1, True, "k_equals_n"),
    (77, 1, 4, 2, -1, True, "tiny_1x4_k2"),
    (123, 16, 8, 2, -1, True, "many_rows"),
]


class TopKModel(nn.Module):
    """Linear projection, then 2 topk calls. The kernel searches for the best 1 of 8
    values and sorts for the best 4, so the exported program needs both ways."""

    def __init__(self, dim_in=8, k=2, topk_dim=-1, largest=True):
        super().__init__()
        self.linear = nn.Linear(dim_in, dim_in, bias=False)
        self.k = k
        self.topk_dim = topk_dim
        self.largest = largest

    def forward(self, x):
        x = self.linear(x) * (x < torch.topk(x, 1).values)
        values, indices = torch.topk(x, self.k, dim=self.topk_dim, largest=self.largest)
        return values, indices


def _make_inputs(seed, rows, cols, dtype=torch.bfloat16, device="cuda"):
    torch.manual_seed(seed)
    return (torch.randn(rows, cols, dtype=dtype, device=device),)


def _save_tensor(t, path):
    t_cpu = t.cpu().contiguous()
    with open(path, "wb") as f:
        f.write(bytes(t_cpu.untyped_storage()))


def _load_output(path, shape, dtype):
    data = np.fromfile(path, dtype=np.uint8)
    return torch.frombuffer(bytearray(data), dtype=dtype).reshape(shape)


def export_topk(output_dir):
    """Export a TopKModel (rows=4, cols=8, k=4, largest=True) to .pte + .ptd."""
    torch.manual_seed(42)
    model = (
        TopKModel(dim_in=8, k=4, largest=True)
        .to(device="cuda", dtype=torch.bfloat16)
        .eval()
    )
    inputs = _make_inputs(42, 4, 8)

    with torch.no_grad():
        ep = export(model, inputs, strict=True)

    return _save_program(ep, output_dir), model


def _save_program(ep, output_dir):
    """Lower to the CUDA backend and write .pte + .ptd."""
    os.makedirs(output_dir, exist_ok=True)

    specs = [CudaBackend.generate_method_name_compile_spec("forward")]
    et_prog = to_edge_transform_and_lower(
        ep,
        partitioner=[CudaPartitioner(specs)],
        compile_config=EdgeCompileConfig(
            _check_ir_validity=False, _skip_dim_order=True
        ),
    )
    et_program = et_prog.to_executorch(
        config=ExecutorchBackendConfig(
            extract_delegate_segments=True,
            do_quant_fusion_and_const_prop=True,
            memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False),
            sym_shape_eval_pass=ConstraintBasedSymShapeEvalPass(),
        ),
    )

    pte_path = os.path.join(output_dir, "topk.pte")
    with open(pte_path, "wb") as f:
        et_program.write_to_file(f)

    if hasattr(et_program, "_tensor_data") and et_program._tensor_data:
        et_program.write_tensor_data_to_file(output_dir)

    return pte_path


def _run_cpp_runner(runner_path, pte_path, ptd_path, input_files, output_base):
    """Run executor_runner and return subprocess result."""
    cmd = [
        runner_path,
        f"--model_path={pte_path}",
        f"--data_path={ptd_path}",
        f"--inputs={','.join(input_files)}",
        f"--output_file={output_base}",
    ]
    env = None
    if torch.version.hip is not None:
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            filter(
                None,
                [os.path.join(sys.prefix, "lib"), env.get("LD_LIBRARY_PATH")],
            )
        )
    return subprocess.run(cmd, capture_output=True, text=True, env=env)


class TestTopK(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is not available")

    def test_eager(self):
        """Triton topk produces correct shapes and dtypes."""
        x = torch.randn(4, 8, dtype=torch.bfloat16, device="cuda")
        vals, idx = triton_topk(x, 2)
        self.assertEqual(vals.shape, torch.Size([4, 2]))
        self.assertEqual(idx.shape, torch.Size([4, 2]))
        self.assertEqual(vals.dtype, torch.bfloat16)
        self.assertEqual(idx.dtype, torch.int64)

    def test_eager_correctness(self):
        """Triton topk matches torch.topk across multiple configs."""
        for seed, rows, cols, k, dim, largest, desc in TEST_CONFIGS:
            with self.subTest(desc=desc):
                torch.manual_seed(seed)
                x = torch.randn(rows, cols, dtype=torch.bfloat16, device="cuda")

                ref_vals, ref_idx = torch.topk(x, k, dim=dim, largest=largest)
                tri_vals, tri_idx = triton_topk(x, k, dim=dim, largest=largest)

                v_diff = (tri_vals.float() - ref_vals.float()).abs().max().item()
                self.assertLess(v_diff, 1e-3, f"{desc}: value diff {v_diff}")
                self.assertTrue(
                    torch.equal(tri_idx, ref_idx),
                    f"{desc}: indices mismatch",
                )

    def test_sorted_order(self):
        """The first k of a stable sort: NaN above infinity, and the smallest index
        first among equal values, for a small k and for the whole row."""
        inf, nan, big = float("inf"), float("nan"), 2**24
        floats = [
            [inf, -nan, 3, 2, 2, -0.0, 0.0, -1, -2, -3, 4, 5, -inf],
            [nan, inf, -5, 0.0, -0.0, 1, -nan, 1, -1, 7, -inf, 6, -2],
            [-0.0, 0.0] * 6 + [0.0],
        ]
        ints = [
            [big, big + 1, 2**31 - 1, 3, 2, 2, 0, -1, 1 - big, -big, -(2**31), 1, 5],
            [-(2**31), 5, -big, 1 - big, 0, 2**31 - 1, big + 1, big, 9, 8, 7, 6, 5],
        ]
        cases = (
            (torch.tensor(floats), (2, 13)),
            (torch.tensor(floats).bfloat16(), (2, 13)),
            (torch.tensor(floats).half(), (2, 13)),
            (torch.tensor(ints, dtype=torch.int32), (2, 13)),
            # As float32, these are infinity, or equal (2**24 and 2**24 + 1).
            (torch.tensor(floats).double() * 1e300, (2, 13)),
            (torch.tensor(ints) * (2**31 + 1), (2, 13)),
            # Triton 3.8 cannot sort for the best 1 of 2.
            (torch.arange(2.0).expand(2, -1), (1, 2)),
            # 3 searches of 4096 keys, 22 searches and 1 sort of 1024 keys.
            (torch.arange(-4096.0, 4096).view(2, -1).abs(), (1, 3)),
            (torch.arange(-1024.0, 1024).view(2, -1).abs(), (22, 300)),
        )
        for rows, ks in cases:
            # Many rows, so that a store past the best k changes the next row. A slice,
            # because the kernel reads rows without a gap between them.
            x = rows.repeat(32, 2).cuda()[:, : rows.shape[1]]
            # sorted=False only changes float32, which has its own kernel for it.
            flags = (True,) if x.dtype == torch.float32 else (True, False)
            for largest, is_sorted, k in itertools.product((True, False), flags, ks):
                args = {"k": k, "largest": largest, "sorted": is_sorted}
                with self.subTest(dtype=x.dtype, **args):
                    vals, idx = triton_topk(x, **args)
                    order = torch.argsort(x.cpu(), descending=largest, stable=True)
                    self.assertTrue(torch.equal(idx.cpu(), order[:, :k]))
                    # As bytes: NaN is not equal to itself, and 0 is equal to -0.
                    ref = x.gather(1, idx).view(torch.uint8)
                    self.assertTrue(torch.equal(vals.view(torch.uint8), ref))

    def test_rows_past_32_bit_offsets(self):
        """The last row starts 2**31 values into the input. k = 64 sorts 4096 keys."""
        torch.cuda.empty_cache()
        if torch.cuda.mem_get_info()[0] < 10 * 2**30:
            self.skipTest("needs 10 GiB of free device memory")
        x = torch.arange(4096.0, device="cuda").repeat(2**19 + 1, 1)
        x[-1] = x[-1].flip(0)
        for k, is_sorted in ((64, True), (1, False)):
            with self.subTest(k=k, sorted=is_sorted):
                _, idx = triton_topk(x, k, sorted=is_sorted)
                self.assertEqual(idx[0].tolist(), list(range(4095, 4095 - k, -1)))
                self.assertEqual(idx[-1].tolist(), list(range(k)))

    def test_dynamic_sizes(self):
        """A program exported with 20 values per row and k = 5 runs with other sizes."""
        try:
            from executorch.extension.pybindings import portable_lib
        except ImportError:
            self.skipTest("needs the Python runtime")

        class DynamicTopK(nn.Module):
            def forward(self, x, y):
                x, k = x + y.sum(), y.shape[0]
                # An export finds no maximum for the width of this slice.
                step = torch.topk(x[:, :: x.shape[1] // k], 1)
                unsorted = torch.topk(x, k, sorted=False)
                return *torch.topk(x, k), *torch.topk(x.long(), k), *unsorted, *step

        inputs = (torch.randn(4, 20, device="cuda"), torch.zeros(5, device="cuda"))
        sizes = ({1: Dim("n", min=8, max=70)}, {0: Dim("k", min=1, max=9)})
        ep = export(DynamicTopK(), inputs, dynamic_shapes=sizes, strict=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            pte_path = _save_program(ep, tmpdir)
            ptd_path = os.path.join(tmpdir, "aoti_cuda_blob.ptd")
            program = portable_lib._load_for_executorch(pte_path, ptd_path)
            for n, k in ((20, 5), (9, 9), (33, 1), (70, 8)):
                with self.subTest(n=n, k=k):
                    args = (torch.arange(4.0 * n).view(4, n), torch.zeros(k))
                    for out, ref in zip(program.forward(args), DynamicTopK()(*args)):
                        self.assertTrue(torch.equal(out.sort()[0], ref.sort()[0]))

    def test_empty_dimension(self):
        """N=0 with k=0 returns empty tensors (matches torch.topk)."""
        x = torch.empty(4, 0, dtype=torch.bfloat16, device="cuda")
        vals, idx = triton_topk(x, 0, dim=-1)
        ref_vals, ref_idx = torch.topk(x, 0, dim=-1)
        self.assertEqual(vals.shape, ref_vals.shape)
        self.assertEqual(idx.shape, ref_idx.shape)

    def test_nan_handling(self):
        """NaN treated as larger than all finite values (matches torch.topk)."""
        cases = [
            ("all_nan_largest", [float("nan")] * 3, 2, True),
            ("mixed_largest", [1.0, float("nan"), 3.0, float("nan"), 2.0], 3, True),
            ("mixed_smallest", [1.0, float("nan"), 3.0, float("nan"), 2.0], 3, False),
            (
                "mixed_smallest_all",
                [1.0, float("nan"), 3.0, float("nan"), 2.0],
                5,
                False,
            ),
        ]
        for desc, data, k, largest in cases:
            with self.subTest(desc=desc):
                x = torch.tensor([data], dtype=torch.float32, device="cuda")
                tv, ti = triton_topk(x, k, largest=largest)
                rv, ri = torch.topk(x, k, largest=largest)

                # NaN count must match
                self.assertEqual(
                    tv.isnan().sum().item(),
                    rv.isnan().sum().item(),
                    f"{desc}: NaN count mismatch",
                )
                # Finite values and indices must match
                tv_finite = tv[~tv.isnan()]
                rv_finite = rv[~rv.isnan()]
                if tv_finite.numel() > 0:
                    v_diff = (tv_finite - rv_finite).abs().max().item()
                    self.assertLess(v_diff, 1e-3, f"{desc}: value diff {v_diff}")
                    self.assertTrue(
                        torch.equal(ti[~tv.isnan()], ri[~rv.isnan()]),
                        f"{desc}: finite indices mismatch",
                    )

    def test_3d_non_last_dim(self):
        """Topk on non-last dimension of 3D tensor."""
        torch.manual_seed(42)
        x = torch.randn(2, 5, 3, dtype=torch.bfloat16, device="cuda")
        tv, ti = triton_topk(x, 2, dim=1)
        rv, ri = torch.topk(x, 2, dim=1)
        self.assertEqual(tv.shape, rv.shape)
        v_diff = (tv.float() - rv.float()).abs().max().item()
        self.assertLess(v_diff, 1e-3)
        self.assertTrue(torch.equal(ti, ri))

    def test_export_cuda(self):
        """Export succeeds and produces non-empty .pte."""
        with tempfile.TemporaryDirectory() as tmpdir:
            pte_path, _ = export_topk(tmpdir)
            self.assertTrue(os.path.exists(pte_path))
            self.assertGreater(os.path.getsize(pte_path), 0)

    def test_e2e_cpp_runner(self):
        """Export once, run executor_runner with multiple inputs, compare."""
        self.assertTrue(
            os.path.exists(RUNNER_PATH),
            f"executor_runner not found at {RUNNER_PATH}. "
            "Build with: cmake --build cmake-out --target executor_runner",
        )

        # Exported model: rows=4, cols=8, k=4, largest=True
        rows, cols, k = 4, 8, 4
        e2e_seeds = [0, 7, 42, 99, 123, 2024]

        with tempfile.TemporaryDirectory() as tmpdir:
            export_dir = os.path.join(tmpdir, "export")
            pte_path, model = export_topk(export_dir)
            ptd_path = os.path.join(export_dir, "aoti_cuda_blob.ptd")

            for seed in e2e_seeds:
                with self.subTest(seed=seed):
                    inputs = _make_inputs(seed, rows, cols)

                    with torch.no_grad():
                        ref_vals, ref_idx = model(*inputs)

                    run_dir = os.path.join(tmpdir, f"run_seed{seed}")
                    os.makedirs(run_dir)

                    input_files = []
                    for i, tensor in enumerate(inputs):
                        path = os.path.join(run_dir, f"{i}.bin")
                        _save_tensor(tensor, path)
                        input_files.append(path)

                    output_base = os.path.join(run_dir, "output")
                    result = _run_cpp_runner(
                        RUNNER_PATH, pte_path, ptd_path, input_files, output_base
                    )
                    failure = (
                        f"seed={seed} executor_runner failed:\n"
                        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
                    )
                    self.assertEqual(
                        result.returncode,
                        0,
                        failure,
                    )

                    cpp_vals = _load_output(
                        f"{output_base}-0.bin",
                        (rows, k),
                        torch.bfloat16,
                    )
                    cpp_idx = _load_output(
                        f"{output_base}-1.bin",
                        (rows, k),
                        torch.int64,
                    )

                    v_diff = (
                        (cpp_vals.float() - ref_vals.cpu().float()).abs().max().item()
                    )
                    self.assertLess(v_diff, 0.01, f"seed={seed}: value diff {v_diff}")
                    self.assertTrue(
                        torch.equal(cpp_idx, ref_idx.cpu()),
                        f"seed={seed}: indices mismatch\n"
                        f"  cpp: {cpp_idx}\n  ref: {ref_idx.cpu()}",
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=None)
    args, remaining = parser.parse_known_args()

    if args.output_dir:
        export_topk(args.output_dir)
    else:
        sys.argv = [sys.argv[0]] + remaining
        unittest.main()
