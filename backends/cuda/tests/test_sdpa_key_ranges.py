# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from executorch.backends.cuda.triton.kernels.sdpa_key_ranges import (
    _sdpa_key_ranges_kernel,
    _tiles,
    sdpa_key_ranges,
)
from torch._dynamo.exc import UserError
from torch._subclasses.fake_tensor import FakeTensorMode


def _windows(lengths, device="cuda"):
    """Key ranges and the equivalent dense mask of block-diagonal windows."""
    ranges = []
    start = 0
    for length in lengths:
        ranges += [(start, start + length)] * length
        start += length
    ranges = torch.tensor(ranges, dtype=torch.int32, device=device).view(-1, 2)
    keys = torch.arange(start, device=device)
    mask = (keys >= ranges[:, :1]) & (keys < ranges[:, 1:])
    return ranges, mask


def _reference(q, k, v, mask, scale):
    groups = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(groups, dim=1)
    v = v.repeat_interleave(groups, dim=1)
    return F.scaled_dot_product_attention(
        q.float(), k.float(), v.float(), attn_mask=mask, scale=scale
    )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class SdpaKeyRangesTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def _qkv(self, length, heads=4, kv_heads=None, dim=96, dtype=torch.bfloat16):
        kv_heads = kv_heads or heads

        def make(h):
            return torch.randn(1, h, length, dim, device="cuda", dtype=dtype)

        return make(heads), make(kv_heads), make(kv_heads)

    def _check(self, q, k, v, ranges, mask, atol=2e-2):
        scale = q.shape[-1] ** -0.5
        out = sdpa_key_ranges(q, k, v, ranges, scale)
        self.assertEqual(out.shape, q.shape)
        self.assertEqual(out.dtype, q.dtype)
        torch.testing.assert_close(
            out.float(), _reference(q, k, v, mask, scale), atol=atol, rtol=0
        )
        return out

    def test_block_diagonal_windows(self):
        for lengths in (
            [1],
            [4],
            [5, 3],
            [1024, 1024, 64, 1024, 32],
            [17, 200, 1, 129, 64],
            # Two images' windows back to back.
            [1024, 512, 960, 1024, 96, 4],
        ):
            with self.subTest(lengths=lengths):
                ranges, mask = _windows(lengths)
                self._check(*self._qkv(sum(lengths)), ranges, mask)

    def test_head_dims_and_grouped_heads(self):
        ranges, mask = _windows([300, 77, 150])
        for dim, heads, kv_heads in (
            (8, 2, 2),
            (64, 4, 4),
            (80, 4, 2),
            (128, 8, 1),
            (256, 2, 2),
        ):
            with self.subTest(dim=dim, heads=heads, kv_heads=kv_heads):
                self._check(
                    *self._qkv(527, heads=heads, kv_heads=kv_heads, dim=dim),
                    ranges,
                    mask,
                )

    def test_float16(self):
        ranges, mask = _windows([100, 28])
        self._check(*self._qkv(128, dtype=torch.float16), ranges, mask, atol=5e-3)

    def test_without_ranges_every_row_sees_every_key(self):
        q, k, v = self._qkv(1100)
        out = self._check(q, k, v, None, None)
        full = torch.tensor([[0, 1100]], dtype=torch.int32, device="cuda")
        self.assertTrue(
            torch.equal(
                out,
                sdpa_key_ranges(q, k, v, full.expand(1100, 2).contiguous(), 96**-0.5),
            )
        )

    def test_overlapping_and_empty_ranges(self):
        length = 300
        lo = torch.randint(0, length, (length,), device="cuda")
        hi = lo + torch.randint(0, 200, (length,), device="cuda")
        hi[::7] = lo[::7]
        ranges = torch.stack([lo, hi], dim=1).to(torch.int32)
        # A query tile whose rows all see nothing visits no key tile.
        ranges[128:256] = 0
        self.assertTrue(self._check_rows(*self._qkv(length), ranges).any())

    def _check_rows(self, q, k, v, ranges, values_seen=None):
        """Rows that see keys match the dense reference over ``values_seen``
        (default ``v``); rows that see none are zeros."""
        scale = q.shape[-1] ** -0.5
        out = sdpa_key_ranges(q, k, v, ranges, scale)
        keys = torch.arange(k.shape[2], device=ranges.device)
        mask = (keys >= ranges[:, :1]) & (keys < ranges[:, 1:])
        empty = ~mask.any(dim=1)
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(
            torch.equal(out[:, :, empty], torch.zeros_like(out[:, :, empty]))
        )
        expected = _reference(
            q, k, v if values_seen is None else values_seen, mask, scale
        )
        torch.testing.assert_close(
            out[:, :, ~empty].float(), expected[:, :, ~empty], atol=2e-2, rtol=0
        )
        return empty

    def test_skips_key_tiles_outside_the_ranges(self):
        # Each 128-row query tile sees one 128-key tile; the values between
        # them are NaN, which reach the output if a tile visits them. Empty
        # rows must not widen their tile's key span either: one in the first
        # tile ends past it, and the second tile's include its first row.
        q, _, _ = self._qkv(256)
        _, k, v = self._qkv(512)
        lo = torch.where(torch.arange(256, device="cuda") < 128, 0, 384)
        ranges = torch.stack([lo, lo + 128], dim=1).to(torch.int32)
        ranges[5] = torch.tensor([300, 300])
        ranges[128] = torch.tensor([0, 0])
        ranges[130] = torch.tensor([0, 0])
        ranges[131] = torch.tensor([600, 700])
        ranges[132] = torch.tensor([50, 20])
        seen = v.clone()
        v[:, :, 128:384] = float("nan")
        seen[:, :, 128:384] = 0
        empty = self._check_rows(q, k, v, ranges, values_seen=seen)
        self.assertEqual(empty.nonzero().flatten().tolist(), [5, 128, 130, 131, 132])

    def test_empty_rows_ignore_the_values_their_tile_visits(self):
        # Row 5's tile visits keys from 0 on, where V is NaN or Inf outside
        # every range.
        q, _, _ = self._qkv(128)
        _, k, v = self._qkv(256)
        ranges = torch.tensor([[100, 228]], dtype=torch.int32, device="cuda")
        ranges = ranges.repeat(128, 1)
        ranges[5] = 0
        v[:, :, :50] = float("nan")
        v[:, :, 50:100] = float("inf")
        out = sdpa_key_ranges(q, k, v, ranges, 1.0)
        self.assertTrue(torch.equal(out[:, :, 5], torch.zeros_like(out[:, :, 5])))

    def test_clips_ranges(self):
        ranges = torch.tensor(
            [
                [-5, 64],
                [-100, -1],
                [500, 9999],
                [512, 600],
                [600, 700],
                [50, 20],
                [7, 7],
                [0, 512],
            ],
            dtype=torch.int32,
            device="cuda",
        ).repeat(32, 1)
        q, _, _ = self._qkv(256)
        _, k, v = self._qkv(512)
        empty = self._check_rows(q, k, v, ranges)
        self.assertEqual(
            empty[:8].tolist(), [False, True, False, True, True, True, True, False]
        )

    def test_batches_strides_and_longer_keys(self):
        # Two batches in the [B, L, H, D] layout attention projections produce,
        # with more keys than queries.
        q, k, v = (
            torch.randn(
                2, length, 4, 80, device="cuda", dtype=torch.bfloat16
            ).transpose(1, 2)
            for length in (300, 500, 500)
        )
        lo = torch.randint(0, 400, (300,), device="cuda")
        ranges = torch.stack([lo, lo + 100], dim=1).to(torch.int32)
        keys = torch.arange(500, device="cuda")
        self._check(q, k, v, ranges, (keys >= lo[:, None]) & (keys < lo[:, None] + 100))
        self._check(q, k, v, None, None)

    def _assert_rejected(self, q, k, v, ranges, message):
        """Both the op and its fake implementation, which export traces on
        host tensors, refuse the inputs with ``message``."""
        for fake in (False, True):
            with self.subTest(fake=fake), self.assertRaisesRegex(ValueError, message):
                if fake:
                    with FakeTensorMode(allow_non_fake_inputs=True) as mode:
                        torch.ops.triton.sdpa_key_ranges(
                            *(mode.from_tensor(t) for t in (q, k, v)),
                            None if ranges is None else mode.from_tensor(ranges),
                            1.0,
                        )
                else:
                    sdpa_key_ranges(q, k, v, ranges, 1.0)

    def test_rejects_bad_ranges(self):
        q, k, v = self._qkv(16)
        ranges, _ = _windows([16])
        for bad, message in (
            (ranges.long(), "Int32"),
            (ranges[:8], "L_q rows"),
            (ranges[:, :1], "two columns"),
            (ranges.t().contiguous().t(), "key_ranges must be contiguous"),
            (
                torch.zeros(16, 3, dtype=torch.int32, device="cuda")[:, :2],
                "key_ranges must be contiguous",
            ),
            (ranges.cpu(), "the query's device"),
        ):
            with self.subTest(shape=bad.shape, stride=bad.stride()):
                self._assert_rejected(q, k, v, bad, message)

    def test_rejects_bad_query_key_value(self):
        q, k, v = self._qkv(16)
        with self.assertRaisesRegex(ValueError, "CUDA tensors"):
            sdpa_key_ranges(q.cpu(), k.cpu(), v.cpu(), None, 1.0)
        strided = self._qkv(16, dim=192)[0][..., ::2]
        dtype = "share a bfloat16 or float16 dtype"
        for args, message in (
            ((q, k, v.half()), dtype),
            ((q, k.half(), v), dtype),
            ((q.float(), k.float(), v.float()), dtype),
            ((q, k, v.cpu()), "one device"),
            ((q, k[0], v[0]), r"\[B, H, L, D\]"),
            ((q, k, v[:, :, :8]), "one shape"),
            ((q, k[..., :8], v[..., :8]), "the query's head size"),
            ((q, k[:, :0], v[:, :0]), "have a head"),
            ((q, k[:, :3], v[:, :3]), "multiple of the KV heads"),
            ((q, k.expand(2, -1, -1, -1), v.expand(2, -1, -1, -1)), "query's batch"),
            ((strided, k, v), "head dimension must be contiguous"),
            ((q, strided, v), "head dimension must be contiguous"),
            ((q, k, strided), "head dimension must be contiguous"),
            (self._qkv(16, dim=264), "at most 256"),
            ((q[:, :1].expand(1, 65536, -1, -1), k, v), "at most 65535"),
        ):
            with self.subTest(args=[(t.dtype, t.shape, t.stride()) for t in args]):
                self._assert_rejected(*args, None, message)

    @unittest.skipUnless(torch.cuda.device_count() > 1, "two GPUs required")
    def test_rejects_tensors_on_two_devices(self):
        q, k, v = self._qkv(16)
        with self.assertRaises(ValueError):
            sdpa_key_ranges(q, k, v.to("cuda:1"), None, 1.0)

    def test_rejects_heads_past_32_bit_offsets(self):
        def rows(length, stride=2**14):
            return torch.empty_strided(
                (1, 1, length, 128),
                (0, 0, stride, 1),
                device="cuda",
                dtype=torch.bfloat16,
            )

        with FakeTensorMode():
            sdpa_key_ranges(*[rows(2**17 - 1)] * 3, None, 1.0)
            # The query alone, and a short query over keys or values alone.
            for q, k, v in (
                (rows(2**17), rows(2**17, 128), rows(2**17, 128)),
                (rows(16), rows(2**17), rows(2**17, 128)),
                (rows(16), rows(2**17, 128), rows(2**17)),
            ):
                with self.subTest(q=q.shape, k=k.shape), self.assertRaisesRegex(
                    ValueError, r"2\*\*31"
                ):
                    sdpa_key_ranges(q, k, v, None, 1.0)

    def test_batch_offsets_past_2_31_elements(self):
        size = 2**31 + 2**10
        if torch.cuda.mem_get_info()[0] < 2 * size + 2**28:
            self.skipTest("needs 4.25 GiB of free GPU memory")
        # A batch stride under 2**31, which Triton passes as int32.
        q = torch.empty(size, device="cuda", dtype=torch.bfloat16).as_strided(
            (3, 1, 16, 64), (2**30, 0, 64, 1)
        )
        q.copy_(torch.randn(q.shape, device="cuda"))
        self._check(q, q, q, None, None)

    def test_export_keeps_the_checks_on_symbolic_sizes(self):
        from torch.export import Dim, export

        class Attention(torch.nn.Module):
            def forward(self, q, k, v, ranges):
                return torch.ops.triton.sdpa_key_ranges(q, k, v, ranges, 1.0)

        q, k, v = (torch.randn(2, 2, 300, 64, dtype=torch.bfloat16) for _ in range(3))
        ranges = torch.zeros(300, 2, dtype=torch.int32)
        batch, kv_batch = Dim("batch", max=8), Dim("kv_batch", max=8)
        length, kv_length, rows = (Dim(n, max=1024) for n in ("l", "kv_l", "rows"))
        for shapes in (
            ({2: length}, {2: length}, {2: length}, {0: rows}),
            ({2: length}, {2: kv_length}, {2: length}, {0: length}),
            ({0: batch}, {0: kv_batch}, {0: kv_batch}, None),
        ):
            with self.subTest(shapes=shapes):
                with self.assertRaisesRegex(UserError, "must always be equal"):
                    export(
                        Attention(),
                        (q, k, v, ranges),
                        dynamic_shapes=shapes,
                        strict=True,
                    )
        # At 2 heads of 64, the fused projection's rows span 384 elements.
        with self.assertRaisesRegex(UserError, "max=5592405"):
            export(
                _WindowAttention(heads=2, dim=64, window=96),
                (torch.randn(300, 384),),
                dynamic_shapes=({0: Dim("length")},),
                strict=True,
            )


class _WindowAttention(torch.nn.Module):
    """Attention over windows of ``window`` tokens, with the ranges built in
    the graph from the sequence length, or over all tokens without a
    ``window``."""

    def __init__(self, heads, dim, window):
        super().__init__()
        self.heads, self.dim, self.window = heads, dim, window

    def forward(self, x):
        # x: Float[L, 3 * heads * dim]
        length = x.shape[0]
        q, k, v = (
            t.view(1, length, self.heads, self.dim).transpose(1, 2)
            for t in x.to(torch.bfloat16).chunk(3, dim=1)
        )
        ranges = None
        if self.window is not None:
            lo = torch.arange(length, device=x.device) // self.window * self.window
            hi = torch.clamp(lo + self.window, max=length)
            ranges = torch.stack([lo, hi], dim=1).to(torch.int32)
        out = torch.ops.triton.sdpa_key_ranges(q, k, v, ranges, self.dim**-0.5)
        return out.transpose(1, 2).reshape(length, -1).float()


def _execute(program, inputs):
    """Runs forward of a lowered program once per input, as an app would."""
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "model.pte")
        with open(path, "wb") as f:
            program.write_to_file(f)
        program.write_tensor_data_to_file(directory)
        runner = os.environ.get("RUN_CUDA_PROGRAM")
        if runner:
            # Buck runs CUDA's AOTI shims separately from LibTorch's symbols.
            first, second = inputs
            np.save(os.path.join(directory, "input.npy"), first.numpy())
            np.save(os.path.join(directory, "input2.npy"), second.numpy())
            subprocess.run([runner, directory], check=True)
            return [
                torch.from_numpy(np.load(os.path.join(directory, name)))
                for name in ("output.npy", "output2.npy")
            ]

        from executorch.runtime import Runtime

        (data,) = [
            os.path.join(directory, name)
            for name in os.listdir(directory)
            if name.endswith(".ptd")
        ]
        method = Runtime.get().load_program(path, data_path=data).load_method("forward")
        return [method.execute([x])[0] for x in inputs]


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
@unittest.skipIf(
    torch.version.hip is not None,
    "loads through the Python runtime, which the ROCm build does not include",
)
class SdpaKeyRangesExportTest(unittest.TestCase):
    def test_lowers_with_a_dynamic_sequence_length(self):
        torch.manual_seed(0)
        for window in (96, None):
            with self.subTest(window=window):
                self._lower_and_run(
                    _WindowAttention(heads=2, dim=64, window=window).eval()
                )

    def _lower_and_run(self, module):
        from executorch.backends.cuda.cuda_backend import CudaBackend
        from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
        from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower
        from torch.export import Dim, export

        length = Dim("length", min=1, max=1024)
        # Traced on the host, as models are, before lowering moves it to the GPU.
        with torch.no_grad():
            exported = export(
                module,
                (torch.randn(300, 384),),
                dynamic_shapes=({0: length},),
                strict=True,
            )
        program = to_edge_transform_and_lower(
            exported,
            partitioner=[
                CudaPartitioner(
                    [CudaBackend.generate_method_name_compile_spec("forward")]
                )
            ],
            compile_config=EdgeCompileConfig(
                _check_ir_validity=False, _skip_dim_order=True
            ),
        ).to_executorch()

        inputs = [torch.randn(n, 384) for n in (200, 517)]
        for x, output in zip(inputs, _execute(program, inputs)):
            with torch.no_grad():
                expected = module(x.cuda()).cpu()
            self.assertEqual(output.shape, expected.shape)
            torch.testing.assert_close(output, expected, atol=1e-2, rtol=0)


@triton.jit
def _with_fp64_scale(
    q, k, v, o, ranges, H, LQ, LK, D, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10,
    s11, scale, NUM_GROUPS: tl.constexpr, BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):  # fmt: skip
    _sdpa_key_ranges_kernel(
        q, k, v, o, ranges, H, LQ, LK, D, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9,
        s10, s11, scale.to(tl.float64), NUM_GROUPS, True, BLOCK_M, BLOCK_N,
        BLOCK_D,
    )  # fmt: skip


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class SdpaKeyRangesCompileTest(unittest.TestCase):
    """Inductor and AOTI can hand the kernel its float scale as fp64."""

    def setUp(self):
        torch.manual_seed(0)

    def test_kernel_takes_an_fp64_scale(self):
        q, k, v = (
            torch.randn(1, 2, 300, 64, device="cuda", dtype=torch.bfloat16)
            for _ in range(3)
        )
        ranges, mask = _windows([96, 96, 96, 12])
        out = torch.empty_like(q)
        block_m, block_n, num_warps, num_stages = _tiles(
            64, torch.version.hip is not None
        )
        _with_fp64_scale[(triton.cdiv(300, block_m), 2)](
            q, k, v, out, ranges, 2, 300, 300, 64,
            *q.stride()[:3], *k.stride()[:3], *v.stride()[:3], *out.stride()[:3],
            0.125, NUM_GROUPS=1, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_D=64,
            num_warps=num_warps, num_stages=num_stages,
        )  # fmt: skip
        torch.testing.assert_close(
            out.float(), _reference(q, k, v, mask, 0.125), atol=2e-2, rtol=0
        )

    def test_torch_compile_fullgraph(self):
        for window in (96, None):
            module = _WindowAttention(heads=2, dim=64, window=window).eval()
            compiled = torch.compile(module, fullgraph=True)
            for length in (200, 517):
                x = torch.randn(length, 384, device="cuda")
                with self.subTest(window=window, length=length), torch.no_grad():
                    torch.testing.assert_close(
                        compiled(x), module(x), atol=1e-2, rtol=0
                    )

    def test_aoti_compile_and_package(self):
        from executorch.export.utils import is_fbcode
        from torch.export import Dim, export

        for dynamic, window in ((False, 96), (True, 96), (True, None)):
            module = _WindowAttention(heads=2, dim=64, window=window).eval()
            with self.subTest(
                dynamic=dynamic, window=window
            ), tempfile.TemporaryDirectory() as d:
                shapes = ({0: Dim("length", min=1, max=1024)},) if dynamic else None
                with torch.no_grad():
                    exported = export(
                        module,
                        (torch.randn(300, 384, device="cuda"),),
                        dynamic_shapes=shapes,
                        strict=True,
                    )
                torch._inductor.aoti_compile_and_package(
                    exported, package_path=os.path.join(d, "model.pt2")
                )
                if is_fbcode():
                    # Running the program is skipped in fbcode.
                    continue
                inputs = [
                    torch.randn(n, 384, device="cuda")
                    for n in ((200, 517) if dynamic else (300,))
                ]
                torch.save(inputs, os.path.join(d, "inputs.pt"))
                # In a fresh process: once the ExecuTorch CUDA backend is
                # loaded, its AOTI shims shadow LibTorch's.
                subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        "import sys, torch; d = sys.argv[1]; "
                        "run = torch._inductor.aoti_load_package(d + '/model.pt2'); "
                        "inputs = torch.load(d + '/inputs.pt', weights_only=True); "
                        "torch.save([run(x) for x in inputs], "
                        "d + '/outputs.pt')",
                        d,
                    ],
                    check=True,
                )
                outputs = torch.load(os.path.join(d, "outputs.pt"), weights_only=True)
                for x, output in zip(inputs, outputs):
                    with torch.no_grad():
                        torch.testing.assert_close(output, module(x), atol=1e-2, rtol=0)


if __name__ == "__main__":
    unittest.main()
