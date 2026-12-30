# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""q4_gs32_zpf16 KV format: the PyTorch reference against the format's defining
quantize-dequantize, and the store and tile decode against the reference bit
for bit.

* Reference (CPU): ``dequantize(quantize(x))`` equals the group-32 affine 4-bit
  QDQ written op by op, and the packed row has the documented layout.
* Store (GPU): the bytes of every row equal the CPU reference's over
  adversarial inputs (constant groups of either sign and zero, exact .5 ties in
  ``x / scale - offset``, scales halfway between fp16 values, at the fp16
  underflow clamp and past fp16's range, BF16 extremes, normals at many
  scales), at the rows the batched-sequence slot rule picks, and nowhere else.
* Tile decode (GPU): equals the reference decode for arbitrary bytes, strided
  rows and masked tails, and its MMAs equal those over the same values loaded
  as BF16 rows.
"""

import itertools
import math
import unittest

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from executorch.backends.cuda.tests.offgraph_kv_test_utils import (
    fused_k_norm_row_budget,
    inductor_rms_norms,
)
from executorch.backends.cuda.triton.kernels.quant_kv import (
    _load_q4_gs32_zpf16_tile,
    KV_FORMAT_BF16,
    KV_FORMAT_Q4_GS32_ZPF16,
    KV_FORMATS,
    q4_gs32_zpf16_kv_dequantize_reference,
    q4_gs32_zpf16_kv_packed_dim,
    q4_gs32_zpf16_kv_quantize_reference,
    q4_gs32_zpf16_kv_store,
)
from triton.language.extra import libdevice

HEAD_DIMS = (32, 64, 128, 256)


def _columns(n):
    """The store's physical column count, as the device tensor it reads."""
    return torch.tensor([n], dtype=torch.int32, device="cuda")


def _qdq(x, group_size):
    """The format's defining quantize-dequantize, op by op."""
    rows = x.float().reshape(-1, group_size)
    low = rows.amin(dim=-1, keepdim=True)
    high = rows.amax(dim=-1, keepdim=True)
    span = high - low
    span = torch.where(span > 0, span, high.abs())
    scale = span * torch.tensor(1 / 15, dtype=torch.float32)
    scale = scale.clamp_min(2**-24).to(torch.float16).float()
    offset = (low / scale).to(torch.float16).float()
    codes = torch.round(rows / scale - offset).clamp(0, 15)
    return ((codes + offset) * scale).reshape(x.shape).to(torch.bfloat16)


def _adversarial(head_dim, seed=0):
    """BF16 [N, head_dim] rows whose groups of 32 cover the format's edge cases,
    the hand-built ones first (callers keep a prefix)."""
    g = torch.Generator().manual_seed(seed)
    groups = []
    # Constant groups (span 0 -> |high|), including signed zeros.
    for c in (0.0, -0.0, 1.0, -1.0, 3.0, -7.5, 1e-6, -2e-7, 1e4, -6e4):
        groups.append(torch.full((1, 32), c))
    mixed_zero = torch.zeros(2, 32)
    mixed_zero[0, ::2] = -0.0
    mixed_zero[1, 1::2] = -0.0
    mixed_zero[:, 5] = 1.0
    groups.append(mixed_zero)
    # Exact ties in x / scale - offset: scale 1 (offset 0 and -8), scale 2.
    k = torch.arange(32, dtype=torch.float32)
    groups.append(torch.cat([torch.tensor([0.0, 15.0]), (k[:30] % 15) + 0.5])[None])
    groups.append(torch.cat([torch.tensor([-8.0, 7.0]), (k[:30] % 15) - 7.5])[None])
    groups.append(torch.cat([torch.tensor([0.0, 30.0]), 2 * (k[:30] % 15) + 1])[None])
    # Random ties x = (c - 7.5) * s in groups [-8s, 7s] (scale s, offset -8),
    # exact in BF16; only IEEE division resolves them for s not a power of two.
    s = [0.25, 2.0, 3.0, 5.0, 7.0, 11.0, 13.0, 0.375, 3 * 2**-12, 5 * 2**-20]
    s = torch.tensor(s)[:, None]
    c = torch.randint(0, 15, (s.shape[0], 30), generator=g).float()
    groups.append(torch.cat([-8 * s, 7 * s, (c - 7.5) * s], -1))
    # The same ties one lane over: the row quantizer divides even and odd
    # elements apart.
    groups += [torch.roll(ties, 1, -1) for ties in groups[-4:]]
    # Scales at the midpoint between two fp16 values, and spans whose fp16
    # scale depends on how span / 15 rounds.
    for e in (-14, -3, 0, 4, 12):
        odd = torch.arange(1, 18, 2, dtype=torch.float32)[:, None]
        c = torch.randint(0, 15, (odd.shape[0], 30), generator=g).float()
        high = torch.full_like(odd, 15.0)
        groups.append(torch.cat([-15 * odd * 2**-11, high, c], -1) * 2.0**e)
    groups.append(
        torch.tensor(
            [
                [-0.00045013427734375, 0.353515625] + [0.0] * 30,
                [-3.65625, 0.01409912109375] + [0.0] * 30,
                [-182.0, 0.87109375] + [0.0] * 30,
                [0.0, 2.2351741790771484e-06] + [0.0] * 30,
            ]
        )
    )
    # Spans just inside and past fp16's largest scale (65504 * 15), BF16 extremes.
    groups.append(
        torch.tensor(
            [
                [0.0, 978_944.0] + [1.0] * 30,
                [0.0, 982_000.0] + [1.0] * 30,
                [-5e5, 4.9e5] + [0.0] * 30,
            ]
        )
    )
    bf16 = torch.finfo(torch.bfloat16)
    groups.append(
        torch.tensor(
            [
                [bf16.max, -bf16.max] + [0.0] * 30,
                [bf16.max] * 32,
                [bf16.tiny] * 16 + [-bf16.tiny] * 16,
                [bf16.smallest_normal * 2**-7] * 32,
                [bf16.tiny, 0.0] + [bf16.tiny * 3] * 30,
            ]
        )
    )
    # Normals, and narrow groups far from zero, at many scales.
    for scale in (1e-30, 1e-7, 3e-6, 1e-4, 1e-2, 1.0, 1e2, 1e4, 6e4):
        groups.append(torch.randn(16, 32, generator=g) * scale)
        groups.append(torch.rand(4, 32, generator=g) * scale + 3 * scale)
    x = torch.cat(groups).to(torch.bfloat16).reshape(-1, 32)
    x = x[: x.shape[0] // (head_dim // 32) * (head_dim // 32)]
    return x.reshape(-1, head_dim)


def _same_bits(a, b):
    """BF16 tensors equal bit for bit, NaNs only where both are NaN (NaN
    payloads differ between CPU and CUDA)."""
    nan = a.isnan()
    return torch.equal(nan, b.isnan()) and torch.equal(
        a[~nan].view(torch.int16), b[~nan].view(torch.int16)
    )


def _same_qdq(a, b):
    """``_same_bits`` up to the sign of zero: the defining QDQ keeps the sign
    of a code that rounds to -0, which unsigned 4-bit storage cannot."""
    nan = a.isnan()
    return torch.equal(nan, b.isnan()) and bool((a[~nan] == b[~nan]).all())


def _skip_if_no_cuda() -> None:
    if not torch.cuda.is_available():
        raise unittest.SkipTest("CUDA not available")


def _codec_rows():
    """BF16 rows of two groups each: values 0..15 twice with ties at 2.5 and
    3.5, and a constant group; a -0 minimum, and an all-zero group holding a
    -0; a wide group and a tiny one."""
    x = torch.zeros(3, 64)
    x[0, :32] = torch.arange(32) % 16
    x[0, 5], x[0, 23] = 2.5, 3.5
    x[0, 32:] = -3.5
    x[1, :32] = torch.arange(32) * 0.25
    x[1, 0], x[1, 40] = -0.0, -0.0
    x[2, :32] = torch.linspace(-1000, 1000, 32)
    x[2, 32:] = torch.linspace(1e-6, 3e-6, 32)
    return x.bfloat16()


# The bytes the cache layer's reference codec (encode_row in
# extension/llm/cache/kv_codec.h) gives _codec_rows().
_CODEC_BYTES = [
    [0x10, 0x32, 0x24, 0x76, 0x98, 0xBA, 0xDC, 0xFE, 0x10, 0x32, 0x54, 0x46]
    + [0x98, 0xBA, 0xDC, 0xFE]
    + [0x00] * 16
    + [0x00, 0x3C, 0x00, 0x00, 0x77, 0x33, 0x80, 0xCB],
    [0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB]
    + [0xCC, 0xDD, 0xEE, 0xFF]
    + [0x00] * 16
    + [0x22, 0x38, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00],
    [0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB]
    + [0xCC, 0xDD, 0xEE, 0xFF, 0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x88]
    + [0x99, 0xAA, 0xBB, 0xCC, 0xED, 0xFE, 0xFF, 0xFF]
    + [0x2B, 0x58, 0x7F, 0xC7, 0x02, 0x00, 0x30, 0x48],
]


class ReferenceTest(unittest.TestCase):
    def test_dequantized_reference_is_the_defining_qdq(self) -> None:
        for head_dim in HEAD_DIMS:
            x = _adversarial(head_dim)
            actual = q4_gs32_zpf16_kv_dequantize_reference(
                q4_gs32_zpf16_kv_quantize_reference(x)
            )
            self.assertTrue(_same_qdq(actual, _qdq(x, 32)), head_dim)

    def test_row_layout(self) -> None:
        # Group 0: values 0..15 twice (scale 1, offset 0, codes = values);
        # group 1: -8 then 7, i.e. scale 1, offset -8.
        x = torch.zeros(64)
        x[:32] = torch.arange(32) % 16
        x[32:] = 7.0
        x[32] = -8.0
        row = q4_gs32_zpf16_kv_quantize_reference(x.to(torch.bfloat16))
        self.assertEqual(row.shape, (q4_gs32_zpf16_kv_packed_dim(64),))
        self.assertEqual(row.dtype, torch.uint8)
        expected_codes = [0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE] * 2
        expected_codes += [0xF0] + [0xFF] * 15
        self.assertEqual(row[:32].tolist(), expected_codes)
        # fp16 1.0 = 0x3C00, -8.0 = 0xC800, little-endian.
        self.assertEqual(row[32:].tolist(), [0, 0x3C, 0, 0, 0, 0x3C, 0, 0xC8])

    def test_scale_multiplies_by_the_fp32_reciprocal(self) -> None:
        # The scale is span / 15 as the CUDA kernels compute it, a multiply by
        # fp32(1/15); for these spans it rounds to another fp16 value than the
        # true quotient.
        for low, high in ((-182.0, 0.87109375), (0.0, 2.2351741790771484e-06)):
            x = torch.zeros(32)
            x[:2] = torch.tensor([low, high])
            row = q4_gs32_zpf16_kv_quantize_reference(x.to(torch.bfloat16))
            span = torch.tensor(high - low)
            scale = (span * torch.tensor(1 / 15)).to(torch.float16)
            self.assertNotEqual(scale.item(), (span / 15).to(torch.float16).item())
            self.assertEqual(
                row[16:18].tolist(), list(scale.reshape(1).view(torch.uint8))
            )

    def test_ties_round_to_even(self) -> None:
        x = torch.zeros(32)
        x[:6] = torch.tensor([0.0, 15.0, 0.5, 1.5, 2.5, 3.5])
        row = q4_gs32_zpf16_kv_quantize_reference(x.to(torch.bfloat16))
        self.assertEqual(row[:3].tolist(), [0xF0, 0x20, 0x42])

    def test_signed_zero_minimum_stores_positive_offset(self) -> None:
        x = torch.zeros(32, dtype=torch.bfloat16)
        x[3] = -0.0
        x[7] = 1.0
        row = q4_gs32_zpf16_kv_quantize_reference(x)
        self.assertEqual(row[18:20].tolist(), [0, 0])

    def test_reference_matches_the_cache_codec(self) -> None:
        rows = q4_gs32_zpf16_kv_quantize_reference(_codec_rows())
        self.assertEqual(rows.tolist(), _CODEC_BYTES)
        # Ties to even, and the constant group's zero point carries its value.
        expected = torch.arange(32.0) % 16
        expected[5], expected[23] = 2.0, 4.0
        decoded = q4_gs32_zpf16_kv_dequantize_reference(rows[0])
        self.assertTrue(torch.equal(decoded[:32].float(), expected))
        self.assertTrue((decoded[32:] == -3.5).all())

    def test_format_table(self) -> None:
        # The ids are the cache layer's KVStorage values, which the runtime reads.
        self.assertEqual(
            {i: f.name for i, f in KV_FORMATS.items()},
            {0: "bf16", 1: "q4_gs32_zpf16", 3: "nvfp4"},
        )
        fmt = KV_FORMATS[KV_FORMAT_Q4_GS32_ZPF16]
        self.assertEqual((fmt.storage_dtype, fmt.row_width(128)), (torch.uint8, 80))
        self.assertEqual(KV_FORMATS[KV_FORMAT_BF16].row_width(128), 128)

    def test_rejects_rows_of_other_widths(self) -> None:
        for rows in (
            torch.zeros(4, 79, dtype=torch.uint8),
            torch.zeros(4, 5, dtype=torch.uint8),
            torch.zeros(4, 80),
        ):
            with self.assertRaisesRegex(ValueError, "q4_gs32_zpf16 rows"):
                q4_gs32_zpf16_kv_dequantize_reference(rows)


class StoreTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _skip_if_no_cuda()

    def _kv(self, head_dim, heads=2, batch=1):
        """Adversarial BF16 K/V [batch, heads, T, head_dim] and their reference rows."""
        x = _adversarial(head_dim)
        tokens = x.shape[0] // (2 * heads * batch)
        x = x[: 2 * heads * batch * tokens].reshape(2, batch, heads, tokens, head_dim)
        rows = q4_gs32_zpf16_kv_quantize_reference(x)
        return x[0].cuda(), x[1].cuda(), rows[0].cuda(), rows[1].cuda()

    def _store_in_order(self, k, v, k_rows, v_rows):
        T = k.shape[2]
        pos = torch.arange(T, device="cuda")
        q4_gs32_zpf16_kv_store(
            k, v, pos, k_rows, v_rows, torch.zeros_like(pos), T, _columns(1)
        )

    def test_store_bytes_match_the_reference(self) -> None:
        for head_dim in HEAD_DIMS:
            k, v, k_ref, v_ref = self._kv(head_dim, batch=2)
            B, H, T, _ = k.shape
            k_rows = torch.zeros(
                B,
                T,
                H,
                q4_gs32_zpf16_kv_packed_dim(head_dim),
                device="cuda",
                dtype=torch.uint8,
            )
            v_rows = torch.zeros_like(k_rows)
            self._store_in_order(k, v, k_rows, v_rows)
            self.assertTrue(torch.equal(k_rows.transpose(1, 2), k_ref), head_dim)
            self.assertTrue(torch.equal(v_rows.transpose(1, 2), v_ref), head_dim)

    def test_store_bytes_are_the_cache_codecs(self) -> None:
        x = _codec_rows().cuda().reshape(1, 1, 3, 64)
        rows = torch.zeros(1, 3, 1, 40, device="cuda", dtype=torch.uint8)
        pos = torch.arange(3, device="cuda")
        q4_gs32_zpf16_kv_store(
            x, x, pos, rows, rows.clone(), torch.zeros_like(pos), 3, _columns(1)
        )
        self.assertEqual(rows[0, :, 0].tolist(), _CODEC_BYTES)

    def test_store_takes_any_input_strides(self) -> None:
        k, v, k_ref, v_ref = self._kv(128)
        B, H, T, D = k.shape
        k_bshd = k.transpose(1, 2).contiguous().transpose(1, 2)
        v_wide = torch.zeros(B, H, T, 2 * D, device="cuda", dtype=k.dtype)
        v_wide[..., ::2] = v
        k_rows = torch.zeros(B, T, H, 80, device="cuda", dtype=torch.uint8)
        v_rows = torch.zeros_like(k_rows)
        self._store_in_order(k_bshd, v_wide[..., ::2], k_rows, v_rows)
        self.assertTrue(torch.equal(k_rows.transpose(1, 2), k_ref))
        self.assertTrue(torch.equal(v_rows.transpose(1, 2), v_ref))

    def test_store_reads_sources_past_32_bit_offsets(self) -> None:
        # Token 2 of a K/V view whose tokens are 2^30 elements apart starts
        # 2^31 elements into its buffer, past what 32-bit offsets reach.
        stride = 1 << 30
        buffer = 2 * stride + 64
        torch.cuda.empty_cache()
        if torch.cuda.mem_get_info()[0] < 2 * buffer + (1 << 30):
            raise unittest.SkipTest("needs 5 GiB of free device memory")
        x = torch.empty(buffer, device="cuda", dtype=torch.bfloat16)
        x = x.as_strided((1, 1, 3, 64), (0, 0, stride, 1))
        values = torch.randn(1, 1, 3, 64, dtype=torch.bfloat16)
        x.copy_(values)
        k_rows = torch.zeros(1, 3, 1, 40, device="cuda", dtype=torch.uint8)
        v_rows = torch.zeros_like(k_rows)
        self._store_in_order(x, x, k_rows, v_rows)
        expected = q4_gs32_zpf16_kv_quantize_reference(values[0, 0]).cuda()
        self.assertTrue(torch.equal(k_rows[0, :, 0], expected))
        self.assertTrue(torch.equal(v_rows[0, :, 0], expected))

    def test_store_rows_follow_the_slot_rule(self) -> None:
        # Row (position % rows) * columns + seq_cols, wrapping negative
        # positions as torch.remainder does; rows outside the storage dropped.
        k, v, k_ref, v_ref = self._kv(64)
        T = 8
        k, v, k_ref, v_ref = k[:, :, :T], v[:, :, :T], k_ref[:, :, :T], v_ref[:, :, :T]
        dev = "cuda"
        position = torch.tensor([-9, -2, 0, 9, 18, 27, 36, 13], device=dev)
        seq_cols = torch.tensor([2, 0, 1, 1, 0, 2, 2, 1], device=dev)
        for rows, columns, S in ((8, 3, 24), (8, 3, 15), (40, 3, 120), (40, 1, 30)):
            cols = seq_cols if columns > 1 else torch.zeros_like(seq_cols)
            # One row past the storage, which a row of S must not reach.
            k_buf = torch.zeros(1, S + 1, 2, 40, device=dev, dtype=torch.uint8)
            v_buf = torch.zeros_like(k_buf)
            q4_gs32_zpf16_kv_store(
                k,
                v,
                position,
                k_buf[:, :S],
                v_buf[:, :S],
                cols,
                rows,
                _columns(columns),
            )
            target = torch.remainder(position, rows) * columns + cols
            live = target < S
            self.assertEqual(len(set(target.tolist())), T)
            for buf, ref in ((k_buf, k_ref), (v_buf, v_ref)):
                expected = torch.zeros_like(buf)
                expected[0, target[live]] = ref[0].transpose(0, 1)[live]
                self.assertTrue(torch.equal(buf, expected), (rows, columns, S))

    def test_captured_store_reads_the_current_columns(self) -> None:
        # The column count is read on the device, so one captured store writes
        # at whatever physical width the runtime sets before each replay, with
        # and without the fused K norm.
        k, v, k_ref, v_ref = self._kv(64)
        T = 8
        k, v, k_ref, v_ref = k[:, :, :T], v[:, :, :T], k_ref[:, :, :T], v_ref[:, :, :T]
        position = torch.arange(T, device="cuda") + 5
        cols = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], device="cuda")
        rows = 16
        for eps in (None, 1e-5):
            ks = torch.zeros(1, rows * 9, 2, 40, device="cuda", dtype=torch.uint8)
            vs = torch.zeros_like(ks)
            columns = _columns(9)
            q4_gs32_zpf16_kv_store(k, v, position, ks, vs, cols, rows, columns, eps)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                q4_gs32_zpf16_kv_store(k, v, position, ks, vs, cols, rows, columns, eps)
            for width in (3, 2, 9):
                ks.zero_()
                vs.zero_()
                columns.fill_(width)
                graph.replay()
                eager_k = torch.zeros_like(ks)
                eager_v = torch.zeros_like(vs)
                q4_gs32_zpf16_kv_store(
                    k, v, position, eager_k, eager_v, cols, rows, columns, eps
                )
                self.assertTrue(torch.equal(ks, eager_k), (eps, width))
                self.assertTrue(torch.equal(vs, eager_v), (eps, width))
                target = (position % rows) * width + cols
                self.assertTrue(ks[0, target].any(-1).any(-1).all())
                if eps is None:
                    self.assertTrue(
                        torch.equal(ks[0, target], k_ref[0].transpose(0, 1))
                    )
                    self.assertTrue(
                        torch.equal(vs[0, target], v_ref[0].transpose(0, 1))
                    )

    def test_store_rejects_invalid_operands(self) -> None:
        k, v, _, _ = self._kv(64)
        T = k.shape[2]
        pos = torch.arange(T, device="cuda")
        cols = torch.zeros_like(pos)
        ks = torch.zeros(1, T, 2, 40, device="cuda", dtype=torch.uint8)
        shifted = torch.zeros(T * 80 + 2, device="cuda", dtype=torch.uint8)
        shifted = shifted[2:].view(1, T, 2, 40)
        cases = {
            "fp32 K/V": lambda: q4_gs32_zpf16_kv_store(
                k.float(), v.float(), pos, ks, ks.clone(), cols, T, _columns(1)
            ),
            "row width": lambda: q4_gs32_zpf16_kv_store(
                k, v, pos, ks[..., :36], ks[..., :36].clone(), cols, T, _columns(1)
            ),
            "BF16 storage": lambda: q4_gs32_zpf16_kv_store(
                k, v, pos, ks.bfloat16(), ks.bfloat16(), cols, T, _columns(1)
            ),
            "unaligned storage": lambda: q4_gs32_zpf16_kv_store(
                k, v, pos, shifted, shifted, cols, T, _columns(1)
            ),
            "seq_cols shape": lambda: q4_gs32_zpf16_kv_store(
                k, v, pos, ks, ks.clone(), cols[:3], 8, _columns(3)
            ),
            "rows": lambda: q4_gs32_zpf16_kv_store(
                k, v, pos, ks, ks.clone(), cols, 0, _columns(1)
            ),
            "int64 columns": lambda: q4_gs32_zpf16_kv_store(
                k, v, pos, ks, ks.clone(), cols, T, _columns(1).long()
            ),
        }
        for name, store in cases.items():
            with self.subTest(name), self.assertRaisesRegex(
                ValueError, "q4_gs32_zpf16_kv_store"
            ):
                store()

    def test_store_rejects_tokens_sharing_a_row(self) -> None:
        # Their codes and scale/offset pairs would mix in the row. Column 0 of
        # two holds a sequence, column 1 is the scratch.
        k, v, _, _ = self._kv(64)
        k, v = k[:, :, :2], v[:, :, :2]
        storage = torch.zeros(1, 30, 2, 40, device="cuda", dtype=torch.uint8)
        cols = torch.zeros(2, dtype=torch.long, device="cuda")
        for position in ([3, 11], [3, -5]):
            position = torch.tensor(position, device="cuda")
            with self.assertRaisesRegex(ValueError, "two tokens write one storage row"):
                q4_gs32_zpf16_kv_store(
                    k, v, position, storage, storage.clone(), cols, 8, _columns(2)
                )
        # A row past the storage is not written, so tokens may share it.
        position = torch.tensor([20, 60], device="cuda")
        q4_gs32_zpf16_kv_store(
            k, v, position, storage, storage.clone(), cols, 40, _columns(2)
        )
        self.assertFalse(storage.any())
        # Padding tokens of a static step all write the scratch column.
        position = torch.zeros(2, dtype=torch.long, device="cuda")
        scratch = torch.ones_like(cols)
        q4_gs32_zpf16_kv_store(
            k, v, position, storage, storage.clone(), scratch, 8, _columns(2)
        )
        self.assertTrue(storage[0, 1].any())
        self.assertFalse(storage[0, 0].any() or storage[0, 2:].any())

    def test_store_rejects_columns_outside_the_layout(self) -> None:
        # Row 3's column 2 of two would be row 4's column 0, and its column -1
        # row 2's column 1: another token's slot inside the storage.
        k, v, _, _ = self._kv(64)
        k, v = k[:, :, :1], v[:, :, :1]
        storage = torch.zeros(1, 30, 2, 40, device="cuda", dtype=torch.uint8)
        position = torch.tensor([3], device="cuda")
        for col, columns in ((2, 2), (-1, 2), (0, 0)):
            cols = torch.tensor([col], device="cuda")
            with self.subTest(col=col, columns=columns), self.assertRaisesRegex(
                ValueError, r"seq_cols in \[0, columns\)"
            ):
                q4_gs32_zpf16_kv_store(
                    k, v, position, storage, storage.clone(), cols, 8, _columns(columns)
                )
        self.assertFalse(storage.any())


EPS = 1e-5


def _inductor_rms_norm(x, eps, one_row=False):
    with inductor_rms_norms(one_row) as norm:
        return norm(x, eps)


def _k_rows(kind, n, head_dim, generator):
    """BF16 [n, head_dim] K rows of one family."""
    shape = (n, head_dim)

    def randn(*size):
        return torch.randn(*size, generator=generator, device="cuda")

    def exp2(lo, hi, size):
        e = torch.randint(lo, hi, size, generator=generator, device="cuda")
        return torch.exp2(e.float())

    if kind == "normal":
        x = randn(*shape)
    elif kind == "row_scale":
        x = randn(*shape) * exp2(-40, 40, (n, 1))
    elif kind == "element_scale":
        x = randn(*shape) * exp2(-12, 12, shape)
    elif kind == "outliers":
        x = randn(*shape)
        idx = torch.randint(0, head_dim, (n, 4), generator=generator, device="cuda")
        x.scatter_(1, idx, randn(n, 4) * 60)
    elif kind == "subnormal":
        x = randn(*shape) * exp2(-140, -100, (n, 1))
    elif kind == "overflowing":
        # Squares past fp32's range.
        x = randn(*shape) * exp2(55, 70, (n, 1))
    elif kind == "bits":
        bits = torch.randint(-(2**15), 2**15, shape, generator=generator, device="cuda")
        x = bits.to(torch.int16).view(torch.bfloat16).float()
        x = torch.where(x.isfinite(), x, torch.zeros_like(x))
    else:
        x = torch.zeros(shape, device="cuda")
        x[1:] = 1.0
        x[2, 1:] = 0.0
        x[3] = torch.finfo(torch.bfloat16).max
        x[4, ::2] = -torch.finfo(torch.bfloat16).tiny
    return x.to(torch.bfloat16)


K_ROW_KINDS = (
    "normal",
    "row_scale",
    "element_scale",
    "outliers",
    "subnormal",
    "overflowing",
    "bits",
    "special",
)


def _stored(k, v, k_norm_eps=None, position=None, seq_cols=None, rows=0, columns=1):
    """Packed K/V rows of BHSD ``k``/``v`` [1, 2, T, D] stored at the slot rule's
    rows (default: token t at row t), the rest of the storage left at 0xA5."""
    T, D = k.shape[2], k.shape[3]
    if position is None:
        position = torch.arange(T, device="cuda")
        seq_cols = torch.zeros_like(position)
        rows = T + 64
    k_rows = torch.full(
        (1, 64 + T, 2, q4_gs32_zpf16_kv_packed_dim(D)),
        0xA5,
        device="cuda",
        dtype=torch.uint8,
    )
    v_rows = k_rows.clone()
    q4_gs32_zpf16_kv_store(
        k, v, position, k_rows, v_rows, seq_cols, rows, _columns(columns), k_norm_eps
    )
    return k_rows, v_rows


def _bf16_step_toward(b: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """The BF16 neighbor of ``b`` on ``target``'s side (above when equal)."""
    bits = b.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    up = target >= b.double()
    sign = bits & 0x8000
    magnitude = bits & 0x7FFF
    away = up != (sign != 0)  # away from zero: up when positive, down when negative
    stepped = sign | torch.where(away, magnitude + 1, magnitude - 1)
    from_zero = torch.where(up, 0x0001, 0x8001)
    bits = torch.where((magnitude == 0) & ~away, from_zero, stepped)
    return bits.to(torch.int16).view(torch.bfloat16)


def _summation_order_near_tie(x, normed, got, want, eps, max_ties=10) -> bool:
    """Whether the fused store's packed row ``got`` differs from ``want``, the
    unfused store of ``normed`` (another kernel's BF16 norm of the BF16 row
    ``x``), only as summing the squares in another fp32 order can make it.

    Any order sums the ``D`` squares (exact in fp32 for BF16 inputs) within
    ``D`` units in the last place (u = 2^-24) of the exact sum, so with the
    rsqrt (within 2 u), the eps add and the final multiply, each kernel's fp32
    norm lies within (D / 2 + 4) u
    of the exact one; two orders can round an element to different BF16 values
    only if its exact norm lies within that of the midpoint between them. So
    each element of ``normed`` must be a BF16 neighbor of the exact (FP64) norm,
    and ``got`` must be the bytes of ``normed`` with only elements whose exact
    norm lies within (D + 8) u (twice the bound) of such a midpoint moved to
    their other neighbor. A kernel off by more, a wrong slot or a corrupted
    byte is not explained."""
    D = x.numel()
    x64 = x.double().cpu()
    exact = x64 * torch.rsqrt((x64 * x64).mean() + eps)
    normed, got, want = normed.cpu(), got.cpu(), want.cpu()
    if not bool(exact.isfinite().all()):
        return False
    if not torch.equal(q4_gs32_zpf16_kv_quantize_reference(normed), want):
        return False
    other = _bf16_step_toward(normed, exact)
    ref64, other64 = normed.double(), other.double()
    if not bool(((exact - ref64) * (exact - other64) <= 0).all()):
        return False  # not a BF16 neighbor of the exact norm
    ties = (exact - (ref64 + other64) / 2).abs() <= (D + 8) * 2.0**-24 * exact.abs()
    for g in range(D // 32):
        bytes_g = [
            *range(16 * g, 16 * g + 16),
            *range(D // 2 + 4 * g, D // 2 + 4 * g + 4),
        ]
        if torch.equal(got[bytes_g], want[bytes_g]):
            continue
        candidates = [32 * g + i for i in range(32) if ties[32 * g + i]]
        if len(candidates) > max_ties:
            return False
        for mask in range(1, 1 << len(candidates)):
            moved = normed.clone()
            for bit, i in enumerate(candidates):
                if mask >> bit & 1:
                    moved[i] = other[i]
            if torch.equal(
                q4_gs32_zpf16_kv_quantize_reference(moved)[bytes_g], got[bytes_g]
            ):
                break
        else:
            return False
    return True


# K row kinds whose squares and sums stay in fp32's normal range: given the
# device's rsqrt, every device rounds the fused norm of these rows alike.
EXACT_K_ROW_KINDS = ("normal", "row_scale", "element_scale", "outliers")

# On gfx950 Inductor's multi-row candidates (XBLOCK 4, 8 or 16 with 2 warps, or
# 2 with 4) combine the lanes with DPP and permlane steps in orders the fused
# norm does not reproduce, and autotune picks among them by timing: at D = 256
# they store 2, 2, 2 and 1 of the 2^14 seeded "outliers" K rows differently
# from it, each a summation-order near tie (``_summation_order_near_tie``).
GFX950_D256_OUTLIER_ROWS = 4


def _order_rows_allowed(device: torch.device, head_dim: int, kind: str) -> int:
    """K rows past ``fused_k_norm_row_budget`` the comparison with Inductor may
    differ in, each a near tie: only the measured gfx950 D = 256 outliers case."""
    if torch.version.hip is None or (head_dim, kind) != (256, "outliers"):
        return 0
    arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
    return GFX950_D256_OUTLIER_ROWS if arch == "gfx950" else 0


def _matches_inductor(rows, normed, got, want, eps, budget, allowed=0) -> bool:
    """Whether the fused store's packed rows ``got`` [n, P] match ``want``, the
    unfused store of Inductor's BF16 norm ``normed`` [n, D] of BF16 ``rows``: at
    most ``budget`` rows differ, or at most ``allowed`` rows that are each a
    summation-order near tie."""
    differing = (got != want).any(-1).nonzero().flatten().tolist()
    if len(differing) <= budget:
        return True
    return len(differing) <= allowed and all(
        _summation_order_near_tie(rows[r], normed[r], got[r], want[r], eps)
        for r in differing
    )


def _fused_order_sum(rows: torch.Tensor) -> torch.Tensor:
    """quant_kv._bf16_rms_norm's fp32 sum of squares of BF16 rows [n, D], in its
    order: element pairs (2m, 2m + 1), adjacent pairs twice, then halves."""
    x = rows.float()
    s = x * x  # exact for BF16
    s = s[:, 0::2] + s[:, 1::2]
    s = s[:, 0::2] + s[:, 1::2]
    s = s[:, 0::2] + s[:, 1::2]
    while s.shape[1] > 1:
        s = s[:, : s.shape[1] // 2] + s[:, s.shape[1] // 2 :]
    return s[:, 0]


@triton.jit
def _norm_rsqrt_kernel(S, R, n, eps, D: tl.constexpr, BLOCK: tl.constexpr):
    """rsqrt(S / D + eps) as _bf16_rms_norm takes it, on this device."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    eps = eps.to(tl.float32)
    tl.store(R + i, libdevice.rsqrt(tl.load(S + i, m, 1.0) / D + eps), m)


def _device_norm_rsqrt(s: torch.Tensor, eps: float, D: int) -> torch.Tensor:
    s = s.cuda()
    r = torch.empty_like(s)
    _norm_rsqrt_kernel[(triton.cdiv(s.numel(), 1024),)](
        s, r, s.numel(), eps, D=D, BLOCK=1024
    )
    return r.cpu()


def _norm_rows(rows, s, eps, rsqrt=_device_norm_rsqrt) -> torch.Tensor:
    """Packed rows of BF16 rows [n, D] normed with fp32 sums of squares ``s``:
    rsqrt(s / D + eps) (by default this device's), times the row, rounded to
    BF16 and quantized by the reference codec."""
    rows = rows.cpu()
    r = rsqrt(s, eps, rows.shape[-1])
    normed = (rows.float() * r[:, None]).to(torch.bfloat16)
    return q4_gs32_zpf16_kv_quantize_reference(normed)


def _fused_norm_rows(rows: torch.Tensor, eps: float, **kwargs) -> torch.Tensor:
    """Packed rows the fused store must write for BF16 K rows [n, D]: the norm
    summed in the kernel's order, with this device's rsqrt."""
    return _norm_rows(rows, _fused_order_sum(rows.cpu()), eps, **kwargs)


class SummationOrderNearTieTest(unittest.TestCase):
    """The explanation ROCm rows past the fused K norm's row budget must pass
    (no GPU needed)."""

    def _case(self):
        """A BF16 row, its BF16 norm, and one element whose exact norm lies
        within the order bound of a BF16 midpoint and whose move changes the
        row's bytes."""
        g = torch.Generator().manual_seed(0)
        for _ in range(4000):
            x = torch.randn(256, generator=g).to(torch.bfloat16)
            x64 = x.double()
            exact = x64 * torch.rsqrt((x64 * x64).mean() + 1e-5)
            normed = exact.float().to(torch.bfloat16)
            other = _bf16_step_toward(normed, exact)
            mid = (normed.double() + other.double()) / 2
            for i in (
                torch.nonzero((exact - mid).abs() <= 2.0**-17 * exact.abs())
                .flatten()
                .tolist()
            ):
                moved = normed.clone()
                moved[i] = other[i]
                want = q4_gs32_zpf16_kv_quantize_reference(normed)
                got = q4_gs32_zpf16_kv_quantize_reference(moved)
                if not torch.equal(got, want):
                    return x, normed, got, want, i
        self.fail("no near tie found")

    def test_a_near_tie_move_is_explained(self) -> None:
        x, normed, got, want, _ = self._case()
        self.assertTrue(_summation_order_near_tie(x, normed, got, want, 1e-5))
        self.assertTrue(_summation_order_near_tie(x, normed, want, want, 1e-5))

    def test_other_differences_are_not_explained(self) -> None:
        x, normed, got, want, _ = self._case()
        x64 = x.double()
        exact = x64 * torch.rsqrt((x64 * x64).mean() + 1e-5)
        other = _bf16_step_toward(normed, exact)
        mid = (normed.double() + other.double()) / 2
        relative_distance = (exact - mid).abs() / exact.abs().clamp_min(1e-30)
        # Pick a far move that changes the packed row, far beyond the order bound.
        for far in (relative_distance > 2.0**-12).nonzero().flatten().tolist():
            moved = normed.clone()
            moved[far] = other[far]
            far_bytes = q4_gs32_zpf16_kv_quantize_reference(moved)
            if not torch.equal(far_bytes, want):
                break
        else:
            self.fail("no byte-changing move far from a BF16 midpoint")
        self.assertFalse(_summation_order_near_tie(x, normed, far_bytes, want, 1e-5))
        corrupted = got.clone()
        corrupted[-1] ^= 0x40  # a scale or offset byte
        self.assertFalse(_summation_order_near_tie(x, normed, corrupted, want, 1e-5))
        # A norm off by more than the summation-order bound is not a neighbor.
        off = (normed.float() * (1 + 2**-6)).to(torch.bfloat16)
        self.assertFalse(
            _summation_order_near_tie(
                x, off, got, q4_gs32_zpf16_kv_quantize_reference(off), 1e-5
            )
        )
        # Nor are bytes of another row.
        self.assertFalse(_summation_order_near_tie(x.flip(0), normed, got, want, 1e-5))


class FusedKNormChecksControlTest(unittest.TestCase):
    """On CPU stand-ins (CPU rsqrt, another summation order for Inductor), the
    two checks pass a correct fused norm and fail one with a wrong eps."""

    @staticmethod
    def _cpu_rsqrt(s, eps, D):
        return torch.rsqrt(s.float() / D + torch.tensor(eps, dtype=torch.float32))

    def test_wrong_eps_fails_the_exact_and_the_capped_checks(self) -> None:
        D, n = 256, 1 << 14
        for seed in (0, 1):
            g = torch.Generator().manual_seed(seed)
            x = torch.randn(n, D, generator=g)
            idx = torch.randint(0, D, (n, 4), generator=g)
            x = x.scatter(1, idx, torch.randn(n, 4, generator=g) * 60).bfloat16()
            correct = _fused_norm_rows(x, EPS, rsqrt=self._cpu_rsqrt)
            wrong_eps = _fused_norm_rows(x, 4 * EPS, rsqrt=self._cpu_rsqrt)
            # The exact check: the wrong eps changes stored rows.
            self.assertGreater(int((wrong_eps != correct).any(-1).sum()), 0, seed)
            # Inductor stand-in: adjacent pairs all the way down.
            s = x.float() ** 2
            while s.shape[1] > 1:
                s = s[:, 0::2] + s[:, 1::2]
            s = s[:, 0]
            want = _norm_rows(x, s, EPS, rsqrt=self._cpu_rsqrt)
            normed = (x.float() * self._cpu_rsqrt(s, EPS, D)[:, None]).bfloat16()
            budget, allowed = 1e-4 * n, GFX950_D256_OUTLIER_ROWS
            self.assertTrue(
                _matches_inductor(x, normed, correct, want, EPS, budget, allowed), seed
            )
            self.assertFalse(
                _matches_inductor(x, normed, wrong_eps, want, EPS, budget, allowed),
                seed,
            )


class FusedKNormTest(unittest.TestCase):
    """With ``k_norm_eps`` the q4_gs32_zpf16 store takes K before its gainless RMS
    norm and stores the bytes it stores for the BF16 norm of Inductor's kernel
    in the multi-row tiles its autotune usually picks for steps of more than 4
    rows: bit for bit on SM8x (verified on SM80). Inductor's one-row tile (its
    only choice for at most 4 rows) and eager ``F.rms_norm`` sum the squares
    in other orders and round about 2e-4 of random rows' BF16 K differently,
    which changes the stored bytes of about 2e-5 of rows, by at most one
    quantization step. On SM120 Inductor's multi-row candidates (XBLOCK 8 and
    32, 2 warps) sum the lanes in yet another order: about 2e-5 of rows differ
    there at D = 128 and up to about 1e-4 at D = 256, so that architecture is
    held to 1e-3 of the rows and the others, unverified, to 1e-4. On gfx950
    Inductor's candidates sum in orders of their own (see
    ``GFX950_D256_OUTLIER_ROWS``). Independently of Inductor, the store must
    write exactly its own order's norm (``test_store_is_the_fused_order_norm``)."""

    @classmethod
    def setUpClass(cls) -> None:
        _skip_if_no_cuda()

    def _kv(self, kind, n, head_dim, seed=0):
        g = torch.Generator(device="cuda").manual_seed(seed)
        k = _k_rows(kind, n, head_dim, g)
        v = torch.randn(n, head_dim, generator=g, device="cuda").bfloat16()
        # The step's K and V as the projections give them: [B, T, H, D] views.
        wide = torch.zeros(n // 2, 3 * 2 * head_dim, device="cuda", dtype=k.dtype)
        wide[:, : 2 * head_dim] = k.view(n // 2, -1)
        wide[:, 2 * head_dim : 4 * head_dim] = v.view(n // 2, -1)
        k = wide[None, :, : 2 * head_dim].unflatten(-1, (2, head_dim))
        v = wide[None, :, 2 * head_dim : 4 * head_dim].unflatten(-1, (2, head_dim))
        return k, v

    def test_store_matches_the_prefill_norm(self) -> None:
        for head_dim, kind in itertools.product(HEAD_DIMS, K_ROW_KINDS):
            n = 1 << 20 if head_dim == 128 else 1 << 14
            k, v = self._kv(kind, n, head_dim)
            normed = _inductor_rms_norm(k, EPS)
            fused = _stored(k.transpose(1, 2), v.transpose(1, 2), EPS)
            unfused = _stored(normed.transpose(1, 2), v.transpose(1, 2))
            budget = fused_k_norm_row_budget(n)
            T, P = k.shape[1], fused[0].shape[-1]
            for index, (got, want) in enumerate(zip(fused, unfused)):
                got, want = got[0, :T].reshape(-1, P), want[0, :T].reshape(-1, P)
                allowed = (
                    _order_rows_allowed(k.device, head_dim, kind) if index == 0 else 0
                )
                self.assertTrue(
                    _matches_inductor(
                        k.reshape(-1, head_dim),
                        normed.reshape(-1, head_dim),
                        got,
                        want,
                        EPS,
                        budget,
                        allowed,
                    ),
                    (head_dim, kind, index, int((got != want).any(-1).sum()), budget),
                )

    def test_store_is_the_fused_order_norm(self) -> None:
        """On any device the fused store writes exactly the norm summed in its
        fixed order with the device's rsqrt, for K rows whose squares and sums
        stay in fp32's normal range, and V without a norm."""
        for head_dim, kind in itertools.product(HEAD_DIMS, EXACT_K_ROW_KINDS):
            k, v = self._kv(kind, 1 << 14, head_dim)
            fused = _stored(k.transpose(1, 2), v.transpose(1, 2), EPS)
            plain = _stored(k.transpose(1, 2), v.transpose(1, 2))
            want = _fused_norm_rows(k.reshape(-1, head_dim), EPS)
            got = fused[0][0, : k.shape[1]].reshape(want.shape).cpu()
            self.assertEqual(int((got != want).any(-1).sum()), 0, (head_dim, kind))
            self.assertTrue(torch.equal(fused[1], plain[1]), (head_dim, kind))

    def test_decode_tile_and_eager_differ_in_few_rows(self) -> None:
        n = 1 << 20
        for kind in ("normal", "outliers"):
            k, v = self._kv(kind, n, 128, seed=1)
            fused = _stored(k.transpose(1, 2), v.transpose(1, 2), EPS)[0]
            for name, normed in (
                ("decode tile", _inductor_rms_norm(k, EPS, one_row=True)),
                ("eager", F.rms_norm(k, (128,), None, EPS)),
            ):
                other = _stored(normed.transpose(1, 2), v.transpose(1, 2))[0]
                rows = int((fused != other).flatten(2).any(-1).sum())
                self.assertLess(rows, 1e-4 * n, (kind, name))
                if name == "decode tile":
                    # The pinned tile is the one compiled (about 20 rows).
                    self.assertGreater(rows, 0, kind)

    def test_fused_store_follows_the_slot_rule(self) -> None:
        # Distinct rows of a 3-column storage over 112 rows: positions lapping
        # a ring of 64 or 112 rows, negative ones included; rows past the
        # storage are dropped.
        T = 48
        k, v = self._kv("normal", 2 * T, 64)
        k, v = k.transpose(1, 2), v.transpose(1, 2)
        normed = _inductor_rms_norm(k.transpose(1, 2), EPS).transpose(1, 2)
        g = torch.Generator(device="cuda").manual_seed(3)
        seq_cols = torch.randint(0, 3, (T,), generator=g, device="cuda")
        for rows in (64, 112):
            lap = torch.randint(-1, 3, (T,), generator=g, device="cuda")
            position = torch.randperm(rows, generator=g, device="cuda")[:T] + rows * lap
            step = (position, seq_cols, rows, 3)
            fused = _stored(k, v, EPS, *step)
            unfused = _stored(normed, v, None, *step)
            for got, want in zip(fused, unfused):
                self.assertTrue(torch.equal(got, want), rows)

    def test_rejects_eps_it_cannot_apply(self) -> None:
        k, v = self._kv("normal", 8, 64)
        for eps in (-1.0, math.nan):
            with self.assertRaisesRegex(ValueError, "q4_gs32_zpf16_kv_store"):
                _stored(k.transpose(1, 2), v.transpose(1, 2), eps)
        k, v = self._kv("normal", 8, 512)
        _stored(k.transpose(1, 2), v.transpose(1, 2))
        with self.assertRaisesRegex(ValueError, "at most 256 with k_norm_eps"):
            _stored(k.transpose(1, 2), v.transpose(1, 2), EPS)


# Compiles the fused-K-norm store for one GPU target in a fresh interpreter (its
# own Triton cache), with quant_kv's HIP switch set as that target's PyTorch
# build sets it; Triton needs no GPU for this.
_COMPILE_STORE = """
import sys
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from executorch.backends.cuda.triton.kernels import quant_kv

backend, arch, warp_size = sys.argv[1], sys.argv[2], int(sys.argv[3])
quant_kv._HIP = tl.constexpr(backend == "hip")
signature = {"K_ptr": "*bf16", "V_ptr": "*bf16", "POS_ptr": "*i64",
             "COL_ptr": "*i64", "COLUMNS_ptr": "*i32", "KS": "*u8", "VS": "*u8"}
for side in "kv":
    signature |= {f"stride_{side}{d}": "i64" for d in "bhtd"}
signature |= {name: "i32" for name in ("H", "S", "rows")}
signature |= {"eps": "fp32", "NORM_K": "constexpr", "D": "constexpr",
              "ROW": "constexpr"}
for D in (32, 128, 256):
    source = ASTSource(
        quant_kv._q4_gs32_zpf16_kv_store_kernel,
        signature,
        {"NORM_K": True, "D": D, "ROW": D // 2 + D // 8},
    )
    target = GPUTarget(backend, int(arch) if backend == "cuda" else arch, warp_size)
    kernel = triton.compile(source, target=target, options={"num_warps": 1})
    print(D, "rsqrt" in kernel.asm["ttir"])
"""


class FusedKNormCompileTest(unittest.TestCase):
    """The store with the fused K norm compiles for CUDA and for ROCm: Triton's
    HIP libdevice has no ``mul_rn``, so the norm's squares take an FMA there."""

    def _compile(self, backend: str, arch: str, warp_size: int) -> None:
        import os
        import subprocess
        import sys
        import tempfile

        from triton.backends import backends

        triton_backend = {"hip": "amd", "cuda": "nvidia"}[backend]
        if triton_backend not in backends:
            self.skipTest(f"Triton has no {triton_backend} backend")
        with tempfile.TemporaryDirectory() as cache:
            env = dict(os.environ, TRITON_CACHE_DIR=cache)
            result = subprocess.run(
                [sys.executable, "-c", _COMPILE_STORE, backend, arch, str(warp_size)],
                env=env,
                capture_output=True,
                text=True,
            )
        self.assertEqual(result.returncode, 0, result.stderr[-4000:])
        self.assertEqual(
            result.stdout.split(), ["32", "True", "128", "True", "256", "True"]
        )

    def test_compiles_for_rocm_gfx950(self) -> None:
        self._compile("hip", "gfx950", 64)

    def test_compiles_for_cuda_sm80(self) -> None:
        self._compile("cuda", "80", 32)


@triton.jit
def _decode_tile_kernel(
    ROWS,
    OUT,
    n_rows,
    stride_n,
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    tile = _load_q4_gs32_zpf16_tile(ROWS, offs, offs < n_rows, stride_n, BLOCK_N, D)
    tl.store(OUT + offs[:, None] * D + tl.arange(0, D)[None, :], tile)


@triton.jit
def _dot_tile_kernel(
    Q,
    ROWS,
    OUT,
    stride_n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
    Q4_GS32_ZPF16: tl.constexpr,
):
    rows = tl.arange(0, BLOCK_M)
    offs = tl.arange(0, BLOCK_N)
    q = tl.load(Q + rows[:, None] * D + tl.arange(0, D)[None, :])
    if Q4_GS32_ZPF16:
        tile = _load_q4_gs32_zpf16_tile(
            ROWS, offs, offs < BLOCK_N, stride_n, BLOCK_N, D
        )
    else:
        tile = tl.load(ROWS + offs[:, None] * stride_n + tl.arange(0, D)[None, :])
    qk = tl.dot(q, tl.trans(tile))
    tl.store(OUT + rows[:, None] * BLOCK_N + offs[None, :], qk)
    pv = tl.dot(qk.to(tl.bfloat16), tile)
    out = OUT + BLOCK_M * BLOCK_N + rows[:, None] * D + tl.arange(0, D)[None, :]
    tl.store(out, pv)


class TileDecodeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _skip_if_no_cuda()

    def _decode(self, rows, D, n_rows, block_n=16):
        grid = triton.cdiv(n_rows, block_n)
        out = torch.full((grid * block_n, D), 7.0, device="cuda", dtype=torch.bfloat16)
        _decode_tile_kernel[(grid,)](
            rows, out, n_rows, rows.stride(0), BLOCK_N=block_n, D=D
        )
        return out

    def test_decode_matches_the_reference_for_any_bytes(self) -> None:
        g = torch.Generator().manual_seed(3)
        for head_dim in HEAD_DIMS:
            n = 77
            width = q4_gs32_zpf16_kv_packed_dim(head_dim)
            rows = torch.randint(0, 256, (n, width), generator=g, dtype=torch.uint8)
            expected = q4_gs32_zpf16_kv_dequantize_reference(rows)
            out = self._decode(rows.cuda(), head_dim, n)
            self.assertTrue(_same_bits(out[:n].cpu(), expected), head_dim)
            self.assertFalse(out[n:].any())

    def test_products_match_the_dequantized_bf16_tile(self) -> None:
        # Q.K^T and P.V over the decoded tile equal the same MMAs over its
        # values loaded as BF16 rows, bit for bit, across tile shapes.
        torch.manual_seed(5)
        block_m = 16
        for head_dim, block_n, num_warps in itertools.product(
            (64, 128), (32, 64, 128), (4, 8)
        ):
            x = torch.randn(block_n, head_dim, device="cuda", dtype=torch.bfloat16)
            rows = q4_gs32_zpf16_kv_quantize_reference(x)
            values = q4_gs32_zpf16_kv_dequantize_reference(rows)
            q = torch.randn(block_m, head_dim, device="cuda", dtype=torch.bfloat16)
            outs = []
            for tile, q4_gs32_zpf16 in ((rows, True), (values, False)):
                out = torch.empty(
                    block_m * (block_n + head_dim), device="cuda", dtype=torch.float32
                )
                _dot_tile_kernel[(1,)](
                    q,
                    tile,
                    out,
                    tile.stride(0),
                    BLOCK_M=block_m,
                    BLOCK_N=block_n,
                    D=head_dim,
                    Q4_GS32_ZPF16=q4_gs32_zpf16,
                    num_warps=num_warps,
                )
                outs.append(out)
            self.assertTrue(torch.equal(*outs), (head_dim, block_n, num_warps))

    def test_decode_of_stored_rows_is_the_defining_qdq(self) -> None:
        for head_dim in HEAD_DIMS:
            x = _adversarial(head_dim, seed=4)
            rows = q4_gs32_zpf16_kv_quantize_reference(x)
            # Strided rows: every other row of a [N, 2, width] buffer.
            buf = torch.zeros(rows.shape[0], 2, rows.shape[1], dtype=torch.uint8)
            buf[:, 1] = rows
            buf = buf.cuda()[:, 1]
            out = self._decode(buf, head_dim, rows.shape[0], 32)
            expected = _qdq(x, 32)
            self.assertTrue(_same_qdq(out[: rows.shape[0]].cpu(), expected), head_dim)
