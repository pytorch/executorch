# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Comprehensive tests for the Triton SDPA kernel.

Tests MHA, GQA, MQA with various head dims, sequence lengths, causal/non-causal,
and bool masks. Reference outputs are computed using torch SDPA with expanded KV
heads (for GQA/MQA) in float32 for numerical stability.

Test parametrization adapted from FlashAttention (tests/cute/test_flash_attn.py).
"""

import contextlib
import importlib
import itertools
import unittest
from unittest import mock

import torch
import torch.nn.functional as F


def _skip_if_no_cuda():
    if not torch.cuda.is_available():
        raise unittest.SkipTest("CUDA not available")
    if not torch.cuda.is_bf16_supported():
        raise unittest.SkipTest("BF16 not supported on this GPU")


def _import_sdpa():
    from executorch.backends.cuda.triton.kernels.sdpa import sdpa

    return sdpa


def _reference_sdpa(q, k, v, attn_mask=None, is_causal=False, scale=None):
    """Compute reference SDPA in float32 with expanded KV heads for GQA.

    Adapted from FlashAttention's testing.py: expand KV heads via
    repeat_interleave, upcast to float32, use torch SDPA.
    """
    H_q = q.shape[1]
    H_kv = k.shape[1]
    num_groups = H_q // H_kv

    # Expand KV heads for GQA/MQA
    if num_groups > 1:
        k = k.repeat_interleave(num_groups, dim=1)
        v = v.repeat_interleave(num_groups, dim=1)

    # Expand mask head dim if needed
    if attn_mask is not None and attn_mask.shape[1] == 1 and H_q > 1:
        attn_mask = attn_mask.expand(-1, H_q, -1, -1)

    # Upcast to float32 for reference accuracy
    return F.scaled_dot_product_attention(
        q.float(),
        k.float(),
        v.float(),
        attn_mask=attn_mask,
        is_causal=is_causal,
        scale=scale,
    )


def _max_abs_error(out, ref):
    return (out.float() - ref.float()).abs().max().item()


# bf16 kernel vs fp32 reference tolerance.
# The benchmark cross-validates backends at 1e-2; tests use the same bar.
MAX_ABS_TOL = 1e-2


# ---------------------------------------------------------------------------
# Test configurations adapted from FlashAttention
# ---------------------------------------------------------------------------

# Head dimensions: power-of-2 and non-power-of-2
HEAD_DIMS_POW2 = [64, 128, 256]
HEAD_DIMS_NON_POW2 = [80, 96]

# Sequence length pairs (seqlen_q, seqlen_kv) adapted from FlashAttention
SEQLEN_PAIRS_BASIC = [
    (1, 1),
    (1, 64),
    (1, 128),
    (1, 512),
    (4, 128),
    (64, 64),
    (64, 128),
    (128, 128),
    (128, 256),
    (256, 256),
]

# GQA configurations: (H_q, H_kv, label)
GQA_CONFIGS = [
    (4, 4, "mha"),  # MHA: 1:1
    (6, 3, "gqa_2x"),  # GQA: 2 Q heads per KV head
    (8, 2, "gqa_4x"),  # GQA: 4 Q heads per KV head
    (16, 2, "gqa_8x"),  # GQA: 8 Q heads per KV head (Qwen 3.5 MoE config)
    (6, 1, "mqa"),  # MQA: all Q heads share 1 KV head
]


class TestTritonSdpa(unittest.TestCase):
    """Test Triton SDPA kernel correctness against PyTorch reference."""

    @classmethod
    def setUpClass(cls):
        _skip_if_no_cuda()
        cls.sdpa = _import_sdpa()

    # ------------------------------------------------------------------
    # MHA tests (no GQA, backwards compatibility)
    # ------------------------------------------------------------------

    def test_mha_basic(self):
        """MHA with various seqlens, pow2 head dims, no mask."""
        for D, (Lq, Lk) in itertools.product(HEAD_DIMS_POW2, SEQLEN_PAIRS_BASIC):
            if Lq > Lk:
                continue  # skip invalid causal configs
            with self.subTest(D=D, Lq=Lq, Lk=Lk):
                B, H = 2, 4
                torch.manual_seed(42)
                q = torch.randn(B, H, Lq, D, dtype=torch.bfloat16, device="cuda")
                k = torch.randn(B, H, Lk, D, dtype=torch.bfloat16, device="cuda")
                v = torch.randn(B, H, Lk, D, dtype=torch.bfloat16, device="cuda")

                out = self.sdpa(q, k, v)
                ref = _reference_sdpa(q, k, v)

                self.assertFalse(torch.isnan(out).any(), "NaN in output")
                self.assertLess(
                    _max_abs_error(out, ref), MAX_ABS_TOL, f"D={D} Lq={Lq} Lk={Lk}"
                )

    def test_mha_causal(self):
        """MHA with causal masking."""
        for D in HEAD_DIMS_POW2:
            for L in [64, 128, 256]:
                with self.subTest(D=D, L=L):
                    B, H = 2, 4
                    torch.manual_seed(42)
                    q = torch.randn(B, H, L, D, dtype=torch.bfloat16, device="cuda")
                    k = torch.randn(B, H, L, D, dtype=torch.bfloat16, device="cuda")
                    v = torch.randn(B, H, L, D, dtype=torch.bfloat16, device="cuda")

                    out = self.sdpa(q, k, v, is_causal=True)
                    ref = _reference_sdpa(q, k, v, is_causal=True)

                    self.assertFalse(torch.isnan(out).any())
                    self.assertLess(_max_abs_error(out, ref), MAX_ABS_TOL)

    def test_mha_bool_mask(self):
        """MHA with explicit bool attention mask."""
        B, H, D = 1, 4, 64
        for Lq, Lk in [(4, 128), (64, 64), (1, 256)]:
            with self.subTest(Lq=Lq, Lk=Lk):
                torch.manual_seed(42)
                q = torch.randn(B, H, Lq, D, dtype=torch.bfloat16, device="cuda")
                k = torch.randn(B, H, Lk, D, dtype=torch.bfloat16, device="cuda")
                v = torch.randn(B, H, Lk, D, dtype=torch.bfloat16, device="cuda")

                # Sparse mask: only first half of KV visible
                mask = torch.zeros(B, 1, Lq, Lk, dtype=torch.bool, device="cuda")
                mask[:, :, :, : Lk // 2] = True

                out = self.sdpa(q, k, v, attn_mask=mask)
                ref = _reference_sdpa(q, k, v, attn_mask=mask)

                self.assertFalse(torch.isnan(out).any())
                self.assertLess(_max_abs_error(out, ref), MAX_ABS_TOL)

    def test_mha_non_pow2_head_dim(self):
        """MHA with non-power-of-2 head dimensions."""
        for D in HEAD_DIMS_NON_POW2:
            for Lq, Lk in [(1, 64), (4, 128), (64, 64), (128, 128)]:
                if Lq > Lk:
                    continue
                with self.subTest(D=D, Lq=Lq, Lk=Lk):
                    B, H = 1, 4
                    torch.manual_seed(42)
                    q = torch.randn(B, H, Lq, D, dtype=torch.bfloat16, device="cuda")
                    k = torch.randn(B, H, Lk, D, dtype=torch.bfloat16, device="cuda")
                    v = torch.randn(B, H, Lk, D, dtype=torch.bfloat16, device="cuda")

                    out = self.sdpa(q, k, v)
                    ref = _reference_sdpa(q, k, v)

                    self.assertFalse(torch.isnan(out).any())
                    self.assertLess(_max_abs_error(out, ref), MAX_ABS_TOL)

    def test_mha_non_pow2_causal(self):
        """MHA with non-pow2 head dim and causal masking."""
        for D in HEAD_DIMS_NON_POW2:
            for L in [64, 128]:
                with self.subTest(D=D, L=L):
                    B, H = 1, 4
                    torch.manual_seed(42)
                    q = torch.randn(B, H, L, D, dtype=torch.bfloat16, device="cuda")
                    k = torch.randn(B, H, L, D, dtype=torch.bfloat16, device="cuda")
                    v = torch.randn(B, H, L, D, dtype=torch.bfloat16, device="cuda")

                    out = self.sdpa(q, k, v, is_causal=True)
                    ref = _reference_sdpa(q, k, v, is_causal=True)

                    self.assertFalse(torch.isnan(out).any())
                    self.assertLess(_max_abs_error(out, ref), MAX_ABS_TOL)

    # ------------------------------------------------------------------
    # GQA tests
    # ------------------------------------------------------------------

    def test_gqa_decode(self):
        """GQA decode (seqlen_q=1)."""
        for (H_q, H_kv, label), D, Lk in itertools.product(
            GQA_CONFIGS, [64, 128, 256], [64, 128, 512]
        ):
            if H_q == H_kv:
                continue  # skip MHA, tested above
            with self.subTest(label=label, D=D, Lk=Lk):
                B, Lq = 1, 1
                torch.manual_seed(42)
                q = torch.randn(B, H_q, Lq, D, dtype=torch.bfloat16, device="cuda")
                k = torch.randn(B, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")
                v = torch.randn(B, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")

                out = self.sdpa(q, k, v, enable_gqa=True)
                ref = _reference_sdpa(q, k, v)

                self.assertEqual(out.shape, (B, H_q, Lq, D))
                self.assertFalse(torch.isnan(out).any())
                self.assertLess(
                    _max_abs_error(out, ref), MAX_ABS_TOL, f"{label} D={D} Lk={Lk}"
                )

    def test_gqa_decode_with_mask(self):
        """GQA decode with bool attention mask."""
        for H_q, H_kv, label in GQA_CONFIGS:
            if H_q == H_kv:
                continue
            with self.subTest(label=label):
                B, Lq, Lk, D = 1, 1, 256, 128
                torch.manual_seed(42)
                q = torch.randn(B, H_q, Lq, D, dtype=torch.bfloat16, device="cuda")
                k = torch.randn(B, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")
                v = torch.randn(B, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")

                # Mask: only first 100 positions visible
                mask = torch.zeros(B, 1, Lq, Lk, dtype=torch.bool, device="cuda")
                mask[:, :, :, :100] = True

                out = self.sdpa(q, k, v, attn_mask=mask, enable_gqa=True)
                ref = _reference_sdpa(q, k, v, attn_mask=mask)

                self.assertFalse(torch.isnan(out).any())
                self.assertLess(_max_abs_error(out, ref), MAX_ABS_TOL)

    def test_gqa_short_seqlen(self):
        """GQA with short seqlen_q (2-8)."""
        for Lq in [2, 4, 8]:
            for H_q, H_kv, label in [(8, 2, "gqa_4x"), (16, 2, "gqa_8x")]:
                with self.subTest(label=label, Lq=Lq):
                    B, Lk, D = 1, 256, 128
                    torch.manual_seed(42)
                    q = torch.randn(B, H_q, Lq, D, dtype=torch.bfloat16, device="cuda")
                    k = torch.randn(B, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")
                    v = torch.randn(B, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")

                    out = self.sdpa(q, k, v, enable_gqa=True)
                    ref = _reference_sdpa(q, k, v)

                    self.assertFalse(torch.isnan(out).any())
                    self.assertLess(_max_abs_error(out, ref), MAX_ABS_TOL)

    def test_gqa_prefill(self):
        """GQA prefill (long seqlen_q)."""
        for (H_q, H_kv, label), L in itertools.product(
            [(8, 2, "gqa_4x"), (16, 2, "gqa_8x"), (6, 1, "mqa")],
            [64, 128, 256],
        ):
            with self.subTest(label=label, L=L):
                B, D = 1, 128
                torch.manual_seed(42)
                q = torch.randn(B, H_q, L, D, dtype=torch.bfloat16, device="cuda")
                k = torch.randn(B, H_kv, L, D, dtype=torch.bfloat16, device="cuda")
                v = torch.randn(B, H_kv, L, D, dtype=torch.bfloat16, device="cuda")

                out = self.sdpa(q, k, v, is_causal=True, enable_gqa=True)
                ref = _reference_sdpa(q, k, v, is_causal=True)

                self.assertEqual(out.shape, (B, H_q, L, D))
                self.assertFalse(torch.isnan(out).any())
                self.assertLess(_max_abs_error(out, ref), MAX_ABS_TOL)

    def test_every_tile_packed_or_not_matches(self):
        """Each standard-kernel tile over a masked GQA step bounded by kv_len:
        packing changes which rows share a tile, not any row's arithmetic, so
        packed and unpacked agree exactly, and both match the reference."""
        import triton

        sdpa_module = importlib.import_module(
            "executorch.backends.cuda.triton.kernels.sdpa"
        )
        kernel = sdpa_module._sdpa_fwd_kernel
        B, H_q, H_kv, D, Lk, kv_len = 1, 32, 2, 128, 512, 300
        torch.manual_seed(0)
        k = torch.randn(B, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(B, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")
        kv_len_t = torch.tensor([kv_len], dtype=torch.int64, device="cuda")
        configs = sdpa_module._sdpa_fwd_prune(
            kernel.configs, None, HEAD_DIM=D, NUM_GROUPS=H_q // H_kv
        )
        self.assertEqual({c.kwargs["PACK_GQA"] for c in configs}, {False, True})
        # 5 is the narrowest (each packed tile spans the most heads) and 37 is
        # not a tile multiple; small-query split-K is switched off so the
        # standard kernel serves every width, as for symbolic widths.
        for Lq in (5, 37, 32, 64):
            q = torch.randn(B, H_q, Lq, D, dtype=torch.bfloat16, device="cuda")
            # Query i sees an interleaved subset of the live cells, as a cell
            # step's mask does.
            mask = torch.zeros(B, 1, Lq, Lk, dtype=torch.bool, device="cuda")
            cells = torch.arange(kv_len, device="cuda")
            mask[0, 0, cells % Lq, cells] = True
            ref = _reference_sdpa(
                q, k[:, :, :kv_len], v[:, :, :kv_len], attn_mask=mask[..., :kv_len]
            )
            # Few cells per row leave outputs near V's magnitude, where bf16
            # rounding of the output alone approaches MAX_ABS_TOL.
            tol = max(MAX_ABS_TOL, 2 * _max_abs_error(ref.to(torch.bfloat16), ref))
            outs = {}
            for config in configs:
                single = triton.autotune(configs=[config], key=kernel.keys)(kernel.fn)
                with self.subTest(Lq=Lq, config=str(config)), mock.patch.object(
                    sdpa_module, "_sdpa_fwd_kernel", single
                ), mock.patch.object(
                    sdpa_module, "_small_query_tile_fits", lambda *args: False
                ), mock.patch.object(
                    sdpa_module,
                    "_launch_small_query_splitk",
                    side_effect=AssertionError("standard kernel expected"),
                ):
                    out = self.sdpa(
                        q, k, v, attn_mask=mask, enable_gqa=True, kv_len=kv_len_t
                    )
                    self.assertLess(_max_abs_error(out, ref), tol)
                    tile = (
                        tuple(
                            sorted(
                                (key, value)
                                for key, value in config.kwargs.items()
                                if key != "PACK_GQA"
                            )
                        ),
                        config.num_warps,
                        config.num_stages,
                    )
                    outs.setdefault(tile, []).append(out)
            for tile, (unpacked, packed) in outs.items():
                with self.subTest(Lq=Lq, tile=tile):
                    self.assertTrue(torch.equal(unpacked, packed))

    def test_every_tile_drops_keys_past_the_end(self):
        """Each standard-kernel tile without a mask: keys at or past the key
        count, or past kv_len, stay out of the softmax."""
        import triton

        sdpa_module = importlib.import_module(
            "executorch.backends.cuda.triton.kernels.sdpa"
        )
        kernel = sdpa_module._sdpa_fwd_kernel
        B, H, Lq, D = 1, 4, 16, 64
        configs = sdpa_module._sdpa_fwd_prune(
            kernel.configs, None, HEAD_DIM=D, NUM_GROUPS=1
        )
        # No tile size divides 80 keys, only the 32-key tiles divide 96, and
        # kv_len is only known on the device.
        for Lk, kv_len in ((80, None), (96, None), (128, 80)):
            torch.manual_seed(Lk)
            q = torch.randn(B, H, Lq, D, dtype=torch.bfloat16, device="cuda")
            k = torch.randn(B, H, Lk, D, dtype=torch.bfloat16, device="cuda")
            v = torch.randn(B, H, Lk, D, dtype=torch.bfloat16, device="cuda")
            valid = Lk if kv_len is None else kv_len
            ref = _reference_sdpa(q, k[:, :, :valid], v[:, :, :valid])
            kwargs = {}
            if kv_len is not None:
                kwargs["kv_len"] = torch.tensor([kv_len], device="cuda")
            for config in configs:
                single = triton.autotune(configs=[config], key=kernel.keys)(kernel.fn)
                with self.subTest(Lk=Lk, kv_len=kv_len, config=str(config)):
                    with mock.patch.object(sdpa_module, "_sdpa_fwd_kernel", single):
                        out = self.sdpa(q, k, v, **kwargs)
                    self.assertLess(_max_abs_error(out, ref), MAX_ABS_TOL)

    def test_mha_never_packs(self):
        sdpa_module = importlib.import_module(
            "executorch.backends.cuda.triton.kernels.sdpa"
        )
        configs = sdpa_module._sdpa_fwd_prune(
            sdpa_module._sdpa_fwd_kernel.configs, None, HEAD_DIM=128, NUM_GROUPS=1
        )
        self.assertTrue(configs)
        self.assertFalse(any(c.kwargs["PACK_GQA"] for c in configs))

    def test_gqa_non_pow2_head_dim(self):
        """GQA with non-power-of-2 head dimensions."""
        for D in HEAD_DIMS_NON_POW2:
            for Lq, Lk in [(1, 128), (4, 200), (64, 64)]:
                with self.subTest(D=D, Lq=Lq, Lk=Lk):
                    B, H_q, H_kv = 1, 8, 2
                    torch.manual_seed(42)
                    q = torch.randn(B, H_q, Lq, D, dtype=torch.bfloat16, device="cuda")
                    k = torch.randn(B, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")
                    v = torch.randn(B, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")

                    out = self.sdpa(q, k, v, enable_gqa=True)
                    ref = _reference_sdpa(q, k, v)

                    self.assertFalse(torch.isnan(out).any())
                    self.assertLess(
                        _max_abs_error(out, ref), MAX_ABS_TOL, f"D={D} Lq={Lq} Lk={Lk}"
                    )

    def test_gqa_causal_prefill(self):
        """GQA with causal masking during prefill."""
        for H_q, H_kv, label in [(8, 2, "gqa_4x"), (6, 1, "mqa")]:
            for L in [64, 128]:
                with self.subTest(label=label, L=L):
                    B, D = 2, 128
                    torch.manual_seed(42)
                    q = torch.randn(B, H_q, L, D, dtype=torch.bfloat16, device="cuda")
                    k = torch.randn(B, H_kv, L, D, dtype=torch.bfloat16, device="cuda")
                    v = torch.randn(B, H_kv, L, D, dtype=torch.bfloat16, device="cuda")

                    out = self.sdpa(q, k, v, is_causal=True, enable_gqa=True)
                    ref = _reference_sdpa(q, k, v, is_causal=True)

                    self.assertFalse(torch.isnan(out).any())
                    self.assertLess(_max_abs_error(out, ref), MAX_ABS_TOL)

    def test_gqa_causal_decode_with_mask(self):
        """GQA decode with causal-like bool mask (simulating KV cache)."""
        H_q, H_kv, D = 16, 2, 256
        for cache_len in [64, 256, 512]:
            with self.subTest(cache_len=cache_len):
                B, Lq = 1, 1
                torch.manual_seed(42)
                q = torch.randn(B, H_q, Lq, D, dtype=torch.bfloat16, device="cuda")
                k = torch.randn(
                    B, H_kv, cache_len, D, dtype=torch.bfloat16, device="cuda"
                )
                v = torch.randn(
                    B, H_kv, cache_len, D, dtype=torch.bfloat16, device="cuda"
                )

                # KV cache mask: first `pos` entries are valid
                pos = cache_len * 3 // 4
                mask = torch.zeros(B, 1, Lq, cache_len, dtype=torch.bool, device="cuda")
                mask[:, :, :, :pos] = True

                out = self.sdpa(q, k, v, attn_mask=mask, enable_gqa=True)
                ref = _reference_sdpa(q, k, v, attn_mask=mask)

                self.assertFalse(torch.isnan(out).any())
                self.assertLess(_max_abs_error(out, ref), MAX_ABS_TOL)

    def test_gqa_batch_size(self):
        """GQA with batch_size > 1."""
        for B in [2, 4]:
            with self.subTest(B=B):
                H_q, H_kv, Lq, Lk, D = 8, 2, 1, 128, 128
                torch.manual_seed(42)
                q = torch.randn(B, H_q, Lq, D, dtype=torch.bfloat16, device="cuda")
                k = torch.randn(B, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")
                v = torch.randn(B, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")

                out = self.sdpa(q, k, v, enable_gqa=True)
                ref = _reference_sdpa(q, k, v)

                self.assertFalse(torch.isnan(out).any())
                self.assertLess(_max_abs_error(out, ref), MAX_ABS_TOL)

    # ------------------------------------------------------------------
    # Qwen 3.5 MoE configuration
    # ------------------------------------------------------------------

    def test_qwen35_moe_config(self):
        """Exact Qwen 3.5 MoE attention config: H_q=16, H_kv=2, D=256."""
        B, H_q, H_kv, D = 1, 16, 2, 256
        for Lq, Lk in [(1, 128), (1, 512), (1, 1024), (4, 512)]:
            with self.subTest(Lq=Lq, Lk=Lk):
                torch.manual_seed(42)
                q = torch.randn(B, H_q, Lq, D, dtype=torch.bfloat16, device="cuda")
                k = torch.randn(B, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")
                v = torch.randn(B, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")

                # Simulate KV cache mask
                mask = torch.ones(B, 1, Lq, Lk, dtype=torch.bool, device="cuda")

                out = self.sdpa(q, k, v, attn_mask=mask, enable_gqa=True)
                ref = _reference_sdpa(q, k, v, attn_mask=mask)

                self.assertEqual(out.shape, (B, H_q, Lq, D))
                self.assertFalse(torch.isnan(out).any())
                self.assertLess(
                    _max_abs_error(out, ref),
                    MAX_ABS_TOL,
                    f"Qwen config Lq={Lq} Lk={Lk}",
                )

    # ------------------------------------------------------------------
    # Edge cases and validation
    # ------------------------------------------------------------------

    def test_output_shape(self):
        """Output shape is always [B, H_q, L_q, D]."""
        B, D = 1, 64
        for H_q, H_kv in [(4, 4), (8, 2), (6, 1)]:
            for Lq, Lk in [(1, 64), (32, 64)]:
                with self.subTest(H_q=H_q, H_kv=H_kv, Lq=Lq, Lk=Lk):
                    q = torch.randn(B, H_q, Lq, D, dtype=torch.bfloat16, device="cuda")
                    k = torch.randn(B, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")
                    v = torch.randn(B, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")
                    enable = H_q != H_kv
                    out = self.sdpa(q, k, v, enable_gqa=enable)
                    self.assertEqual(out.shape, (B, H_q, Lq, D))
                    self.assertEqual(out.dtype, torch.bfloat16)

    def test_custom_scale(self):
        """Custom attention scale."""
        B, H, Lq, Lk, D = 1, 4, 1, 64, 128
        torch.manual_seed(42)
        q = torch.randn(B, H, Lq, D, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(B, H, Lk, D, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(B, H, Lk, D, dtype=torch.bfloat16, device="cuda")

        scale = 0.05
        out = self.sdpa(q, k, v, scale=scale)
        ref = _reference_sdpa(q, k, v, scale=scale)

        self.assertFalse(torch.isnan(out).any())
        self.assertLess(_max_abs_error(out, ref), MAX_ABS_TOL)

    def test_all_masked(self):
        """All-masked block should produce zeros, not NaN."""
        B, H, D = 1, 4, 64
        Lq, Lk = 4, 128
        torch.manual_seed(42)
        q = torch.randn(B, H, Lq, D, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(B, H, Lk, D, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(B, H, Lk, D, dtype=torch.bfloat16, device="cuda")

        # All-False mask: every entry is masked
        mask = torch.zeros(B, 1, Lq, Lk, dtype=torch.bool, device="cuda")
        out = self.sdpa(q, k, v, attn_mask=mask)

        self.assertFalse(torch.isnan(out).any(), "All-masked should not NaN")
        self.assertFalse(torch.isinf(out).any(), "All-masked should not Inf")

    def test_gqa_validation_errors(self):
        """Invalid GQA configs should raise RuntimeError."""
        B, D = 1, 64

        # H_q not divisible by H_kv
        q = torch.randn(B, 5, 1, D, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(B, 3, 64, D, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(B, 3, 64, D, dtype=torch.bfloat16, device="cuda")
        with self.assertRaises(RuntimeError):
            self.sdpa(q, k, v, enable_gqa=True)

        # H_q != H_kv without enable_gqa
        q = torch.randn(B, 8, 1, D, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(B, 2, 64, D, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(B, 2, 64, D, dtype=torch.bfloat16, device="cuda")
        with self.assertRaises(RuntimeError):
            self.sdpa(q, k, v, enable_gqa=False)

    def test_per_head_mask_rejected(self):
        """Per-head masks (H>1) should be rejected since the kernel broadcasts."""
        B, H, Lq, Lk, D = 1, 4, 4, 64, 64
        q = torch.randn(B, H, Lq, D, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(B, H, Lk, D, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(B, H, Lk, D, dtype=torch.bfloat16, device="cuda")
        mask = torch.ones(B, H, Lq, Lk, dtype=torch.bool, device="cuda")
        with self.assertRaises(RuntimeError):
            self.sdpa(q, k, v, attn_mask=mask)

    def test_gqa_all_masked_decode(self):
        """GQA decode with all-masked block should not NaN."""
        B, H_q, H_kv, Lq, Lk, D = 1, 8, 2, 1, 128, 64
        torch.manual_seed(42)
        q = torch.randn(B, H_q, Lq, D, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(B, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(B, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")

        mask = torch.zeros(B, 1, Lq, Lk, dtype=torch.bool, device="cuda")
        out = self.sdpa(q, k, v, attn_mask=mask, enable_gqa=True)

        self.assertFalse(torch.isnan(out).any())
        self.assertFalse(torch.isinf(out).any())

    def test_causal_lq_ne_lkv_rejected(self):
        """is_causal=True with L_q != L_kv should raise RuntimeError."""
        B, H, D = 1, 4, 64
        q = torch.randn(B, H, 1, D, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(B, H, 128, D, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(B, H, 128, D, dtype=torch.bfloat16, device="cuda")
        with self.assertRaises(RuntimeError):
            self.sdpa(q, k, v, is_causal=True)

    def test_wide_non_pow2_head_rejected(self):
        """A non-pow2 head wider than one tile should raise, not be cut short."""
        q = torch.randn(1, 2, 64, 640, dtype=torch.bfloat16, device="cuda")
        with self.assertRaises(RuntimeError):
            self.sdpa(q, q, q)

    def test_non_pow2_no_mask(self):
        """Non-pow2 head dim without mask should work (mask_ptr=0 path)."""
        B, H, Lq, Lk, D = 1, 4, 4, 64, 40  # D=40 is not pow2
        torch.manual_seed(42)
        q = torch.randn(B, H, Lq, D, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(B, H, Lk, D, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(B, H, Lk, D, dtype=torch.bfloat16, device="cuda")

        out = self.sdpa(q, k, v)
        ref = _reference_sdpa(q, k, v)

        self.assertFalse(torch.isnan(out).any())
        self.assertLess(_max_abs_error(out, ref), MAX_ABS_TOL)

    # ------------------------------------------------------------------
    # is_causal + kv_len: in-kernel bottom-right causal reconstruction
    #
    # This mirrors the global-attention path: instead of passing a
    # dense [B, 1, L_q, L_kv] causal bool mask, the caller passes
    # attn_mask=None, is_causal=True, kv_len=<filled positions>. The kernel
    # reconstructs a standard causal mask with BOTTOM-RIGHT alignment (query row
    # i sits at absolute position (kv_len - L_q) + i and attends to keys
    # [0, (kv_len - L_q) + i]) — the correct semantics for chunked prefill /
    # decode over a KV cache. These tests assert numerically equivalent output
    # to the explicit dense bottom-right causal mask.
    # ------------------------------------------------------------------

    @staticmethod
    def _dense_bottom_right_causal_mask(B, Lq, kv_len, Lk, device):
        """Dense [B, 1, Lq, Lk] causal mask, bottom-right aligned + kv_len bound.

        Row i (absolute position (kv_len - Lq) + i) attends to keys
        [0, (kv_len - Lq) + i]; positions >= kv_len are never attended (matches
        the FlatKVCache empty-tail semantics the kv_len bound enforces).
        """
        q_abs = (kv_len - Lq) + torch.arange(Lq, device=device).view(Lq, 1)
        cache_pos = torch.arange(Lk, device=device).view(1, Lk)
        keep = (cache_pos <= q_abs) & (cache_pos < kv_len)
        return keep.view(1, 1, Lq, Lk).expand(B, 1, Lq, Lk).contiguous()

    def test_mask_is_causal_matches_dense_prefill(self):
        """is_causal + kv_len reconstruction == explicit dense causal, prefill shapes.

        Sweeps GQA ratios and chunked-prefill shapes (L_q < L_kv, the global
        layer case: a prefill chunk of L_q new queries over a kv_len-long
        context in a large flat buffer).
        """
        D = 128  # head_dim (pow2)
        B = 1
        # (H_q, H_kv, L_q, kv_len, L_kv_buffer)
        shapes = [
            (16, 2, 128, 128, 256),  # first chunk: kv_len == L_q
            (16, 2, 64, 200, 256),  # later chunk: L_q < kv_len < buffer
            (8, 2, 32, 96, 512),  # smaller chunk, larger buffer
            (4, 4, 64, 64, 128),  # MHA square
        ]
        for H_q, H_kv, Lq, kv_len, Lk in shapes:
            with self.subTest(H_q=H_q, H_kv=H_kv, Lq=Lq, kv_len=kv_len, Lk=Lk):
                torch.manual_seed(0)
                q = torch.randn(B, H_q, Lq, D, dtype=torch.bfloat16, device="cuda")
                k = torch.randn(B, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")
                v = torch.randn(B, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")
                kv_len_t = torch.tensor([kv_len], dtype=torch.int32, device="cuda")

                dense = self._dense_bottom_right_causal_mask(B, Lq, kv_len, Lk, "cuda")
                out_dense = self.sdpa(
                    q, k, v, attn_mask=dense, enable_gqa=True, kv_len=kv_len_t
                )
                out_inkernel = self.sdpa(
                    q,
                    k,
                    v,
                    attn_mask=None,
                    enable_gqa=True,
                    kv_len=kv_len_t,
                    is_causal=True,
                )
                # Same masking semantics; the two paths may autotune to different
                # tiles (different bf16 reduction order), so compare with a tight
                # tolerance rather than bit-exact.
                self.assertLess(
                    _max_abs_error(out_inkernel, out_dense),
                    MAX_ABS_TOL,
                    "is_causal + kv_len != dense causal",
                )
                # And both must match the fp32 reference within tolerance.
                ref = _reference_sdpa(q, k, v, attn_mask=dense)
                self.assertLess(_max_abs_error(out_inkernel, ref), MAX_ABS_TOL)
                self.assertLess(_max_abs_error(out_dense, ref), MAX_ABS_TOL)

    def test_mask_is_causal_small_query_splitk(self):
        """Small-query split-K (L_q 2..16) keeps bottom-right causal masking."""
        sdpa_module = importlib.import_module(
            "executorch.backends.cuda.triton.kernels.sdpa"
        )
        B, H_q, H_kv, D = 1, 8, 2, 128
        kv_len, Lk = 131, 256
        for Lq in (2, 3, 4, 5, 8, 16):
            with self.subTest(Lq=Lq):
                torch.manual_seed(Lq)
                q = torch.randn(B, H_q, Lq, D, dtype=torch.bfloat16, device="cuda")
                k = torch.randn(B, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")
                v = torch.randn(B, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")
                kv_len_t = torch.tensor([kv_len], dtype=torch.int32, device="cuda")
                dense = self._dense_bottom_right_causal_mask(B, Lq, kv_len, Lk, "cuda")

                with mock.patch.object(
                    sdpa_module,
                    "_launch_small_query_splitk",
                    wraps=sdpa_module._launch_small_query_splitk,
                ) as small_query_launcher:
                    out = self.sdpa(
                        q,
                        k,
                        v,
                        enable_gqa=True,
                        kv_len=kv_len_t,
                        is_causal=True,
                    )
                self.assertEqual(small_query_launcher.call_count, 1)
                ref = _reference_sdpa(q, k, v, attn_mask=dense)

                self.assertFalse(torch.isnan(out).any())
                self.assertLess(_max_abs_error(out, ref), MAX_ABS_TOL)

    def test_explicit_mask_composes_with_causal_kv_len(self):
        """An explicit mask is intersected with the reconstructed causal mask."""
        B, H_q, H_kv, Lq, Lk, D = 1, 8, 2, 4, 256, 128
        kv_len = 131
        torch.manual_seed(5)
        q = torch.randn(B, H_q, Lq, D, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(B, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(B, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")
        kv_len_t = torch.tensor([kv_len], dtype=torch.int32, device="cuda")
        extra = torch.ones(B, 1, Lq, Lk, dtype=torch.bool, device="cuda")
        extra[:, :, :, 1::3] = False
        causal = self._dense_bottom_right_causal_mask(B, Lq, kv_len, Lk, "cuda")

        out = self.sdpa(
            q,
            k,
            v,
            attn_mask=extra,
            enable_gqa=True,
            kv_len=kv_len_t,
            is_causal=True,
        )
        ref = _reference_sdpa(q, k, v, attn_mask=extra & causal)

        self.assertFalse(torch.isnan(out).any())
        self.assertLess(_max_abs_error(out, ref), MAX_ABS_TOL)

    @unittest.skipIf(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
        "TMA requires SM90+",
    )
    def test_tma_causal_prefill_common_head_dims(self):
        """TMA causal prefill supports common power-of-two head dimensions."""
        import triton
        from triton.runtime._allocation import _allocator

        sdpa_module = importlib.import_module(
            "executorch.backends.cuda.triton.kernels.sdpa"
        )

        # Tensor descriptors require a small runtime descriptor workspace in
        # eager mode. Inductor supplies this allocator in the production path.
        self.addCleanup(triton.set_allocator, _allocator.get())
        triton.set_allocator(
            lambda size, alignment, stream: torch.empty(
                size, dtype=torch.int8, device="cuda"
            )
        )
        B, H_q, H_kv = 1, 4, 2
        kv_len, Lk = 4096, 16384

        # Five rows: a query block shorter than the TMA tile.
        for D, Lq in ((64, 512), (128, 512), (64, 5)):
            with self.subTest(D=D, Lq=Lq):
                self.assertIsNotNone(sdpa_module._tma_prefill_config(D, Lq))
                torch.manual_seed(D)
                q = torch.randn(B, H_q, Lq, D, dtype=torch.bfloat16, device="cuda")
                k = torch.randn(B, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")
                v = torch.randn(B, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")
                kv_len_t = torch.tensor([kv_len], dtype=torch.int32, device="cuda")
                dense = self._dense_bottom_right_causal_mask(B, Lq, kv_len, Lk, "cuda")

                with mock.patch.object(
                    sdpa_module,
                    "_cuda_compile_target_is_sm90_or_newer",
                    return_value=True,
                ):
                    out_tma = self.sdpa(
                        q,
                        k,
                        v,
                        attn_mask=None,
                        enable_gqa=True,
                        kv_len=kv_len_t,
                        is_causal=True,
                    )
                with mock.patch.object(
                    sdpa_module,
                    "_cuda_compile_target_is_sm90_or_newer",
                    return_value=False,
                ):
                    out_existing = self.sdpa(
                        q,
                        k,
                        v,
                        attn_mask=None,
                        enable_gqa=True,
                        kv_len=kv_len_t,
                        is_causal=True,
                    )
                out_dense = self.sdpa(
                    q,
                    k,
                    v,
                    attn_mask=dense,
                    enable_gqa=True,
                    kv_len=kv_len_t,
                )

                self.assertFalse(torch.isnan(out_tma).any())
                self.assertLess(_max_abs_error(out_tma, out_dense), MAX_ABS_TOL)
                self.assertLess(_max_abs_error(out_tma, out_existing), MAX_ABS_TOL)

    @unittest.skipIf(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
        "TMA requires SM90+",
    )
    def test_tma_falls_back_for_noncontiguous_head_dim(self):
        """TMA descriptors are used only when Q/K/V have unit inner stride."""
        B, H_q, H_kv, Lq, kv_len, Lk, D = 1, 4, 2, 512, 4096, 16384, 128
        torch.manual_seed(6)
        q = torch.randn(B, H_q, Lq, D * 2, dtype=torch.bfloat16, device="cuda")[
            ..., ::2
        ]
        k = torch.randn(B, H_kv, Lk, D * 2, dtype=torch.bfloat16, device="cuda")[
            ..., ::2
        ]
        v = torch.randn(B, H_kv, Lk, D * 2, dtype=torch.bfloat16, device="cuda")[
            ..., ::2
        ]
        kv_len_t = torch.tensor([kv_len], dtype=torch.int32, device="cuda")
        dense = self._dense_bottom_right_causal_mask(B, Lq, kv_len, Lk, "cuda")

        out = self.sdpa(q, k, v, enable_gqa=True, kv_len=kv_len_t, is_causal=True)
        ref = _reference_sdpa(q, k, v, attn_mask=dense)

        self.assertFalse(torch.isnan(out).any())
        self.assertLess(_max_abs_error(out, ref), MAX_ABS_TOL)

    @unittest.skipIf(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
        "TMA requires SM90+",
    )
    def test_tma_fully_masked_rows_are_finite(self):
        """Rows before the beginning of a short KV prefix return zero, not NaN."""
        import triton
        from triton.runtime._allocation import _allocator

        self.addCleanup(triton.set_allocator, _allocator.get())
        triton.set_allocator(
            lambda size, alignment, stream: torch.empty(
                size, dtype=torch.int8, device="cuda"
            )
        )
        B, H_q, H_kv, Lq, kv_len, Lk, D = 1, 4, 2, 512, 128, 16384, 128
        torch.manual_seed(7)
        q = torch.randn(B, H_q, Lq, D, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(B, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(B, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")
        kv_len_t = torch.tensor([kv_len], dtype=torch.int32, device="cuda")
        dense = self._dense_bottom_right_causal_mask(B, Lq, kv_len, Lk, "cuda")

        out = self.sdpa(q, k, v, enable_gqa=True, kv_len=kv_len_t, is_causal=True)
        ref = _reference_sdpa(q, k, v, attn_mask=dense)

        self.assertFalse(torch.isnan(out).any())
        self.assertLess(_max_abs_error(out, ref), MAX_ABS_TOL)

    def test_mask_is_causal_matches_dense_decode(self):
        """is_causal + kv_len is a no-op vs dense for L_q==1 decode over a KV cache."""
        D, B, H_q, H_kv = 128, 1, 16, 2
        for kv_len, Lk in [(64, 512), (300, 512), (511, 512)]:
            with self.subTest(kv_len=kv_len, Lk=Lk):
                torch.manual_seed(1)
                q = torch.randn(B, H_q, 1, D, dtype=torch.bfloat16, device="cuda")
                k = torch.randn(B, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")
                v = torch.randn(B, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")
                kv_len_t = torch.tensor([kv_len], dtype=torch.int32, device="cuda")

                dense = self._dense_bottom_right_causal_mask(B, 1, kv_len, Lk, "cuda")
                out_dense = self.sdpa(
                    q, k, v, attn_mask=dense, enable_gqa=True, kv_len=kv_len_t
                )
                out_inkernel = self.sdpa(
                    q,
                    k,
                    v,
                    attn_mask=None,
                    enable_gqa=True,
                    kv_len=kv_len_t,
                    is_causal=True,
                )
                self.assertLess(
                    _max_abs_error(out_inkernel, out_dense),
                    MAX_ABS_TOL,
                    "decode is_causal + kv_len != dense",
                )

    def test_mask_is_causal_requires_kv_len(self):
        """is_causal=True with L_q != L_kv and no kv_len should raise."""
        B, H, Lq, Lk, D = 1, 4, 32, 64, 128
        torch.manual_seed(0)
        q = torch.randn(B, H, Lq, D, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(B, H, Lk, D, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(B, H, Lk, D, dtype=torch.bfloat16, device="cuda")
        with self.assertRaises(RuntimeError):
            self.sdpa(q, k, v, is_causal=True)

    def test_symbolic_query_length_keeps_its_range(self):
        """Lowering a call with a symbolic L_q keeps the declared range: a
        guard on L_q (the TMA path and its tiles depend on it) would pin the
        method's width to the side of the example it took."""
        from executorch.backends.cuda.cuda_backend import CudaBackend
        from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
        from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower

        sdpa_module = importlib.import_module(
            "executorch.backends.cuda.triton.kernels.sdpa"
        )

        class Attend(torch.nn.Module):
            def forward(self, q, k, v, mask, kv_len):
                return torch.ops.triton.sdpa(
                    q, k, v, mask, 0.0, mask is None, 0.0, True, kv_len
                )

        # (D, traced L_q, masked, SM90): the masked call; a call that can
        # take TMA; one that cannot (D = 256) whose L_kv check came first; the
        # same D = 128 call before SM90; a D = 64 call at a short traced L_q.
        cases = [
            (128, 576, True, None),
            (128, 576, False, True),
            (256, 4, False, True),
            (128, 576, False, False),
            (64, 4, False, True),
        ]
        H_q, H_kv, Lk = 4, 2, 16384
        for D, Lq, masked, sm90 in cases:
            with self.subTest(D=D, Lq=Lq, masked=masked, sm90=sm90):
                torch._dynamo.reset()
                q = torch.randn(1, H_q, Lq, D, dtype=torch.bfloat16, device="cuda")
                k = torch.randn(1, H_kv, Lk, D, dtype=torch.bfloat16, device="cuda")
                mask = (
                    torch.ones(1, 1, Lq, Lk, dtype=torch.bool, device="cuda")
                    if masked
                    else None
                )
                kv_len = torch.tensor([Lk // 2], device="cuda")
                width = torch.export.Dim("width", min=2, max=4096)
                program = torch.export.export(
                    Attend(),
                    (q, k, k, mask, kv_len),
                    dynamic_shapes=(
                        {2: width},
                        None,
                        None,
                        {2: width} if masked else None,
                        None,
                    ),
                )
                arch = (
                    contextlib.nullcontext()
                    if sm90 is None
                    else mock.patch.object(
                        sdpa_module,
                        "_cuda_compile_target_is_sm90_or_newer",
                        return_value=sm90,
                    )
                )
                with arch:
                    plan = (
                        to_edge_transform_and_lower(
                            program,
                            partitioner=[
                                CudaPartitioner(
                                    [
                                        CudaBackend.generate_method_name_compile_spec(
                                            "forward"
                                        )
                                    ]
                                )
                            ],
                            compile_config=EdgeCompileConfig(_check_ir_validity=False),
                        )
                        .to_executorch()
                        .executorch_program.execution_plan[0]
                    )
                carrying = (0, 3) if masked else (0,)
                widths = [plan.values[plan.inputs[i]].val.sizes[2] for i in carrying]
                self.assertEqual(widths, [4096] * len(carrying))


if __name__ == "__main__":
    unittest.main()
