# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from dataclasses import replace

import torch
import torch.nn.functional as F
from executorch.examples.models.llama.attention import (
    AttentionMHA,
    KVCache,
    RingKVCache,
)
from executorch.examples.models.llama.model_args import ModelArgs
from executorch.examples.models.llama.rope import Rope


class SlidingPrefillTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.args = ModelArgs(
            dim=16,
            n_layers=2,
            n_heads=2,
            n_kv_heads=1,
            head_dim=8,
            max_seq_len=256,
            max_context_len=1024,
            sliding_window=256,
            layer_types=["sliding_attention", "full_attention"],
            use_kv_cache=True,
            enable_dynamic_shape=True,
        )

    def test_rejects_chunk_above_window(self) -> None:
        args = replace(self.args, max_seq_len=257)
        with self.assertRaisesRegex(
            ValueError,
            r"max_seq_len \(257\) must not exceed "
            r"sliding_window \(256\) for cached sliding attention",
        ):
            AttentionMHA(args, layer_id=0, rope=Rope(args))

    def test_rejects_old_spark_recipe(self) -> None:
        args = replace(self.args, max_seq_len=1024, sliding_window=512)
        with self.assertRaisesRegex(
            ValueError,
            r"max_seq_len \(1024\) must not exceed "
            r"sliding_window \(512\) for cached sliding attention",
        ):
            AttentionMHA(args, layer_id=0, rope=Rope(args))

    def test_full_attention_allows_chunk_above_window(self) -> None:
        args = replace(self.args, max_seq_len=1024)
        attention = AttentionMHA(args, layer_id=1, rope=Rope(args))
        self.assertIsInstance(attention.kv_cache, KVCache)
        self.assertNotIsInstance(attention.kv_cache, RingKVCache)
        self.assertEqual(attention.kv_cache.k_cache.shape[2], 1024)

    def test_uncached_sliding_attention_allows_chunk_above_window(self) -> None:
        args = replace(self.args, max_seq_len=1024, use_kv_cache=False)
        rope = Rope(args)
        attention = AttentionMHA(args, layer_id=0, rope=rope)
        x = torch.randn(1, 1024, args.dim)
        with torch.no_grad():
            output, _ = attention(x, *rope.get_freqs(None, 1024))
        self.assertEqual(output.shape, x.shape)
        self.assertTrue(torch.isfinite(output).all())

    def test_lfm3_sized_prefill_matches_uncached_after_wrap(self) -> None:
        rope = Rope(self.args)
        reference_args = replace(self.args, use_kv_cache=False)
        reference = AttentionMHA(reference_args, layer_id=0, rope=Rope(reference_args))
        attention = AttentionMHA(self.args, layer_id=0, rope=rope)
        attention.load_state_dict(reference.state_dict(), strict=False)
        self.assertIsInstance(attention.kv_cache, RingKVCache)
        self.assertEqual(attention.kv_cache.k_cache.shape[2], 512)
        x = torch.randn(1, 768, self.args.dim)
        with torch.no_grad():
            expected, _ = reference(x, *reference.rope.get_freqs(None, 768))
            for start in range(0, 768, 256):
                input_pos = torch.tensor([start])
                actual, _ = attention(
                    x[:, start : start + 256],
                    *rope.get_freqs(input_pos, 256),
                    input_pos=input_pos,
                )
                torch.testing.assert_close(
                    actual, expected[:, start : start + 256], rtol=1e-5, atol=1e-6
                )

    def test_chunk_above_window_plus_one_loses_early_query_keys(self) -> None:
        cache = RingKVCache(1, 4, 1, 1, enable_dynamic_shape=True)
        history = torch.arange(4, dtype=torch.float32).reshape(1, 1, 4, 1)
        cache.update(torch.tensor([0]), torch.zeros_like(history), history)
        values = torch.arange(4, 10, dtype=torch.float32).reshape(1, 1, 6, 1)
        keys, cached_values = cache.update(
            torch.tensor([4]), torch.zeros_like(values), values
        )
        positions = cache.cache_positions_manager.cache_positions
        self.assertNotIn(1, positions.tolist())
        self.assertIn(9, positions.tolist())
        query = torch.zeros_like(values)
        actual = F.scaled_dot_product_attention(
            query,
            keys,
            cached_values,
            attn_mask=cache.create_causal_mask_for_ring_buffer(4, 6),
        )
        all_values = torch.arange(10, dtype=torch.float32).reshape(1, 1, 10, 1)
        delta = torch.arange(4, 10).reshape(-1, 1) - torch.arange(10)
        expected = F.scaled_dot_product_attention(
            query,
            torch.zeros_like(all_values),
            all_values,
            attn_mask=(delta >= 0) & (delta < 4),
        )
        self.assertEqual(expected[0, 0, 0, 0].item(), 2.5)
        self.assertEqual(actual[0, 0, 0, 0].item(), 3.0)
        torch.testing.assert_close(actual[:, :, 1:], expected[:, :, 1:])
