# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import sys
import unittest
from unittest import mock

import torch
from executorch.examples.models.llama.attention import AttentionMHA, KVCache
from executorch.examples.models.llama.model_args import ModelArgs
from executorch.examples.models.llama.rope import Rope
from executorch.examples.models.llama.source_transformation.attention_sink import (
    enable_attention_sink,
    KVCacheWithAttentionSink,
    RopeWithAttentionSink,
)
from executorch.examples.models.llama.source_transformation.custom_kv_cache import (
    CustomKVCache,
    CustomKVCacheWithAttentionSink,
    CustomRingKVCache,
    QuantizedKVCache,
    QuantizedRingKVCache,
    replace_kv_cache_with_ring_kv_cache,
)


class KVCacheBackwardCompatibilityTest(unittest.TestCase):
    def params(self):
        return ModelArgs(
            dim=16,
            n_layers=1,
            n_heads=2,
            head_dim=8,
            max_context_len=64,
            max_seq_len=16,
            use_kv_cache=True,
            enable_dynamic_shape=True,
        )

    def test_custom_sink_keeps_legacy_positional_and_mixed_calls(self):
        caches = [
            CustomKVCacheWithAttentionSink(1, 2, 8, window_size=4, sink_size=2),
            CustomKVCacheWithAttentionSink(1, 2, 8, 4, 2, torch.float64),
            CustomKVCacheWithAttentionSink(
                max_batch_size=1, n_heads=2, head_dim=8, window_size=4, sink_size=2
            ),
        ]
        for cache in caches:
            self.assertEqual(cache.k_cache.shape, (1, 10, 2, 8))
            self.assertEqual(cache.window_size, 4)
            self.assertEqual(cache.sink_size, 2)
        self.assertEqual(caches[1].k_cache.dtype, torch.float64)

    def test_sink_cache_keeps_legacy_rope_and_dtype_position(self):
        rope = RopeWithAttentionSink(self.params(), 4, 2)
        cache = KVCacheWithAttentionSink(2, 8, True, rope, 4, 2, 1, torch.float64)
        self.assertEqual(rope.ring_size, 8)
        self.assertEqual(cache.k_cache.shape, (1, 2, 10, 8))
        self.assertEqual(cache.k_cache.dtype, torch.float64)
        values = torch.randn(1, 2, 5, 8, dtype=torch.float64)
        cache.update(torch.tensor([0]), values, values)
        torch.testing.assert_close(cache.k_cache[:, :, :5], values)

    def test_sink_sizing_options_are_optional_keywords(self):
        rope = RopeWithAttentionSink(self.params(), 4, 2, max_seq_len=3)
        cache = KVCacheWithAttentionSink(
            2, 8, True, rope, 4, 2, max_context_length=64, max_seq_len=3
        )
        custom = CustomKVCacheWithAttentionSink(
            1, 2, 8, 4, 2, max_context_length=64, max_seq_len=3
        )
        self.assertEqual(cache.k_cache.shape, (1, 2, 9, 8))
        self.assertEqual(custom.k_cache.shape, (1, 9, 2, 8))
        converted = CustomKVCacheWithAttentionSink.from_kv_cache_with_attention_sink(
            cache
        )
        self.assertEqual(converted.k_cache.shape, custom.k_cache.shape)

    def test_sink_conversion_accepts_the_legacy_cache_contract(self):
        rope = RopeWithAttentionSink(self.params(), 4, 2)
        cache = KVCacheWithAttentionSink(2, 8, True, rope, 4, 2)
        # Existing cache objects did not carry the new sizing metadata.
        del cache.full_context_length
        del cache.max_seq_len
        converted = CustomKVCacheWithAttentionSink.from_kv_cache_with_attention_sink(
            cache
        )
        self.assertEqual(converted.k_cache.shape, (1, 10, 2, 8))

    def test_ring_factories_keep_legacy_two_argument_calls(self):
        for source in [
            CustomKVCache(1, 64, 2, 8, torch.float64),
            KVCache(1, 64, 2, 8, True, torch.float64),
        ]:
            with self.subTest(source=type(source)):
                custom = CustomRingKVCache.from_custom_kv_cache(source, 4)
                self.assertEqual(custom.k_cache.shape, (1, 8, 2, 8))
                self.assertEqual(custom.k_cache.dtype, torch.float64)
                self.assertEqual(custom.window_size, 4)
                sized = CustomRingKVCache.from_custom_kv_cache(source, 4, max_seq_len=3)
                self.assertEqual(sized.k_cache.shape, (1, 7, 2, 8))
        quantized = QuantizedRingKVCache.from_quantized_kv_cache(
            QuantizedKVCache(1, 64, 2, 8), 4
        )
        self.assertEqual(quantized.k_cache.shape, (1, 8, 2, 8))
        self.assertEqual(quantized.window_size, 4)

    def test_ring_transformation_keeps_legacy_capacity_and_new_opt_in(self):
        for max_seq_len, cache_size in [(None, 8), (3, 7)]:
            model = torch.nn.Module()
            layer = torch.nn.Module()
            layer.attention = torch.nn.Module()
            layer.attention.kv_cache = KVCache(1, 64, 2, 8, True)
            layer.attention.SDPA = torch.nn.Identity()
            model.layers = torch.nn.ModuleList([layer])
            # This regular-cache path does not execute native custom operators.
            with mock.patch.dict(
                sys.modules,
                {"executorch.extension.llm.custom_ops.custom_ops": mock.Mock()},
            ):
                if max_seq_len is None:
                    replace_kv_cache_with_ring_kv_cache(model, [4])
                else:
                    replace_kv_cache_with_ring_kv_cache(
                        model, [4], max_seq_len=max_seq_len
                    )
            self.assertEqual(layer.attention.kv_cache.k_cache.size(2), cache_size)
            self.assertEqual(layer.attention.kv_cache.window_size, 4)

    def test_attention_sink_transformation_keeps_legacy_four_argument_call(self):
        params = self.params()
        model = torch.nn.Module()
        model.rope = Rope(params)
        model.attention = AttentionMHA(params, 0, model.rope)
        enable_attention_sink(model, params, 2, 4)
        self.assertEqual(model.rope.ring_size, 8)
        self.assertEqual(model.attention.kv_cache.k_cache.size(2), 10)
