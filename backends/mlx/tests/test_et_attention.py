# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import unittest
from dataclasses import replace

import torch
from executorch.backends.mlx.llm.et_attention import MLXAttentionMHA
from executorch.backends.mlx.llm.source_transformation import (
    transform_attention_mha_to_mlx,
)
from executorch.examples.models.llama.attention import AttentionMHA
from executorch.examples.models.llama.model_args import ModelArgs
from executorch.examples.models.llama.rope import Rope
from torch._subclasses.fake_tensor import FakeTensorMode


class AttentionStep(torch.nn.Module):
    def __init__(self, attention: MLXAttentionMHA):
        super().__init__()
        self.attention = attention

    def forward(self, x: torch.Tensor, input_pos: torch.Tensor) -> torch.Tensor:
        cos, sin = self.attention.rope.get_freqs(input_pos, x.shape[1])
        return self.attention(x, cos, sin, input_pos=input_pos)[0]


class MLXAttentionTest(unittest.TestCase):
    def _make_attention(self, sliding=True, before_rope=True, dtype=torch.float32):
        torch.manual_seed(17)
        args = ModelArgs(
            dim=32,
            n_heads=4,
            n_kv_heads=2,
            head_dim=8,
            n_layers=1,
            max_batch_size=1,
            max_seq_len=4 if sliding else 9,
            max_context_len=24,
            use_kv_cache=True,
            enable_dynamic_shape=True,
            use_hf_rope=True,
            partial_rotary_factor=0.5,
            use_qk_norm=True,
            qk_norm_before_rope=before_rope,
            headwise_attn_output_gate=True,
            sliding_window=4,
            layer_types=["sliding_attention" if sliding else "full_attention"],
        )
        source = AttentionMHA(args, 0, Rope(args)).eval().to(dtype)
        with torch.no_grad():
            source.q_norm_fn.weight.copy_(torch.linspace(0.5, 1.5, args.head_dim))
            source.k_norm_fn.weight.copy_(torch.linspace(1.5, 0.5, args.head_dim))
        reference_args = replace(args, use_kv_cache=False, max_seq_len=9)
        reference = (
            AttentionMHA(reference_args, 0, Rope(reference_args)).eval().to(dtype)
        )
        reference_weights = {
            name: value
            for name, value in source.state_dict().items()
            if not name.startswith("kv_cache.")
        }
        reference.load_state_dict(reference_weights)
        converted = MLXAttentionMHA.from_attention_mha(source)
        return source, reference, converted

    def _reference(self, reference, x):
        rope = reference.rope
        return reference(x, rope.freqs_cos[: x.shape[1]], rope.freqs_sin[: x.shape[1]])[
            0
        ]

    def _chunks(self, step, x, chunks):
        outputs = []
        start = 0
        for length in chunks:
            outputs.append(step(x[:, start : start + length], torch.tensor([start])))
            start += length
        self.assertEqual(start, x.shape[1])
        return torch.cat(outputs, dim=1)

    @torch.no_grad()
    def test_chunked_prefill_decode_and_restart(self):
        for sliding in (False, True):
            for before_rope in (False, True):
                for dtype in (torch.float32, torch.float16):
                    with self.subTest(
                        sliding=sliding, before_rope=before_rope, dtype=dtype
                    ):
                        _, reference, converted = self._make_attention(
                            sliding, before_rope, dtype
                        )
                        step = AttentionStep(converted)
                        x = torch.randn(1, 15, 32, dtype=dtype)
                        expected = self._reference(reference, x)
                        actual = self._chunks(step, x, (3, 5, 2, 1, 4))
                        tolerance = 2e-3 if dtype == torch.float16 else 1e-5
                        torch.testing.assert_close(
                            actual, expected, atol=tolerance, rtol=tolerance
                        )
                        # A shorter new sequence must not see the previous cache tail.
                        restarted = torch.randn(1, 9, 32, dtype=dtype)
                        actual = self._chunks(step, restarted, (2, 5, 1, 1))
                        torch.testing.assert_close(
                            actual,
                            self._reference(reference, restarted),
                            atol=tolerance,
                            rtol=tolerance,
                        )

    def test_conversion_preserves_weights_and_geometry(self):
        source, reference, converted = self._make_attention()
        self.assertEqual(source.rope.params.max_seq_len, 4)
        self.assertFalse(reference.use_kv_cache)
        self.assertEqual(reference.rope.params.max_seq_len, 9)
        self.assertIs(converted.og, source.og)
        self.assertIs(converted.q_norm_fn, source.q_norm_fn)
        self.assertIs(converted.k_norm_fn, source.k_norm_fn)
        self.assertIs(converted.rope, source.rope)
        self.assertTrue(converted.is_sliding)
        self.assertEqual(converted.window_size, 4)
        self.assertEqual(converted.rope_dims, 4)
        self.assertEqual(converted.kv_cache.k_cache.shape[2], 24)
        self.assertEqual(
            converted.kv_cache.k_cache.dtype, source.kv_cache.k_cache.dtype
        )
        self.assertIsNot(converted.kv_cache.k_cache, source.kv_cache.k_cache)
        container = torch.nn.ModuleList([source])
        transform_attention_mha_to_mlx(container)
        self.assertIsInstance(container[0], MLXAttentionMHA)
        self.assertIs(container[0].og, source.og)

    @torch.no_grad()
    def test_registry_constructor(self):
        source, reference, _ = self._make_attention()
        direct = MLXAttentionMHA(source.rope.params, 0, source.rope).eval()
        direct.load_state_dict(
            {
                name: value
                for name, value in source.state_dict().items()
                if not name.startswith("kv_cache.")
            },
            strict=False,
        )
        x = torch.randn(1, 9, 32)
        torch.testing.assert_close(
            AttentionStep(direct)(x, torch.tensor([0])), self._reference(reference, x)
        )

    @torch.no_grad()
    def test_gate_and_window_negative_controls(self):
        _, reference, converted = self._make_attention()
        x = torch.randn(1, 12, 32)
        expected = self._reference(reference, x)
        without_gate = copy.deepcopy(reference)
        without_gate.headwise_attn_output_gate = False
        without_window = copy.deepcopy(reference)
        without_window.mask.copy_(torch.ones_like(without_window.mask).tril())
        self.assertGreater(
            (expected - self._reference(without_gate, x)).abs().max().item(), 1e-3
        )
        self.assertGreater(
            (expected - self._reference(without_window, x)).abs().max().item(), 1e-3
        )
        torch.testing.assert_close(
            AttentionStep(converted)(x, torch.tensor([0])),
            expected,
            atol=1e-5,
            rtol=1e-5,
        )

    @torch.no_grad()
    def test_export_replays_dynamic_chunks(self):
        for sliding in (False, True):
            with self.subTest(sliding=sliding):
                _, reference, converted = self._make_attention(sliding)
                step = AttentionStep(converted)
                seq = torch.export.Dim("seq", min=1, max=9)
                exported = torch.export.export(
                    step,
                    (torch.randn(1, 3, 32), torch.tensor([0])),
                    dynamic_shapes=({1: seq}, None),
                    strict=True,
                )
                targets = [
                    node.target
                    for node in exported.graph.nodes
                    if node.op == "call_function"
                ]
                self.assertIn(torch.ops.mlx.custom_sdpa.default, targets)
                self.assertEqual(
                    targets.count(torch.ops.mlx.kv_cache_update.default), 2
                )
                self.assertIn(torch.ops.aten.sigmoid.default, targets)
                x = torch.randn(1, 15, 32)
                actual = self._chunks(exported.module(), x, (3, 5, 2, 1, 4))
                torch.testing.assert_close(
                    actual, self._reference(reference, x), atol=1e-5, rtol=1e-5
                )
                restarted = torch.randn(1, 7, 32)
                actual = self._chunks(exported.module(), restarted, (2, 4, 1))
                torch.testing.assert_close(
                    actual, self._reference(reference, restarted), atol=1e-5, rtol=1e-5
                )

    @torch.no_grad()
    def test_lfm3_window_boundary_and_disabled_features(self):
        for sliding, gated, window in (
            (True, True, 256),
            (False, True, 256),
            (True, False, 256),
            (True, False, 0),
            (False, False, 0),
        ):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(
                    sliding=sliding, gated=gated, window=window, dtype=dtype
                ):
                    torch.manual_seed(17)
                    args = ModelArgs(
                        dim=32,
                        n_heads=4,
                        n_kv_heads=2,
                        head_dim=8,
                        n_layers=1,
                        max_batch_size=1,
                        max_seq_len=256,
                        max_context_len=1024,
                        use_kv_cache=True,
                        enable_dynamic_shape=True,
                        use_hf_rope=True,
                        partial_rotary_factor=0.5,
                        use_qk_norm=True,
                        qk_norm_before_rope=True,
                        headwise_attn_output_gate=gated,
                        sliding_window=window,
                        layer_types=[
                            "sliding_attention" if sliding else "full_attention"
                        ],
                    )
                    source = AttentionMHA(args, 0, Rope(args)).eval().to(dtype)
                    reference_args = replace(args, use_kv_cache=False, max_seq_len=641)
                    reference = (
                        AttentionMHA(reference_args, 0, Rope(reference_args))
                        .eval()
                        .to(dtype)
                    )
                    reference.load_state_dict(
                        {
                            name: value
                            for name, value in source.state_dict().items()
                            if not name.startswith("kv_cache.")
                        }
                    )
                    converted = MLXAttentionMHA.from_attention_mha(source)
                    self.assertEqual(hasattr(converted, "og"), gated)
                    self.assertEqual(converted.window_size, window if sliding else None)
                    x = torch.randn(1, 641, 32, dtype=dtype)
                    actual = self._chunks(
                        AttentionStep(converted), x, (128, 128, 256, 128, 1)
                    )
                    tolerance = 2e-2 if dtype == torch.bfloat16 else 1e-5
                    torch.testing.assert_close(
                        actual,
                        self._reference(reference, x),
                        atol=tolerance,
                        rtol=tolerance,
                    )

    def test_fake_cache_update_linear_and_ring_positions(self):
        with FakeTensorMode():
            cache = torch.zeros(1, 1, 24, 4)
            one_token = torch.zeros(1, 1, 1, 4)
            result = torch.ops.mlx.kv_cache_update(cache, one_token, 23)
            self.assertEqual(result.shape, (1,))
            self.assertEqual(result.dtype, one_token.dtype)
            ring_result = torch.ops.mlx.kv_cache_update(
                cache, one_token, 30, ring_size=8
            )
            self.assertEqual(ring_result.shape, (1,))

    def test_rejects_cache_overflow(self):
        _, _, converted = self._make_attention()
        with self.assertRaises(RuntimeError):
            AttentionStep(converted)(torch.randn(1, 3, 32), torch.tensor([23]))
