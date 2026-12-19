# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import itertools
import unittest

import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.examples.models.lfm2.short_conv import ShortConv
from executorch.examples.models.llama.llama_transformer import construct_transformer
from executorch.examples.models.llama.model_args import ModelArgs
from executorch.exir import to_edge_transform_and_lower
from executorch.extension.pybindings.portable_lib import (
    _load_for_executorch_from_buffer,
)
from parameterized import parameterized


def _pos(start: int, length: int) -> torch.Tensor:
    return torch.arange(start, start + length, dtype=torch.long)


class ShortConvStateTest(unittest.TestCase):
    def test_short_conv_resets_state_on_new_sequence(self):
        torch.manual_seed(0)
        conv = ShortConv(dim=8).eval()
        first = torch.randn(1, 5, 8)
        second = torch.randn(1, 4, 8)

        with torch.no_grad():
            fresh = conv(second, _pos(0, 4))
            conv(first, _pos(0, 5))
            self.assertFalse(torch.allclose(conv.conv_state, torch.zeros(1, 2, 8)))
            after_first = conv(second, _pos(0, 4))

        torch.testing.assert_close(after_first, fresh)

    def test_short_conv_keeps_state_within_sequence(self):
        torch.manual_seed(0)
        conv = ShortConv(dim=8).eval()
        x = torch.randn(1, 6, 8)

        with torch.no_grad():
            full = conv(x, _pos(0, 6))
            prefill = conv(x[:, :3], _pos(0, 3))
            decode = [conv(x[:, i : i + 1], _pos(i, 1)) for i in range(3, 6)]

        torch.testing.assert_close(torch.cat([prefill, *decode], dim=1), full)

    def test_short_conv_no_input_pos_does_not_leak_state(self):
        torch.manual_seed(0)
        conv = ShortConv(dim=8).eval()
        x = torch.randn(1, 4, 8)

        with torch.no_grad():
            first = conv(x)
            second = conv(x)

        torch.testing.assert_close(first, second)


class BCTShortConvReference(ShortConv):
    """The pre-BTC forward path, with the same parameters and reset behavior."""

    def __init__(self, source: ShortConv):
        super().__init__(source.dim, source.L_cache, source.bias)
        # Match the parent allocation, including singleton-dimension strides.
        self.conv_state = torch.zeros(1, source.dim, source.L_cache - 1, device="cpu")
        state = source.state_dict()
        state["conv_state"] = state["conv_state"].transpose(-1, -2).contiguous()
        self.to(source.conv.weight.dtype)
        self.load_state_dict(state)

    def forward(
        self, x: torch.Tensor, input_pos: torch.Tensor | None = None
    ) -> torch.Tensor:
        self._maybe_reset_state(input_pos)
        B = self.B_proj(x).transpose(-1, -2)
        C = self.C_proj(x).transpose(-1, -2)
        x = self.x_proj(x).transpose(-1, -2)
        Bx = torch.cat([self.conv_state, B * x], dim=-1)
        with torch.no_grad():
            self.conv_state.copy_(Bx[..., -(self.L_cache - 1) :])
        conv_out = self.conv(Bx)[..., : x.size(-1)]
        return self.out_proj((C * conv_out).transpose(-1, -2).contiguous())


class ShortConvNumericsTest(unittest.TestCase):
    @parameterized.expand(
        itertools.product(
            (1, 7, 8),
            (2, 3, 5),
            (False, True),
            (torch.float32, torch.float16, torch.bfloat16),
        )
    )
    @torch.no_grad()
    def test_matches_bct_reference(self, dim, cache_length, bias, dtype):
        torch.manual_seed(0)
        conv = ShortConv(dim, cache_length, bias=bias).eval().to(dtype)
        reference = BCTShortConvReference(conv).eval()
        self.assertEqual(
            reference.conv_state.stride(),
            (dim * (cache_length - 1), cache_length - 1, 1),
        )
        x = torch.randn(1, 9, dim, dtype=dtype)
        full = reference(x, _pos(0, 9))
        torch.testing.assert_close(conv(x, _pos(0, 9)), full)
        pieces = []
        start = 0
        for length in (1, 2, 4, 1, 1):
            chunk = x[:, start : start + length]
            pos = _pos(start, length)
            actual = conv(chunk, pos)
            torch.testing.assert_close(actual, reference(chunk, pos))
            torch.testing.assert_close(
                conv.conv_state,
                reference.conv_state.transpose(-1, -2),
                rtol=0,
                atol=0,
            )
            self.assertEqual(conv.conv_state.shape, (1, cache_length - 1, dim))
            pieces.append(actual)
            start += length
        torch.testing.assert_close(torch.cat(pieces, dim=1), full)
        torch.testing.assert_close(conv(x), reference(x))
        conv.reset_cache()
        reference.reset_cache()
        torch.testing.assert_close(conv(x, _pos(9, 9)), reference(x, _pos(9, 9)))

    @torch.no_grad()
    def test_unit_kernel_has_empty_history(self):
        conv = ShortConv(7, L_cache=1, bias=True).eval()
        x = torch.randn(1, 3, 7)
        expected = conv.out_proj(
            conv.C_proj(x)
            * conv.conv((conv.B_proj(x) * conv.x_proj(x)).transpose(1, 2)).transpose(
                1, 2
            )
        )
        torch.testing.assert_close(conv(x, _pos(0, 3)), expected)
        self.assertEqual(conv.conv_state.shape, (1, 0, 7))
        torch.testing.assert_close(conv(x[:, :1], _pos(3, 1)), expected[:, :1])

    @parameterized.expand(((float("nan"),), (float("inf"),), (-float("inf"),)))
    @torch.no_grad()
    def test_nonfinite_position_reset_preserves_existing_contract(self, value):
        conv = ShortConv(8).eval()
        reference = BCTShortConvReference(conv).eval()
        x = torch.randn(1, 1, 8)
        conv.conv_state.fill_(value)
        reference.conv_state.fill_(value)
        actual = conv(x, _pos(0, 1))
        torch.testing.assert_close(actual, reference(x, _pos(0, 1)), equal_nan=True)
        self.assertFalse(torch.isfinite(actual).all())
        conv.reset_cache()
        self.assertTrue(torch.isfinite(conv(x, _pos(0, 1))).all())
        conv.conv_state.fill_(value)
        self.assertTrue(torch.isfinite(conv(x)).all())


class ShortConvRuntimeTest(unittest.TestCase):
    def _runtime(self, conv, use_xnnpack, with_position=True, start_only=False):
        seq = torch.export.Dim("seq", min=1, max=9)
        inputs = (torch.randn(1, 4, conv.dim, dtype=conv.conv.weight.dtype),)
        shapes = ({1: seq},)
        if with_position:
            inputs += (_pos(0, 1 if start_only else 4),)
            shapes += ({} if start_only else {0: seq},)
        with torch.no_grad():
            ep = torch.export.export(copy.deepcopy(conv), inputs, dynamic_shapes=shapes)
            edge = to_edge_transform_and_lower(
                ep,
                partitioner=[XnnpackPartitioner()] if use_xnnpack else [],
            )
            program = edge.to_executorch()
        plan = program.executorch_program.execution_plan[0]
        self.assertEqual(bool(plan.delegates), use_xnnpack)
        if use_xnnpack:
            self.assertNotIn("aten::convolution", [op.name for op in plan.operators])
        return _load_for_executorch_from_buffer(program.buffer)

    @parameterized.expand(
        (
            (7, 2, False, (False, torch.float32)),
            (8, 3, True, (False, torch.float32)),
            (7, 3, True, (True, torch.float32)),
            (8, 5, False, (True, torch.float32)),
            (7, 5, False, (True, torch.float16)),
            (8, 2, True, (True, torch.float16)),
        )
    )
    @torch.no_grad()
    def test_dynamic_prefill_decode_and_reset(self, dim, cache_length, bias, backend):
        use_xnnpack, dtype = backend
        torch.manual_seed(0)
        conv = ShortConv(dim, cache_length, bias=bias).eval().to(dtype)
        reference = BCTShortConvReference(conv).eval()
        runtime = self._runtime(conv, use_xnnpack)
        old_runtime = self._runtime(reference, use_xnnpack)
        x = torch.randn(1, 9, dim, dtype=dtype)
        full = reference(x, _pos(0, 9))
        # Fused fp16 kernels round differently from eager; backend parity stays exact.
        reference_tolerances = (
            {"rtol": 1e-3, "atol": torch.finfo(dtype).eps}
            if dtype == torch.float16
            else {}
        )
        # Reset again with one token after a long sequence; then chunked prefill
        # and single-token decode must not see the old tail of the cache.
        for lengths in ((9,), (1, 2, 4, 1, 1), (4, 4, 1)):
            start = 0
            pieces = []
            for length in lengths:
                inputs = [x[:, start : start + length], _pos(start, length)]
                actual = runtime.forward(inputs)[0].clone()
                old_actual = old_runtime.forward(inputs)[0].clone()
                torch.testing.assert_close(actual, old_actual, rtol=0, atol=0)
                expected = reference(*inputs)
                torch.testing.assert_close(old_actual, expected, **reference_tolerances)
                torch.testing.assert_close(actual, expected, **reference_tolerances)
                pieces.append(actual)
                start += length
            torch.testing.assert_close(
                torch.cat(pieces, dim=1), full, **reference_tolerances
            )

    @parameterized.expand(((False,), (True,)))
    @torch.no_grad()
    def test_dynamic_prefill_with_single_start_position(self, use_xnnpack):
        conv = ShortConv(8, bias=True).eval()
        reference = BCTShortConvReference(conv).eval()
        runtime = self._runtime(conv, use_xnnpack, start_only=True)
        x = torch.randn(1, 9, 8)
        for lengths in ((9,), (1, 2, 4, 1, 1)):
            start = 0
            for length in lengths:
                inputs = [x[:, start : start + length], _pos(start, 1)]
                torch.testing.assert_close(
                    runtime.forward(inputs)[0], reference(*inputs)
                )
                start += length

    @parameterized.expand(((False,), (True,)))
    @torch.no_grad()
    def test_dynamic_whole_sequences_without_position(self, use_xnnpack):
        conv = ShortConv(8).eval()
        reference = BCTShortConvReference(conv).eval()
        runtime = self._runtime(conv, use_xnnpack, with_position=False)
        for length in (9, 1, 4, 1):
            x = torch.randn(1, length, 8)
            torch.testing.assert_close(runtime.forward([x])[0], reference(x))


class Lfm2HybridModelStateTest(unittest.TestCase):
    def _make_model(self) -> torch.nn.Module:
        args = ModelArgs(
            dim=32,
            hidden_dim=64,
            n_layers=3,
            n_heads=4,
            n_kv_heads=2,
            vocab_size=64,
            max_seq_len=32,
            max_context_len=32,
            max_batch_size=1,
            use_kv_cache=True,
            use_hf_rope=True,
            use_qk_norm=True,
            qk_norm_before_rope=True,
            generate_full_logits=True,
            layer_types=["conv", "full_attention", "conv"],
        )
        return construct_transformer(args).eval()

    def test_new_sequence_matches_fresh_model(self):
        torch.manual_seed(0)
        model = self._make_model()
        reused = copy.deepcopy(model)
        first = torch.randint(0, 64, (1, 7))
        second = torch.randint(0, 64, (1, 5))

        with torch.no_grad():
            fresh = model(second, {"input_pos": _pos(0, 5)})
            reused(first, {"input_pos": _pos(0, 7)})
            after_first = reused(second, {"input_pos": _pos(0, 5)})

        torch.testing.assert_close(after_first, fresh)

    @torch.no_grad()
    def test_hybrid_logits_match_bct_reference(self):
        torch.manual_seed(0)
        model = self._make_model()
        reference = copy.deepcopy(model)
        reference.layers[0].conv = BCTShortConvReference(model.layers[0].conv).eval()
        reference.layers[2].conv = BCTShortConvReference(model.layers[2].conv).eval()
        tokens = torch.randint(0, 64, (1, 9))
        full = reference(tokens, {"input_pos": _pos(0, 9)})
        for lengths in ((9,), (1, 2, 4, 1, 1)):
            start = 0
            pieces = []
            for length in lengths:
                chunk = tokens[:, start : start + length]
                options = {"input_pos": _pos(start, length)}
                actual = model(chunk, options)
                torch.testing.assert_close(actual, reference(chunk, options))
                pieces.append(actual)
                start += length
            torch.testing.assert_close(torch.cat(pieces, dim=1), full)


if __name__ == "__main__":
    unittest.main()
