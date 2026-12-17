# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import itertools
import unittest
from types import SimpleNamespace
from typing import Optional
from unittest.mock import MagicMock, patch

import pytest
import torch

pytest.importorskip("lm_eval", reason="requires lm-evaluation-harness")

from executorch.examples.models.llama import eval_llama_lib  # noqa: E402
from executorch.examples.models.llama.evaluate.eager_eval import (  # noqa: E402
    EagerEvalWrapper,
)


class TestEagerEvalWrapperTokenIds(unittest.TestCase):
    @staticmethod
    def _wrapper(**token_ids: Optional[int]) -> EagerEvalWrapper:
        # HFLM initialization loads a model and is unrelated to these properties.
        wrapper = object.__new__(EagerEvalWrapper)
        wrapper._tokenizer = SimpleNamespace(**token_ids)  # pyre-ignore[8]
        return wrapper

    def test_token_id_fallbacks(self):
        cases = (
            ({"bos_id": 1, "eot_id": 2, "eos_id": 3}, 2, 1),
            ({"bos_id": 0, "eot_id": 2, "eos_id": 3}, 2, 0),
            ({"bos_id": None, "eot_id": 2, "eos_id": 3}, 2, 2),
            ({"bos_id": None, "eot_id": 0, "eos_id": 3}, 0, 0),
            ({"bos_id": None, "eot_id": None, "eos_id": 0}, 0, 0),
            ({"eos_id": 0}, 0, 0),
        )

        for token_ids, expected_eot, expected_prefix in cases:
            with self.subTest(token_ids=token_ids):
                wrapper = self._wrapper(**token_ids)
                self.assertEqual(wrapper.eot_token_id, expected_eot)
                self.assertEqual(wrapper.prefix_token_id, expected_prefix)


class TestETPybindEvalWrapper(unittest.TestCase):
    @staticmethod
    def _wrapper(use_kv_cache, tokens, max_seq_length):
        # The wrapper reads use_kv_cache and the size of the forward's token input.
        pte = MagicMock()
        pte.run_method.side_effect = {"use_kv_cache": [use_kv_cache]}.get
        pte.method_meta().input_tensor_meta().sizes.return_value = (1, tokens)
        config = SimpleNamespace(
            base=SimpleNamespace(tokenizer_path="tokenizer.model"),
            export=SimpleNamespace(max_seq_length=max_seq_length),
        )
        with patch(
            "lm_eval.models.huggingface.HFLM.__init__", return_value=None
        ), patch(
            "executorch.extension.pybindings.portable_lib._load_for_executorch",
            return_value=pte,
        ), patch.object(
            eval_llama_lib, "get_tokenizer"
        ):
            wrapper = eval_llama_lib.gen_eval_wrapper(
                "llama3", SimpleNamespace(pte="model.pte", tokenizer_bin=None), config
            )
        return wrapper, pte

    def test_max_length_fits_the_pte_token_input(self):
        # use_kv_cache, the forward's token input size, the eval's
        # max_seq_length, and the max_length it should get.
        cases = (
            # Without a KV cache, a static-shape export takes exactly its
            # max_seq_length tokens, and a dynamic-shape export one less.
            (False, 4, 5, 4),
            (False, 7, 8, 7),
            # Only a KV cache .pte is refused for taking 1 token per call.
            (False, 1, 2, 1),
            # A dynamic-shape KV export takes up to its max_seq_length tokens.
            (True, 125, 128, 125),
            (True, 256, 128, 128),
        )
        for use_kv_cache, tokens, max_seq_length, expected in cases:
            with self.subTest(use_kv_cache=use_kv_cache, tokens=tokens):
                with patch("logging.warning") as warning:
                    wrapper, pte = self._wrapper(use_kv_cache, tokens, max_seq_length)
                self.assertEqual(wrapper.max_length, expected)
                self.assertEqual(warning.called, expected < max_seq_length)
                pte.method_meta.assert_called_with("forward")
                pte.method_meta.return_value.input_tensor_meta.assert_called_with(0)

    def test_refuses_a_static_shape_kv_pte(self):
        # It takes 1 token per call, whatever max_seq_length asks for.
        for max_seq_length in (1, 128):
            with self.subTest(max_seq_length=max_seq_length):
                with self.assertRaisesRegex(ValueError, "--disable_dynamic_shape"):
                    self._wrapper(True, 1, max_seq_length)


class TestEvalLlamaWithAttentionSink(unittest.TestCase):
    @staticmethod
    def _eval(
        use_attention_sink,
        max_seq_length,
        line_length,
        num_lines,
        eval_tokens,
        enable_dynamic_shape=True,
        local_global_attention=None,
        use_sdpa_with_kv_cache=False,
        quantize_kv_cache=False,
    ):
        calls = []

        class Model(torch.nn.Module):
            # Like Transformer.forward, which reads input_pos from attn_options.
            def forward(self, tokens, attn_options):
                input_pos = attn_options.get("input_pos").item()
                calls.append((input_pos, tokens.shape[1]))
                positions = torch.arange(
                    input_pos, input_pos + tokens.shape[1], device=tokens.device
                )
                torch.testing.assert_close(tokens[0], positions % 16)
                # A perplexity of 1 means each chunk was scored against the
                # tokens that follow it.
                return 100.0 * torch.nn.functional.one_hot((tokens + 1) % 16, 16)

        config = SimpleNamespace(
            model=SimpleNamespace(
                use_attention_sink=use_attention_sink,
                enable_dynamic_shape=enable_dynamic_shape,
                local_global_attention=local_global_attention,
                use_sdpa_with_kv_cache=use_sdpa_with_kv_cache,
                quantize_kv_cache=quantize_kv_cache,
            ),
            export=SimpleNamespace(max_seq_length=max_seq_length),
            base=SimpleNamespace(tokenizer_path="tokenizer.model"),
        )
        # Each token is its position mod 16. The eval does not feed the last
        # token of a line, so the next line starts at that position.
        line_starts = itertools.count(step=line_length - 1)

        def encode(text, bos, eos):
            start = next(line_starts)
            return [i % 16 for i in range(start, start + line_length)]

        tokenizer = SimpleNamespace(encode=encode)
        with patch(
            "executorch.extension.llm.export.config.llm_config.LlmConfig.from_args",
            return_value=config,
        ), patch.object(
            eval_llama_lib,
            "_prepare_for_llama_export",
            return_value=SimpleNamespace(model=Model()),
        ), patch.object(
            eval_llama_lib, "get_tokenizer", return_value=tokenizer
        ), patch.object(
            eval_llama_lib, "load_dataset", return_value={"text": ["line"] * num_lines}
        ):
            perplexity = eval_llama_lib.eval_llama_with_attention_sink(
                "llama3", SimpleNamespace(attention_sink_eval_tokens=eval_tokens)
            )
        return calls, perplexity

    def test_feeds_each_line_in_chunks_with_input_pos_options(self):
        calls, perplexity = self._eval("4,2", 3, 7, 2, 12)
        # The second line starts at the position where the first one ended.
        self.assertEqual(calls, [(0, 3), (3, 3), (6, 3), (9, 3)])
        self.assertAlmostEqual(perplexity, 1.0, places=4)

    def test_caps_the_chunk_at_window_plus_one(self):
        # The CLI default max_seq_length with the example's sink and window.
        calls, perplexity = self._eval("4,124", 128, 301, 1, 200)
        self.assertEqual(calls, [(0, 125), (125, 75)])
        self.assertAlmostEqual(perplexity, 1.0, places=4)

    def test_caps_the_chunk_at_max_seq_length(self):
        calls, perplexity = self._eval("4,8", 3, 7, 1, 6)
        self.assertEqual(calls, [(0, 3), (3, 3)])
        self.assertAlmostEqual(perplexity, 1.0, places=4)

    def test_feeds_one_token_per_call_with_static_shapes(self):
        calls, perplexity = self._eval("4,2", 3, 5, 1, 4, enable_dynamic_shape=False)
        self.assertEqual(calls, [(0, 1), (1, 1), (2, 1), (3, 1)])
        self.assertAlmostEqual(perplexity, 1.0, places=4)

    def test_refuses_local_global_attention(self):
        with self.assertRaisesRegex(ValueError, "local_global_attention"):
            self._eval("4,8", 9, 20, 1, 16, local_global_attention=[4])

    def test_runs_on_the_cpu_with_cpu_only_custom_ops(self):
        # Sink size 0 is the attention sink that quantize_kv_cache supports.
        for sink, options in (
            ("4,8", {"use_sdpa_with_kv_cache": True}),
            ("0,8", {"quantize_kv_cache": True}),
        ):
            with self.subTest(**options), patch(
                "torch.cuda.is_available", return_value=True
            ), patch.object(
                torch.nn.Module,
                "to",
                autospec=True,
                side_effect=lambda model, device: model,
            ) as to:
                _, perplexity = self._eval(sink, 9, 20, 1, 16, **options)
                self.assertEqual(to.call_args.kwargs, {"device": "cpu"})
                self.assertAlmostEqual(perplexity, 1.0, places=4)
