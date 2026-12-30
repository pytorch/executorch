# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from unittest.mock import MagicMock, patch

import pytest

import torch
from executorch.examples.models.llama.runner.generation import LlamaRunner, next_token


class _Tokenizer:
    n_words = 100
    eos_id = 99

    def decode_token(self, token: int) -> str:
        return str(token)


class _RecordingRunner(LlamaRunner):
    def __init__(
        self,
        *,
        use_kv_cache: bool,
        enable_dynamic_shape: bool,
    ):
        with patch(
            "executorch.examples.models.llama.runner.generation.get_tokenizer",
            return_value=_Tokenizer(),
        ):
            super().__init__(
                tokenizer_path="unused",
                max_seq_len=5,
                max_batch_size=1,
                use_kv_cache=use_kv_cache,
                vocab_size=100,
                enable_dynamic_shape=enable_dynamic_shape,
            )
        self.calls = []

    def forward(self, tokens, input_pos=None):
        if (
            self.use_kv_cache
            and not self.enable_dynamic_shape
            and tokens.shape != (1, 1)
        ):
            raise RuntimeError(
                f"static input requires shape (1, 1), got {tokens.shape}"
            )
        self.calls.append(
            (
                tokens.flatten().tolist(),
                None if input_pos is None else input_pos.item(),
            )
        )
        last_token = tokens[0, -1].item()
        sampled_token = 20 if last_token == 12 else 99 if last_token == 20 else 0
        logits = torch.full((1, 100), -1.0)
        logits[0, sampled_token] = 1.0
        return logits


class GenerationTest(unittest.TestCase):
    def test_static_kv_cache_prefills_one_token_at_a_time(self):
        runner = _RecordingRunner(use_kv_cache=True, enable_dynamic_shape=False)

        generated = runner.generate(
            prompt_tokens=[10, 11, 12],
            max_seq_len=5,
            temperature=0,
            pos_base=7,
        )

        self.assertEqual(generated, [20, 99])
        self.assertEqual(
            runner.calls,
            [([10], 7), ([11], 8), ([12], 9), ([20], 10)],
        )

    def test_dynamic_kv_cache_preserves_parallel_prefill(self):
        runner = _RecordingRunner(use_kv_cache=True, enable_dynamic_shape=True)

        generated = runner.generate(
            prompt_tokens=[10, 11, 12],
            max_seq_len=5,
            temperature=0,
            pos_base=7,
        )

        self.assertEqual(generated, [20, 99])
        self.assertEqual(runner.calls, [([10, 11, 12], 7), ([20], 10)])

    def test_static_non_kv_cache_preserves_full_sequence_calls(self):
        runner = _RecordingRunner(use_kv_cache=False, enable_dynamic_shape=False)

        generated = runner.generate(
            prompt_tokens=[10, 11, 12],
            max_seq_len=5,
            temperature=0,
            pos_base=7,
        )

        self.assertEqual(generated, [20, 99])
        self.assertEqual(
            runner.calls,
            [([10, 11, 12], None), ([10, 11, 12, 20], None)],
        )


if __name__ == "__main__":
    unittest.main()


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_next_token_uses_final_position(temperature):
    logits = torch.tensor([[[1000.0, -1000.0], [-1000.0, 1000.0]]])
    assert next_token(logits, temperature, 0.9) == 1
    assert next_token(logits[:, -1, :], temperature, 0.9) == 1


@pytest.mark.parametrize("kv_cache", [False, True])
def test_generation_with_full_sequence_logits(kv_cache):
    class Runner(LlamaRunner):
        def forward(self, tokens, input_pos=None):
            return torch.nn.functional.one_hot(1 - tokens, num_classes=2).float()

    tokenizer = MagicMock(eos_id=2, n_words=2, stop_tokens=[])
    with patch(
        "executorch.examples.models.llama.runner.generation.get_tokenizer",
        return_value=tokenizer,
    ):
        runner = Runner(
            tokenizer_path=None,
            tokenizer_config_path=None,
            max_seq_len=4,
            max_batch_size=1,
            use_kv_cache=kv_cache,
            vocab_size=2,
            enable_dynamic_shape=True,
        )
    assert runner.generate([1, 0], max_seq_len=4, temperature=0.0) == [1, 0]


@pytest.mark.parametrize("limit", [1, 2])
def test_prompt_requires_generation_space(limit):
    runner = _RecordingRunner(use_kv_cache=True, enable_dynamic_shape=True)
    with pytest.raises(ValueError, match="leave room for generation"):
        runner.generate([0, 1], max_seq_len=limit)


@pytest.mark.parametrize("eos, stops", [(1, []), (2, [1])])
@pytest.mark.parametrize("echo", [True, False])
def test_stop_after_prefill(eos, stops, echo):
    runner = _RecordingRunner(use_kv_cache=True, enable_dynamic_shape=True)
    runner.tokenizer = MagicMock(eos_id=eos, stop_tokens=stops)
    with patch.object(
        runner, "_prefill_chunk", return_value=torch.tensor([[0.0, 1.0]])
    ), patch.object(runner, "forward") as forward:
        result = runner.generate([0], max_seq_len=4, temperature=0, echo=echo)
    assert result == ([0, 1] if echo else [1])
    forward.assert_not_called()
    runner.tokenizer.decode_token.assert_not_called()


@pytest.mark.parametrize("dynamic", [True, False])
def test_cached_generation_past_step_limit(dynamic):
    runner = _RecordingRunner(use_kv_cache=True, enable_dynamic_shape=dynamic)
    runner.step_limit = 2 if dynamic else 1
    runner.context_limit = 12
    assert runner.generate([11, 12], max_seq_len=5, temperature=0, pos_base=7) == [
        20,
        99,
    ]
    assert runner.calls[-1] == ([20], 9)
    assert runner.generate([11, 12], max_seq_len=5, temperature=0, pos_base=9) == [20]


def test_dynamic_prefill_step_limit():
    runner = _RecordingRunner(use_kv_cache=True, enable_dynamic_shape=True)
    runner.step_limit = 2
    runner.context_limit = 12
    with pytest.raises(ValueError, match="forward step limit"):
        runner.generate([10, 11, 12], max_seq_len=5)
    assert not runner.calls


def test_uncached_prefix_fits_step_limit():
    runner = _RecordingRunner(use_kv_cache=False, enable_dynamic_shape=True)
    runner.step_limit = 2
    assert runner.generate([11, 12], max_seq_len=5, temperature=0) == [20]
    assert runner.calls == [([11, 12], None)]


def test_position_offset_limits_context():
    runner = _RecordingRunner(use_kv_cache=True, enable_dynamic_shape=True)
    runner.context_limit = 8
    with pytest.raises(ValueError, match="leave room"):
        runner.generate([1, 2], max_seq_len=5, pos_base=6)
