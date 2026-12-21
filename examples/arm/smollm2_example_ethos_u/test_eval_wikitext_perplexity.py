# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import eval_wikitext_perplexity as evaluator  # type: ignore[import-not-found]
import numpy as np


class _Tokenizer:
    def encode(self, prompt, *, bos, eos):
        assert bos and not eos
        return [1, 2, 3]


def test_kv_ppl_uses_fresh_session_for_each_prompt(monkeypatch):
    """Independent prompts must not share mutable KV state."""
    sessions = []

    class FakeSession:
        def __init__(self, fvp, runner, pte, timeout):
            self.calls = []
            sessions.append(self)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            pass

        def run(self, token_id, pos, *, phase, prompt_no):
            self.calls.append((token_id, pos, phase, prompt_no))
            return np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)

    monkeypatch.setattr(evaluator, "KvFvpRunnerSession", FakeSession)
    ppl = evaluator.eval_model_ppl(
        name="single",
        fvp="fvp",
        runner="runner",
        pte=None,
        tokenizer=_Tokenizer(),
        prompts=["first", "second"],
        window=3,
        pad_id=0,
        max_tokens_per_prompt=0,
        timeout=120,
        use_kv_cache=True,
        max_context_length=3,
        parallel_prompts=2,
    )

    assert ppl > 0
    assert len(sessions) == 2
    assert sorted(session.calls for session in sessions) == [
        [(1, 0, "prefill", 1), (2, 1, "prefill", 1)],
        [(1, 0, "prefill", 2), (2, 1, "prefill", 2)],
    ]
