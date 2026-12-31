# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import sys
from argparse import Namespace
from unittest.mock import Mock

import pytest
import torch
from executorch.examples.models.llama.runner import native
from executorch.examples.models.qwen3 import compare_lora_baseline as helper
from executorch.examples.models.qwen3.compare_lora_baseline import (
    CompletionResult,
    run_completion,
)
from executorch.exir import to_edge


@pytest.mark.parametrize("kv_cache", [False, True])
def test_multimethod_dispatch(tmp_path, monkeypatch, kv_cache):
    class Scores(torch.nn.Module):
        def __init__(self, offset):
            super().__init__()
            self.offset = offset

        def forward(self, tokens, input_pos=None):
            if input_pos is not None:
                tokens = tokens + input_pos
            return tokens.unsqueeze(-1).float() + self.offset

    tokens = torch.tensor([[1, 2]])
    inputs = (tokens, torch.tensor([3])) if kv_cache else (tokens,)
    methods = {"base_forward": 1, "lora_forward": 2}
    programs = {
        name: torch.export.export(Scores(offset), inputs)
        for name, offset in methods.items()
    }
    path = tmp_path / "tiny.pte"
    path.write_bytes(to_edge(programs).to_executorch().buffer)
    params = tmp_path / "params.json"
    params.write_text(json.dumps({"vocab_size": 1}))
    monkeypatch.setattr(native.LlamaRunner, "__init__", lambda self, **kwargs: None)
    args = Namespace(
        params=params,
        pte=str(path),
        kv_cache=kv_cache,
        tokenizer=None,
        tokenizer_config=None,
        max_len=8,
    )
    for name, offset in methods.items():
        runner = native.NativeLlamaRunner(args, method_name=name)
        torch.testing.assert_close(runner.forward(*inputs), Scores(offset)(*inputs))
    args.kv_cache = not kv_cache
    with pytest.raises(ValueError, match="kv_cache"):
        native.NativeLlamaRunner(args, method_name=name)


def test_explicit_forward_generation(tmp_path, monkeypatch):
    class Scores(torch.nn.Module):
        def forward(self, tokens, input_pos):
            value = tokens.float() - 2 * input_pos.float()
            return torch.stack((-value, value), dim=-1)

    program = torch.export.export(Scores(), (torch.tensor([[1]]), torch.tensor([0])))
    path = tmp_path / "forward.pte"
    path.write_bytes(to_edge(program).to_executorch().buffer)
    params = tmp_path / "params.json"
    params.write_text(json.dumps({"vocab_size": 2}))
    tokenizer = Mock(n_words=2, eos_id=0, stop_tokens=[])
    tokenizer.encode.return_value = [1]
    tokenizer.decode.return_value = "10"
    monkeypatch.setattr(
        "executorch.examples.models.llama.runner.generation.get_tokenizer",
        lambda *args: tokenizer,
    )
    args = Namespace(
        params=params,
        pte=str(path),
        kv_cache=True,
        tokenizer=None,
        tokenizer_config=None,
        max_len=3,
        prompt="test",
        temperature=0.0,
    )
    assert run_completion(args, "forward").token_ids == [1, 0]
    args.kv_cache = False
    with pytest.raises(ValueError, match="kv_cache"):
        run_completion(args, "forward")


class _FakeTokenizer:
    def decode(self, token_ids):
        return "|".join(str(token_id) for token_id in token_ids)


class _FakeRunner:
    def __init__(self, args, *, method_name):
        self.method_name = method_name
        self.args = args
        self.tokenizer = _FakeTokenizer()

    def text_completion(self, prompt, temperature):
        assert prompt == self.args.prompt
        assert temperature == self.args.temperature
        if self.method_name == "base_forward":
            return [1, 2, 3]
        if self.method_name == "lora_forward":
            return [1, 2, 4]
        raise AssertionError(f"unexpected method_name: {self.method_name}")


def test_run_completion_uses_requested_method_name(monkeypatch) -> None:
    monkeypatch.setattr(helper, "NativeLlamaRunner", _FakeRunner)
    args = Namespace(prompt="solve", temperature=0.0, method_name="unused")

    result = run_completion(args, "lora_forward")

    assert result == CompletionResult(
        method_name="lora_forward",
        token_ids=[1, 2, 4],
        text="1|2|4",
    )
    assert args.method_name == "unused"


@pytest.mark.parametrize(
    "tokens,extra,status",
    [
        ([2], ["--require_difference"], 0),
        ([1], [], 0),
        ([1], ["--require_difference"], 1),
    ],
)
def test_cli(monkeypatch, tokens, extra, status):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare",
            "--pte",
            "model.pte",
            "--tokenizer",
            "t.json",
            "--tokenizer_config",
            "c.json",
            "--prompt",
            "solve",
            *extra,
        ],
    )

    def complete(args, method):
        return CompletionResult(
            method,
            [1] if method == "base_forward" else tokens,
            method if tokens == [1] else "text",
        )

    monkeypatch.setattr(helper, "run_completion", complete)
    assert helper.main() == status


@pytest.mark.parametrize(
    "option,value",
    [("--temperature", "1"), ("--max_len", "0"), ("--base_method", "lora_forward")],
)
def test_invalid_options(option, value):
    args = helper.build_args_parser().parse_args(
        [
            "--pte",
            "model.pte",
            "--tokenizer",
            "t.json",
            "--tokenizer_config",
            "c.json",
            "--prompt",
            "solve",
            option,
            value,
        ]
    )
    with pytest.raises(ValueError, match=option):
        helper.validate_args(args)
