# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import sys
from types import SimpleNamespace

import pytest
import uvicorn
from executorch.examples.llm_server.python import server


@pytest.mark.parametrize("configured", [False, True])
def test_launcher_checks_assistant_header_before_starting_worker(
    monkeypatch, caplog, configured
):
    header = "<|start_header_id|>assistant<|end_header_id|>\n\n"

    class Tokenizer:
        chat_template = "llama"
        all_special_tokens = []

        def apply_chat_template(self, messages, **kwargs):
            return "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>" + header

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda path: Tokenizer())
        ),
    )
    argv = [
        "server",
        "--worker-bin",
        "worker",
        "--model-path",
        "model.pte",
        "--tokenizer-path",
        "tokenizer.json",
        "--hf-tokenizer",
        "local-tokenizer",
    ]
    if configured:
        argv.extend(["--assistant-header", header])
    monkeypatch.setattr(sys, "argv", argv)

    def spawn(args):
        warnings = [
            record for record in caplog.records if "Assistant header" in record.message
        ]
        assert len(warnings) == (0 if configured else 1)
        return object()

    monkeypatch.setattr(server, "_spawn", spawn)
    apps = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: apps.append(app))
    server.main()
    assert len(apps) == 1


def test_legacy_server_forwards_template_and_system_profile(monkeypatch, tmp_path):
    jinja = tmp_path / "custom.jinja"
    jinja.write_text(
        "{{ server_system_profile.model_identity }}<|im_start|>assistant\n",
        encoding="utf-8",
    )
    profile = tmp_path / "profile.json"
    profile.write_text('{"model_identity": "Museum guide"}', encoding="utf-8")

    captured = {}

    class _FakeTemplate:
        def __init__(self, *args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs

        def generation_preamble(self):
            captured["preflight"] = True
            return ""

        def turn_stop_sequences(self):
            return []

        def special_tokens(self):
            return []

    monkeypatch.setattr(server, "ChatTemplate", _FakeTemplate)
    monkeypatch.setattr(server, "_spawn", lambda args: object())
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "server",
            "--worker-bin",
            "worker",
            "--model-path",
            "model.pte",
            "--tokenizer-path",
            "tokenizer.json",
            "--hf-tokenizer",
            "local-tokenizer",
            "--chat-template-file",
            str(jinja),
            "--system-profile",
            str(profile),
        ],
    )
    server.main()
    assert captured["preflight"] is True
    assert captured["kwargs"]["chat_template"] == jinja.read_text(encoding="utf-8")
    assert captured["kwargs"]["system_profile"] == {"model_identity": "Museum guide"}


@pytest.mark.parametrize(
    "flag,contents",
    [
        ("--chat-template-file", "custom"),
        ("--system-profile", '{"model_identity": "Guide"}'),
    ],
)
def test_legacy_server_rejects_template_config_under_chatml_fallback(
    monkeypatch, tmp_path, flag, contents
):
    path = tmp_path / "cfg"
    path.write_text(contents, encoding="utf-8")
    monkeypatch.setattr(
        server, "_spawn", lambda args: pytest.fail("worker started on invalid config")
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "server",
            "--worker-bin",
            "worker",
            "--model-path",
            "model.pte",
            "--tokenizer-path",
            "tokenizer.json",
            "--allow-chatml-fallback",
            flag,
            str(path),
        ],
    )
    with pytest.raises(ValueError, match="ChatML fallback"):
        server.main()
