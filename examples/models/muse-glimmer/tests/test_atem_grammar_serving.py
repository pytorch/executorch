# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Generation-option selection in the Muse adapter, before any worker call."""

import asyncio
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from executorch.examples.models.muse_glimmer.serving.worker_extension import (
    GlimmerWireExtension,
)

pytest.importorskip("fastapi")
pytest.importorskip("jsonschema")
pytest.importorskip("regex")

from executorch.examples.llm_server.python.errors import APIError
from executorch.examples.llm_server.python.protocol import ChatCompletionRequest
from executorch.examples.models.muse_glimmer.serving import serve_batching
from executorch.examples.models.muse_glimmer.serving.chat_template import (
    MuseGlimmerChatTemplate,
)
from executorch.examples.models.muse_glimmer.serving.framing import (
    ASSISTANT_HEADER,
    MESSAGE_CONTROL,
)
from executorch.examples.models.muse_glimmer.serving.serve import MuseGlimmerServingChat
from executorch.examples.models.muse_glimmer.serving.tool_parsers.atem import (
    AtemToolCallDetector,
)


class Capture(MuseGlimmerServingChat):
    async def _create_response(
        self, req, prompt_input, options, preamble, *args, **kwargs
    ):
        return options, preamble


@pytest.fixture(scope="module")
def hf_dir():
    path = os.environ.get("MUSE_GLIMMER_HF_DIR")
    if not path:
        pytest.skip("set MUSE_GLIMMER_HF_DIR to a local Glimmer tokenizer directory")
    return Path(path)


@pytest.fixture(scope="module")
def template(hf_dir):
    return MuseGlimmerChatTemplate(hf_dir, assistant_header=ASSISTANT_HEADER)


def _server(template, *, constrain=True, supports=True):
    return Capture(
        SimpleNamespace(
            model_extension=GlimmerWireExtension(supports, False),
            supports_ignore_eos=True,
            default_stop_strings=[],
        ),
        template,
        "glimmer",
        constrain_atem=constrain,
        tool_detector_cls=AtemToolCallDetector,
    )


def _options(server, tools, choice="auto", **kwargs):
    req = ChatCompletionRequest(
        messages=[{"role": "user", "content": "help"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": "Fetch data",
                    "parameters": {"type": "object"},
                },
            }
            for name in tools
        ],
        tool_choice=choice,
        **kwargs,
    )
    return asyncio.run(server._create(req, None, None))


def test_only_active_auto_tools_select_grammar(template):
    server = _server(template)
    for choice in (None, "auto"):
        options, preamble = _options(server, ["fetch", "app.read"], choice)
        assert preamble == ""
        assert options.stop == []
        assert options.model_request == template.atem_grammar(
            ["fetch.fetch", "app.read"], preamble
        )
    for tools, choice in (([], "auto"), (["fetch"], "none")):
        assert _options(server, tools, choice)[0].model_request is None
    assert (
        _options(_server(template, constrain=False), ["fetch"])[0].model_request is None
    )


def test_cannot_weaken_explicit_constraints(template, monkeypatch):
    with pytest.raises(ValueError, match="worker"):
        _server(template, supports=False)
    server = _server(template)
    with pytest.raises(APIError):
        _options(server, ["fetch"], ignore_eos=True)
    with pytest.raises(APIError):
        _options(server, ["fetch"], choice="required")
    with pytest.raises(APIError):
        _options(server, ["fetch", "fetch.fetch"])
    monkeypatch.setattr(server, "_resolve_preamble", lambda *args: None)
    with pytest.raises(APIError):
        _options(server, ["fetch"])
    assert _options(server, ["fetch"], "none")[0].model_request is None


@pytest.fixture(scope="module", params=[False, True], ids=["qualified", "preserved"])
def name_template(hf_dir, request):
    return MuseGlimmerChatTemplate(
        hf_dir, assistant_header=ASSISTANT_HEADER, preserve_tool_names=request.param
    )


@pytest.mark.parametrize("bad", ["a/b", "café"])
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "sse"])
def test_mixed_tool_names_fail_before_render_only_when_constrained(
    name_template, bad, stream, monkeypatch
):
    from executorch.examples.models.muse_glimmer.tests.test_atem_tool_parser import (
        _atem,
    )
    from executorch.examples.models.muse_glimmer.tests.test_migration_contracts import (
        client_for,
        request,
        response_message,
    )

    body = request({"properties": {"q": {"type": "string"}}}, stream)
    body["tools"].append({"type": "function", "function": {"name": bad}})
    wire = name_template.format_tool_name("edit")
    client, serving = client_for(
        f" to={wire}{MESSAGE_CONTROL}" + _atem(wire, [("q", "done")]),
        template=name_template,
    )
    resp = client.post("/v1/chat/completions", json=body)
    msg, finish = response_message(resp, stream)
    assert resp.status_code == 200 and finish == "tool_calls"
    assert [call["function"]["name"] for call in msg["tool_calls"]] == ["edit"]

    serving._constrain_atem = True
    monkeypatch.setattr(
        name_template,
        "render",
        lambda *a, **kw: pytest.fail("rendered invalid catalog"),
    )
    resp = client.post("/v1/chat/completions", json=body)
    assert resp.status_code == 400 and resp.headers["content-type"].startswith(
        "application/json"
    )
    error = resp.json()["error"]
    assert error["code"] == "invalid_value" and error["type"] == "invalid_request_error"
    assert f"tools[1].function.name ({bad!r})" in error["message"]
    assert "ASCII" in error["message"] and "remove this tool" in error["message"]
    assert len(serving._runtime.prompts) == 1  # Only the ordinary request generated.


def test_name_collision_identifies_both_declarations(template):
    with pytest.raises(APIError) as caught:
        _options(_server(template), ["edit", "edit.edit"])
    assert caught.value.status == 400
    assert "tools[1].function.name ('edit.edit')" in caught.value.message
    assert "tools[0].function.name ('edit')" in caught.value.message


def test_inactive_bad_names_do_not_affect_tool_choice_none(name_template):
    options, _ = _options(_server(name_template), ["a/b", "café"], choice="none")
    assert options.model_request is None


def test_reserved_name_depends_on_the_effective_recipient(name_template):
    if name_template.format_tool_name("edit") == "edit":
        with pytest.raises(APIError) as caught:
            _options(_server(name_template), ["edit", "self"])
        assert "tools[1].function.name ('self')" in caught.value.message
        assert "reserved" in caught.value.message
    else:
        options, _ = _options(_server(name_template), ["edit", "self"])
        assert '"self.self"' in options.model_request


def test_invalid_name_preview_is_bounded_and_escaped(template):
    name = "line\nbreak/" + "q" * 2000
    with pytest.raises(APIError) as caught:
        _options(_server(template), [name, "good"])
    assert "tools[0].function.name" in caught.value.message
    assert "line\\nbreak/" in caught.value.message and "\n" not in caught.value.message
    assert len(caught.value.message) < 400


def test_external_stock_template_preserves_effective_names(hf_dir):
    template = MuseGlimmerChatTemplate(
        hf_dir,
        chat_template=(hf_dir / "chat_template.jinja").read_text(),
        preserve_tool_names=True,
        assistant_header=ASSISTANT_HEADER,
    )
    options, preamble = _options(_server(template), ["fetch", "app.read"])
    assert preamble == ""
    assert options.model_request == template.atem_grammar(
        ["fetch", "app.read"], preamble
    )


def test_custom_template_with_canonical_suffix_is_not_assumed_to_be_atem(hf_dir):
    template = MuseGlimmerChatTemplate(
        hf_dir,
        chat_template="{{ bos_token }}"
        + ASSISTANT_HEADER
        + f" to=self{MESSAGE_CONTROL}",
        assistant_header=ASSISTANT_HEADER,
    )
    with pytest.raises(ValueError, match="stock Glimmer"):
        _server(template)


def test_batching_cli_opt_in(tmp_path):
    import sys

    pte = tmp_path / "model.pte"
    pte.touch()
    (tmp_path / "tokenizer.json").write_text("{}")
    args = [
        "--worker-bin",
        sys.executable,
        "--model-path",
        str(pte),
        "--tokenizer-path",
        str(tmp_path / "tokenizer.json"),
        "--hf-tokenizer",
        str(tmp_path),
        "--max-context",
        "4096",
    ]

    def flags(*extras):
        return serve_batching._worker_command(
            serve_batching._parse_args(args + list(extras))
        )

    assert not any("atem_grammar" in flag for flag in flags())
    assert "--enable_atem_grammar=true" in flags(
        "--constrain-atem", "--tool-parser", "atem"
    )
    with pytest.raises(SystemExit):
        flags("--constrain-atem")
    with pytest.raises(SystemExit):
        flags(
            "--constrain-atem",
            "--tool-parser",
            "atem",
            "--hf-tokenizer",
            str(tmp_path / "different"),
        )
