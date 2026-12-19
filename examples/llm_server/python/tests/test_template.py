# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Contract tests for chat-template kwargs (e.g. enable_thinking) passthrough."""

import pytest
from executorch.examples.llm_server.python.chat_template import ChatTemplate
from executorch.examples.llm_server.python.errors import APIError
from executorch.examples.llm_server.python.openai_transcript import (
    OpenAITranscriptState,
)
from executorch.examples.llm_server.python.protocol import (
    ChatMessage,
    FunctionCall,
    ToolCall,
)


class _FakeHF:
    def __init__(self):
        self.seen_kwargs = None
        self.seen_messages = None
        self.encode_add_special = None
        self.chat_template = "fake"
        self.bos_token = "<bos>"

    def apply_chat_template(
        self, messages, tools, add_generation_prompt, tokenize, **kwargs
    ):
        self.seen_kwargs = kwargs
        self.seen_messages = messages
        return "PROMPT"

    # Default add_special_tokens=True mirrors real HF tokenizers (so a caller
    # that forgets to disable specials would over-count).
    def encode(self, text, add_special_tokens=True):
        self.encode_add_special = add_special_tokens
        return list(range(len(text)))  # 1 id per char, deterministic


class _GemmaToolResponseHF(_FakeHF):
    def __init__(
        self,
        tool_prompt="<|turn>model\n<|tool_response>response:x<tool_response|>",
        preamble="<|channel>thought\n<channel|>",
    ):
        super().__init__()
        self.tool_prompt = tool_prompt
        self.preamble = preamble

    def apply_chat_template(
        self, messages, tools, add_generation_prompt, tokenize, **kwargs
    ):
        self.seen_kwargs = kwargs
        self.seen_messages = messages
        if messages and messages[-1]["role"] == "tool":
            return self.tool_prompt
        return "<|turn>user\n<turn|>\n<|turn>model\n" + self.preamble


def _template_with_fake(defaults=None):
    t = ChatTemplate(
        hf_tokenizer_path=None, allow_fallback=True, default_template_kwargs=defaults
    )
    fake = _FakeHF()
    t._hf = fake
    return t, fake


def _template_with_gemma_tool_response_fake(
    tool_prompt="<|turn>model\n<|tool_response>response:x<tool_response|>",
    preamble="<|channel>thought\n<channel|>",
    append=False,
):
    t = ChatTemplate(
        hf_tokenizer_path=None,
        allow_fallback=True,
        assistant_header="<|turn>model\n",
        append_generation_prompt_after_tool_response=append,
    )
    fake = _GemmaToolResponseHF(tool_prompt=tool_prompt, preamble=preamble)
    t._hf = fake
    return t, fake


def test_count_tokens_excludes_special_tokens():
    # The rendered prompt already carries control tokens, so count_tokens must
    # encode with add_special_tokens=False (matching the session/prefix-cache
    # paths) — not the tokenizer's default True, which double-counts BOS/EOS and
    # can falsely reject near-limit requests under --max-context.
    t, fake = _template_with_fake()
    n = t.count_tokens("PROMPT")
    assert fake.encode_add_special is False
    assert n == len("PROMPT")


def test_default_template_kwargs_applied():
    t, fake = _template_with_fake(defaults={"enable_thinking": False})
    t.render([ChatMessage(role="user", content="hi")])
    assert fake.seen_kwargs == {"enable_thinking": False}


def test_per_request_kwargs_override_defaults():
    t, fake = _template_with_fake(defaults={"enable_thinking": False})
    t.render(
        [ChatMessage(role="user", content="hi")],
        template_kwargs={"enable_thinking": True},
    )
    assert fake.seen_kwargs["enable_thinking"] is True


def test_no_kwargs_when_none():
    t, fake = _template_with_fake(defaults=None)
    t.render([ChatMessage(role="user", content="hi")])
    assert fake.seen_kwargs == {}


@pytest.fixture
def tokenizer_dir(tmp_path):
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"UNK": 0}, unk_token="UNK")),
        chat_template={"default": "plain", "tool_use": "tools"},
    )
    tokenizer.save_pretrained(tmp_path)
    return str(tmp_path)


def test_native_template_selection_and_profile_isolation(tokenizer_dir):
    messages = [ChatMessage(role="user", content="hi")]
    tools = [{"type": "function", "function": {"name": "lookup"}}]
    source = (
        "{{ server_system_profile.model_identity if server_system_profile is defined else 'unset' }}"
        "|{{ mode }}"
    )
    profile = {"model_identity": "first"}
    first = ChatTemplate(
        tokenizer_dir,
        chat_template=source,
        system_profile=profile,
        default_template_kwargs={"chat_template": "tool_use"},
    )
    profile["model_identity"] = "second"
    second = ChatTemplate(tokenizer_dir, chat_template=source, system_profile=profile)
    unconfigured = ChatTemplate(tokenizer_dir, chat_template=source)
    native = ChatTemplate(tokenizer_dir)
    assert native.render(messages) == "plain"
    assert native.render(messages, tools=tools) == "tools"
    assert (
        first.render(messages, tools=tools, template_kwargs={"mode": "a"}) == "first|a"
    )
    assert second.render(messages) == "second|"
    assert unconfigured.render(messages) == "unset|"
    assert first.render(messages) == "first|"


@pytest.mark.parametrize(
    "profile",
    [
        [],
        "bad",
        {},
        {"unknown": "x"},
        {"model_identity": None},
        {"tool_use_instruction": " \t"},
        {"tool_preamble": " \n"},
        {"tool_recipient_order": "descending"},
    ],
)
def test_constructor_validates_system_profile(profile):
    with pytest.raises(ValueError, match="system profile"):
        ChatTemplate(allow_fallback=True, system_profile=profile)


@pytest.mark.parametrize("bad_template", ["", " \n\t", 123])
def test_constructor_validates_chat_template(tokenizer_dir, bad_template):
    with pytest.raises(ValueError, match="chat_template must be a nonempty string"):
        ChatTemplate(tokenizer_dir, chat_template=bad_template)


def test_chat_template_requires_hf_tokenizer():
    with pytest.raises(ValueError, match="chat_template requires an HF tokenizer"):
        ChatTemplate(allow_fallback=True, chat_template="custom")


@pytest.mark.parametrize("path", [None, "tokenizer-without-template"])
def test_profile_requires_hf_template(monkeypatch, path):
    if path:
        transformers = pytest.importorskip("transformers")
        fake = _FakeHF()
        fake.chat_template = None
        monkeypatch.setattr(
            transformers.AutoTokenizer, "from_pretrained", lambda _: fake
        )
    with pytest.raises(ValueError, match="system_profile requires an HF chat template"):
        ChatTemplate(
            path, allow_fallback=True, system_profile={"model_identity": "Guide"}
        )


def test_profile_mapping_not_shared_with_renderer(monkeypatch):
    transformers = pytest.importorskip("transformers")
    fake = _FakeHF()
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda _: fake)
    template = ChatTemplate("unused", system_profile={"model_identity": "Guide"})
    messages = [ChatMessage(role="user", content="hi")]
    template.render(messages)
    assert fake.seen_kwargs["server_system_profile"] == {"model_identity": "Guide"}
    fake.seen_kwargs["server_system_profile"]["model_identity"] = "modified"
    template.render(messages)
    assert fake.seen_kwargs["server_system_profile"] == {"model_identity": "Guide"}


@pytest.mark.parametrize(
    "key",
    [
        "chat_template",
        "server_system_profile",
        "conversation",
        "tools",
        "add_generation_prompt",
        "tokenize",
    ],
)
def test_reserved_kwargs_rejected_for_render_and_cached_preamble(tokenizer_dir, key):
    # A trusted HF named-template default makes the equivalent client override
    # hit the *same* preamble cache key if validation happens too late.
    template = ChatTemplate(
        tokenizer_dir,
        assistant_header="",
        default_template_kwargs={"chat_template": "tool_use"},
    )
    messages = [ChatMessage(role="user", content="hi")]
    assert template.render(messages) == "tools"
    assert template.generation_preamble() == ""
    for render in (
        lambda **kw: template.render(messages, **kw),
        template.generation_preamble,
    ):
        with pytest.raises(APIError, match=key) as error:
            render(template_kwargs={key: "tool_use"})
        assert (error.value.status, error.value.code) == (400, "invalid_value")


def test_profile_used_for_tool_suffix_and_transcript_replay(tokenizer_dir):
    template = ChatTemplate(
        tokenizer_dir,
        chat_template=(
            "{{ server_system_profile.model_identity }}|"
            "{% for m in messages %}{{ m.role }}:{{ m.content }};{% endfor %}"
            "{% if messages[-1].role == 'tool' %}END"
            "{% else %}assistant:{{ server_system_profile.tool_use_instruction }}{{ mode }}{% endif %}"
        ),
        assistant_header="assistant:",
        append_generation_prompt_after_tool_response=True,
        tool_response_generation_prompt_markers=("END",),
        system_profile={"model_identity": "A", "tool_use_instruction": "pick"},
    )
    request = [ChatMessage(role="user", content="hi")]
    kwargs = {"mode": "!"}
    history = request + [
        ChatMessage(role="assistant", content="answer"),
        ChatMessage(role="tool", content="result", tool_call_id="lookup"),
    ]
    rendered = template.render(history, template_kwargs=kwargs)
    assert rendered.endswith("ENDassistant:pick!")
    transcript = OpenAITranscriptState(template)
    transcript.record_assistant_turn(
        session_id="s",
        request_messages=request,
        prior_turns=0,
        content="answer",
        tool_calls=None,
        generated_token_ids=[42],
        preamble=template.generation_preamble(kwargs),
    )
    replay = {
        "session_id": "s",
        "messages": history,
        "rendered_prompt": rendered,
        "tools": None,
    }
    assert transcript.build_prompt_input(**replay, template_kwargs=kwargs).segments == [
        {"text": "A|user:hi;assistant:pick!"},
        {"ids": [42]},
        {"text": ";tool:result;ENDassistant:pick!"},
    ]
    for key in ("chat_template", "server_system_profile"):
        with pytest.raises(APIError, match=key) as error:
            transcript.build_prompt_input(
                **replay, template_kwargs={key: "replacement"}
            )
        assert (error.value.status, error.value.code) == (400, "invalid_value")


def test_strict_template_rejecting_empty_user_does_not_fail_startup(
    tokenizer_dir, caplog
):
    strict = (
        "{% if not messages[-1].content %}{{ raise_exception('User content required') }}{% endif %}"
        "{% for m in messages %}{{ m.role }}:{{ m.content }};{% endfor %}"
        "{% if add_generation_prompt %}assistant:{% endif %}"
    )
    template = ChatTemplate(
        tokenizer_dir, chat_template=strict, assistant_header="assistant:"
    )
    assert template.generation_preamble() == ""
    assert any("User content required" in rec.message for rec in caplog.records)
    messages = [ChatMessage(role="user", content="Hello")]
    rendered = template.render(messages)
    assert rendered == "user:Hello;assistant:"
    assert template.generation_preamble_for_prompt(rendered, messages) == ""


def test_message_dependent_generation_prefix_preserved_or_skipped_on_replay(
    tokenizer_dir,
):
    question_reasoning = (
        "{% for m in messages %}"
        "<|start|>{{ m.role }}{% if m.role == 'assistant' %} to=user{% endif %}<|message|>{{ m.content }}<|eot|>"
        "{% endfor %}"
        "{% if add_generation_prompt %}<|start|>assistant"
        "{% if messages[-1].content.endswith('?') %} to=self<|message|>{% endif %}{% endif %}"
    )
    template = ChatTemplate(
        tokenizer_dir,
        chat_template=question_reasoning,
        assistant_header="<|start|>assistant",
    )
    assert template.generation_preamble() == ""
    turn1 = [ChatMessage(role="user", content="Why?")]
    rendered1 = template.render(turn1)
    assert rendered1.endswith("<|start|>assistant to=self<|message|>")
    preamble1 = template.generation_preamble_for_prompt(rendered1, turn1)
    assert preamble1 == " to=self<|message|>"

    transcript = OpenAITranscriptState(template)
    transcript.record_assistant_turn(
        session_id="q",
        request_messages=turn1,
        prior_turns=0,
        content="Because.",
        tool_calls=None,
        generated_token_ids=[99],
        preamble=preamble1,
    )
    turn2 = turn1 + [
        ChatMessage(role="assistant", content="Because."),
        ChatMessage(role="user", content="Thanks"),
    ]
    rendered2 = template.render(turn2)
    segments = transcript.build_prompt_input(
        session_id="q",
        messages=turn2,
        rendered_prompt=rendered2,
        tools=None,
        template_kwargs={},
    ).segments
    assert segments == [
        {
            "text": "<|start|>user<|message|>Why?<|eot|><|start|>assistant to=self<|message|>"
        },
        {"ids": [99]},
        {"text": "<|eot|><|start|>user<|message|>Thanks<|eot|><|start|>assistant"},
    ]

    # Unverifiable header returns None so callers skip ID replay safely.
    no_header = ChatTemplate(
        tokenizer_dir,
        chat_template="{% for m in messages %}{{ m.content }}{% endfor %}{% if add_generation_prompt %}>>{% endif %}",
        assistant_header="<|start|>assistant",
    )
    rendered_nh = no_header.render(turn1)
    assert no_header.generation_preamble_for_prompt(rendered_nh, turn1) is None

    # Multi-header generation prefix returns None so replay never drops prefilled text.
    multi_header = ChatTemplate(
        tokenizer_dir,
        chat_template=(
            "{% for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>{% endfor %}"
            "{% if add_generation_prompt %}<|start|>assistant to=user<|message|>I will check.<|eom|><|start|>assistant{% endif %}"
        ),
        assistant_header="<|start|>assistant",
    )
    rendered_mh = multi_header.render(turn1)
    assert rendered_mh.endswith("<|start|>assistant")
    assert multi_header.generation_preamble_for_prompt(rendered_mh, turn1) is None


def test_tool_turn_explicit_bare_header_preserves_template_choice(tokenizer_dir):
    template = ChatTemplate(
        tokenizer_dir,
        chat_template=(
            "{% for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>{% endfor %}"
            "{% if add_generation_prompt %}<|start|>assistant"
            "{% if messages[-1].role != 'tool' %} to=user<|message|>{% endif %}{% endif %}"
        ),
        assistant_header="<|start|>assistant",
        append_generation_prompt_after_tool_response=True,
    )
    user_turn = [ChatMessage(role="user", content="hi")]
    tool_turn = user_turn + [
        ChatMessage(role="assistant", content="calling"),
        ChatMessage(role="tool", tool_call_id="c1", content="ok"),
    ]
    assert template.render(user_turn).endswith("<|start|>assistant to=user<|message|>")
    rendered_tool = template.render(tool_turn)
    assert rendered_tool.endswith("<|eot|><|start|>assistant")
    assert not rendered_tool.endswith(" to=user<|message|>")


def test_strip_rendered_prefix_before_worker_tokenization():
    t = ChatTemplate(
        hf_tokenizer_path=None, allow_fallback=True, strip_rendered_prefix="PRO"
    )
    fake = _FakeHF()
    t._hf = fake
    out = t.render([ChatMessage(role="user", content="hi")])
    assert out == "MPT"
    assert fake.seen_messages[0]["content"] == "hi"


def test_strip_rendered_prefix_fails_if_missing():
    t = ChatTemplate(
        hf_tokenizer_path=None, allow_fallback=True, strip_rendered_prefix="MISS"
    )
    t._hf = _FakeHF()
    with pytest.raises(ValueError, match="strip prefix"):
        t.render([ChatMessage(role="user", content="hi")])


def test_strip_rendered_bos_uses_tokenizer_bos(monkeypatch):
    transformers = pytest.importorskip("transformers")
    fake = _FakeHF()

    def apply_chat_template(messages, tools, add_generation_prompt, tokenize, **kwargs):
        fake.seen_messages = messages
        return "<bos>PROMPT"

    fake.apply_chat_template = apply_chat_template
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda _path: fake
    )
    t = ChatTemplate("unused", strip_rendered_bos=True)
    assert t.render([ChatMessage(role="user", content="hi")]) == "PROMPT"


def test_fallback_ignores_kwargs_without_hf():
    # No HF tokenizer → ChatML fallback, must not raise on kwargs.
    t = ChatTemplate(
        hf_tokenizer_path=None,
        allow_fallback=True,
        default_template_kwargs={"enable_thinking": False},
    )
    out = t.render([ChatMessage(role="user", content="hi")], template_kwargs={"x": 1})
    assert "<|im_start|>user" in out and out.endswith("<|im_start|>assistant\n")


@pytest.mark.parametrize("header", ["<|im_start|>assistant\n", ""])
def test_generation_preamble_warns_once_for_missing_header(caplog, header):
    template = ChatTemplate(allow_fallback=True, assistant_header=header)
    template._hf = _FakeHF()
    caplog.clear()
    for kwargs in (None, None, {"enable_thinking": False}):
        assert template.generation_preamble(kwargs) == ""
    assert len(caplog.records) == 1
    assert "Assistant header" in caplog.text
    assert "--assistant-header" in caplog.text


def test_generation_preamble_accepts_custom_header_without_warning(caplog):
    template, _ = _template_with_gemma_tool_response_fake()
    caplog.clear()
    assert template.generation_preamble() == "<|channel>thought\n<channel|>"
    assert not caplog.records


def test_tool_response_generation_prompt_disabled_by_default():
    t, _ = _template_with_gemma_tool_response_fake(append=False)
    out = t.render([ChatMessage(role="tool", tool_call_id="c1", content="ok")])
    assert out.endswith("<tool_response|>")
    assert "<|channel>thought" not in out


def test_tool_response_generation_prompt_appended_for_gemma():
    t, _ = _template_with_gemma_tool_response_fake(append=True)
    out = t.render([ChatMessage(role="tool", tool_call_id="c1", content="ok")])
    assert out.endswith("<tool_response|><|turn>model\n<|channel>thought\n<channel|>")


def test_tool_response_generation_prompt_handles_turn_end_case():
    t, _ = _template_with_gemma_tool_response_fake(
        tool_prompt="<|turn>model\nLet me check.<turn|>\n",
        preamble="",
        append=True,
    )
    out = t.render([ChatMessage(role="tool", tool_call_id="c1", content="ok")])
    assert out.endswith("<turn|>\n<|turn>model\n")


def test_tool_response_generation_prompt_not_double_inserted():
    t, _ = _template_with_gemma_tool_response_fake(
        tool_prompt=(
            "<|turn>model\n<|tool_response>response:x<tool_response|>"
            "<|turn>model\n<|channel>thought\n<channel|>"
        ),
        append=True,
    )
    out = t.render([ChatMessage(role="tool", tool_call_id="c1", content="ok")])
    assert out.count("<|turn>model\n") == 2
    assert out.count("<|channel>thought\n<channel|>") == 1


def test_tool_response_generation_prompt_completes_header_only_prompt():
    t, _ = _template_with_gemma_tool_response_fake(
        tool_prompt="<|turn>model\n<|tool_response>response:x<tool_response|><|turn>model\n",
        append=True,
    )
    out = t.render([ChatMessage(role="tool", tool_call_id="c1", content="ok")])
    assert out.endswith("<|turn>model\n<|channel>thought\n<channel|>")
    assert out.count("<|turn>model\n") == 2


def test_tool_response_generation_prompt_requires_final_tool_message():
    t, _ = _template_with_gemma_tool_response_fake(
        tool_prompt="<|turn>model\n<|tool_response>response:x<tool_response|>",
        append=True,
    )
    out = t.render([ChatMessage(role="user", content="ok")])
    assert out == "<|turn>user\n<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"


# (5) Chat-template behaviors: multi-turn ordering, system message, roles.
def test_multi_turn_order_preserved():
    t = ChatTemplate(hf_tokenizer_path=None, allow_fallback=True)
    out = t.render(
        [
            ChatMessage(role="user", content="first"),
            ChatMessage(role="assistant", content="second"),
            ChatMessage(role="user", content="third"),
        ]
    )
    assert out.index("first") < out.index("second") < out.index("third")
    assert out.endswith("<|im_start|>assistant\n")  # generation prompt appended


def test_system_message_rendered():
    t = ChatTemplate(hf_tokenizer_path=None, allow_fallback=True)
    out = t.render(
        [
            ChatMessage(role="system", content="You are terse."),
            ChatMessage(role="user", content="hi"),
        ]
    )
    assert "<|im_start|>system\nYou are terse." in out


def test_each_role_labeled():
    t = ChatTemplate(hf_tokenizer_path=None, allow_fallback=True)
    out = t.render(
        [
            ChatMessage(role="system", content="s"),
            ChatMessage(role="user", content="u"),
            ChatMessage(role="assistant", content="a"),
        ]
    )
    for role in ("system", "user", "assistant"):
        assert f"<|im_start|>{role}" in out


# Tool round-trip: a turn-2 request (assistant tool_call + tool result) must
# serialize into the shape any HF chat template consumes — the multi-turn loop
# breaks at turn 2 otherwise. OpenAI sends tool-call arguments as a JSON string;
# HF templates expect a mapping (Qwen renders `arguments|items`), so the server
# decodes it before templating.
def test_tool_call_arguments_decoded_for_template():
    t, fake = _template_with_fake()
    t.render(
        [
            ChatMessage(role="user", content="weather?"),
            ChatMessage(
                role="assistant",
                content=None,
                tool_calls=[
                    ToolCall(
                        index=0,
                        id="c1",
                        type="function",
                        function=FunctionCall(
                            name="get_weather", arguments='{"city": "Paris"}'
                        ),
                    )
                ],
            ),
            ChatMessage(role="tool", tool_call_id="c1", content='{"temp_c": 18}'),
        ]
    )
    msgs = fake.seen_messages
    asst = next(m for m in msgs if m["role"] == "assistant")
    assert asst["tool_calls"][0]["function"]["name"] == "get_weather"
    # Decoded from the JSON string into a mapping the template can iterate.
    assert asst["tool_calls"][0]["function"]["arguments"] == {"city": "Paris"}
    tool = next(m for m in msgs if m["role"] == "tool")
    assert tool["tool_call_id"] == "c1" and "temp_c" in tool["content"]


def test_tool_call_non_json_arguments_left_as_string():
    # A non-JSON arguments value must not crash; it passes through unchanged.
    t, fake = _template_with_fake()
    t.render(
        [
            ChatMessage(
                role="assistant",
                content=None,
                tool_calls=[
                    ToolCall(
                        index=0,
                        id="c1",
                        type="function",
                        function=FunctionCall(name="f", arguments="not json"),
                    )
                ],
            )
        ]
    )
    asst = next(m for m in fake.seen_messages if m["role"] == "assistant")
    assert asst["tool_calls"][0]["function"]["arguments"] == "not json"


class _HFSpecials:
    """Minimal fake HF tokenizer exposing all_special_tokens / eos_token."""

    def __init__(self, all_special_tokens, eos_token="<|im_end|>"):
        self.all_special_tokens = list(all_special_tokens)
        self.eos_token = eos_token


def _template_with_specials(all_special_tokens, eos_token="<|im_end|>"):
    t = ChatTemplate(hf_tokenizer_path=None, allow_fallback=True)
    t._hf = _HFSpecials(all_special_tokens, eos_token)
    return t


def test_turn_stop_excludes_tool_delimiters():
    # A tokenizer that marks BOTH a turn terminator and tool/structural delimiters
    # as special: the stop set must keep the terminator and drop the delimiters,
    # else generation halts at <tool_call> before the parser sees the call.
    t = _template_with_specials(
        ["<|im_end|>", "<tool_call>", "</tool_call>", "<|box_start|>"],
        eos_token="<|im_end|>",
    )
    stops = t.turn_stop_sequences()
    assert "<|im_end|>" in stops
    assert "<tool_call>" not in stops
    assert "</tool_call>" not in stops
    assert "<|box_start|>" not in stops


def test_turn_stop_includes_eos_and_known_terminators():
    t = _template_with_specials(
        ["<|endoftext|>", "<|eot_id|>", "<tool_call>"], eos_token="<|endoftext|>"
    )
    stops = t.turn_stop_sequences()
    assert "<|endoftext|>" in stops  # the tokenizer EOS
    assert "<|eot_id|>" in stops  # allowlisted terminator registered as special
    assert "<tool_call>" not in stops


def test_turn_stop_drops_whitespace_only_specials():
    t = _template_with_specials(["<|im_end|>", "  ", "\n", ""], eos_token="<|im_end|>")
    stops = t.turn_stop_sequences()
    assert all(s.strip() for s in stops)
    assert "  " not in stops and "\n" not in stops


def test_turn_stop_fallback_without_hf_is_narrow():
    t = ChatTemplate(hf_tokenizer_path=None, allow_fallback=True)  # no _hf
    stops = t.turn_stop_sequences()
    assert "<|im_end|>" in stops
    assert "<tool_call>" not in stops


def test_fallback_extracts_text_parts_not_repr():
    # The ChatML fallback renders list-content text parts, not a Python repr.
    t = ChatTemplate(hf_tokenizer_path=None, allow_fallback=True)  # no _hf
    msg = ChatMessage(
        role="user",
        content=[
            {"type": "text", "text": "hello"},
            {"type": "image_url", "image_url": {}},
        ],
    )
    out = t.render([msg])
    assert "hello" in out
    assert "image_url" not in out and "{'type'" not in out  # no repr leak
