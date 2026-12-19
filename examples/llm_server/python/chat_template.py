# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Render OpenAI chat messages into a single prompt string.

The ExecuTorch runner tokenizes a plain prompt; chat formatting is the server's
job (control plane). We use the Hugging Face tokenizer's ``chat_template``
(via ``--hf-tokenizer``) unless a trusted template is supplied at startup.
The generic ChatML fallback is opt-in only (``allow_fallback``): it is
approximate and cannot reproduce model-specific controls (e.g. enable_thinking),
so it must be a deliberate choice rather than a silent default.
"""

import argparse
import json
import logging
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any, Optional

from .errors import APIError
from .protocol import ChatMessage

logger = logging.getLogger(__name__)


_DEFAULT_SPECIAL_TOKENS = ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end|>"]

# Chat turn terminators eligible to be used as generation stop strings. This is a
# deliberate allowlist of end-of-turn / end-of-text tokens -- NOT the tokenizer's
# full special-token set. Structural/tool delimiters (e.g. <tool_call>) must reach
# the tool parser, so they are intentionally excluded: using them as hard stops
# would truncate a tool call before it is ever parsed.
_TURN_TERMINATORS = (
    "<|im_end|>",
    "<|endoftext|>",
    "<|eot_id|>",
    "<|eot|>",
    "<|end|>",
    "<|end_of_text|>",
    "<end_of_turn>",
    "<turn|>",
    "</s>",
)

_TOOL_RESPONSE_GENERATION_PROMPT_MARKERS = (
    "<tool_response|>",
    "<tool_response|>\n",
    "<turn|>\n",
)


def _validated_chat_template(template: Any) -> str:
    if not isinstance(template, str) or not template.strip():
        raise ValueError("chat_template must be a nonempty string")
    return template


def _validated_system_profile(profile: Any) -> dict[str, str]:
    if not isinstance(profile, dict):
        raise ValueError("system profile must be a JSON object")
    if not profile:
        raise ValueError("system profile must define at least one field")
    for key, value in profile.items():
        if key not in (
            "model_identity",
            "tool_use_instruction",
            "tool_preamble",
            "tool_recipient_order",
        ):
            raise ValueError(f"unknown system profile field: {key!r}")
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"system profile field {key!r} must be a nonempty string")
    if profile.get("tool_recipient_order", "declaration") not in (
        "declaration",
        "sorted",
    ):
        raise ValueError(
            "system profile tool_recipient_order must be 'declaration' or 'sorted'"
        )
    return dict(profile)


def _read_chat_template(path: str) -> str:
    try:
        return _validated_chat_template(
            Path(path).expanduser().read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as error:
        raise argparse.ArgumentTypeError(f"{path}: {error}") from error


def _read_system_profile(path: str) -> dict[str, str]:
    try:
        text = Path(path).expanduser().read_text(encoding="utf-8")
        return _validated_system_profile(json.loads(text))
    except (OSError, ValueError) as error:
        raise argparse.ArgumentTypeError(f"{path}: {error}") from error


def add_template_config_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--chat-template-file",
        dest="chat_template",
        type=_read_chat_template,
        metavar="PATH",
        help="Use this trusted UTF-8 Jinja file instead of the model's chat template.",
    )
    parser.add_argument(
        "--system-profile",
        type=_read_system_profile,
        metavar="PATH",
        help="UTF-8 JSON object with optional model_identity and tool_use_instruction strings.",
    )


def template_config_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """Forward only explicit startup options, leaving model defaults intact."""
    config = {
        "chat_template": args.chat_template,
        "system_profile": args.system_profile,
    }
    return {key: value for key, value in config.items() if value is not None}


def validate_request_template_kwargs(kwargs: Optional[dict[str, Any]]) -> None:
    for key in (
        "chat_template",
        "server_system_profile",
        "conversation",
        "tools",
        "add_generation_prompt",
        "tokenize",
    ):
        if kwargs and key in kwargs:
            raise APIError(
                400,
                f"chat_template_kwargs.{key} is reserved for server configuration.",
                "invalid_request_error",
                "invalid_value",
            )


def _content_text(content) -> str:
    """Best-effort text for the ChatML fallback: a str as-is, or the concatenated
    text parts of an OpenAI list-content message (non-text parts dropped). Avoids
    rendering a Python repr of structured content. None -> empty string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                out.append(str(part.get("text", "")))
            elif isinstance(part, str):
                out.append(part)
        return "".join(out)
    return str(content or "")


def _decode_tool_call_arguments(messages: list[dict[str, Any]]) -> None:
    """In-place: parse each tool call's ``function.arguments`` from a JSON string
    into an object.

    OpenAI sends assistant tool-call arguments as a JSON-encoded string, but HF
    chat templates expect a mapping (e.g. Qwen renders ``arguments|items`` into
    ``<parameter=…>`` tags). Without this, a multi-turn tool conversation makes
    the template raise "Can only get item pairs from a mapping". HTTP request
    validation requires object-valued JSON. Direct template callers bypassing
    request validation retain their original value if JSON decoding fails.
    """
    for m in messages:
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function")
            if not isinstance(fn, dict):
                continue
            args = fn.get("arguments")
            if args is None or args == "":
                fn["arguments"] = {}
            elif isinstance(args, str):
                try:
                    fn["arguments"] = json.loads(args)
                except (ValueError, TypeError):
                    pass


def format_tool_names(
    messages: list[ChatMessage],
    tools: Optional[list[dict[str, Any]]],
    *,
    format_name: Callable[[str], str],
) -> tuple[list[ChatMessage], Optional[list[dict[str, Any]]]]:
    """Apply a model's naming convention to validated function tools and history.

    Work on copies: the API, output parser and transcript still use the client's names.
    """
    tools = deepcopy(tools)
    seen = set()
    for tool in tools or ():
        fn = tool["function"]
        name = format_name(fn["name"])
        if name in seen:
            raise APIError(
                400,
                "Ambiguous tool names after formatting",
                "invalid_request_error",
                "invalid_value",
            )
        seen.add(name)
        fn["name"] = name
    messages = [m.model_copy(deep=True) for m in messages]
    for message in messages:
        if message.role == "tool" and message.name:
            message.name = format_name(message.name)
        for call in message.tool_calls or ():
            if call.function.name:
                call.function.name = format_name(call.function.name)
    return messages, tools


class ChatTemplate:
    def __init__(
        self,
        hf_tokenizer_path: Optional[str] = None,
        default_template_kwargs: Optional[dict[str, Any]] = None,
        allow_fallback: bool = False,
        assistant_header: str = "<|im_start|>assistant\n",
        strip_rendered_prefix: str = "",
        strip_rendered_bos: bool = False,
        append_generation_prompt_after_tool_response: bool = False,
        tool_response_generation_prompt_markers: Optional[tuple[str, ...]] = None,
        chat_template: Optional[str] = None,
        system_profile: Optional[dict[str, str]] = None,
    ):
        if strip_rendered_prefix and strip_rendered_bos:
            raise ValueError("use either strip_rendered_prefix or strip_rendered_bos")
        if chat_template is not None:
            chat_template = _validated_chat_template(chat_template)
        self._assistant_header = assistant_header
        self._warned_assistant_header = False
        self._strip_rendered_prefix = strip_rendered_prefix
        self._append_generation_prompt_after_tool_response = (
            append_generation_prompt_after_tool_response
        )
        self._tool_response_generation_prompt_markers = (
            tool_response_generation_prompt_markers
            or _TOOL_RESPONSE_GENERATION_PROMPT_MARKERS
        )
        # Cache of the (deterministic) generation scaffold per resolved mode, so
        # warm-resume bookkeeping doesn't re-render a probe prompt every request.
        self._preamble_cache: dict[tuple, str] = {}
        self._hf = None
        if hf_tokenizer_path:
            from transformers import AutoTokenizer

            self._hf = AutoTokenizer.from_pretrained(hf_tokenizer_path)
            if chat_template is not None:
                self._hf.chat_template = chat_template
            if self._hf.chat_template is None:
                self._hf = None
                if not allow_fallback:
                    raise ValueError(
                        f"HF tokenizer at {hf_tokenizer_path} has no chat_template; "
                        "pass an explicit fallback flag to use approximate ChatML."
                    )
                logger.warning(
                    "No chat_template at %s; using approximate ChatML.",
                    hf_tokenizer_path,
                )
            if strip_rendered_bos:
                bos = getattr(self._hf, "bos_token", None)
                if not isinstance(bos, str) or not bos:
                    raise ValueError(
                        "strip_rendered_bos requires a tokenizer with bos_token"
                    )
                self._strip_rendered_prefix = bos
        elif not allow_fallback:
            raise ValueError(
                "A chat template is required: pass --hf-tokenizer for the model's own "
                "template, or opt into approximate ChatML with --allow-chatml-fallback."
            )
        elif strip_rendered_bos:
            raise ValueError("strip_rendered_bos requires --hf-tokenizer")
        else:
            logger.warning(
                "No --hf-tokenizer; using approximate ChatML (no thinking control)."
            )
        self._configure_render_options(
            default_template_kwargs, chat_template, system_profile
        )

    def _configure_render_options(self, defaults, chat_template, system_profile):
        self._defaults = dict(defaults or {})
        if chat_template is not None:
            # HF consults the render kwarg before the tokenizer's template.
            self._defaults.pop("chat_template", None)
        if "server_system_profile" in self._defaults:
            raise ValueError(
                "pass system_profile directly, not in default_template_kwargs"
            )
        self._system_profile = (
            _validated_system_profile(system_profile)
            if system_profile is not None
            else None
        )
        if self._hf is None and chat_template is not None:
            raise ValueError(
                "chat_template requires an HF tokenizer; ChatML fallback cannot render it"
            )
        if self._hf is None and self._system_profile is not None:
            raise ValueError(
                "system_profile requires an HF chat template; ChatML fallback cannot render it"
            )

    def _prepare_inputs(
        self,
        messages: list[ChatMessage],
        tools: Optional[list[dict[str, Any]]],
    ) -> tuple[list[ChatMessage], Optional[list[dict[str, Any]]]]:
        return messages, tools

    def _render_hf(
        self,
        messages: list[ChatMessage],
        tools: Optional[list[dict[str, Any]]] = None,
        template_kwargs: Optional[dict[str, Any]] = None,
        *,
        add_generation_prompt: bool = True,
    ) -> str:
        messages, tools = self._prepare_inputs(messages, tools)
        kwargs = {**self._defaults, **(template_kwargs or {})}
        if self._system_profile is not None:
            kwargs["server_system_profile"] = self._system_profile.copy()
        dumped = [m.model_dump(exclude_none=True) for m in messages]
        _decode_tool_call_arguments(dumped)
        from jinja2 import TemplateError, TemplateSyntaxError

        try:
            rendered = self._hf.apply_chat_template(
                dumped,
                tools=tools,
                add_generation_prompt=add_generation_prompt,
                tokenize=False,
                **kwargs,
            )
        except TemplateSyntaxError as error:
            raise ValueError(f"Invalid chat template: {error}") from error
        except TemplateError as error:
            raise APIError(
                400,
                f"Invalid chat template input: {error}",
                "invalid_request_error",
                "invalid_value",
            ) from error
        if self._strip_rendered_prefix and rendered.startswith(
            self._strip_rendered_prefix
        ):
            rendered = rendered[len(self._strip_rendered_prefix) :]
        elif self._strip_rendered_prefix:
            raise ValueError(
                "rendered prompt did not start with configured strip prefix "
                f"{self._strip_rendered_prefix!r}"
            )
        return rendered

    def render(
        self,
        messages: list[ChatMessage],
        tools: Optional[list[dict[str, Any]]] = None,
        template_kwargs: Optional[dict[str, Any]] = None,
    ) -> str:
        validate_request_template_kwargs(template_kwargs)
        if self._hf is not None:
            rendered = self._render_hf(
                messages,
                tools=tools,
                template_kwargs=template_kwargs,
                add_generation_prompt=True,
            )
            return self._maybe_append_tool_response_generation_prompt(
                rendered, messages, tools, template_kwargs
            )
        return self._fallback(messages)

    def _maybe_append_tool_response_generation_prompt(
        self,
        rendered: str,
        messages: list[ChatMessage],
        tools: Optional[list[dict[str, Any]]],
        template_kwargs: Optional[dict[str, Any]],
    ) -> str:
        if (
            not self._append_generation_prompt_after_tool_response
            or not messages
            or messages[-1].role != "tool"
        ):
            return rendered
        has_prompt_marker = any(
            rendered.endswith(marker)
            for marker in self._tool_response_generation_prompt_markers
        )
        header_after_marker = (
            bool(self._assistant_header)
            and rendered.endswith(self._assistant_header)
            and any(
                rendered[: -len(self._assistant_header)].endswith(marker)
                for marker in self._tool_response_generation_prompt_markers
            )
        )
        if not has_prompt_marker and not header_after_marker:
            return rendered

        prompt = self._assistant_header + self.generation_preamble(
            template_kwargs=template_kwargs, tools=tools
        )
        if not prompt or rendered.endswith(prompt):
            return rendered
        if header_after_marker:
            return rendered + prompt[len(self._assistant_header) :]
        return rendered + prompt

    def generation_preamble(
        self,
        template_kwargs: Optional[dict[str, Any]] = None,
        tools: Optional[list[dict[str, Any]]] = None,
    ) -> str:
        """The deterministic text the generation prompt appends after the final
        ``<|im_start|>assistant\\n`` for this mode (Qwen3 no-think:
        ``<think>\\n\\n</think>\\n\\n``; think: ``<think>\\n``; ``""`` for
        templates that add no scaffold). The worker prefills this into resident
        KV, so warm-resume splicing must reproduce it ahead of a turn's generated
        ids. Computed by rendering a trivial prompt with the same mode resolution
        AND ``tools`` as :meth:`render`, taking the text after the final assistant
        header. ``tools`` is threaded (and keyed) so that if a template ever makes
        the post-header scaffold tool-dependent, the stored preamble still matches
        the resident one (for Qwen3 the scaffold is tool-independent -> same key).
        Returns ``""`` for the fallback / no-scaffold templates (fix is a no-op).
        """
        validate_request_template_kwargs(template_kwargs)
        merged = {**self._defaults, **(template_kwargs or {})}
        if tools:
            try:
                tools_key = json.dumps(
                    tools, sort_keys=True, ensure_ascii=False, default=str
                )
            except (TypeError, ValueError):
                tools_key = repr(tools)
        else:
            tools_key = None
        key = (tuple(sorted((k, repr(v)) for k, v in merged.items())), tools_key)
        cached = self._preamble_cache.get(key)
        if cached is not None:
            return cached
        try:
            rendered = self.render(
                [ChatMessage(role="user", content="")],
                tools=tools,
                template_kwargs=template_kwargs,
            )
        except APIError as error:
            # Template syntax errors raise ValueError above; a runtime APIError
            # here means a valid template rejected the synthetic empty-user
            # probe (e.g., via raise_exception). Warn instead of failing startup;
            # generation_preamble_for_prompt still recovers the actual prefix.
            if not self._warned_assistant_header:
                logger.warning(
                    "Chat template rejected the empty-user generation-preamble "
                    "probe (%s); preamble recovery will inspect each rendered prompt.",
                    error.message,
                )
                self._warned_assistant_header = True
            self._preamble_cache[key] = ""
            return ""
        marker = self._assistant_header
        idx = rendered.rfind(marker) if marker else -1
        if idx == -1 and not self._warned_assistant_header:
            logger.warning(
                "Assistant header %r was not found in the chat template's generation "
                "prompt. Stored-token replay may fall back to rendered text; configure "
                "assistant_header (--assistant-header for the generic server).",
                marker,
            )
            self._warned_assistant_header = True
        preamble = rendered[idx + len(marker) :] if idx != -1 else ""
        self._preamble_cache[key] = preamble
        return preamble

    def generation_preamble_for_prompt(
        self,
        rendered_prompt: str,
        messages: list[ChatMessage],
        *,
        tools: Optional[list[dict[str, Any]]] = None,
        template_kwargs: Optional[dict[str, Any]] = None,
        probe: Optional[str] = None,
    ) -> Optional[str]:
        """Recover the actual generation prefix emitted after ``assistant_header``
        for ``rendered_prompt``.

        Diffs ``rendered_prompt`` against an ``add_generation_prompt=False``
        render of ``messages`` so multi-header or message-dependent prefixes
        cannot masquerade as a shorter suffix. Returns ``None`` if the boundary
        cannot be verified or contains multiple assistant headers, signaling the
        caller to skip stored-token replay for this turn rather than corrupting
        history.
        """
        if probe is None:
            probe = self.generation_preamble(template_kwargs, tools=tools)
        marker = self._assistant_header
        if self._hf is None or not marker:
            return probe
        try:
            without_gen = self._render_hf(
                messages,
                tools=tools,
                template_kwargs=template_kwargs,
                add_generation_prompt=False,
            )
        except (APIError, ValueError):
            return None
        if not rendered_prompt.startswith(without_gen):
            return None
        gen_prompt = rendered_prompt[len(without_gen) :]
        if not gen_prompt.startswith(marker):
            return None
        preamble = gen_prompt[len(marker) :]
        if marker in preamble:
            return None
        return preamble

    def assistant_header(self) -> str:
        return self._assistant_header

    def chat_template_str(self) -> Optional[str]:
        """Raw chat-template string (for tool-format auto-detection), if available."""
        return (
            getattr(self._hf, "chat_template", None) if self._hf is not None else None
        )

    def count_tokens(self, prompt: str) -> Optional[int]:
        """Token count for the rendered prompt, or None if no tokenizer is available."""
        if self._hf is not None:
            # The prompt is already rendered (apply_chat_template includes the
            # control tokens), so encode without re-adding BOS/EOS — matching the
            # session/prefix-cache paths, so the count isn't inflated and
            # near-limit requests aren't falsely rejected under --max-context.
            return len(self._hf.encode(prompt, add_special_tokens=False))
        return None

    def turn_stop_sequences(self) -> list[str]:
        """Generation stop strings: model/template-specific *turn terminators*
        only -- the tokenizer's EOS plus known chat turn-end tokens -- NOT the
        full special-token set.

        Structural/tool delimiters (e.g. <tool_call>) are deliberately excluded:
        if a tokenizer registers them as special, using the whole special set as
        hard stops would halt generation at the delimiter and truncate the tool
        call before the parser ever sees it. Whitespace-only tokens are dropped.
        User-supplied request `stop` strings are handled separately and are not
        affected by this set.

        May return [] if the tokenizer has no eos_token and registers none of the
        known terminators as special; in that case end-of-turn detection relies
        entirely on the worker's EOS-by-token-id check (e.g. the Qwen engine adds
        <|im_end|> to eos_ids), so the string set here is only a backstop.
        """
        if self._hf is None:
            return list(_DEFAULT_SPECIAL_TOKENS)
        specials = {
            t
            for t in (getattr(self._hf, "all_special_tokens", []) or [])
            if isinstance(t, str) and t.strip()
        }
        out: list[str] = []
        eos = getattr(self._hf, "eos_token", None)
        if isinstance(eos, str) and eos.strip():
            out.append(eos)
        for t in _TURN_TERMINATORS:
            if t in specials and t not in out:
                out.append(t)
        return out

    def special_tokens(self) -> list[str]:
        """ALL special-token strings, for final content cleanup -- stripping any
        special token that leaked into visible output. Deliberately broad, and
        distinct from turn_stop_sequences(): this set must NOT be used as
        generation stops or pre-parse truncation (that would halt/cut a tool call
        at a structural delimiter), only to scrub trailing specials from the
        already-parsed visible content. Whitespace-only tokens are dropped so a
        stray '  ' token can't truncate content at the first double space.
        """
        if self._hf is not None:
            toks = list(getattr(self._hf, "all_special_tokens", []) or [])
            return [t for t in toks if isinstance(t, str) and t.strip()]
        return list(_DEFAULT_SPECIAL_TOKENS)

    @staticmethod
    def _fallback(messages: list[ChatMessage]) -> str:
        # Approximate ChatML, TEXT-ONLY. Provide --hf-tokenizer for model-correct
        # formatting (reasoning controls like enable_thinking, and structured
        # tool/multimodal turns, which this fallback cannot reproduce). This path
        # renders only text content: assistant `tool_calls` and a tool-role
        # `tool_call_id` are dropped, so it is NOT a correctness path for tool or
        # multimodal conversations -- use a real --hf-tokenizer for those.
        parts = []
        for m in messages:
            content = _content_text(m.content)
            parts.append(f"<|im_start|>{m.role}\n{content}<|im_end|>")
        parts.append("<|im_start|>assistant\n")
        return "\n".join(parts)
