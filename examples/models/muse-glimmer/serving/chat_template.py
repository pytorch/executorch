# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Muse's template, tool-name translation, and tool-result ordering."""

import hashlib
import json
import re
from collections import Counter
from functools import cached_property
from pathlib import Path

from executorch.examples.llm_server.python.chat_template import (
    ChatTemplate,
    format_tool_names,
)
from executorch.examples.llm_server.python.errors import APIError

from .framing import (
    body_spans,
    CONTROLS,
    recipient_bodies,
    RESERVED_RECIPIENTS,
    wire_tool_name,
)
from .tool_parsers.atem import parameter_value_spans

REASONING_EFFORTS = ("low", "medium", "high")


def resolve_tool_result_names(messages):
    names = {}
    result = []
    for message in messages:
        for call in message.tool_calls or []:
            names[call.id] = call.function.name
        if (
            message.role == "tool"
            and not message.name
            and message.tool_call_id in names
        ):
            message = message.model_copy(update={"name": names[message.tool_call_id]})
        result.append(message)
    return result


def _preserved_tool_name(name: str) -> str:
    if name in RESERVED_RECIPIENTS:
        raise APIError(
            400,
            f"Tool name {name!r} is a reserved Muse recipient",
            "invalid_request_error",
            "invalid_value",
        )
    return name


def order_repeated_tool_results(messages, *, format_name=wire_tool_name):
    """Put results with the same rendered name in call order, in place.

    The template labels a result only with its function name, so the model can
    tell results of calls to the same function apart only by their order. Each
    such group is reordered within the positions it already occupies. Results
    already in call order, results of other functions, and results that do not
    match the preceding consecutive assistant messages' calls keep their
    positions. Repeated call IDs and repeated result IDs within a run are
    excluded from reordering. Non-tool messages never move.
    """
    calls = []
    start = 0
    while start < len(messages):
        if messages[start].role != "tool":
            if messages[start].role == "assistant":
                calls.extend(messages[start].tool_calls or [])
            else:
                calls.clear()
            start += 1
            continue
        end = start
        while end < len(messages) and messages[end].role == "tool":
            end += 1
        call_ids = Counter(call.id for call in calls)
        call_order = {
            call.id: (index, format_name(call.function.name))
            for index, call in enumerate(calls)
            if call_ids[call.id] == 1 and call.function.name
        }
        ids = Counter(message.tool_call_id for message in messages[start:end])
        groups = {}
        for position in range(start, end):
            message = messages[position]
            call = call_order.get(message.tool_call_id)
            if call is None or not message.name or ids[message.tool_call_id] != 1:
                continue
            index, name = call
            if name == format_name(message.name):
                groups.setdefault(name, []).append((index, position))
        for positions in groups.values():
            ordered = [messages[position] for _, position in sorted(positions)]
            for (_, position), message in zip(positions, ordered):
                messages[position] = message
        calls.clear()
        start = end


def require_tokenizer_class(hf_tokenizer_path) -> None:
    """Refuses transformers 4 for a tokenizer config naming `TokenizersBackend`.

    Transformers 4 lacks that class, and its loader then fails with a less
    direct error. Every other class is left to the loader to resolve.
    """
    config_path = Path(hf_tokenizer_path) / "tokenizer_config.json"
    if not config_path.is_file():
        return
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("tokenizer_class") != "TokenizersBackend":
        return
    import transformers

    if int(re.match(r"\d+", transformers.__version__).group()) < 5:
        raise RuntimeError(
            "This tokenizer config names TokenizersBackend, which needs "
            f"transformers 5 or newer; found transformers {transformers.__version__}"
        )


class MuseGlimmerChatTemplate(ChatTemplate):
    format_tool_name = staticmethod(wire_tool_name)

    def __init__(
        self,
        *args,
        preserve_tool_names: bool = False,
        reasoning_efforts: tuple[str, ...] = REASONING_EFFORTS,
        **kwargs,
    ):
        self.reasoning_efforts = reasoning_efforts
        if preserve_tool_names:
            self.format_tool_name = _preserved_tool_name
        hf_tokenizer_path = args[0] if args else kwargs.get("hf_tokenizer_path")
        if hf_tokenizer_path:
            require_tokenizer_class(hf_tokenizer_path)
        if "chat_template" not in kwargs and hf_tokenizer_path:
            kwargs["chat_template"] = Path(__file__).with_suffix(".jinja").read_text()
        super().__init__(*args, **kwargs)

    @cached_property
    def supports_atem_grammar(self):
        text = self.chat_template_str()
        if not isinstance(text, str):
            return False
        if text == Path(__file__).with_suffix(".jinja").read_text():
            return True
        # Stock tokenizers/glimmer_{1_0,1_5}/chat_template.jinja from
        # meta-models/muse-inference v0.1.0rc8 (df73495d). A similar-looking
        # Jinja template can transform or omit tools despite the same preamble.
        return hashlib.sha256(text.encode()).hexdigest() in {
            "cfc67e5f349f37690dfd31ed1f18bc4442a9dd32fe39a648f993cb4eb3cae678",
            "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3",
        }

    def atem_grammar(self, names, preamble):
        from .selective_atem import build_descriptor

        if not self.supports_atem_grammar:
            raise ValueError(
                "Unsupported chat template for constrained ATEM generation"
            )
        return build_descriptor(self._hf, names, preamble)

    @cached_property
    def _reasoning_markers(self):
        if self._hf is None:
            return None
        markers = {}
        for marker in CONTROLS:
            ids = self._hf.encode(marker, add_special_tokens=False)
            if len(ids) == 1 and ids[0] in self._hf.all_special_ids:
                markers[ids[0]] = marker
        if all(
            marker in markers.values()
            for marker in ("<|message|>", "<|eom|>", "<|eot|>")
        ):
            return markers
        return None

    def count_reasoning_tokens(self, token_ids):
        """Count original generated IDs in the same body spans as extraction."""
        if self._reasoning_markers is None:
            return None
        parts, boundaries = [], {0: 0}
        cursor = offset = 0
        for i, token in enumerate(token_ids):
            if token in self._reasoning_markers:
                part = self._hf.decode(
                    token_ids[cursor : i + 1],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                marker = self._reasoning_markers[token]
                if not part.endswith(marker):
                    return None
                parts.append(part)
                offset += len(part)
                boundaries[offset - len(marker)] = i
                boundaries[offset] = i + 1
                cursor = i + 1
        parts.append(
            self._hf.decode(
                token_ids[cursor:],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
        )
        text = "".join(parts)
        boundaries[len(text)] = len(token_ids)
        count = 0
        protected = parameter_value_spans(text)
        for header, start, end in recipient_bodies(text, protected):
            spans = list(body_spans(text, start, end, protected))
            if header.group(1) != "self" or not any(
                text[a:b].strip() for a, b in spans
            ):
                continue
            for begin, stop in spans:
                if begin not in boundaries or stop not in boundaries:
                    return None
                count += boundaries[stop] - boundaries[begin]
        return count

    def _prepare_inputs(self, messages, tools):
        return format_tool_names(messages, tools, format_name=self.format_tool_name)
