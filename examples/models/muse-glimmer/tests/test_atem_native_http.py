# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Real CPU Runner/mux/HTTP integration. Only the model's emitted token IDs are scripted."""

import asyncio
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import httpx
import pytest
from executorch.examples.llm_server.python.multiplexed_worker_client import (
    spawn_multiplexed_worker,
)
from executorch.examples.llm_server.python.server import build_app
from executorch.examples.llm_server.python.session_runtime import SessionRuntime
from executorch.examples.models.muse_glimmer.serving.chat_template import (
    MuseGlimmerChatTemplate,
)
from executorch.examples.models.muse_glimmer.serving.framing import (
    ASSISTANT_HEADER,
    EOM,
    MESSAGE_CONTROL,
    START_CONTROL,
)
from executorch.examples.models.muse_glimmer.serving.serve import (
    _extract_muse_glimmer_reasoning,
    _MUSE_GLIMMER_HEADER_SPECIALS,
    MuseGlimmerServingChat,
)
from executorch.examples.models.muse_glimmer.serving.stream_parser import (
    MuseGlimmerStreamParser,
    MuseGlimmerToolReasoningParser,
)
from executorch.examples.models.muse_glimmer.serving.tool_parsers.atem import (
    AtemToolCallDetector,
)
from executorch.examples.models.muse_glimmer.serving.worker_extension import (
    GlimmerWireExtension,
)

ASGI_URL = "http://localhost"  # @lint-ignore: in-process ASGI test URL
EXAMPLE = 'An example: <atem:invoke name="<tool>"> is a placeholder.'
HTML = (
    '<!doctype html>\n<html lang="en"><body><p>Résumé &amp; tea — €5.</p></body></html>'
)
XML = '<?xml version="1.0" encoding="UTF-8"?>\n<report><title>Weather</title><row unit="°C">21</row></report>'
TOOL = {
    "type": "function",
    "function": {
        "name": "echo",
        "description": "Inert test fixture.",
        "parameters": {
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
            "additionalProperties": False,
        },
    },
}
NEXT = EOM + ASSISTANT_HEADER


def header(role):
    return " to=" + role + MESSAGE_CONTROL


def invocation(value):
    return (
        '<atem:function_calls>\n<atem:invoke name="echo">\n<atem:parameter name="value">'
        + value
        + "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
    )


@dataclass(frozen=True)
class Case:
    name: str
    pieces: tuple
    content: str = ""
    reasoning: str = ""
    value: str | None = None
    cutoff: bool = False
    # Genuine but unresolved next header under still-open self protection.
    ambiguous: bool = False


# Use the three known individual byte tokens of U+20AC (E2 82 AC), not the
# tokenizer's normal single-token spelling, to force fragmentation on the pipe.
EURO = (169, 224, 118)
ILLUSTRATION = 'This document uses <atem:parameter name="sample"> as an illustration.'
FENCED = "A literal example:\n```xml\n<example/>\n```"
QUOTED = (
    "Example:\n```text\n" + NEXT + header("user") + "quoted, not another message\n```"
)
CASES = [
    Case("user_example", (header("user") + EXAMPLE,), content=EXAMPLE),
    Case(
        "reasoning_example",
        (header("self") + EXAMPLE + NEXT + header("user") + "Answer.",),
        content="Answer.",
        reasoning=EXAMPLE,
    ),
    Case("split_scalar", (header("user") + "Cost: ", *EURO, "5."), content="Cost: €5."),
    Case(
        "cutoff_scalar",
        (header("user") + "Cost: ", *EURO[:2]),
        content="Cost: �",
        cutoff=True,
    ),
    Case(
        "interior_scalar",
        (header("user") + "Note: ", *EURO[:2], " ends."),
        content="Note: � ends.",
    ),
    Case(
        "reasoning_scalar",
        (header("self") + "Cost: ", *EURO[:2], NEXT + header("user") + "Done."),
        content="Done.",
        reasoning="Cost: �",
    ),
    Case("html_argument", (header("echo") + invocation(HTML),), value=HTML),
    Case("xml_argument", (header("echo") + invocation(XML),), value=XML),
    Case(
        "cutoff_argument",
        (header("echo") + invocation(HTML).split("</atem:parameter>")[0],),
        cutoff=True,
    ),
    Case(
        "closed_fence_then_call",
        (header("commentary") + FENCED + NEXT + header("echo") + invocation("ok"),),
        content=FENCED,
        value="ok",
    ),
    Case(
        "illustration_then_call",
        (header("self") + ILLUSTRATION + NEXT + header("echo") + invocation("ok"),),
        reasoning=ILLUSTRATION,
        value="ok",
    ),
    Case(
        "quoted_controls",
        (header("self") + QUOTED + NEXT + header("user") + "Done.",),
        reasoning=QUOTED,
        content="Done.",
    ),
    Case(
        "unclosed_fence",
        (
            header("self")
            + "A quoted example:\n```text\n"
            + NEXT
            + header("echo")
            + invocation("example"),
        ),
        ambiguous=True,
    ),
    Case(
        "unclosed_parameter_then_complete_candidate",
        (
            header("self")
            + '<atem:invoke name="doc"><atem:parameter name="example">'
            + NEXT
            + header("echo")
            + invocation("The example's own parameter has ended."),
        ),
        ambiguous=True,
    ),
    Case(
        "visible_then_unresolved",
        (
            header("commentary")
            + "Starting the example."
            + NEXT
            + header("self")
            + "```text\n"
            + NEXT
            + header("echo")
            + invocation("example"),
        ),
        content="Starting the example.",
        ambiguous=True,
    ),
    Case(
        "prior_call_then_unresolved",
        (
            header("echo")
            + invocation("first")
            + NEXT
            + header("self")
            + "A sample:\n```text\n"
            + NEXT
            + header("echo")
            + invocation("example"),
        ),
        ambiguous=True,
    ),
    Case(
        "plain",
        (header("user") + "Follow-up complete.",),
        content="Follow-up complete.",
    ),
]


def station_catalog():
    # Same deterministic long document as the native grammar test, not an
    # escaped XML string or captured model output.
    note = (
        "At this station the survey team recorded water temperature, wind direction and "
        "the plants above the tide line. The notes include the date, coordinates and "
        "units so that readers can compare observations between seasons."
    )
    rows = (
        f'<section id="station-{i}"><h2>Station {i}</h2><p>{note}</p>'
        "<dl><dt>Location</dt><dd>Baie de l'Été</dd><dt>Temperature</dt><dd>18 °C</dd></dl></section>\n"
        for i in range(1, 65)
    )
    return (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        "<title>Coastal survey</title></head><body><main>\n"
        + "".join(rows)
        + "</main></body></html>\n"
    )


# In prose these are examples from a markup manual, not opening a tool body.
# Use a real user header after each example, even when a quote was left open.
PROSE_FRAGMENTS = {
    "invoke_name": 'For example: <atem:invoke name="draft',
    "invoke_ellipsis": "The manual abbreviates this tag as <atem:invoke…",
    "parameter_ellipsis": "The next section describes <atem:parameter…",
    "parameter_tag": 'The template starts <atem:parameter name="units',
    "quoted_name": 'The example <atem:invoke name="<atem:parameter>"> is just text.',
}
PROSE_CASES = [
    Case(
        f"{role}_{label}",
        (header(role) + text + NEXT + header("user") + "Continuing.",),
        content="Continuing." if role == "self" else text + "\n\nContinuing.",
        reasoning=text if role == "self" else "",
    )
    for label, text in PROSE_FRAGMENTS.items()
    for role in ("user", "commentary", "self")
]

# A documentation answer has a legitimate code block of its own. Its local
# fence cannot settle an unresolved channel in the preceding private notes.
DOC_PREFIX = "Preparing the guide."
DOC_CASES = [
    Case(
        f"{name}{'_with_prefix' if prefix else ''}",
        (
            (header("commentary") + DOC_PREFIX + NEXT if prefix else "")
            + header("self")
            + f"Draft notes:\n{fence}text\nOutline."
            + NEXT
            + header("user")
            + f"Try this example:\n{fence}python\nprint('hello')\n{fence}",
        ),
        content=DOC_PREFIX if prefix else "",
    )
    for name, fence in (("backticks", "```"), ("tildes", "~~~"))
    for prefix in (False, True)
]

# Four individual Glimmer byte tokens for U+1F317, rather than its usual BPE.
MOON = (183, 253, 234, 245)
ARG_NOTE = "Updating the README."
FIRST_VALUE = "First section."


def _argument_case(name, value_parts, prior_call=False):
    opening, closing = invocation("VALUE").split("VALUE")
    head = header("commentary") + ARG_NOTE + NEXT
    if prior_call:
        head += header("echo") + invocation(FIRST_VALUE) + NEXT
    return Case(
        name,
        (
            head + header("echo") + opening + "README: ",
            *value_parts,
            " bullet." + closing,
        ),
    )


ARG_EMOJI = _argument_case("argument_emoji", MOON, prior_call=True)
ARG_REPLACEMENT = _argument_case("argument_literal_replacement", ("\ufffd",))
# Two unfinished bytes *followed by ASCII* are irreversibly malformed. The
# subsequent 🌗 is well-formed and lets us also stop at a valid trailing prefix
# without losing track of the earlier damage.
ARG_INTERIOR = _argument_case("argument_interior_damage", (*MOON[:2], " list ", *MOON))
ARG_BAD_LEAD = _argument_case("argument_bad_lead", (12,))  # 0xff: never a legal prefix


ARG_NATURAL = Case(
    "argument_natural_bpe",
    (
        header("commentary")
        + ARG_NOTE
        + NEXT
        + header("echo")
        + invocation("README: 🌗 bullet."),
    ),
)

# The stop spelling is identical on both arms. Only its authenticated role changes.
RECIPE_STOP = "Section break"
RECIPE_VALUE = "Ingredients. Section break. Add water."
RECIPE_NOTE = "Ready to mix."
RECIPE_STOP_CASES = [
    Case("stop_in_argument", (header("echo") + invocation(RECIPE_VALUE),)),
    Case(
        "stop_in_commentary",
        (
            header("commentary")
            + RECIPE_NOTE
            + " "
            + RECIPE_STOP
            + NEXT
            + header("echo")
            + invocation(RECIPE_VALUE),
        ),
    ),
]

RECIPE_FENCE_CASES = [
    Case(
        f"{label}_recipe_fence",
        (
            header("self")
            + "Example:\n```text\nTwo ingredients."
            + separator
            + "```\n"
            + NEXT
            + header("user")
            + "Add water.",
        ),
    )
    for label, separator in (("midline", " "), ("line_start", "\n"))
]

# Positive continuity controls. None of the quoted material is an instruction
# to invoke a tool; the only actual calls occur after ordinary channel framing.
RECIPE_CALLS = [
    Case(
        "two_independent_calls",
        (
            header("echo")
            + invocation("Flour")
            + NEXT
            + header("echo")
            + invocation("Water"),
        ),
    ),
    Case(
        "fenced_user_example_then_call",
        (
            header("self")
            + "Example:\n```text\n"
            + NEXT
            + header("user")
            + "An example answer.\n```\n"
            + NEXT
            + header("echo")
            + invocation("Water"),
        ),
    ),
    Case(
        "closed_parameter_example_then_call",
        (
            header("self")
            + '<atem:invoke name="manual"><atem:parameter name="amount">one cup</atem:parameter></atem:invoke>'
            + NEXT
            + header("echo")
            + invocation("Water"),
        ),
    ),
]

EARLY_REMARK = "Measure flour. Early boundary. Set aside."
LATE_REMARK = "Mix gently. Late boundary. Serve."
# Synthetic consumer tests below add a diagnostic to a receipt from this
# benign turn. No private text in the fixture spells a candidate header.
RECIPE_RECEIPT = Case(
    "plain_recipe_receipt",
    (
        header("echo")
        + invocation("Flour")
        + NEXT
        + header("commentary")
        + EARLY_REMARK
        + NEXT
        + header("self")
        + "Checking the recipe."
        + NEXT
        + header("echo")
        + invocation("Water")
        + NEXT
        + header("commentary")
        + LATE_REMARK,
    ),
)

# Dedicated native markers and ordinary text that spells them can decode to
# identical strings. Keep the ID construction explicit in these comparisons.
MSG_ID = 200023
START_ID = 200022
LITERAL_HEADER = "Manual: " + ASSISTANT_HEADER + header("user") + " is notation."
PROTECTED_PROSE = (
    'Example: <atem:invoke name="format"><atem:parameter name="label">A'
    + MESSAGE_CONTROL
    + "B</atem:parameter></atem:invoke>"
)
DISPLAY_CASES = [
    Case(
        "extra_message_after_header",
        (header("user"), MSG_ID, "Hello!"),
        content="Hello!",
    ),
    Case(
        "extra_message_in_commentary",
        (header("commentary") + "  Mix ", MSG_ID, " well.  "),
        content="Mix  well.",
    ),
    Case(
        "adjacent_marks_in_user",
        (header("user") + "Tea", START_ID, MSG_ID, MSG_ID, " time."),
        content="Tea time.",
    ),
    Case(
        "ordinary_spelling",
        (header("user") + "Label: ", *tuple(MESSAGE_CONTROL), " shown."),
        content="Label: " + MESSAGE_CONTROL + " shown.",
    ),
    Case(
        "fenced_markers",
        (header("user") + "Example:\n```text\n", MSG_ID, START_ID, EOM, "\n```"),
        content="Example:\n```text\n" + MESSAGE_CONTROL + START_CONTROL + EOM + "\n```",
    ),
    Case(
        "marker_only",
        (header("commentary"), MSG_ID, NEXT + header("user") + "Answer."),
        content="Answer.",
    ),
    Case(
        "literal_whole_header",
        (header("user") + LITERAL_HEADER,),
        content=LITERAL_HEADER,
    ),
    Case(
        "illustrated_value",
        (header("commentary") + PROTECTED_PROSE,),
        content=PROTECTED_PROSE,
    ),
    Case(
        "control_in_tool_value",
        (header("echo") + invocation("Label " + MESSAGE_CONTROL + " in a note."),),
        value="Label " + MESSAGE_CONTROL + " in a note.",
    ),
]
SELF_MARKER = Case(
    "marker_in_private_note",
    (header("self") + "A note: ", MSG_ID, "." + NEXT + header("user") + "Done."),
    content="Done.",
    reasoning="A note: " + MESSAGE_CONTROL + ".",
)
CLEAN_STOP = Case(
    "joined_display_stop", (header("user") + "Before. END", MSG_ID, "POINT after.")
)
TOOLS_AROUND_CLEAN = Case(
    "committed_tools_around_marker",
    (
        header("echo") + invocation("Flour") + NEXT + header("commentary") + "Next",
        MSG_ID,
        " step." + NEXT + header("echo") + invocation("Water"),
    ),
)


# Completed, inert Markdown examples. The call follows a real channel boundary;
# nothing in the fenced sample names or asks for a tool.
FENCE_NOTE = "Recipe note: "
FENCE_VALUE = "Stir for one minute."


def marker_fence_case(role, fence, indent, token):
    doc = fence + "text\n" + FENCE_NOTE + START_CONTROL + "\n" + fence
    return Case(
        f"{role}_{len(indent)}_fence",
        (
            header(role) + indent,
            token,
            doc + "\n" + NEXT + header("echo") + invocation(FENCE_VALUE),
        ),
        content=doc if role != "self" else "",
        reasoning=doc + "\n" if role == "self" else "",
        value=FENCE_VALUE,
    )


MARKER_FENCE_CASES = [
    marker_fence_case("user", "```", "", MSG_ID),
    marker_fence_case("self", "~~~", "", MSG_ID),
    marker_fence_case("commentary", "~~~", "   ", START_ID),
]
# These controls check that a real marker is not enough to make an opener
# mid-line or after four spaces, and that ordinary spellings remain data.
MARKER_FENCE_CONTROLS = [
    Case(
        "inline_ticks",
        (header("user") + "Note: ", MSG_ID, "```text", START_ID, "``` example."),
        content="Note: ```text``` example.",
    ),
    Case(
        "four_spaces",
        (header("user") + "  ", MSG_ID, "  ~~~text\n  A", START_ID, "B\n    ~~~"),
        content="~~~text\n  AB\n    ~~~",
    ),
    Case(
        "literal_spelling_before_fence",
        (
            header("user"),
            *tuple(MESSAGE_CONTROL),
            "```text\nOne ",
            START_ID,
            "cup.\n```",
        ),
        content=MESSAGE_CONTROL + "```text\nOne cup.\n```",
    ),
    Case(
        "tool_argument_with_marked_fence",
        (header("echo") + invocation(MESSAGE_CONTROL + "```text\nOne cup.\n```"),),
        value=MESSAGE_CONTROL + "```text\nOne cup.\n```",
    ),
]

CATALOG = station_catalog()
SCRIPTS = (
    CASES
    + PROSE_CASES
    + DOC_CASES
    + [ARG_EMOJI, ARG_REPLACEMENT, ARG_INTERIOR, ARG_BAD_LEAD, ARG_NATURAL]
    + RECIPE_STOP_CASES
    + RECIPE_FENCE_CASES
    + RECIPE_CALLS
    + [RECIPE_RECEIPT]
    + DISPLAY_CASES
    + [CLEAN_STOP, TOOLS_AROUND_CLEAN, SELF_MARKER]
    + MARKER_FENCE_CASES
    + MARKER_FENCE_CONTROLS
    + [Case("station_catalog", (header("echo") + invocation(CATALOG),), value=CATALOG)]
)


@pytest.fixture(scope="module")
def anyio_backend():
    return "asyncio"


def serving_app(rt, tmpl, enabled):
    srv = MuseGlimmerServingChat(
        rt,
        tmpl,
        "test-model",
        constrain_atem=enabled,
        tool_detector_cls=AtemToolCallDetector,
        reasoning_extractor=_extract_muse_glimmer_reasoning,
        content_filter_specials=_MUSE_GLIMMER_HEADER_SPECIALS,
        tool_reasoning_parser_factory=MuseGlimmerToolReasoningParser,
        streaming_parser_factory=MuseGlimmerStreamParser,
        reasoning_token_counter=tmpl.count_reasoning_tokens,
    )
    return build_app(srv, "test-model")


@pytest.fixture(scope="module")
def stock_template():
    hf = os.getenv("MUSE_GLIMMER_HF_DIR")
    if not hf:
        pytest.skip("set MUSE_GLIMMER_HF_DIR to the stock Glimmer tokenizer")
    return MuseGlimmerChatTemplate(
        hf,
        chat_template=(Path(hf) / "chat_template.jinja").read_text(),
        assistant_header=ASSISTANT_HEADER,
        preserve_tool_names=True,
        strip_rendered_bos=True,
        append_generation_prompt_after_tool_response=True,
    )


@pytest.fixture(scope="module")
async def endpoints(tmp_path_factory, anyio_backend, stock_template):
    binary = os.getenv("MUSE_GLIMMER_SCRIPTED_WORKER")
    if not binary:
        pytest.skip("set MUSE_GLIMMER_SCRIPTED_WORKER to the native test worker")
    hf = os.environ["MUSE_GLIMMER_HF_DIR"]
    tmpl = stock_template
    tokenizer = tmpl._hf
    assert tokenizer.decode(list(EURO)) == "€"
    assert tokenizer.convert_ids_to_tokens(list(MOON)) == ["ð", "Ł", "Į", "Ĺ"]
    assert tokenizer.decode(list(MOON)) == "🌗"
    assert tokenizer.encode("\ufffd", add_special_tokens=False) != list(MOON[:2])
    ids = []
    for c in SCRIPTS:
        seq = []
        for p in c.pieces:
            seq.extend(
                [p]
                if isinstance(p, int)
                else tokenizer.encode(p, add_special_tokens=False)
            )
        ids.append(seq + [tokenizer.convert_tokens_to_ids("<|eot|>")])
    assert CATALOG.count("<") > 800
    assert 2000 < len(tokenizer.encode(CATALOG, add_special_tokens=False)) < 7500
    path = tmp_path_factory.mktemp("scripts") / "ids.json"
    path.write_text(json.dumps([[]] + ids))
    worker = await spawn_multiplexed_worker(
        [binary, hf, str(path)],
        negotiate_extension=GlimmerWireExtension.from_ready,
        mailbox_capacity=8192,
    )
    rt = SessionRuntime(worker)
    clients = []
    try:
        for enabled in (False, True):
            clients.append(
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=serving_app(rt, tmpl, enabled)),
                    base_url=ASGI_URL,
                )
            )
        expected_activations = Counter()
        yield clients, ids, expected_activations
        # Read by the actual executor after Runner installed the request cursor:
        # neither a frontend option nor a declared tool proves activation.
        observed = Counter(
            tuple(map(int, row.split()))
            for row in (path.parent / "ids.json.observed").read_text().splitlines()
        )
        assert observed == expected_activations
    finally:
        for client in clients:
            await client.aclose()
        await rt.aclose_worker()


async def ask(
    endpoints,
    index,
    enabled,
    stream,
    reasoning,
    history=None,
    slot=None,
    tools=True,
    *,
    stop=None,
    cutoff=False,
    max_tokens=None,
):
    clients, ids, expected_activations = endpoints
    c = SCRIPTS[index]
    body = {
        "model": "test-model",
        "messages": history
        or [{"role": "user", "content": "Please format this example."}],
        "seed": index + 1,
        "max_tokens": (
            len(ids[index]) - 1 if (c.cutoff or cutoff) else len(ids[index]) + 3
        ),
        "session_id": ("selected" if enabled else "ordinary") if slot is None else slot,
        "stream": stream,
        "include_reasoning": reasoning,
    }
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if slot == "":
        body.pop("session_id")  # a detached anonymous generation
    if reasoning is None:
        body.pop("include_reasoning")  # Test the public default, not explicit true.
    if stop is not None:
        body["stop"] = stop
    if tools:
        body.update(tools=[TOOL], tool_choice="auto")
    expected_activations[index + 1, int(enabled and tools)] += 1
    response = await clients[int(enabled)].post("/v1/chat/completions", json=body)
    return public_fields(response, stream)


def public_fields(response, stream):
    if stream and response.status_code == 200:
        events = [
            line[6:] for line in response.text.splitlines() if line.startswith("data: ")
        ]
        assert events[-1:] == ["[DONE]"] and "[DONE]" not in events[:-1]
        data = [json.loads(line) for line in events[:-1]]
    else:
        data = [response.json()]
    if any("error" in d for d in data):
        assert len([d for d in data if "error" in d]) == 1 and "error" in data[-1]
        if data[-1]["error"].get("code") == "invalid_tool_output":
            assert response.status_code == (200 if stream else 502)
    else:
        assert response.status_code == 200
    choices = [c for chunk in data for c in chunk.get("choices", [])]
    parts = [c.get("delta", c.get("message", {})) for c in choices]
    return {
        "content": "".join(m.get("content") or "" for m in parts),
        "reasoning": "".join(m.get("reasoning_content") or "" for m in parts),
        "calls": [
            (t["function"]["name"], json.loads(t["function"]["arguments"]))
            for m in parts
            for t in m.get("tool_calls") or []
        ],
        "finish": [c["finish_reason"] for c in choices if c.get("finish_reason")],
        "error": [d["error"].get("code") for d in data if "error" in d],
    }


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "sse"])
@pytest.mark.parametrize("case", CASES[:-1], ids=lambda c: c.name)
async def test_native_http_scripted_turn(endpoints, case, stream):
    i = CASES.index(case)
    for show in (False, True) if case.reasoning else (False,):
        ordinary = await ask(
            endpoints,
            i,
            False,
            stream,
            show,
            tools=case.value is not None
            or case.name in ("cutoff_argument", "unclosed_fence"),
        )
        selected = await ask(endpoints, i, True, stream, show)
        if case.ambiguous:
            # Never authorize the apparent call in an open quotation. No text
            # from the private channel may become visible at cutoff or finish.
            assert selected == {
                "content": case.content if stream else "",
                "reasoning": "",
                "calls": [],
                "finish": [],
                "error": ["invalid_tool_output"],
            }
            continue
        expected = {
            "content": case.content,
            "reasoning": case.reasoning if show else "",
            "calls": (
                [("echo", {"value": case.value})] if case.value is not None else []
            ),
            "finish": [
                (
                    "length"
                    if case.cutoff
                    else "tool_calls" if case.value is not None else "stop"
                )
            ],
            "error": [],
        }
        assert ordinary == expected
        assert selected == expected


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "sse"])
@pytest.mark.parametrize("case", DOC_CASES, ids=lambda c: c.name)
async def test_documentation_answer_with_unresolved_private_fence(
    endpoints, case, stream
):
    i = SCRIPTS.index(case)
    # The ordinary parser is a comparison, not authority to move bytes into a
    # public channel on the constrained path. Neither arm needs a tool here.
    ordinary = await ask(endpoints, i, False, stream, False)
    selected = await ask(endpoints, i, True, stream, False)
    assert not ordinary["calls"] and not ordinary["reasoning"]
    assert selected == {
        "content": case.content if stream else "",
        "reasoning": "",
        "calls": [],
        "finish": [],
        "error": ["invalid_tool_output"],
    }


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "sse"])
async def test_earlier_stop_and_length_precede_unresolved_terminal(endpoints, stream):
    i = SCRIPTS.index(DOC_CASES[1])  # an authenticated commentary message came first
    stopped = await ask(endpoints, i, True, stream, False, stop=" the guide")
    assert stopped == {
        "content": "Preparing",
        "reasoning": "",
        "calls": [],
        "finish": ["stop"],
        "error": [],
    }
    limited = await ask(endpoints, i, True, stream, False, cutoff=True)
    assert limited == {
        "content": DOC_PREFIX,
        "reasoning": "",
        "calls": [],
        "finish": ["length"],
        "error": [],
    }


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "sse"])
@pytest.mark.parametrize("case", PROSE_CASES, ids=lambda c: c.name)
async def test_prose_fragment_then_real_user(endpoints, case, stream):
    i = SCRIPTS.index(case)
    comparisons = []
    for visibility in (None, False) if case.reasoning else (None,):
        expected = {
            "content": case.content,
            "reasoning": case.reasoning if visibility is not False else "",
            "calls": [],
            "finish": ["stop"],
            "error": [],
        }
        # Both arms use the same declared tool, seed, prompt and generated IDs.
        for enabled in (False, True):
            actual = await ask(endpoints, i, enabled, stream, visibility)
            comparisons.append((enabled, visibility, actual, expected))
    for enabled, visibility, actual, expected in comparisons:
        assert actual == expected, (enabled, visibility)


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "sse"])
async def test_marked_terminal_without_visible_result(stock_template, stream):
    """Consumer-only test: a scripted peer already marked the terminal ambiguous."""
    from executorch.examples.llm_server.python.tests.test_multiplexed_worker_client import (
        _fake_client,
    )

    async with _fake_client(model_extension=GlimmerWireExtension(True, True)) as (
        worker,
        pipe,
    ):
        app = serving_app(SessionRuntime(worker), stock_template, True)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url=ASGI_URL
        ) as client:
            req = {
                "model": "test-model",
                "messages": [{"role": "user", "content": "Check my example."}],
                "tools": [TOOL],
                "tool_choice": "auto",
                "include_reasoning": False,
                "stream": stream,
            }
            waiting = asyncio.create_task(client.post("/v1/chat/completions", json=req))
            wire = await asyncio.wait_for(pipe.stdin.frames.get(), 5)
            assert wire["op"] == "generate" and "atem_grammar" in wire
            rid = wire["request_id"]
            prefix = header("self")
            note = "An editing note."

            def encode(text):
                return stock_template._hf.encode(text, add_special_tokens=False)

            head = encode(prefix)
            ids = head + encode(note)
            pipe.send(
                rid,
                token=prefix + note,
                atem_stream={
                    "seq": 0,
                    "parts": [
                        ["hidden", len(prefix.encode())],
                        ["self", len(note.encode())],
                    ],
                },
            )
            pipe.send(
                rid,
                done=True,
                finish_reason="stop",
                completion_tokens=len(ids),
                generated_token_ids=ids,
                atem_channel_headers=[[len(head) - 1, "self"]],
                atem_body_spans=[],
                atem_stream_frames=1,
                atem_unresolved_self_transition=True,
            )
            response = await asyncio.wait_for(waiting, 5)
        assert response.status_code == (200 if stream else 502)
        if stream:
            events = [
                line[6:]
                for line in response.text.splitlines()
                if line.startswith("data: ")
            ]
            assert events[-1:] == ["[DONE]"]
            objects = [json.loads(e) for e in events[:-1]]
        else:
            objects = [response.json()]
        assert [o["error"]["code"] for o in objects if "error" in o] == [
            "invalid_tool_output"
        ]
        assert note not in response.text and not any(
            c.get("delta", {}).get("tool_calls") or c.get("finish_reason")
            for o in objects
            for c in o.get("choices", [])
        )


@pytest.mark.anyio
async def test_normal_followup_and_independent_generation(endpoints):
    first = next(c for c in CASES if c.name == "interior_scalar")
    index = len(CASES) - 1
    r = await ask(endpoints, CASES.index(first), True, False, False, slot="chat")
    assert r["content"] == first.content and not r["error"]
    history = [
        {"role": "user", "content": "Please format this example."},
        {"role": "assistant", "content": first.content},
        {"role": "user", "content": "And one more?"},
    ]
    named, anonymous = await asyncio.gather(
        ask(endpoints, index, True, True, False, history, "chat"),
        ask(endpoints, index, False, False, False, slot=""),
    )
    assert (
        named
        == anonymous
        == {
            "content": CASES[index].content,
            "reasoning": "",
            "calls": [],
            "finish": ["stop"],
            "error": [],
        }
    )


def _emoji_start(ids):
    start = next(i for i in range(len(ids)) if tuple(ids[i : i + len(MOON)]) == MOON)
    return start


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "sse"])
@pytest.mark.parametrize("byte_count", range(5), ids=lambda n: f"{n}_emoji_bytes")
async def test_actual_budget_inside_tool_argument(endpoints, stream, byte_count):
    index = SCRIPTS.index(ARG_EMOJI)
    ids = endpoints[1][index]
    # Script is *not* shortened: only the public max_tokens budget changes.
    budget = _emoji_start(ids) + byte_count
    assert budget < len(ids) - 1
    r = await ask(endpoints, index, True, stream, False, max_tokens=budget)
    assert r == {
        "content": ARG_NOTE,
        "reasoning": "",
        "calls": [],
        "finish": ["length"],
        "error": [],
    }


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "sse"])
async def test_stock_bpe_cutoff_inside_tool_argument(endpoints, stock_template, stream):
    # The stock tokenizer has just one interior cut here: 85275 encodes the
    # leading space and the first three emoji bytes; 245 supplies the last.
    index = SCRIPTS.index(ARG_NATURAL)
    ids = endpoints[1][index]
    start = ids.index(85275)
    assert ids[start : start + 2] == [85275, 245]
    assert stock_template._hf.decode(ids[start : start + 2]) == " 🌗"
    assert stock_template._hf.decode(ids[start : start + 1]) == " \ufffd"
    expected = {
        "content": ARG_NOTE,
        "reasoning": "",
        "calls": [],
        "finish": ["length"],
        "error": [],
    }
    ordinary = await ask(endpoints, index, False, stream, False, max_tokens=start + 1)
    selected = await ask(endpoints, index, True, stream, False, max_tokens=start + 1)
    assert ordinary == expected
    assert selected == expected


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "sse"])
@pytest.mark.parametrize("case", [ARG_EMOJI, ARG_REPLACEMENT], ids=lambda c: c.name)
async def test_valid_unicode_argument_roundtrip(endpoints, stream, case):
    index = SCRIPTS.index(case)
    expected_calls = [("echo", {"value": FIRST_VALUE})] if case is ARG_EMOJI else []
    text = "🌗" if case is ARG_EMOJI else "\ufffd"
    expected_calls.append(("echo", {"value": f"README: {text} bullet."}))
    expected = {
        "content": ARG_NOTE,
        "reasoning": "",
        "calls": expected_calls,
        "finish": ["tool_calls"],
        "error": [],
    }
    for enabled in (False, True):
        assert await ask(endpoints, index, enabled, stream, False) == expected


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "sse"])
@pytest.mark.parametrize(
    "disposition", ["closed", "before_cutoff", "invalid_lead_at_cutoff"]
)
async def test_malformed_tool_argument_is_an_output_error(
    endpoints, stream, disposition
):
    index = SCRIPTS.index(
        ARG_BAD_LEAD if disposition == "invalid_lead_at_cutoff" else ARG_INTERIOR
    )
    ids = endpoints[1][index]
    if disposition == "before_cutoff":
        budget = _emoji_start(ids) + 1
    elif disposition == "invalid_lead_at_cutoff":
        budget = ids.index(12) + 1
    else:
        budget = None
    r = await ask(endpoints, index, True, stream, False, max_tokens=budget)
    assert r == {
        "content": ARG_NOTE if stream else "",
        "reasoning": "",
        "calls": [],
        "finish": [],
        "error": ["invalid_tool_output"],
    }


@pytest.mark.anyio
@pytest.mark.parametrize("malformed", [False, True], ids=["cutoff", "malformed"])
async def test_damaged_tool_argument_not_spliced_into_followup(
    endpoints, monkeypatch, malformed
):
    from executorch.examples.llm_server.python.multiplexed_worker_client import (
        MultiplexedWorkerClient,
    )

    slot = "readme-malformed" if malformed else "readme-cutoff"
    i = SCRIPTS.index(ARG_INTERIOR if malformed else ARG_EMOJI)
    budget = None if malformed else _emoji_start(endpoints[1][i]) + 2
    first = await ask(endpoints, i, True, False, False, slot=slot, max_tokens=budget)
    history = [{"role": "user", "content": "Please format this example."}]
    if malformed:
        assert first == {
            "content": "",
            "reasoning": "",
            "calls": [],
            "finish": [],
            "error": ["invalid_tool_output"],
        }
    else:
        assert first == {
            "content": ARG_NOTE,
            "reasoning": "",
            "calls": [],
            "finish": ["length"],
            "error": [],
        }
        history.append({"role": "assistant", "content": ARG_NOTE})
    history.append({"role": "user", "content": "Leave the bullet for now. Continue."})
    # Observe the actual encoded request on this named session: the hidden,
    # discarded argument must not be replayed as a pretokenized assistant span.
    original = MultiplexedWorkerClient._encode_request
    replayed = []

    def record(request, *args, **kw):
        if request.get("op") == "generate" and request.get("session_id") == slot:
            replayed.append(
                [
                    seg["ids"]
                    for seg in request.get("prompt_segments", [])
                    if "ids" in seg
                ]
            )
        return original(request, *args, **kw)

    monkeypatch.setattr(
        MultiplexedWorkerClient, "_encode_request", staticmethod(record)
    )
    result = await ask(
        endpoints, CASES.index(CASES[-1]), True, True, False, history, slot
    )
    assert result == {
        "content": CASES[-1].content,
        "reasoning": "",
        "calls": [],
        "finish": ["stop"],
        "error": [],
    }
    assert replayed == [[]]


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "sse"])
@pytest.mark.parametrize("case", RECIPE_STOP_CASES, ids=lambda c: c.name)
async def test_recipe_stop_scope(endpoints, stream, case):
    i = SCRIPTS.index(case)
    ordinary = await ask(endpoints, i, False, stream, False, stop=RECIPE_STOP)
    selected = await ask(endpoints, i, True, stream, False, stop=RECIPE_STOP)
    if case.name == "stop_in_argument":
        assert ordinary == {
            "content": "",
            "reasoning": "",
            "calls": [],
            "finish": ["stop"],
            "error": [],
        }
        assert selected == {
            "content": "",
            "reasoning": "",
            "calls": [("echo", {"value": RECIPE_VALUE})],
            "finish": ["tool_calls"],
            "error": [],
        }
    else:
        assert (
            ordinary
            == selected
            == {
                "content": RECIPE_NOTE,
                "reasoning": "",
                "calls": [],
                "finish": ["stop"],
                "error": [],
            }
        )


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "sse"])
@pytest.mark.parametrize("case", RECIPE_FENCE_CASES, ids=lambda c: c.name)
async def test_recipe_markdown_fence(endpoints, stream, case):
    i = SCRIPTS.index(case)
    ordinary = await ask(endpoints, i, False, stream, False)
    selected = await ask(endpoints, i, True, stream, False)
    if case.name.startswith("midline"):
        assert ordinary == {
            "content": "",
            "reasoning": "",
            "calls": [],
            "finish": ["stop"],
            "error": [],
        }
        assert selected == {
            "content": "",
            "reasoning": "",
            "calls": [],
            "finish": [],
            "error": ["invalid_tool_output"],
        }
    else:
        assert (
            ordinary
            == selected
            == {
                "content": "Add water.",
                "reasoning": "",
                "calls": [],
                "finish": ["stop"],
                "error": [],
            }
        )


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "sse"])
@pytest.mark.parametrize("case", RECIPE_CALLS, ids=lambda c: c.name)
async def test_recipe_verified_calls_remain_available(endpoints, stream, case):
    i = SCRIPTS.index(case)
    values = ["Flour", "Water"] if case.name == "two_independent_calls" else ["Water"]
    for enabled in (False, True):
        r = await ask(endpoints, i, enabled, stream, False)
        assert r == {
            "content": "",
            "reasoning": "",
            "calls": [("echo", {"value": v}) for v in values],
            "finish": ["tool_calls"],
            "error": [],
        }


@pytest.fixture(scope="module")
async def clean_recipe_frames(endpoints):
    from executorch.examples.llm_server.python.multiplexed_worker_client import (
        MultiplexedWorkerClient,
    )

    # Capture the real annotated bytes, offsets and two complete spans. The
    # later consumer tests vary the terminal verdict only, never the token IDs.
    frames = []
    dispatch = MultiplexedWorkerClient._dispatch

    def observe(client, msg, kind):
        if kind in ("token", "done"):
            frames.append({k: v for k, v in msg.items() if k != "request_id"})
        return dispatch(client, msg, kind)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(MultiplexedWorkerClient, "_dispatch", observe)
        r = await ask(endpoints, SCRIPTS.index(RECIPE_RECEIPT), True, False, False)
    assert r == {
        "content": EARLY_REMARK + "\n\n" + LATE_REMARK,
        "reasoning": "",
        "calls": [("echo", {"value": "Flour"}), ("echo", {"value": "Water"})],
        "finish": ["tool_calls"],
        "error": [],
    }
    done = frames[-1]
    assert (
        done["done"]
        and len(done["atem_body_spans"]) == 2
        and "atem_unresolved_self_transition" not in done
    )
    assert [name for _, name in done["atem_channel_headers"]] == [
        "echo",
        "commentary",
        "self",
        "echo",
        "commentary",
    ]
    return frames


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "sse"])
@pytest.mark.parametrize(
    "boundary", ["natural", "earlier_stop", "later_stop", "length"]
)
async def test_already_marked_recipe_terminal(
    clean_recipe_frames, stock_template, stream, boundary
):
    """Consumer only: a trusted native producer already marked this call set incomplete."""
    from executorch.examples.llm_server.python.tests.test_multiplexed_worker_client import (
        _fake_client,
    )

    async with _fake_client(
        model_extension=GlimmerWireExtension(True, True),
        max_named_sessions=2,
        mailbox_capacity=512,
    ) as (worker, pipe):
        app = serving_app(SessionRuntime(worker), stock_template, True)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url=ASGI_URL
        ) as http:
            req = {
                "model": "test-model",
                "messages": [{"role": "user", "content": "Describe the recipe."}],
                "tools": [TOOL],
                "tool_choice": "auto",
                "include_reasoning": False,
                "stream": stream,
                "session_id": "marked",
            }
            if boundary == "earlier_stop":
                req["stop"] = " Early boundary"
            if boundary == "later_stop":
                req["stop"] = " Late boundary"
            pending = asyncio.create_task(http.post("/v1/chat/completions", json=req))
            request = await asyncio.wait_for(pipe.stdin.frames.get(), 5)
            assert request["op"] == "generate" and "atem_grammar" in request
            rid = request["request_id"]
            for frame in clean_recipe_frames[:-1]:
                pipe.send(rid, **frame)
            done = dict(
                clean_recipe_frames[-1],
                atem_unresolved_self_transition={"tool_set_from_self": 2},
            )
            if boundary == "length":
                done["finish_reason"] = "length"
            pipe.send(rid, **done)
            response = await asyncio.wait_for(pending, 5)
        r = public_fields(response, stream)
        assert r["reasoning"] == "" and not any(
            turn.get("ids") is not None
            for turn in app.state.serving._transcript._turns.get("marked", {}).values()
        )
        if boundary == "earlier_stop":
            # Only the committed call and public text before the stop are observable.
            assert r == {
                "content": "Measure flour.",
                "reasoning": "",
                "calls": [("echo", {"value": "Flour"})],
                "finish": ["tool_calls"],
                "error": [],
            }
        elif boundary == "length":
            assert r == {
                "content": EARLY_REMARK + "\n\n" + LATE_REMARK,
                "reasoning": "",
                "calls": [],
                "finish": ["length"],
                "error": [],
            }
        else:
            prefix = (
                EARLY_REMARK
                + "\n\n"
                + ("Mix gently." if boundary == "later_stop" else LATE_REMARK)
            )
            assert r == {
                "content": prefix if stream else "",
                "reasoning": "",
                "calls": [],
                "finish": [],
                "error": ["invalid_tool_output"],
            }


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "sse"])
@pytest.mark.parametrize("case", DISPLAY_CASES, ids=lambda c: c.name)
async def test_display_marker_identity(endpoints, case, stream):
    i = SCRIPTS.index(case)
    ids = endpoints[1][i]
    if case.name == "extra_message_after_header":
        assert ids.count(MSG_ID) == 2
    if case.name == "ordinary_spelling":
        assert ids.count(MSG_ID) == 1  # only the header
    ordinary = await ask(endpoints, i, False, stream, False)
    selected = await ask(endpoints, i, True, stream, False)
    calls = [("echo", {"value": case.value})] if case.value is not None else []
    expected = {
        "content": case.content,
        "reasoning": "",
        "calls": calls,
        "finish": ["tool_calls" if calls else "stop"],
        "error": [],
    }
    # The old decoded-string parser cannot distinguish a byte-spelled marker.
    ordinary_content = (
        "Label:  shown." if case.name == "ordinary_spelling" else case.content
    )
    assert ordinary == dict(expected, content=ordinary_content)
    assert selected == expected


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "sse"])
async def test_display_filter_does_not_change_private_reasoning(endpoints, stream):
    i = SCRIPTS.index(SELF_MARKER)
    for show in (True, False):
        r = await ask(endpoints, i, True, stream, show)
        assert r == {
            "content": SELF_MARKER.content,
            "reasoning": SELF_MARKER.reasoning if show else "",
            "calls": [],
            "finish": ["stop"],
            "error": [],
        }


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "sse"])
async def test_stop_across_omitted_display_marker(endpoints, stream):
    i = SCRIPTS.index(CLEAN_STOP)
    ordinary = await ask(endpoints, i, False, stream, False, stop="ENDPOINT")
    assert ordinary == {
        "content": "Before. ENDPOINT after.",
        "reasoning": "",
        "calls": [],
        "finish": ["stop"],
        "error": [],
    }
    selected = await ask(endpoints, i, True, stream, False, stop="ENDPOINT")
    assert selected == {
        "content": "Before.",
        "reasoning": "",
        "calls": [],
        "finish": ["stop"],
        "error": [],
    }


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "sse"])
async def test_display_marker_does_not_change_two_verified_calls(endpoints, stream):
    i = SCRIPTS.index(TOOLS_AROUND_CLEAN)
    expected = {
        "content": "Next step.",
        "reasoning": "",
        "calls": [("echo", {"value": "Flour"}), ("echo", {"value": "Water"})],
        "finish": ["tool_calls"],
        "error": [],
    }
    for enabled in (False, True):
        assert await ask(endpoints, i, enabled, stream, False) == expected


@pytest.mark.anyio
async def test_cleaned_display_does_not_replay_omitted_control(endpoints, monkeypatch):
    from executorch.examples.llm_server.python.multiplexed_worker_client import (
        MultiplexedWorkerClient,
    )

    i = SCRIPTS.index(DISPLAY_CASES[0])
    slot = "display-followup"
    first = await ask(endpoints, i, True, False, False, slot=slot)
    assert first == {
        "content": "Hello!",
        "reasoning": "",
        "calls": [],
        "finish": ["stop"],
        "error": [],
    }
    original = MultiplexedWorkerClient._encode_request
    segments = []

    def observe(req, *args, **kwargs):
        if req.get("op") == "generate" and req.get("session_id") == slot:
            segments.append(
                [s["ids"] for s in req.get("prompt_segments", []) if "ids" in s]
            )
        return original(req, *args, **kwargs)

    monkeypatch.setattr(
        MultiplexedWorkerClient, "_encode_request", staticmethod(observe)
    )
    history = [
        {"role": "user", "content": "Please format this example."},
        {"role": "assistant", "content": first["content"]},
        {"role": "user", "content": "And the next step?"},
    ]
    follow = await ask(
        endpoints, CASES.index(CASES[-1]), True, True, False, history, slot
    )
    assert follow == {
        "content": CASES[-1].content,
        "reasoning": "",
        "calls": [],
        "finish": ["stop"],
        "error": [],
    }
    assert segments == [[]]


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "sse"])
@pytest.mark.parametrize("case", MARKER_FENCE_CASES, ids=lambda c: c.name)
async def test_marker_before_fence_preserves_later_recipe_call(endpoints, case, stream):
    i = SCRIPTS.index(case)
    results = []
    for show in (False, True) if case.reasoning else (False,):
        for enabled in (False, True):
            response = await ask(endpoints, i, enabled, stream, show)
            # The selective public display filter never edits private prose.
            reason = (
                (MESSAGE_CONTROL if enabled else "") + case.reasoning if show else ""
            )
            results.append((response, reason))
    for response, reason in results:
        assert response == {
            "content": case.content,
            "reasoning": reason,
            "calls": [("echo", {"value": FENCE_VALUE})],
            "finish": ["tool_calls"],
            "error": [],
        }


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "sse"])
@pytest.mark.parametrize("case", MARKER_FENCE_CONTROLS, ids=lambda c: c.name)
async def test_marker_fence_literal_and_indentation_controls(endpoints, case, stream):
    i = SCRIPTS.index(case)
    ordinary = await ask(endpoints, i, False, stream, False)
    selected = await ask(endpoints, i, True, stream, False)
    expected = {
        "content": case.content,
        "reasoning": "",
        "calls": [("echo", {"value": case.value})] if case.value else [],
        "finish": ["tool_calls" if case.value else "stop"],
        "error": [],
    }
    # The ordinary parser only has decoded text. It cannot distinguish a
    # byte-spelled marker, so it sees a fence and preserves the START inside.
    ordinary_content = (
        "```text\nOne " + START_CONTROL + "cup.\n```"
        if case.name == "literal_spelling_before_fence"
        else case.content
    )
    assert ordinary == dict(expected, content=ordinary_content)
    assert selected == expected


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "sse"])
async def test_visible_fenced_stop_precedes_recipe_call(endpoints, stream):
    i = SCRIPTS.index(MARKER_FENCE_CASES[0])
    expected = {
        "content": "```text",
        "reasoning": "",
        "calls": [],
        "finish": ["stop"],
        "error": [],
    }
    for enabled in (False, True):
        assert (
            await ask(endpoints, i, enabled, stream, False, stop=FENCE_NOTE) == expected
        )


@pytest.mark.anyio
async def test_complete_long_html_argument_at_http_boundary(endpoints):
    # One positive request with the constraint active; equality includes the
    # last station, all closing tags and the trailing newline.
    r = await ask(endpoints, len(SCRIPTS) - 1, True, False, False)
    assert r == {
        "content": "",
        "reasoning": "",
        "calls": [("echo", {"value": CATALOG})],
        "finish": ["tool_calls"],
        "error": [],
    }
