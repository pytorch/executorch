# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from executorch.examples.llm_server.python.server import build_app
from executorch.examples.llm_server.python.session_runtime import SessionRuntime
from executorch.examples.llm_server.python.tests.test_multiplexed_worker_client import (
    _fake_client,
)
from executorch.examples.llm_server.python.worker_client import WorkerError
from executorch.examples.models.muse_glimmer.serving.atem_stream import AtemLiveReceipt
from executorch.examples.models.muse_glimmer.serving.framing import (
    ASSISTANT_HEADER,
    EOM,
    MESSAGE_CONTROL,
)
from executorch.examples.models.muse_glimmer.serving.selective_stream import (
    LiveProjection,
)
from executorch.examples.models.muse_glimmer.serving.serve import MuseGlimmerServingChat
from executorch.examples.models.muse_glimmer.serving.tool_parsers.atem import (
    AtemToolCallDetector,
)
from executorch.examples.models.muse_glimmer.serving.worker_extension import (
    AtemResult,
    GlimmerWireExtension,
)
from executorch.examples.models.muse_glimmer.tests import test_selective_atem
from executorch.examples.models.muse_glimmer.tests.test_migration_contracts import (
    request,
    response_message,
)

tmpl = test_selective_atem.tmpl

ASGI_URL = "http://test"  # @lint-ignore: in-process ASGI test URL


def spec(seq, *parts):
    return {"seq": seq, "parts": [[role, len(s.encode())] for role, s in parts]}


@pytest.mark.parametrize(
    "raw,bad",
    [
        ("x", None),
        ("x", {"seq": True, "parts": [["user", 1]]}),
        ("x", {"seq": 1, "parts": [["user", 1]]}),
        ("x", {"seq": 0, "parts": [["self", False]]}),
        ("x", {"seq": 0, "parts": [["name", 1]]}),
        ("x", {"seq": 0, "parts": [["user", 2]]}),
        ("x", {"seq": 0, "parts": []}),
        ("雪", {"seq": 0, "parts": [["hidden", 1], ["user", 2]]}),
        ("yz", {"seq": 0, "parts": [["user", 1], ["self", 1]]}),
    ],
)
def test_bad_wire_evidence(raw, bad):
    with pytest.raises(WorkerError):
        AtemLiveReceipt().accept(raw, bad)


def test_cross_frame_sequence_and_scope():
    async def run():
        async with _fake_client(model_extension=GlimmerWireExtension(True, True)) as (
            client,
            proc,
        ):
            s = client.generate("p", SimpleNamespace(model_request="{}"))
            t = client.generate("p", SimpleNamespace(model_request="{}"))
            await proc.stdin.frames.get()
            await proc.stdin.frames.get()
            for op, role in [(s, "self"), (t, "user")]:
                proc.send(op.request_id, token="雪", atem_stream=spec(0, (role, "雪")))
            assert (await anext(s)).runs == (("self", 1),)
            assert (await anext(t)).runs == (("user", 1),)
            proc.send(s.request_id, done=True, atem_stream_frames=1)
            assert (await s.wait()).model_result.stream_ranges == [(0, 1, "self")]
            proc.send(t.request_id, done=True, atem_stream_frames=2)
            with pytest.raises(WorkerError, match="count"):
                await t.wait()

    asyncio.run(run())


def test_selective_cancel_ack_redacts_and_preserves_generation_admission():
    async def run():
        async with _fake_client(model_extension=GlimmerWireExtension(True, True)) as (
            w,
            p,
        ):
            s = w.generate("p", SimpleNamespace(model_request="{}"))
            await p.stdin.frames.get()
            assert s.cancel()
            cancel = await p.stdin.frames.get()
            p.send(
                cancel["request_id"],
                error="PRIVATE_CANARY",
                code="busy",
                admitted=False,
            )
            with pytest.raises(WorkerError) as caught:
                await anext(s)
            assert (
                caught.value.admitted is None
                and caught.value.reason is None
                and "PRIVATE_CANARY" not in str(caught.value)
            )
            p.send(s.request_id, done=True, cancelled=True, finish_reason="stop")
            assert (await s.wait()).cancelled and w.healthy

    asyncio.run(run())


def test_bad_known_generation_is_quarantined_without_poisoning_peer():
    from executorch.examples.llm_server.python.tests.test_multiplexed_worker_client import (
        _real_client,
    )

    # Real subprocess and pipes. Two named sessions interleave; the bad one
    # already had a queued valid chunk before a bad sequence. Its cancel ACK
    # needn't be adjacent to its terminal. The worker and good peer stay live.
    code = """
print(json.dumps({'ready':True,'multiplexed':True,'supports_atem_grammar':True,'supports_atem_selective_v1':True,'supports_atem_atomic_tool_sets':True,'supports_atem_stream_v1':True}),flush=True)
bad,peer=recv(),recv()
assert bad['session_id']=='bad' and peer['session_id']=='good'
send(bad,token='z',atem_stream={'seq':0,'parts':[['self',1]]})
send(bad,token='q',atem_stream={'seq':3,'parts':[['user',1]]})
send(peer,token='ok',atem_stream={'seq':0,'parts':[['user',2]]})
cancel=recv(); assert cancel['op']=='cancel' and cancel['target_request_id']==bad['request_id']
send(bad,token='late')
send(peer,done=True,finish_reason='stop',atem_stream_frames=1)
send(bad,done=True,finish_reason='stop',cancelled=True)
send(cancel,cancelled=True)
after=recv();send(after,token='again');send(after,done=True,finish_reason='stop')
"""

    async def run():
        async with _real_client(
            code, negotiate=True, negotiate_extension=GlimmerWireExtension.from_ready
        ) as client:
            bad, good = (
                client.generate("p", SimpleNamespace(model_request="{}", session_id=n))
                for n in ("bad", "good")
            )
            assert await anext(good) == "ok"
            assert (await good.wait()).model_result.stream_ranges == [(0, 2, "user")]
            for op in (lambda: anext(bad), bad.wait):
                with pytest.raises(WorkerError) as caught:
                    await op()
                assert caught.value.code == "invalid_atem_stream"
            assert client.healthy
            after = client.generate("p", SimpleNamespace(session_id="good"))
            assert [part async for part in after] == ["again"]

    asyncio.run(asyncio.wait_for(run(), 10))


@pytest.mark.parametrize(
    "frame",
    [
        b'{"PRIVATE_CANARY":\n',
        b'["PRIVATE_CANARY"]\n',
        b'{"request_id":"PRIVATE_CANARY","done":true}\n',
        b'{"request_id":1,"token":"PRIVATE_CANARY","done":true}\n',
        b"\xff PRIVATE_CANARY\n",
    ],
)
def test_uncorrelated_wire_error_redacts_peer_content(frame):
    async def run():
        async with _fake_client(model_extension=GlimmerWireExtension(True, True)) as (
            w,
            proc,
        ):
            a = w.generate("a", SimpleNamespace(model_request="{}"))
            b = w.generate("b", SimpleNamespace())
            await proc.stdin.frames.get()
            await proc.stdin.frames.get()
            proc.stdout.feed_data(frame)
            errs = await asyncio.gather(a.wait(), b.wait(), return_exceptions=True)
            assert w.failed and all(
                isinstance(e, WorkerError) and "PRIVATE_CANARY" not in str(e)
                for e in errs
            )

    asyncio.run(run())


def test_untrusted_native_error_and_late_cancel_are_request_scoped():
    async def run():
        async with _fake_client(model_extension=GlimmerWireExtension(True, True)) as (
            w,
            proc,
        ):
            for msg in [
                {
                    "error": "PRIVATE_CANARY",
                    "code": "PRIVATE_CANARY",
                    "reason": "PRIVATE_CANARY",
                },
                {"done": True, "finish_reason": "length", "cancelled": True},
            ]:
                a = w.generate("a", SimpleNamespace(model_request="{}"))
                b = w.generate("b", SimpleNamespace())
                await proc.stdin.frames.get()
                await proc.stdin.frames.get()
                proc.send(a.request_id, **msg)
                proc.send(b.request_id, token="ok")
                proc.send(b.request_id, done=True, finish_reason="stop")
                with pytest.raises(WorkerError) as caught:
                    await a.wait()
                assert (
                    "PRIVATE_CANARY" not in str(caught.value)
                    and caught.value.code != "PRIVATE_CANARY"
                    and caught.value.reason != "PRIVATE_CANARY"
                )
                assert (
                    [text async for text in b] == ["ok"]
                    and proc.stdin.frames.empty()
                    and w.healthy
                )

    asyncio.run(run())


def test_bounded_stop_matcher_deferred_with_no_disclosure():
    from executorch.examples.llm_server.python.stop_matcher import StopMatcher

    p = LiveProjection(["x" * StopMatcher.MAX_NODES], True)
    receipt = AtemLiveReceipt()
    f = receipt.accept("private", spec(0, ("self", "private")))
    assert p.deferred and list(p.feed(f)) == [] and p.seq == 1


@pytest.mark.parametrize(
    "marker", [MESSAGE_CONTROL, ASSISTANT_HEADER.removesuffix("assistant")]
)
def test_display_marker_never_leaks_a_split_prefix(marker):
    for cut in range(len(marker) + 1):
        live = LiveProjection([], True)
        receipt = AtemLiveReceipt()
        fields = []
        for piece in ("Before." + marker[:cut], marker[cut:] + "After."):
            frame = receipt.accept(piece, spec(receipt.frames, ("user", piece)))
            fields.extend(d.content for d in live.feed(frame))
        assert "".join(fields) == "Before."
        assert live.deferred and live.seq == 2


def test_incomplete_public_marker_flushes_at_a_real_channel_boundary():
    live = LiveProjection([], False)
    receipt = AtemLiveReceipt()
    # These pieces spell a marker only if someone joins different bodies.
    pieces = [
        ("user", "A" + MESSAGE_CONTROL[:-1]),
        ("hidden", "boundary"),
        ("commentary", MESSAGE_CONTROL[-1:] + "B"),
    ]
    shown = []
    for role, piece in pieces:
        frame = receipt.accept(piece, spec(receipt.frames, (role, piece)))
        shown.extend(d.content for d in live.feed(frame))
    assert not live.deferred
    assert (
        "".join(shown)
        == "A" + MESSAGE_CONTROL[:-1] + "\n\n" + MESSAGE_CONTROL[-1:] + "B"
    )


@pytest.mark.parametrize(("ending", "expected"), [("d", ""), ("X", "a")])
def test_ambiguous_prefix_waits_for_earliest_visible_stop(ending, expected):
    live = LiveProjection(["abcd", "bc"], True)
    receipt = AtemLiveReceipt()

    def feed(raw):
        frame = receipt.accept(raw, spec(receipt.frames, ("user", raw)))
        return [delta.content for delta in live.feed(frame)]

    assert not feed("abc")
    assert "".join(feed(ending)) == expected and live.stopped


def test_partial_stop_flushes_at_channel_end():
    live = LiveProjection(["STOP"], True)
    receipt = AtemLiveReceipt()
    out = []
    for role, text in [("user", "x ST"), ("hidden", "h"), ("commentary", "OP")]:
        frame = receipt.accept(text, spec(receipt.frames, (role, text)))
        out.extend(d.content for d in live.feed(frame))
    assert "".join(out) == "x ST\n\nOP" and not live.stopped


@pytest.mark.parametrize("split", [1, 5, 1000])
def test_reasoning_is_held_from_a_literal_eom_until_the_next_message(split):
    live = LiveProjection([], True)
    receipt = AtemLiveReceipt()

    def feed(role, text):
        out = []
        for i in range(0, len(text), split):
            piece = text[i : i + split]
            frame = receipt.accept(piece, spec(receipt.frames, (role, piece)))
            out.extend(live.feed(frame))
        return out

    notes = "Notes: 1 <| 2\n```text\n"
    quoted = EOM + ASSISTANT_HEADER + " to=user" + MESSAGE_CONTROL + "Quoted."
    shown = feed("self", notes + quoted)
    assert "".join(d.reasoning_content for d in shown) == notes and live.quoted
    later = feed("hidden", EOM) + feed("user", "Done.")
    assert "".join(d.reasoning_content or "" for d in later) == quoted
    assert "".join(d.content or "" for d in later) == "Done." and not live.quoted


class Turn:
    def __init__(self, template):
        self.t = test_selective_atem.Trace(template)
        self.pieces = []

    def header(self, name):
        head = (
            (EOM + ASSISTANT_HEADER if self.t.ids else "")
            + " to="
            + name
            + MESSAGE_CONTROL
        )
        self.t.header(name)
        self.pieces.append(("hidden", head))

    def part(self, role, text):
        self.t.add(text)
        self.pieces.append((role, text))

    def call(self, name):
        self.header("edit.edit")
        a = len(self.t.ids)
        self.t.body(name)
        self.pieces.append(
            (
                "hidden",
                self.t.hf.decode(
                    self.t.ids[a:],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                ),
            )
        )

    def terminal(self):
        return {
            "done": True,
            "finish_reason": "stop",
            "matched_stop": None,
            "completion_tokens": len(self.t.ids),
            "generated_token_ids": self.t.ids,
            "atem_channel_headers": self.t.headers,
            "atem_body_spans": self.t.spans,
        }


@pytest.mark.parametrize("disconnect", [False, True])
def test_visible_deltas_precede_terminal_and_disconnect_cancels(tmpl, disconnect):
    from executorch.examples.llm_server.python.protocol import ChatCompletionRequest

    async def run():
        async with _fake_client(
            model_extension=GlimmerWireExtension(True, True),
            max_named_sessions=4,
        ) as (worker, proc):
            srv = MuseGlimmerServingChat(
                SessionRuntime(worker),
                tmpl,
                "test-model",
                constrain_atem=True,
                tool_detector_cls=AtemToolCallDetector,
            )
            req = ChatCompletionRequest(
                **dict(
                    request({}, True),
                    session_id="live",
                    include_reasoning=False,
                    atem_grammar="not a server capability",
                    model_request="not accepted from HTTP",
                )
            )
            opening = asyncio.create_task(srv.create(req))
            wire = await proc.stdin.frames.get()
            assert "model_request" not in wire
            assert json.loads(wire["atem_grammar"])["type"] == "atem_selective_v1"
            rid = wire["request_id"]
            u = Turn(tmpl)
            u.header("self")
            u.part("self", "never visible")
            u.header("user")
            u.part("user", "first ")
            u.part("user", "second")
            u.call("only after done")

            def send(seq, parts):
                proc.send(
                    rid,
                    token="".join(x for _, x in parts),
                    atem_stream=spec(seq, *parts),
                )

            send(0, u.pieces[:3])
            stream = await opening
            assert '"role":"assistant"' in await anext(stream)
            one = asyncio.create_task(anext(stream))
            send(1, u.pieces[3:4])
            assert '"content":"first"' in await asyncio.wait_for(one, 2)
            two = asyncio.create_task(anext(stream))
            send(2, u.pieces[4:5])
            assert '"content":" second"' in await asyncio.wait_for(two, 2)
            if disconnect:
                close = asyncio.create_task(stream.aclose())
                cancel = await asyncio.wait_for(proc.stdin.frames.get(), 2)
                assert cancel["op"] == "cancel" and cancel["target_request_id"] == rid
                proc.send(cancel["request_id"], cancelled=True)
                proc.send(rid, done=True, finish_reason="stop", cancelled=True)
                await close
                assert "live" not in srv._transcript._turns
            else:
                pending = asyncio.create_task(anext(stream))
                send(3, u.pieces[5:])
                await asyncio.sleep(0)
                assert (
                    not pending.done()
                )  # neither tool arguments nor headers may stream yet
                proc.send(rid, atem_stream_frames=4, **u.terminal())
                suffix = await pending + "".join([x async for x in stream])
                assert "tool_calls" in suffix and "never visible" not in suffix

    asyncio.run(asyncio.wait_for(run(), 10))


@pytest.mark.parametrize(
    "case", ["missing", "wrongseq", "badcut", "truncated", "unsolicited"]
)
def test_wire_rejects_malformed_live_or_cross_policy(case):
    async def run():
        async with _fake_client(model_extension=GlimmerWireExtension(True, True)) as (
            client,
            proc,
        ):
            s = client.generate(
                "p",
                SimpleNamespace(model_request=None if case == "unsolicited" else "{}"),
            )
            await proc.stdin.frames.get()
            if case == "truncated":
                proc.send(s.request_id, done=True)
            else:
                side = spec(1 if case == "wrongseq" else 0, ("user", "雪"))
                if case == "badcut":
                    side["parts"] = [["user", 1], ["hidden", 2]]
                proc.send(
                    s.request_id,
                    token="雪",
                    **({} if case == "missing" else {"atem_stream": side}),
                )
            with pytest.raises(WorkerError):
                await anext(s)

    asyncio.run(run())


def test_terminal_role_mismatch_fails_closed_for_all_calls(tmpl):
    async def run():
        async with _fake_client(
            model_extension=GlimmerWireExtension(True, True),
            max_named_sessions=4,
        ) as (worker, proc):
            srv = MuseGlimmerServingChat(
                SessionRuntime(worker),
                tmpl,
                "test-model",
                constrain_atem=True,
                tool_detector_cls=AtemToolCallDetector,
            )
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=build_app(srv, "test-model")),
                base_url=ASGI_URL,
            ) as http:
                for stream in (False, True):
                    req = dict(request({}, stream), session_id="mismatch")
                    t = Turn(tmpl)
                    t.header("user")
                    t.part("user", "body")
                    t.call("never emitted")
                    response = asyncio.create_task(
                        http.post("/v1/chat/completions", json=req)
                    )
                    wire = await proc.stdin.frames.get()
                    rid = wire["request_id"]
                    for i, (role, text) in enumerate(t.pieces):
                        proc.send(
                            rid,
                            token=text,
                            atem_stream=spec(
                                i, ("hidden" if role == "user" else role, text)
                            ),
                        )
                    proc.send(rid, atem_stream_frames=len(t.pieces), **t.terminal())
                    body = await response
                    assert (
                        "invalid_tool_output" in body.text
                        and '"function":{"name":"edit"' not in body.text
                        and "never emitted" not in body.text
                    )
                    assert "mismatch" not in srv._transcript._turns

    asyncio.run(asyncio.wait_for(run(), 10))


@pytest.mark.parametrize(
    "endrole,expected", [("user", "text" + EOM), ("hidden", "text")]
)
def test_cutoff_terminal_agrees_on_literal_or_structural_eom(tmpl, endrole, expected):
    from executorch.examples.models.muse_glimmer.serving.selective_atem import (
        native_channels,
    )

    t = Turn(tmpl)
    t.header("user")
    t.part("user", "text")
    t.part(endrole, EOM)
    receipt = AtemLiveReceipt()
    for role, s in t.pieces:
        receipt.accept(s, spec(receipt.frames, (role, s)))
    raw = "".join(s for _, s in t.pieces)
    stats = SimpleNamespace(
        finish_reason="length",
        cancelled=False,
        generated_token_ids=t.t.ids,
        completion_tokens=len(t.t.ids),
        model_result=AtemResult(
            t.t.spans, t.t.headers, receipt.seal(receipt.frames), receipt.frames
        ),
    )
    records, pending = native_channels(tmpl._hf, {"edit.edit"}, "", raw, stats)
    assert records == [("user", expected, False)] and pending is (endrole == "hidden")


def fixture_turn(template):
    u = Turn(template)
    u.header("self")
    u.part("self", "\u2003\t")
    u.part("self", "私密 ")
    u.header("self")
    u.part("self", " two\n")
    u.header("user")
    u.part("user", " \t雪 ")
    u.part("user", " hi <atem:function_calls> ")
    u.call("early")
    u.header("commentary")
    u.part("commentary", "  shown ST")
    u.part("commentary", "OP after ")
    u.header("user")
    u.part("user", " done  ")
    u.call("late")
    return u


@pytest.mark.parametrize("stopped", [False, True])
@pytest.mark.parametrize("reason", [False, True])
def test_worker_pipe_to_http_reconciles_exactly(tmpl, stopped, reason):
    async def run():
        async with _fake_client(
            model_extension=GlimmerWireExtension(True, True),
            max_named_sessions=4,
        ) as (native, proc):
            rt = SessionRuntime(native)
            srv = MuseGlimmerServingChat(
                rt,
                tmpl,
                "test-model",
                constrain_atem=True,
                tool_detector_cls=AtemToolCallDetector,
            )
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=build_app(srv, "test-model")),
                base_url=ASGI_URL,
            ) as http:
                for stream in (False, True):
                    req = request({"properties": {"q": {"type": "string"}}}, stream)
                    req["include_reasoning"] = reason
                    if stopped:
                        req["stop"] = "STOP"
                    t = fixture_turn(tmpl)
                    resp = asyncio.create_task(
                        http.post("/v1/chat/completions", json=req)
                    )
                    wire = await asyncio.wait_for(proc.stdin.frames.get(), 5)
                    assert wire["op"] == "generate" and wire["stop"] == []
                    rid = wire["request_id"]
                    # A wire frame can include several owner-retained pieces and channels.
                    batches = [t.pieces[i : i + 2] for i in range(0, len(t.pieces), 2)]
                    for n, parts in enumerate(batches):
                        proc.send(
                            rid,
                            token="".join(x for _, x in parts),
                            atem_stream=spec(n, *parts),
                        )
                    proc.send(rid, atem_stream_frames=len(batches), **t.terminal())
                    body = await resp
                    assert body.status_code == 200, body.text
                    msg, end = response_message(body, stream)
                    assert end == "tool_calls"
                    assert msg["content"] == "雪  hi <atem:function_calls>\n\nshown" + (
                        "" if stopped else " STOP after\n\ndone"
                    )
                    assert (msg.get("reasoning_content") or "") == (
                        "\u2003\t私密 \n two\n" if reason else ""
                    )
                    assert [
                        json.loads(call["function"]["arguments"])["q"]
                        for call in msg["tool_calls"]
                    ] == (["early"] if stopped else ["early", "late"])
                    if stream:
                        lines = [
                            json.loads(line[6:])
                            for line in body.text.splitlines()
                            if line.startswith("data: {")
                        ]
                        deltas = [
                            r["choices"][0]["delta"] for r in lines if r.get("choices")
                        ]
                        assert sum(bool(d.get("content")) for d in deltas) > 1
                        tool = next(
                            i for i, d in enumerate(deltas) if d.get("tool_calls")
                        )
                        assert all(
                            not d.get("content") and not d.get("reasoning_content")
                            for d in deltas[tool:]
                        )

    asyncio.run(asyncio.wait_for(run(), 15))


@pytest.mark.parametrize("include", [False, True])
@pytest.mark.parametrize("stop", [None, "STOP"])
def test_reply_behind_an_open_quotation_reaches_the_client(tmpl, include, stop):
    notes = "Notes STOP:\n```text\nOutline."

    async def run():
        async with _fake_client(
            model_extension=GlimmerWireExtension(True, True),
            max_named_sessions=4,
        ) as (native, proc):
            srv = MuseGlimmerServingChat(
                SessionRuntime(native),
                tmpl,
                "test-model",
                constrain_atem=True,
                tool_detector_cls=AtemToolCallDetector,
            )
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=build_app(srv, "test-model")),
                base_url=ASGI_URL,
            ) as http:
                for stream in (False, True):
                    t = Turn(tmpl)
                    t.header("commentary")
                    t.part("commentary", "Preparing.")
                    t.header("self")
                    # The worker labels everything in the quotation private.
                    for text in (
                        notes,
                        EOM + ASSISTANT_HEADER,
                        " to=user" + MESSAGE_CONTROL,
                        "Done.",
                        " STOP",
                    ):
                        t.part("self", text)
                    response = asyncio.create_task(
                        http.post(
                            "/v1/chat/completions",
                            json=dict(
                                request({}, stream),
                                include_reasoning=include,
                                stop=stop,
                            ),
                        )
                    )
                    rid = (await proc.stdin.frames.get())["request_id"]
                    for i, part in enumerate(t.pieces):
                        proc.send(rid, token=part[1], atem_stream=spec(i, part))
                    proc.send(
                        rid,
                        atem_stream_frames=len(t.pieces),
                        atem_unresolved_self_transition=True,
                        **t.terminal(),
                    )
                    message, finish = response_message(await response, stream)
                    assert finish == "stop" and not message.get("tool_calls")
                    assert message["content"] == "Preparing.\n\nDone." + (
                        "" if stop else " STOP"
                    )
                    assert (message.get("reasoning_content") or "") == (
                        notes if include else ""
                    )

    asyncio.run(asyncio.wait_for(run(), 15))
