# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
from types import SimpleNamespace

import pytest
from executorch.examples.llm_server.python.session_runtime import (
    GenerationOptions,
    PromptInput,
    SessionRuntime,
)
from executorch.examples.llm_server.python.tests.test_concurrent_serving import (
    _call,
    _NativeWorker,
)
from executorch.examples.llm_server.python.tests.test_multiplexed_worker_client import (
    _fake_client,
    _run,
)
from executorch.examples.llm_server.python.worker_client import WorkerError
from executorch.examples.models.muse_glimmer.serving.worker_extension import (
    GlimmerWireExtension,
)


@pytest.mark.parametrize(
    "ready,selective,live",
    [
        ({}, False, False),
        ({"supports_atem_grammar": True}, False, False),
        (
            {"supports_atem_grammar": True, "supports_atem_selective_v1": True},
            False,
            False,
        ),
        (
            {
                "supports_atem_grammar": True,
                "supports_atem_selective_v1": True,
                "supports_atem_atomic_tool_sets": True,
                "supports_atem_stream_v1": "true",
            },
            True,
            False,
        ),
        (
            {
                "supports_atem_grammar": True,
                "supports_atem_selective_v1": True,
                "supports_atem_atomic_tool_sets": True,
                "supports_atem_stream_v1": True,
            },
            True,
            True,
        ),
    ],
)
def test_glimmer_capabilities(ready, selective, live):
    negotiated = GlimmerWireExtension.from_ready(ready)
    assert (negotiated.selective, negotiated.live) == (selective, live)


def test_atem_grammar_is_opt_in_and_fails_before_writing():
    async def scenario():
        spec = '{"type":"atem_selective_v1","names":["read"],"preamble":""}'
        async with _fake_client() as (client, proc):
            with pytest.raises(WorkerError, match="does not support"):
                client.generate("p", SimpleNamespace(model_request=spec))
            assert not proc.stdin.written
        async with _fake_client(model_extension=GlimmerWireExtension(True, False)) as (
            client,
            proc,
        ):
            for invalid in ("", {}, "é" * 32769):
                with pytest.raises(
                    WorkerError, match="invalid .*request|invalid atem_grammar"
                ):
                    client.generate("p", SimpleNamespace(model_request=invalid))
            with pytest.raises(WorkerError, match="requires EOS"):
                client.generate(
                    "p", SimpleNamespace(model_request=spec, ignore_eos=True)
                )
            assert not proc.stdin.written
            for grammar in (spec, None):
                stream = client.generate("p", SimpleNamespace(model_request=grammar))
                request = await proc.stdin.frames.get()
                if grammar is None:
                    assert "atem_grammar" not in request
                else:
                    assert request["atem_grammar"] == spec
                proc.send(stream.request_id, done=True)
                assert [token async for token in stream] == []

    _run(scenario())


def test_runtime_forwards_trusted_grammar_only_to_capable_worker():
    async def scenario():
        for supported in (False, True):
            worker = _NativeWorker(
                model_extension=GlimmerWireExtension(supported, False)
            )
            runtime = SessionRuntime(worker)
            try:
                assert runtime.model_extension.selective is supported
                generation = runtime.generate_stream(
                    None,
                    PromptInput(text="hello"),
                    GenerationOptions(max_new_tokens=1, model_request="fixture"),
                )
                if not supported:
                    with pytest.raises(WorkerError, match="does not support"):
                        await generation.wait_ready()
                    assert worker.calls.empty()
                    continue
                await generation.wait_ready()
                call = await _call(worker)
                assert call[2].atem_grammar == "fixture"
                worker.finish(call[1])
                assert [token async for token in generation] == ["reply"]
            finally:
                await runtime.aclose_worker()

    asyncio.run(scenario())


@pytest.mark.parametrize("bad", [False, 1, "true", None])
def test_unresolved_self_diagnostic_is_a_positive_terminal_flag(bad):
    reader = GlimmerWireExtension(True, False).bind(
        "fixture", ignore_eos=False, max_frame_bytes=1024
    )
    assert not reader.finish({}).unresolved_self_transition
    assert reader.finish(
        {"atem_unresolved_self_transition": True}
    ).unresolved_self_transition
    with pytest.raises(WorkerError, match="transition diagnostic"):
        reader.finish({"atem_unresolved_self_transition": bad})


@pytest.mark.parametrize("origin", [0, 2])
def test_tool_set_diagnostic_identifies_the_originating_self_channel(origin):
    reader = GlimmerWireExtension(True, True).bind(
        "fixture", ignore_eos=False, max_frame_bytes=1024
    )
    result = reader.finish(
        {
            "atem_stream_frames": 0,
            "atem_unresolved_self_transition": {"tool_set_from_self": origin},
        }
    )
    assert result.unresolved_self_transition and result.tool_set_from_self == origin


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"tool_set_from_self": -1},
        {"tool_set_from_self": True},
        {"tool_set_from_self": 0, "extra": 1},
    ],
)
def test_tool_set_diagnostic_requires_exact_shape(bad):
    reader = GlimmerWireExtension(True, False).bind(
        "fixture", ignore_eos=False, max_frame_bytes=1024
    )
    with pytest.raises(WorkerError, match="transition diagnostic"):
        reader.finish({"atem_unresolved_self_transition": bad})
