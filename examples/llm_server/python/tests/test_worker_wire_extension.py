# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A non-model-specific example of the optional generate extension seam."""

import asyncio
from types import SimpleNamespace

import pytest

from executorch.examples.llm_server.python.session_runtime import (
    GenerationOptions,
    GenStats,
    PromptInput,
    SessionRuntime,
)
from executorch.examples.llm_server.python.tests.test_multiplexed_worker_client import (
    _fake_client,
)
from executorch.examples.llm_server.python.worker_client import WorkerError


class WordCount:
    request_field = "count_words"
    text_fields = frozenset()
    terminal_fields = frozenset({"words"})
    error_code = "invalid_word_count"

    def bind(self, value, *, ignore_eos, max_frame_bytes):
        if value != "yes":
            raise WorkerError("unsupported word counter option")
        return self  # stateless, no concurrent mutable reader state

    def text(self, raw, frame):
        return raw

    def finish(self, frame):
        count = frame.get("words")
        if type(count) is not int or count < 0:
            raise WorkerError("invalid count")
        return count


def test_optional_counter_extension_and_ordinary_generation_share_transport():
    async def scenario():
        async with _fake_client(model_extension=WordCount(), max_named_sessions=2) as (
            client,
            proc,
        ):
            runtime = SessionRuntime(client)

            async def generate(key, value):
                stats = GenStats()
                opts = GenerationOptions(max_new_tokens=2, model_request=value)
                async with runtime.generate_stream(
                    key, PromptInput(text="hi"), opts, stats
                ) as g:
                    return [s async for s in g], stats.model_result

            a = asyncio.create_task(generate("extended", "yes"))
            b = asyncio.create_task(generate("normal", None))
            r, s = [await proc.stdin.frames.get() for _ in range(2)]
            assert r["count_words"] == "yes" and "count_words" not in s
            proc.send(s["request_id"], token="ok")
            proc.send(r["request_id"], token="one two")
            proc.send(r["request_id"], done=True, words=2)
            proc.send(s["request_id"], done=True)
            assert await a == (["one two"], 2) and await b == (["ok"], None)

    asyncio.run(scenario())


def test_unconfigured_or_colliding_extension_cannot_write_a_request():
    async def scenario():
        async with _fake_client() as (client, proc):
            with pytest.raises(WorkerError, match="does not support"):
                client.generate("hi", SimpleNamespace(model_request="yes"))
            assert not proc.stdin.written
        for field in ("request_id", "prompt", "session_id", "max_new_tokens", "stop"):
            bad = WordCount()
            bad.request_field = field
            with pytest.raises(ValueError, match="conflicting"):
                async with _fake_client(model_extension=bad):
                    pass

    asyncio.run(scenario())


def test_invalid_base_statistics_stay_fatal_on_extended_terminal():
    async def scenario():
        async with _fake_client(model_extension=WordCount()) as (client, proc):
            extended = client.generate("one", SimpleNamespace(model_request="yes"))
            peer = client.generate("two", SimpleNamespace())
            await proc.stdin.frames.get()
            await proc.stdin.frames.get()
            proc.send(
                extended.request_id,
                done=True,
                cancelled=True,
                finish_reason="length",
                completion_tokens=-1,
                words=1,
            )
            for generation in (extended, peer):
                with pytest.raises(WorkerError, match="invalid worker statistic"):
                    await generation.wait()
            assert client.failed

    asyncio.run(scenario())
