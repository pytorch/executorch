# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Capacity refusals tell clients when to retry."""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from executorch.examples.llm_server.python.errors import SessionCapacity  # noqa: E402

_CHAT = {"model": "test-model", "messages": [{"role": "user", "content": "hi"}]}


@pytest.mark.parametrize("code", ["capacity_exhausted", "session_capacity_exhausted"])
def test_capacity_refusals_carry_retry_after(make_client, monkeypatch, code):
    client, _ = make_client()
    serving = client.app.state.serving

    async def refuse(*args, **kwargs):
        raise SessionCapacity(code)

    monkeypatch.setattr(serving, "create", refuse)
    monkeypatch.setattr(serving, "close_session", refuse)
    monkeypatch.setattr(serving, "reset_session", refuse)

    for response in (
        client.post("/v1/chat/completions", json=_CHAT),
        client.delete("/v1/sessions/s"),
        client.post("/v1/sessions/s/reset"),
    ):
        assert response.status_code == 429
        assert response.headers["retry-after"] == "1"
        assert response.json()["error"]["type"] == "capacity_error"


def test_other_errors_carry_no_retry_after(make_client):
    client, _ = make_client()

    response = client.post(
        "/v1/chat/completions", json=dict(_CHAT, session_id="bad id")
    )

    assert response.status_code == 400
    assert "retry-after" not in response.headers
