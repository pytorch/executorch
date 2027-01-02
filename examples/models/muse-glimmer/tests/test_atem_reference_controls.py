# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native grammar and downstream parser must agree without rewriting raw values."""

import json
import os

import pytest

from executorch.examples.models.muse_glimmer.serving.framing import wire_tool_name
from executorch.examples.models.muse_glimmer.tests import test_atem_tool_parser as ref


@pytest.fixture(scope="module")
def gate(request):
    if "MUSE_GLIMMER_REFERENCE_GATE" not in os.environ:
        pytest.skip("requires native atem_reference_gate binary")
    return request.getfixturevalue("reference_matcher")


def test_token_identity_inside_long_tool_value(gate):
    name = "mcp__workspace_documents__read_by_workspace_and_document_id"
    wire = wire_tool_name(name)
    preamble = f" to={wire}{ref._MESSAGE}"
    raw = f'quoted "</atem:parameter> literal"\nexample: {ref._EOT}'
    body = ref._atem(wire, [("content", raw)])
    left, right = body.split(ref._EOT)

    def encode(text):
        return gate.tokenizer.encode(text, add_special_tokens=False)

    # Same decoded text, different token IDs: the worker stops on actual EOT,
    # but the ordinary ASCII spelling is data in the parameter.
    ordinary = sum((encode(ch) for ch in ref._EOT), [])
    assert not set(ordinary).intersection(gate.stops)
    assert gate.tokenizer.decode(ordinary) == ref._EOT
    ids = encode(left) + ordinary + encode(right) + [gate.eot]
    gate.run_ids(ids, [wire], "complete", preamble)
    gate.run_ids(encode(left) + [gate.eot], [wire], "reject", preamble)
    parsed = ref._parse(
        preamble + body, {name: {"properties": {"content": {"type": "string"}}}}
    )
    assert [(c.name, json.loads(c.arguments)) for c in parsed.calls] == [
        (name, {"content": raw})
    ]


def test_prefilled_recipient_still_binds_the_invocation(gate):
    names = (wire_tool_name("lookup"), wire_tool_name("read"))
    preamble = f" to={names[0]}{ref._MESSAGE}"
    gate.run(ref._atem(names[0], []), names, "complete", preamble)
    gate.run(ref._atem(names[1], []), names, "reject", preamble)
    gate.run(ref._atem(names[0], [])[:-4], names, "incomplete", preamble)
