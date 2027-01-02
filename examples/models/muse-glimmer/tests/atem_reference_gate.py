# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Run real ExecuTorch parser assertions plus the Glimmer generation constraint.

The pytest plugin only observes original parser inputs, after their assertions.
Native checks use the production provider; a missing selected input is a failure.
External parser corpora are replayed as frozen token IDs by replay_atem_traces.py.
"""

import json
import os
import subprocess
from collections import Counter
from functools import wraps

import pytest

from executorch.examples.models.muse_glimmer.serving.selective_atem import (
    build_descriptor,
)
from executorch.examples.models.muse_glimmer.tests import test_atem_tool_parser as et


class ReferenceMatcher:
    def __init__(self, tokenizer_path):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path, local_files_only=True
        )
        self.eot = self.tokenizer.convert_tokens_to_ids(et._EOT)
        self.stops = {self.eot, self.tokenizer.eos_token_id}
        assert len(self.tokenizer) == 202048 and self.stops == {200001, 200008}
        self.proc = subprocess.Popen(
            [os.environ["MUSE_GLIMMER_REFERENCE_GATE"], tokenizer_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        self.counts = Counter()

    def close(self):
        self.proc.stdin.close()
        self.proc.stdout.close()
        assert self.proc.wait(timeout=30) == 0, "native reference gate failed"

    def inspect(self, ids, names, preamble="", probes=()):
        descriptor = build_descriptor(self.tokenizer, names, preamble)
        payload = {
            "descriptor": json.loads(descriptor),
            "ids": ids,
            "probes": list(probes),
        }
        print(json.dumps(payload), file=self.proc.stdin, flush=True)
        line = self.proc.stdout.readline()
        assert line, f"native gate exited: {self.proc.poll()}"
        result = json.loads(line)
        self.counts.update(
            {
                k: result[k]
                for k in ("mask_fills", "free_rows", "token_accepts", "mask_rejections")
            }
        )
        self.counts["traces"] += 1
        return result

    def run(self, text, names, expected, preamble=""):
        # The prompt may have supplied the first assistant start marker.
        ids = self.tokenizer.encode(
            text.removeprefix(et._START + "assistant"), add_special_tokens=False
        )
        if expected == "complete" and ids[-1:] != [self.eot]:
            ids.append(self.eot)
        return self.run_ids(ids, names, expected, preamble)

    def run_ids(self, ids, names, expected, preamble=""):
        r = self.inspect(
            ids, names, preamble, sorted(self.stops) if expected == "incomplete" else ()
        )
        if expected == "reject":
            assert (
                r["token_accepts"] < len(ids)
                and r["mask_rejections"] == 1
                and r["terminal"] is None
            )
        else:
            assert r["token_accepts"] == len(ids) and r["terminated"] == (
                expected == "complete"
            )
            assert r["probes"] == ([False, False] if expected == "incomplete" else [])
            assert r["terminal"] is not None
        return r


_ET_TOOLS = ("get_weather", "add")
_ET = {
    "test_basic_call_without_terminator": "complete",
    "test_basic_call_terminated": "prefix",  # ends in EOM, not EOT
    "test_call_with_start_prefix": "complete",
    "test_multi_param_call": "complete",
    "test_integer_value_coerced_by_schema": "complete",
    "test_per_request_index_is_isolated": "complete",
    "test_multiple_parallel_calls_across_messages": "complete",
    "test_cot_then_tool_call_leading_text_preserved": "prefix",
    "test_call_without_harmony_header": "reject",
    "test_multiple_invokes_in_one_block": "reject",
    "test_orphan_at_start_of_declared_tool_message_is_an_error": "reject",
}
# These originals inject just the ATEM body into the parser. Check those exact
# bytes in the corresponding *prefilled tool recipient* state, not as if the
# grammar should accept an unframed tool call at turn start. Schema-invalid
# scalars are structurally legal; the original test must still reject them.
_PREFILLED = {
    "test_invalid_scalar_does_not_escape_as_wrong_type": "calc",
    "test_param_value_with_literal_parameter_close_preserved": "code_tool",
    "test_param_value_with_xmlish_markup_not_truncated": "code_tool",
    "test_literal_orphan_recipient_in_parameter_is_not_a_tool_message": "get_weather",
    "test_value_with_angle_brackets_kept_as_string": "f",
    "test_number_value_coerced_by_schema": "calc",
    "test_boolean_value_coerced_by_schema": "f",
    "test_boolean_capitalized_value_coerced": "f",
    "test_nullable_string_preserves_schema_type": "f",
    "test_string_schema_keeps_numeric_literal_as_string": "f",
    "test_string_value_is_not_trimmed": "f",
    "test_array_and_object_values_json_decoded": "f",
    "test_integral_json_number_satisfies_integer_schema": "calc",
    "test_untyped_param_falls_back_to_json_guess": "f",
}


def spec(module, test):
    if module.__name__.split(".")[-1] != "test_atem_tool_parser":
        return None
    if test in _PREFILLED:
        return module, "_parse", 0, (_PREFILLED[test],), "complete"
    if test in _ET:
        return module, "_parse", 0, _ET_TOOLS, _ET[test]
    if test in (
        "test_orphan_after_valid_call_invalidates_whole_turn",
        "test_private_opener_does_not_complete_a_later_tool_body",
    ):
        return module, "_parse", 0, _ET_TOOLS, "reject"
    if test == "test_cutoff_cannot_explain_a_missing_tool_message_opener":
        return (
            module.AtemToolCallDetector,
            "detect_and_parse",
            1,
            ("get_weather",),
            "reject",
        )
    return None


_OBSERVED = pytest.StashKey[int]()


def pytest_sessionfinish(session, exitstatus):
    if exitstatus != pytest.ExitCode.OK or session.config.option.collectonly:
        return
    planned = sum(
        spec(item.module, item.originalname or item.name) is not None
        for item in session.items
    )
    observed = session.config.stash.get(_OBSERVED, 0)
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    require_all = os.environ.get("MUSE_GLIMMER_REQUIRE_REFERENCE") == "1"
    missing = require_all and (
        not observed or (reporter is not None and reporter.stats.get("skipped"))
    )
    if missing or observed != planned:
        if reporter is not None:
            reporter.write_line(
                f"ATEM gate did not run: observed {observed}/{planned} selected reference IDs"
            )
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


@pytest.fixture(scope="session")
def reference_matcher(pytestconfig):
    engine = ReferenceMatcher(os.environ["MUSE_GLIMMER_HF_DIR"])
    yield engine
    engine.close()
    reporter = pytestconfig.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(
            f"ATEM selective LLGuidance CPU gate: {dict(sorted(engine.counts.items()))}"
        )


@pytest.fixture(autouse=True)
def check_original_reference_input(request, monkeypatch):
    item = request.node
    target = spec(item.module, item.originalname or item.name)
    if target is None:
        yield
        return
    owner, attribute, text_index, names, expected = target
    engine = request.getfixturevalue("reference_matcher")
    original = getattr(owner, attribute)
    before = engine.counts.copy()
    seen = set()

    @wraps(original)
    def observe(*args, **kwargs):
        seen.add(args[text_index])
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, attribute, observe)
    yield
    assert seen, f"{item.nodeid} did not pass raw input through {attribute}"
    prefilled = _PREFILLED.get(item.originalname or item.name)
    preamble = f" to={prefilled}{et._MESSAGE}" if prefilled else ""
    for text in sorted(seen):
        engine.run(text, names, expected, preamble)
    engine.counts["original_test_ids"] += 1
    item.config.stash[_OBSERVED] = item.config.stash.get(_OBSERVED, 0) + 1
    item.user_properties.extend(
        [
            ("atem_expected", expected),
            ("atem_accepts", engine.counts["token_accepts"] - before["token_accepts"]),
            (
                "atem_rejects",
                engine.counts["mask_rejections"] - before["mask_rejections"],
            ),
        ]
    )
