# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import itertools

import pytest

from executorch.examples.llm_server.python.stop_matcher import StopMatcher


@pytest.mark.parametrize(
    "stops",
    [("abcd", "bc"), ("aaa", "ab"), ("ab", "b", "c"), ("雪⛄", "⛄"), ("a", "ab"), ()],
)
def test_leftmost_stop_matches_full_string_at_every_cut(stops):
    matcher = StopMatcher(stops)
    for text in ("Xabcd!", "XabcX", "Xabc", "Xab", "aaab", "ab", "before雪⛄after", ""):
        positions = [text.find(s) for s in stops if s in text]
        expected = text[: min(positions)] if positions else text
        for a, b in itertools.combinations_with_replacement(range(len(text) + 1), 2):
            matcher.reset()
            chunks = []
            for part in (text[:a], text[a:b], text[b:]):
                value, hit = matcher.feed(part, False)
                chunks.append(value)
                if hit:
                    break
            else:
                value, hit = matcher.feed("", True)
                chunks.append(value)
            assert "".join(chunks) == expected and hit == bool(positions)


def test_shared_prefixes_are_counted_once_at_trie_budget():
    prefix = "p" * (StopMatcher.MAX_NODES - 2)
    matcher = StopMatcher([prefix + "a"] * 2)
    assert matcher.feed(prefix, False) == ("", False)
    assert matcher.feed("a", True) == ("", True)
    with pytest.raises(StopMatcher.TooLarge):
        StopMatcher([prefix + "a", prefix + "b"])
