# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Incremental leftmost literal-stop matching across arbitrarily split text."""

from collections import deque


class StopMatcher:
    """Leftmost stop in one text stream, with Aho–Corasick failure links.

    Keep the earliest completed match, but don't commit it while an earlier
    still-open prefix could win. Keep undecided text as spans, not a suffix
    repeatedly concatenated and searched on every incoming frame.
    """

    # Let callers switch to buffered exact matching instead of growing the trie.
    MAX_NODES = 32768

    class TooLarge(Exception):
        pass

    def __init__(self, stops):
        self.children = [{}]
        self.fail = [0]
        self.depth = [0]
        self.match = [0]  # length of longest complete pattern at this node
        self.open = [0]  # longest suffix that can still extend to a stop
        for stop in stops:
            node = 0
            for ch in stop:
                child = self.children[node].get(ch)
                if child is None:
                    child = len(self.children)
                    if child >= self.MAX_NODES:
                        raise self.TooLarge
                    self.children[node][ch] = child
                    self.children.append({})
                    self.depth.append(self.depth[node] + 1)
                    self.fail.append(0)
                    self.match.append(0)
                    self.open.append(0)
                node = child
            self.match[node] = self.depth[node]
        todo = deque(self.children[0].values())
        while todo:
            node = todo.popleft()
            parent = self.fail[node]
            self.match[node] = max(self.match[node], self.match[parent])
            self.open[node] = (
                self.depth[node] if self.children[node] else self.open[parent]
            )
            for ch, child in self.children[node].items():
                self.fail[child] = self._advance(parent, ch)
                todo.append(child)
        self.reset()

    def _advance(self, node, ch):
        while node and ch not in self.children[node]:
            node = self.fail[node]
        return self.children[node].get(ch, 0)

    def reset(self):
        self.node = self.end = self.base = self.offset = 0
        self.best = None
        self.held = deque()

    def _take(self, stop):
        pieces = []
        while self.base < stop:
            first = self.held[0]
            count = min(stop - self.base, len(first) - self.offset)
            pieces.append(first[self.offset : self.offset + count])
            self.base += count
            self.offset += count
            if self.offset == len(first):
                self.held.popleft()
                self.offset = 0
        return "".join(pieces)

    def feed(self, text: str, final: bool) -> tuple[str, bool]:
        """Return the safe prefix and whether a stop won. Reset before reuse after a hit."""
        if text:
            self.held.append(text)
        for ch in text:
            self.node = self._advance(self.node, ch)
            self.end += 1
            if length := self.match[self.node]:
                start = self.end - length
                self.best = start if self.best is None else min(start, self.best)
            if self.best is not None and self.best <= self.end - self.open[self.node]:
                break
        safe = self.end if final else self.end - self.open[self.node]
        if self.best is not None and self.best <= safe:
            piece = self._take(self.best)
            self.held.clear()
            return piece, True
        return self._take(safe), False
