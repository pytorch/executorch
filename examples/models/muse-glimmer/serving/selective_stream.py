# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Incremental HTTP projection of native-classified selective ATEM bytes."""

from executorch.examples.llm_server.python.protocol import DeltaMessage
from executorch.examples.llm_server.python.stop_matcher import StopMatcher

from .atem_stream import AtemText
from .framing import EOM, MESSAGE_CONTROL, START_CONTROL

from .tool_parsers.schema import ToolOutputError


class LiveProjection:
    def __init__(self, stops, return_reasoning):
        self.deferred = False
        try:
            self.matcher = StopMatcher(stops) if stops else None
        except StopMatcher.TooLarge:
            self.matcher = None
            self.deferred = True
        self.return_reasoning = return_reasoning
        self.seq = 0
        self.role = "hidden"
        self.marker_tail = ""
        self.quoted = []  # reasoning from a literal <|eom|> on: a reply may start there
        self.seen_visible = self.seen_reasoning = self.started = self.stopped = False
        self.space = []  # undecidable strip whitespace; fragments, not quadratic joins

    def _normalized(self, text):
        if not text or self.stopped:
            return None
        if self.role == "self":
            if not self.return_reasoning:
                return None
            if not self.started:
                if not text.strip():
                    self.space.append(text)
                    return None
                text = (
                    ("\n" if self.seen_reasoning else "") + "".join(self.space) + text
                )
                self.seen_reasoning = self.started = True
                self.space.clear()
            return DeltaMessage(reasoning_content=text)
        if not self.started:
            text = text.lstrip()
            if not text:
                return None
            if self.seen_visible:
                text = "\n\n" + text
            self.seen_visible = self.started = True
        core = text.rstrip()
        if not core:
            self.space.append(text)
            return None
        piece = "".join(self.space) + core
        self.space.clear()
        if len(core) < len(text):
            self.space.append(text[len(core) :])
        return DeltaMessage(content=piece)

    def _visible(self, text, final):
        # Live roles authenticate public bytes, not their individual token IDs.
        # Hold only a possible marker prefix; a full spelling must wait for IDs.
        if self.marker_tail or "<" in text:
            text = self.marker_tail + text
            self.marker_tail = ""
            markers = (MESSAGE_CONTROL, START_CONTROL)
            cut = min((p for m in markers if (p := text.find(m)) >= 0), default=-1)
            if cut >= 0:
                self.deferred = True
                text = text[:cut]
            elif not final:
                i = text.rfind("<", max(0, len(text) - max(map(len, markers)) + 1))
                if i >= 0 and any(m.startswith(text[i:]) for m in markers):
                    self.marker_tail = text[i:]
                    text = text[:i]
        if self.matcher is None:
            return self._normalized(text)
        safe, hit = self.matcher.feed(text, final)
        delta = self._normalized(safe)
        if hit:
            self.stopped = True
            self.space.clear()
        return delta

    def _private(self, text):
        # The reply can start inside a quotation that reasoning left open. Hold
        # the text from there until another message or the terminal receipt.
        if self.quoted:
            self.quoted.append(text)
            return None
        text = self.marker_tail + text
        self.marker_tail = ""
        cut = text.find(EOM)
        if cut >= 0:
            self.quoted.append(text[cut:])
            return self._normalized(text[:cut])
        i = text.rfind("<", max(0, len(text) - len(EOM) + 1))
        if i >= 0 and EOM.startswith(text[i:]):
            self.marker_tail = text[i:]
            text = text[:i]
        return self._normalized(text)

    def _end(self):
        delta = None
        if not self.stopped and self.role in ("user", "commentary"):
            delta = self._visible("", True)
        elif self.role == "self":
            delta = self._normalized(self.marker_tail + "".join(self.quoted))
            self.marker_tail = ""
            self.quoted.clear()
        self.space.clear()
        if self.matcher is not None:
            self.matcher.reset()
        self.started = False
        return delta

    def feed(self, frame):
        if not isinstance(frame, AtemText) or frame.seq != self.seq:
            raise ToolOutputError("Missing or out-of-order live ATEM receipt")
        self.seq += 1
        if self.deferred:
            return
        start = 0
        for role, end in frame.runs:
            if self.stopped or self.deferred:
                return
            if role != self.role:
                delta = self._end()
                self.role = role
                if delta:
                    yield delta
                if self.stopped:
                    return
            if role != "hidden":
                text = frame[start:end]
                delta = (
                    self._private(text)
                    if role == "self"
                    else self._visible(text, False)
                )
                if delta:
                    yield delta
            start = end

    def finish(self):
        return self._end()
