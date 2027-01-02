# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Internal, request-local evidence on multiplexed native text frames."""

from executorch.examples.llm_server.python.worker_client import WorkerError


class AtemText(str):
    """Raw worker text plus verified (role, end-character-offset) partitions."""

    __slots__ = ("runs", "seq")

    def __new__(cls, raw, seq, runs):
        obj = super().__new__(cls, raw)
        obj.seq = seq
        obj.runs = tuple(runs)
        return obj


class AtemLiveReceipt:
    def __init__(self, max_ranges=None):
        self.frames = self.chars = 0
        self.max_ranges = max_ranges
        # Non-hidden ranges only; consecutive frames in one channel coalesce.
        self.ranges = []

    def accept(self, raw, sideband):
        if (
            type(raw) is not str
            or not raw
            or type(sideband) is not dict
            or set(sideband) != {"seq", "parts"}
            or type(sideband["seq"]) is not int
            or sideband["seq"] != self.frames
            or type(sideband["parts"]) is not list
            or not sideband["parts"]
        ):
            raise WorkerError("missing or out-of-order selective ATEM text receipt")
        try:
            data = raw.encode("utf-8")
        except UnicodeError as e:
            raise WorkerError("invalid Unicode in selective ATEM frame") from e
        runs = []
        off = chars = 0
        for part in sideband["parts"]:
            if type(part) is not list or len(part) != 2:
                raise WorkerError("invalid selective ATEM text part")
            role, size = part
            if (
                type(role) is not str
                or role not in ("hidden", "user", "commentary", "self")
                or type(size) is not int
                or not 0 < size <= len(data) - off
            ):
                raise WorkerError("invalid selective ATEM role or byte count")
            try:
                chars += (
                    len(raw)
                    if off == 0 and size == len(data)
                    else len(data[off : off + size].decode("utf-8"))
                )
            except UnicodeError as e:
                raise WorkerError(
                    "selective ATEM role boundary splits a UTF-8 scalar"
                ) from e
            off += size
            if runs and runs[-1][0] == role:
                runs[-1] = (role, chars)
            else:
                runs.append((role, chars))
        if off != len(data):
            raise WorkerError("selective ATEM parts do not cover text frame")
        if (
            self.ranges
            and runs
            and self.ranges[-1][1] == self.chars
            and runs[0][0] not in ("hidden", self.ranges[-1][2])
        ):
            raise WorkerError("selective ATEM channel switch without hidden boundary")
        for (before, _), (after, _) in zip(runs, runs[1:]):
            if before != after and "hidden" not in (before, after):
                raise WorkerError(
                    "selective ATEM channel switch without hidden boundary"
                )
        # Verify the whole frame before making any part visible to its consumer.
        prev = 0
        for role, end in runs:
            if role != "hidden":
                a, b = self.chars + prev, self.chars + end
                if self.ranges and self.ranges[-1][1:] == (a, role):
                    self.ranges[-1] = (self.ranges[-1][0], b, role)
                else:
                    if (
                        self.max_ranges is not None
                        and len(self.ranges) >= self.max_ranges
                    ):
                        raise WorkerError(
                            "selective ATEM receipt exceeds terminal capacity"
                        )
                    self.ranges.append((a, b, role))
            prev = end
        value = AtemText(raw, self.frames, runs)
        self.frames += 1
        self.chars += chars
        return value

    def seal(self, count):
        if type(count) is not int or count != self.frames:
            raise WorkerError("selective ATEM terminal frame count mismatch")
        return self.ranges
