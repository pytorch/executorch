# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import argparse
import base64
import json
import os
import select
import struct
import sys
import time
from pathlib import Path


def _encode_pcm(samples: list[int]) -> str:
    raw = struct.pack(f"<{len(samples)}h", *samples)
    return base64.b64encode(raw).decode("ascii")


def _read_cancel_id(control_fd: int, timeout_s: float) -> int | None:
    readable, _, _ = select.select([control_fd], [], [], timeout_s)
    if not readable:
        return None
    frame = b""
    while len(frame) < 8:
        chunk = os.read(control_fd, 8 - len(frame))
        if not chunk:
            return None
        frame += chunk
    return int.from_bytes(frame, "little", signed=False)


def _parse_csv(raw: str) -> list[str]:
    return [item for item in raw.split(",") if item]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-kind", default="text")
    parser.add_argument("--supports-temperature", action="store_true")
    parser.add_argument("--no-cancel", action="store_true")
    parser.add_argument("--supports-speed", action="store_true")
    parser.add_argument("--normalizes-text", action="store_true")
    parser.add_argument("--voices", default="")
    parser.add_argument("--missing-voices", default="{}")
    parser.add_argument("--languages", default="")
    parser.add_argument("--sample-rate", type=int, default=24000)
    parser.add_argument("--marker", default="")
    parser.add_argument("--record-request", default="")
    args = parser.parse_args()

    control_fd_raw = os.environ.get("EXECUTORCH_AUDIO_WORKER_CONTROL_FD")
    control_fd = int(control_fd_raw) if control_fd_raw else None
    if args.no_cancel:
        control_fd = None
    marker = Path(args.marker) if args.marker else None
    record_request = Path(args.record_request) if args.record_request else None

    ready = {
        "ready": True,
        "task": "tts",
        "model": "mock-tts",
        "sample_rate": args.sample_rate,
        "voices": _parse_csv(args.voices),
        "missing_voices": json.loads(args.missing_voices),
        "languages": _parse_csv(args.languages),
        "input_kind": args.input_kind,
        "supports_temperature": args.supports_temperature,
        "supports_speed": args.supports_speed,
        "normalizes_text": args.normalizes_text,
        "supports_cancel": control_fd is not None,
        "max_sessions": 1,
    }
    print(json.dumps(ready), flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        if record_request is not None:
            record_request.write_text(json.dumps(req))
        req_id = req["request_id"]
        text = req.get("text", "")

        if text == "EARLY_ERROR":
            print(
                json.dumps(
                    {
                        "request_id": req_id,
                        "error": "Non-finite audio sample",
                        "code": "non_finite_output",
                    }
                ),
                flush=True,
            )
            continue

        if text == "WAIT_CANCEL":
            chunk = [1000, -1000, 2000, -2000]
            print(
                json.dumps(
                    {
                        "request_id": req_id,
                        "pcm_s16le_b64": _encode_pcm(chunk),
                        "samples": len(chunk),
                    }
                ),
                flush=True,
            )
            if control_fd is None:
                time.sleep(0.5)
                cancel_id = None
            else:
                cancel_id = _read_cancel_id(control_fd, 10.0)
            if marker is not None:
                marker.write_text(
                    json.dumps({"request_id": req_id, "cancel_id": cancel_id})
                )
            print(
                json.dumps(
                    {
                        "request_id": req_id,
                        "done": True,
                        "status": "stopped",
                        "cancelled": cancel_id == req_id,
                        "samples": len(chunk),
                        "chunks": 1,
                        "audio_ms": len(chunk) * 1000.0 / args.sample_rate,
                        "ttfa_ms": 1.0,
                        "total_ms": 5.0,
                        "rtf": 0.1,
                    }
                ),
                flush=True,
            )
            continue

        if text == "IGNORE_CANCEL":
            chunk = [1234, -1234]
            print(
                json.dumps(
                    {
                        "request_id": req_id,
                        "pcm_s16le_b64": _encode_pcm(chunk),
                        "samples": len(chunk),
                    }
                ),
                flush=True,
            )
            time.sleep(30.0)
            continue

        chunks = [[0, 16384, 32767], [-32767, -16384]]
        total_samples = 0
        for samples in chunks:
            total_samples += len(samples)
            print(
                json.dumps(
                    {
                        "request_id": req_id,
                        "pcm_s16le_b64": _encode_pcm(samples),
                        "samples": len(samples),
                    }
                ),
                flush=True,
            )
        status = "truncated" if text == "TRUNCATE" else "complete"
        print(
            json.dumps(
                {
                    "request_id": req_id,
                    "done": True,
                    "status": status,
                    "cancelled": False,
                    "samples": total_samples,
                    "chunks": len(chunks),
                    "audio_ms": total_samples * 1000.0 / args.sample_rate,
                    "ttfa_ms": 1.0,
                    "total_ms": 2.0,
                    "rtf": 0.1,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
