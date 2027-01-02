# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Replay immutable original parser captures using only Python stdlib + the native gate."""

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

# Hashes pin the input IDs, effective name scope, outcomes and original native
# span/header oracles together. These are test fixture captures, not model runs.
CORPORA = {
    "et": (48, "e9672277409530092a54ee67d5c9d6f7c3490c30daf08e6431644ef0e3b0fcd7"),
    "vllm": (29, "20b525e2ff22ae23833595f12d0a03215a60fbf5b5a4cbf7eb9629b7fb35ccf6"),
    "sglang": (19, "a65e50dc080c77f77bb8d62b99c54f3be617ad5be09748f586594b4e4abfee8d"),
}


def replay(gate, tokenizer, directory):
    totals = {}
    for name, (expected_count, digest) in CORPORA.items():
        raw = (directory / f"{name}.native.jsonl").read_bytes()
        assert (
            hashlib.sha256(raw).hexdigest() == digest
        ), f"{name}: fixture identity changed"
        rows = [json.loads(line) for line in raw.splitlines()]
        assert len(rows) == expected_count
        requests = []
        for row in rows:
            requests.append(
                json.dumps(
                    {
                        "descriptor": {
                            "type": "atem_selective_v1",
                            "names": sorted(row["names"]),
                            "preamble": row["preamble"],
                        },
                        "ids": row["ids"],
                        "probes": [p["id"] for p in row["result"]["probes"]],
                    }
                )
            )
        proc = subprocess.run(
            [gate, tokenizer],
            input="\n".join(requests) + "\n",
            text=True,
            stdout=subprocess.PIPE,
            check=True,
        )
        counts = Counter()
        for row, line in zip(rows, proc.stdout.splitlines(), strict=True):
            previous = row["result"]
            actual = json.loads(line)
            for key in ("decision", "token_accepts", "mask_rejections"):
                assert actual[key] == previous[key], (name, row["key"], key)
            assert actual["probes"] == [p["bit"] for p in previous["probes"]], row[
                "key"
            ]
            assert actual["terminated"] == previous["terminal"], row["key"]
            assert actual["free_rows"] == previous["checks"].get("Prose", 0), row["key"]
            assert actual["mask_fills"] == sum(
                v for k, v in previous["checks"].items() if k != "Prose"
            ), row["key"]
            receipt = actual["terminal"]
            assert (receipt is not None) == previous["wire_accepts_receipt"], row["key"]
            if receipt is not None:
                assert receipt["atem_body_spans"] == previous["wire_spans"], row["key"]
                assert receipt["atem_channel_headers"] == previous["wire_headers"], row[
                    "key"
                ]
            counts.update(
                {
                    "traces": 1,
                    "token_accepts": actual["token_accepts"],
                    "mask_fills": actual["mask_fills"],
                    "free_rows": actual["free_rows"],
                    "rejections": actual["mask_rejections"],
                    "receipts": int(receipt is not None),
                }
            )
        totals[name] = dict(counts)
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("do not disable the reference assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gate", type=Path)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    replay(args.gate.resolve(), args.tokenizer, args.directory)
