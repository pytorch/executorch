# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import argparse
from pathlib import Path

import torch
from executorch.exir import to_edge


class StaticTokens(torch.nn.Module):
    def forward(self, tokens):
        values = tokens.to(torch.float32)
        return torch.stack((values, values + 1, values + 2), dim=-1)


class TokensAndPosition(torch.nn.Module):
    def forward(self, tokens, position):
        values = tokens.to(torch.float32)
        positions = position.reshape(1, 1).to(torch.float32)
        return torch.stack((values, positions, values + positions), dim=-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    cases = [
        ("static_int32.pte", StaticTokens(), (torch.ones((1, 4), dtype=torch.int32),)),
        (
            "kv_int32.pte",
            TokensAndPosition(),
            (torch.ones((1, 1), dtype=torch.int32), torch.ones(1, dtype=torch.int32)),
        ),
        ("static_int64.pte", StaticTokens(), (torch.ones((1, 4), dtype=torch.int64),)),
        (
            "kv_int64.pte",
            TokensAndPosition(),
            (torch.ones((1, 1), dtype=torch.int64), torch.ones(1, dtype=torch.int64)),
        ),
    ]
    for name, model, inputs in cases:
        program = to_edge(torch.export.export(model, inputs)).to_executorch()
        (args.outdir / name).write_bytes(program.buffer)

    for dtype in (torch.int32, torch.int64):
        name = f"multimodal_{str(dtype).removeprefix('torch.')}.pte"
        model = StaticTokens()
        inputs = (torch.ones((1, 1), dtype=dtype),)
        program = to_edge(
            {
                "token_embedding": torch.export.export(model, inputs),
            }
        ).to_executorch()
        (args.outdir / name).write_bytes(program.buffer)


if __name__ == "__main__":
    main()
