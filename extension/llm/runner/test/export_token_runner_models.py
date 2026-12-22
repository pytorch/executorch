# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import argparse
from pathlib import Path

import torch
from executorch.exir import ExecutorchBackendConfig, to_edge


class StaticTokens(torch.nn.Module):
    def forward(self, tokens):
        values = tokens.to(torch.float32)
        return torch.stack((values, values + 1, values + 2), dim=-1)


class TokensAndPosition(torch.nn.Module):
    def forward(self, tokens, position):
        values = tokens.to(torch.float32)
        positions = position.reshape(1, -1).to(torch.float32).expand_as(values)
        return torch.stack((values, positions, values + positions), dim=-1)


class EmbeddingsAndPosition(torch.nn.Module):
    def forward(self, embeddings, position):
        return embeddings + position.reshape(1, -1, 1).to(torch.float32)


class TokenEmbeddings(torch.nn.Module):
    def forward(self, tokens):
        values = tokens.to(torch.float32)
        return torch.stack((values, 30 - values, values * 0), dim=-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "get_max_seq_len": 4,
        "get_max_context_len": 32,
        "use_kv_cache": True,
        "enable_dynamic_shape": True,
    }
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
        program = to_edge(
            torch.export.export(model, inputs),
            constant_methods={
                **metadata,
                "use_kv_cache": len(inputs) > 1,
                "enable_dynamic_shape": len(inputs) > 1,
            },
        ).to_executorch()
        (args.outdir / name).write_bytes(program.buffer)

    for dtype in (torch.int32, torch.int64):
        suffix = str(dtype).removeprefix("torch.")
        program = to_edge(
            torch.export.export(
                TokensAndPosition(),
                (torch.ones((1, 4), dtype=dtype), torch.ones(4, dtype=dtype)),
            )
        ).to_executorch()
        (args.outdir / f"cache_position_{suffix}.pte").write_bytes(program.buffer)
        sequence = torch.export.Dim("sequence", min=1, max=4)
        for vector_positions in (False, True):
            program = to_edge(
                {
                    "token_embedding": torch.export.export(
                        TokenEmbeddings(),
                        (torch.ones((1, 2), dtype=dtype),),
                        dynamic_shapes=({1: sequence},),
                    ),
                    "text_decoder": torch.export.export(
                        EmbeddingsAndPosition(),
                        (
                            torch.ones((1, 2, 3)),
                            torch.ones(2 if vector_positions else 1, dtype=dtype),
                        ),
                        dynamic_shapes=(
                            {1: sequence},
                            {0: sequence} if vector_positions else None,
                        ),
                    ),
                },
                constant_methods=metadata,
            ).to_executorch(ExecutorchBackendConfig(remove_view_copy=False))
            prefix = "multimodal_vector" if vector_positions else "multimodal"
            (args.outdir / f"{prefix}_{suffix}.pte").write_bytes(program.buffer)

    program = to_edge(
        {
            name: torch.export.export(
                TokensAndPosition(),
                (
                    torch.ones((1, length), dtype=torch.int32),
                    torch.ones(1, dtype=torch.int32),
                ),
            )
            for name, length in (("prefill", 2), ("decode", 1))
        },
        constant_methods=metadata,
    ).to_executorch()
    (args.outdir / "factory_prefill_decode_int32.pte").write_bytes(program.buffer)


if __name__ == "__main__":
    main()
