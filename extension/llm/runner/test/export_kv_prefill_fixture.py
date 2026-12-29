# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import argparse
from pathlib import Path

import torch
from executorch.examples.models.llama.llama_transformer import construct_transformer
from executorch.examples.models.llama.model_args import ModelArgs
from executorch.exir import ExecutorchBackendConfig, to_edge
from executorch.exir.passes.init_mutable_pass import InitializedMutableBufferPass
from executorch.extension.llm.export.builder import LLMEdgeManager


class ChunkScheduleFixture(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("calls", torch.zeros(1))
        self.register_buffer("vocab", torch.arange(32, dtype=torch.float32).view(1, 32))

    def forward(
        self, tokens: torch.Tensor, args: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        self.calls.add_(1)
        peak = 2 * tokens.to(torch.float32).sum() + args["input_pos"] + self.calls
        return -((self.vocab - peak) ** 2)


def export_cached_model(model: torch.nn.Module, context: int) -> bytes:
    manager = LLMEdgeManager(
        model=model.eval(),
        modelname="cached_prefill",
        max_seq_len=8,
        use_kv_cache=True,
        enable_dynamic_shape=True,
        example_inputs=(
            torch.ones(1, 3, dtype=torch.long),
            {"input_pos": torch.zeros(1, dtype=torch.long)},
        ),
        metadata={
            "get_max_context_len": context,
            "use_kv_cache": True,
            "enable_dynamic_shape": True,
        },
    )
    program = to_edge(
        manager._export(), constant_methods=manager.metadata
    ).to_executorch(
        ExecutorchBackendConfig(passes=[InitializedMutableBufferPass(["calls"])])
    )
    return program.buffer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", required=True)
    output = Path(parser.parse_args().outdir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "schedule.pte").write_bytes(
        export_cached_model(ChunkScheduleFixture(), 16)
    )
    for context in (8, 16):
        torch.manual_seed(17)
        args = ModelArgs(
            dim=32,
            hidden_dim=64,
            n_heads=4,
            n_kv_heads=2,
            n_layers=1,
            head_dim=8,
            vocab_size=97,
            max_batch_size=1,
            max_seq_len=8,
            max_context_len=context,
            use_kv_cache=True,
            enable_dynamic_shape=True,
        )
        model = construct_transformer(args)
        (output / f"attention_c{context}.pte").write_bytes(
            export_cached_model(model, context)
        )


if __name__ == "__main__":
    main()
