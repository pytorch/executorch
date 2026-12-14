# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Write log-mel features, a forced prefix, and eager token IDs for the standalone runner."""

import argparse
from pathlib import Path

import torch
from executorch.extension.audio.export.whisper.adapter import (
    example_input_features,
    prepare_methods,
    prompt_ids,
)
from executorch.extension.audio.export.whisper.transforms import (
    WhisperCrossKV,
    WhisperDecoder,
    WhisperEncoder,
)
from transformers import WhisperForConditionalGeneration


def greedy_transcript(
    encoder: WhisperEncoder,
    cross_kv: WhisperCrossKV,
    decoder: WhisperDecoder,
    example_features: torch.Tensor,
    prefix: list[int],
    eos_ids: set[int],
    max_new_tokens: int,
) -> list[int]:
    ids = list(prefix)
    capacity = decoder.decoder.config.max_target_positions
    if not ids or len(ids) > capacity:
        raise ValueError(
            "the prefix must contain between 1 and max_target_positions tokens"
        )
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")
    max_new_tokens = min(max_new_tokens, capacity - len(ids))
    if max_new_tokens == 0:
        return ids
    with torch.no_grad():
        cross = cross_kv(encoder(example_features))
        window = torch.tensor([ids], dtype=torch.long)
        positions = torch.arange(len(ids), dtype=torch.long)
        logits = decoder(window, positions, *cross)
        for step in range(max_new_tokens):
            next_id = int(logits[0, -1].argmax())
            ids.append(next_id)
            if next_id in eos_ids or step + 1 == max_new_tokens:
                break
            logits = decoder(
                torch.tensor([[next_id]], dtype=torch.long),
                torch.tensor([len(ids) - 1], dtype=torch.long),
                *cross,
            )
    return ids


def write_runner_inputs(
    directory: Path,
    model: WhisperForConditionalGeneration,
    features: torch.Tensor,
    max_new_tokens: int,
) -> None:
    methods = prepare_methods(model, features)
    prefix = prompt_ids(model, features)
    eos = model.config.eos_token_id
    transcript = greedy_transcript(
        methods["encoder"].module,
        methods["cross_kv"].module,
        methods["decoder"].module,
        features,
        prefix,
        {eos} if isinstance(eos, int) else set(eos or []),
        max_new_tokens,
    )
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "input_features.bin").write_bytes(
        features.contiguous().numpy().tobytes()
    )
    for name, ids in (("prompt_ids.txt", prefix), ("expected_ids.txt", transcript)):
        (directory / name).write_text("".join(f"{token}\n" for token in ids))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    model = WhisperForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="sdpa"
    ).eval()
    write_runner_inputs(
        args.out_dir, model, example_input_features(model.config), args.max_new_tokens
    )


if __name__ == "__main__":
    main()
