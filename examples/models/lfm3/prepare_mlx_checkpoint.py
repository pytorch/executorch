# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Prepare a TorchAO-quantized LFM3 checkpoint for the generic MLX exporter."""

import argparse
import json
from importlib.resources import files

import torch
from executorch.examples.models.lfm3.convert_weights import (
    lfm_3_to_meta,
    load_checkpoint,
)
from executorch.examples.models.llama.llama_transformer import construct_transformer
from executorch.examples.models.llama.model_args import ModelArgs
from executorch.extension.llm.export.quantize import quantize_model_


@torch.no_grad()
def quantize_mlx_weights(
    weights: dict[str, torch.Tensor], args: ModelArgs
) -> dict[str, torch.Tensor]:
    model = construct_transformer(args).eval().to(torch.bfloat16)
    missing, unexpected = model.load_state_dict(weights, strict=False, assign=True)
    if unexpected or any(name in dict(model.named_parameters()) for name in missing):
        raise ValueError(
            f"Checkpoint does not match the model: missing={missing}, unexpected={unexpected}"
        )
    model = model.to(torch.bfloat16)
    quantize_model_(
        model,
        qlinear_config="4w",
        qlinear_group_size=64,
        qembedding_config="4w",
        qembedding_group_size=64,
    )
    return {name: parameter.detach() for name, parameter in model.named_parameters()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", help="Hugging Face LFM3 checkpoint directory")
    parser.add_argument("output", help="Output prequantized Meta-format checkpoint")
    options = parser.parse_args()
    config = json.loads(
        files("executorch.examples.models.lfm3")
        .joinpath("config/1_7b_config.json")
        .read_text()
    )
    args = ModelArgs(
        **config, use_kv_cache=False, max_seq_len=256, max_context_len=1024
    )
    weights = lfm_3_to_meta(load_checkpoint(options.input_dir), config)
    torch.save(quantize_mlx_weights(weights, args), options.output)


if __name__ == "__main__":
    main()
