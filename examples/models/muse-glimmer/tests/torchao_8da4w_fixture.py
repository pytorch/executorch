# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Random 8da4w checkpoints in the format load_torchao_model reads."""

import json
import os
from dataclasses import asdict

import torch
from executorch.examples.models.muse_glimmer._quantize_ptq import _pack
from executorch.examples.models.muse_glimmer.model.model import (
    MuseGlimmerConfig,
    MuseGlimmerModel,
)
from executorch.examples.models.muse_glimmer.model.torchao_8da4w_reference import (
    Int4WeightInt8ActTensor,
)


def write_8da4w_checkpoint(
    path: str,
    config: MuseGlimmerConfig,
    group_size: int = 256,
    *,
    vocab_tile_rows: int | None = None,
) -> None:
    """Random weights packed by `_quantize_ptq._pack`; FP32 norm gains near 1."""
    generator = torch.Generator().manual_seed(0)
    state = {}
    with torch.device("meta"):
        shapes = {k: p.shape for k, p in MuseGlimmerModel(config).named_parameters()}
    for name, shape in shapes.items():
        if len(shape) == 2:
            # Tile synthetic vocabulary tables only for serving-sized fixtures.
            rows = (
                min(vocab_tile_rows, shape[0])
                if vocab_tile_rows is not None and shape[0] == config.vocab_size
                else shape[0]
            )
            weight = torch.randn(rows, shape[1], generator=generator) * 0.05
            packed = _pack(weight, group_size)
            if rows != shape[0]:
                repeats = (shape[0] + rows - 1) // rows
                packed = {
                    key: value.repeat(repeats, 1)[: shape[0]]
                    for key, value in packed.items()
                }
            state[name] = Int4WeightInt8ActTensor(**packed, group_size=group_size)
        else:
            state[name] = 1 + 0.1 * torch.randn(*shape, generator=generator)
    torch.save(state, os.path.join(path, "model.pt"))
    with open(os.path.join(path, "params.json"), "w") as f:
        json.dump(asdict(config), f)
