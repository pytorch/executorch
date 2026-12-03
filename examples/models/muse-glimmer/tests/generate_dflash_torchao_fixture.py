# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Build tiny TorchAO target and MLX affine draft fixtures for the DFlash CLI."""

import json
from dataclasses import asdict
from pathlib import Path

import torch
from executorch.examples.models.muse_glimmer._quantize_ptq import (
    Int4WeightInt8ActTensor,
)
from executorch.examples.models.muse_glimmer.loaders.dflash_loader import (
    read_dflash_mlx_config,
)
from executorch.examples.models.muse_glimmer.model.dflash_model import DFlashDraftModel
from executorch.examples.models.muse_glimmer.model.model import (
    MuseGlimmerConfig,
    MuseGlimmerModel,
)
from safetensors.torch import save_file


def write_fixtures(root: Path):
    """Create a local+global target and a one-layer draft tapping both target layers."""
    target, draft = root / "target", root / "draft"
    target.mkdir(parents=True, exist_ok=True)
    draft.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(77)
    cfg = MuseGlimmerConfig(
        dim=256,
        n_layers=2,
        n_heads=4,
        n_kv_heads=1,
        head_dim=64,
        ffn_dim_multiplier=2,
        vocab_size=73,
        max_seq_len=16,
        global_attn_cfg="[4,4,4,0]",
    )
    (target / "params.json").write_text(json.dumps(asdict(cfg)))
    with torch.device("meta"):
        model = MuseGlimmerModel(cfg)
    state = {}
    for key, param in model.named_parameters():
        if param.ndim == 1:
            state[key] = 1 + torch.rand(param.shape, generator=g) * 0.02
        else:
            n, k = param.shape
            c = torch.randint(256, (n, k // 2), generator=g, dtype=torch.uint8)
            s = (torch.rand(n, k // 256, generator=g) * 0.02 + 0.01).half()
            z = (-8 + torch.rand(n, k // 256, generator=g) * 0.11).half()
            state[key] = Int4WeightInt8ActTensor(c, s, z, 256)
    torch.save(state, target / "model.pt")
    draft_cfg = {
        "hidden_size": cfg.dim,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": cfg.head_dim,
        "intermediate_size": 256,
        "vocab_size": cfg.vocab_size,
        "block_size": 4,
        "target_layer_ids": [0, 1],
        "rope_theta": cfg.rope_theta,
        "rms_norm_eps": cfg.norm_eps,
        "mask_token_id": 72,
        "layer_types": ["full_attention"],
        "quantization": {"mode": "affine", "bits": 4, "group_size": 32},
    }
    (draft / "config.json").write_text(json.dumps(draft_cfg))
    with torch.device("meta"):
        model = DFlashDraftModel(read_dflash_mlx_config(str(draft), cfg.max_seq_len))
    state = {}
    for key, param in model.named_parameters():
        if param.ndim == 1:
            state[key] = torch.ones(param.shape, dtype=torch.bfloat16)
        else:
            n, k = param.shape
            base = key.removesuffix(".weight")
            state[key] = torch.randint(
                -(2**31), 2**31, (n, k // 8), generator=g, dtype=torch.int32
            ).view(torch.uint32)
            state[base + ".scales"] = torch.full(
                (n, k // 32), 0.013, dtype=torch.float16
            )
            state[base + ".biases"] = torch.full(
                (n, k // 32), -0.104, dtype=torch.float16
            )
    save_file(state, draft / "model.safetensors")
    return target, draft
