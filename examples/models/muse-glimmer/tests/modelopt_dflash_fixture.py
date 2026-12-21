# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Tiny ModelOpt W4A16 NVFP4 DFlash2 draft checkpoints."""

import json
import os
from unittest.mock import patch

import torch
from safetensors.torch import save_file

QUANTIZED = ("fc", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj")
QUANTIZED += ("down_proj",)
EXCLUDED = ["candidate_selector*", "*attention_conv*", "*mlp_conv*"]
EXCLUDED += ["*embed_tokens*", "*lm_head*"]


def tiny_config(**dflash):
    return {
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": 64,
        "intermediate_size": 96,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "hidden_act": "silu",
        "attention_bias": False,
        "rms_norm_eps": 1e-5,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "vocab_size": 300,
        "max_position_embeddings": 4096,
        "is_causal": False,
        "dflash_config": {
            "block_size": 4,
            "mask_token_id": 299,
            "target_layer_ids": [0, 2],
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 8,
            "selector_top_k": 4,
            **dflash,
        },
        "sliding_window": 32,
        "use_sliding_window": True,
        "layer_types": ["sliding_attention", "full_attention"],
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "W4A16_NVFP4",
            "group_size": 16,
            "kv_cache_quant_algo": None,
            "exclude_modules": EXCLUDED,
        },
    }


def write_modelopt_checkpoint(path, config, seed=2026):
    """Write a random ModelOpt W4A16_NVFP4 draft for HF ``config`` to
    ``path``: packed NVFP4 linears (random E4M3 bytes, zero and subnormal
    scales included, shared q/k/v and gate/up ``weight_scale_2``), BF16
    elsewhere. Returns the tensors."""
    from executorch.examples.models.muse_glimmer.model.dflash_model import (
        DFlashDraftModel,
    )

    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f)
    with torch.device("meta"):
        model = DFlashDraftModel(read_config_only(config))
    generator = torch.Generator().manual_seed(seed)
    tensors, shared = {}, {}
    for fqn, p in model.named_parameters():
        name = fqn.removesuffix(".weight") if "codebook" in fqn else fqn
        module = fqn.split(".")[-2]
        if module not in QUANTIZED:
            tensors[name] = torch.randn(p.shape, generator=generator).bfloat16()
            continue
        n, k = p.shape
        tensors[name] = torch.randint(
            0, 256, (n, k // 2), dtype=torch.uint8, generator=generator
        )
        tensors[f"{name}_scale"] = torch.randint(
            0, 0x7F, (n, k // 16), dtype=torch.uint8, generator=generator
        ).view(torch.float8_e4m3fn)
        group = fqn.split(".")[1] + {"k": "q", "v": "q", "u": "g"}.get(
            module[0], module[0]
        )
        tensors[f"{name}_scale_2"] = shared.setdefault(
            group, torch.rand((), generator=generator) / 2688 + 1e-6
        ).clone()
    save_file(tensors, os.path.join(path, "model.safetensors"))
    return tensors


def read_config_only(config):
    """``DFlashConfig`` of HF ``config`` without a checkpoint."""
    from executorch.examples.models.muse_glimmer.loaders import dflash_loader

    with (
        patch.object(dflash_loader, "_check_modelopt_tensors"),
        patch.object(dflash_loader, "_read_modelopt_json", return_value=(config, {})),
    ):
        return dflash_loader.read_dflash_modelopt_config("unused")
