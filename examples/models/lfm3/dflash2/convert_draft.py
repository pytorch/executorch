# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Load LiquidAI's LFM3 DFlash2 drafters into the shared DFlash2 draft model.

The published checkpoints (for example ``LiquidAI/LFM3-1.7B-DFlash2``) store
DFlash2 weights with LFM-style names and interleaved RoPE pairs. The draft
model used here expects Llama-style names and half-split RoPE, so loading
renames six parameters and reorders the query and key rows of every head.
"""

import json
from pathlib import Path

import torch
from executorch.examples.models.muse_glimmer.model.dflash_model import (
    DFlashConfig,
    DFlashDraftModel,
)
from safetensors.torch import load_file

# LFM3 masks the drafted positions of a block with <|pad|>.
LFM3_MASK_TOKEN_ID = 124893

_RENAMES = (
    ("self_attn.out_proj.", "self_attn.o_proj."),
    ("self_attn.q_layernorm.", "self_attn.q_norm."),
    ("self_attn.k_layernorm.", "self_attn.k_norm."),
    ("mlp.w1.", "mlp.gate_proj."),
    ("mlp.w3.", "mlp.up_proj."),
    ("mlp.w2.", "mlp.down_proj."),
)
_ROPE_ROWS = ("q_proj.weight", "k_proj.weight", "q_norm.weight", "k_norm.weight")


def lfm3_dflash2_config(hf_config: dict, block_size: int | None = None) -> DFlashConfig:
    """Map a drafter's ``config.json`` to a ``DFlashConfig``."""
    if hf_config.get("model_type") != "lfm3_dflash2_draft":
        raise ValueError(
            f"Expected an lfm3_dflash2_draft config, got {hf_config.get('model_type')!r}"
        )
    if hf_config.get("rope_is_neox_style", False):
        raise ValueError("Expected interleaved RoPE pairs (rope_is_neox_style=false)")
    return DFlashConfig(
        dim=hf_config["hidden_size"],
        n_layers=hf_config["num_hidden_layers"],
        n_heads=hf_config["num_attention_heads"],
        n_kv_heads=hf_config["num_key_value_heads"],
        head_dim=hf_config["head_dim"],
        ffn_dim=hf_config["intermediate_size"],
        vocab_size=hf_config["vocab_size"],
        block_size=block_size or hf_config["block_size"],
        target_layers=list(hf_config["target_layer_ids"]),
        rope_theta=hf_config["rope_theta"],
        norm_eps=hf_config["norm_eps"],
        mask_token_id=LFM3_MASK_TOKEN_ID,
        max_seq_len=hf_config.get("trained_context_length", 32768),
        conv_kernel_size=hf_config["conv_kernel_size"],
        conv_group_size=hf_config["conv_group_size"],
        selector_rank=hf_config["selector_rank"],
        selector_top_k=hf_config["selector_top_k"],
    )


def interleaved_to_half_split(weight: torch.Tensor, head_dim: int) -> torch.Tensor:
    """Reorder RoPE dimensions from pairs (0, 1), (2, 3), ... to (0, D/2), (1, D/2 + 1), ...

    Applies per head to projection rows, or directly to a ``[head_dim]`` norm
    weight. Query and key get the same permutation, so attention scores are
    unchanged.
    """
    perm = torch.cat([torch.arange(0, head_dim, 2), torch.arange(1, head_dim, 2)]).to(
        weight.device
    )
    if weight.dim() == 1:
        if weight.shape[0] != head_dim:
            raise ValueError(f"Expected a [{head_dim}] norm weight, got {weight.shape}")
        return weight[perm]
    rows = weight.shape[0]
    if rows % head_dim:
        raise ValueError(f"{rows} rows are not a whole number of {head_dim}-dim heads")
    return weight.view(rows // head_dim, head_dim, -1)[:, perm].reshape(weight.shape)


def convert_dflash2_state_dict(
    state_dict: dict[str, torch.Tensor], head_dim: int
) -> dict[str, torch.Tensor]:
    """Convert a LiquidAI DFlash2 state dict to the shared draft model's names."""
    converted = {}
    for name, tensor in state_dict.items():
        for old, new in _RENAMES:
            name = name.replace(old, new)
        if name.endswith(_ROPE_ROWS):
            tensor = interleaved_to_half_split(tensor, head_dim)
        if name.startswith("candidate_selector.") and name.endswith("codebook"):
            name += ".weight"
        converted[name] = tensor
    return converted


def load_lfm3_dflash2_draft(
    checkpoint_dir: str | Path,
    block_size: int | None = None,
    max_context_length: int = 4096,
    dtype: torch.dtype = torch.float32,
) -> DFlashDraftModel:
    """Build a ``DFlashDraftModel`` from a LiquidAI LFM3 DFlash2 checkpoint dir."""
    checkpoint_dir = Path(checkpoint_dir)
    config = lfm3_dflash2_config(
        json.loads((checkpoint_dir / "config.json").read_text()), block_size
    )
    model = DFlashDraftModel(config, max_context_length=max_context_length)
    state_dict = convert_dflash2_state_dict(
        load_file(str(checkpoint_dir / "model.safetensors")), config.head_dim
    )
    load_converted_state_dict(model, state_dict)
    return model.to(dtype).eval()


def load_converted_state_dict(
    model: DFlashDraftModel, state_dict: dict[str, torch.Tensor]
) -> None:
    """Load every parameter; only the draft's KV cache buffers may be absent."""
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    missing = [name for name in missing if ".kv_cache." not in name]
    if missing or unexpected:
        raise ValueError(
            f"DFlash2 draft weights do not match: missing {missing}, "
            f"unexpected {unexpected}"
        )
