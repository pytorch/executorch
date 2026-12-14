# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

import torch
from torch import nn

from .model import Phonon, PhononConfig


def from_transformers(checkpoint: Path) -> Phonon:
    """Adapt Transformers' FlowLM to the fused attention and one-step flow ABI."""
    from safetensors import safe_open
    from transformers import GradiumPhononTTSForConditionalGeneration

    upstream, info = GradiumPhononTTSForConditionalGeneration.from_pretrained(
        checkpoint,
        dtype=torch.float32,
        output_loading_info=True,
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError(f"Incomplete Phonon checkpoint: {info}")
    cfg = PhononConfig.from_json(checkpoint / "config.json")
    model = Phonon(cfg)
    lm, backbone = model.flow_lm, upstream.model
    c = lm.conditioners
    # The streaming ABI embeds every tokenizer ID, including the padding row.
    c.transcript_in_segment.embed = nn.Embedding.from_pretrained(
        backbone.embed_tokens.weight
    )
    c.speaker_wavs.output_proj = backbone.audio_prompt_proj
    c.num_speakers.embed = backbone.num_speakers_embed
    c.num_speakers.output_proj = backbone.num_speakers_proj
    c.duration_delta.output_proj = backbone.duration_delta_proj
    lm.bos_emb = backbone.bos_latent
    lm.emb_mean = torch.nn.Parameter(upstream.latent_mean)
    lm.emb_std = torch.nn.Parameter(upstream.latent_std)
    lm.input_linear, lm.out_norm, lm.out_eos = (
        backbone.audio_latent_proj,
        backbone.norm,
        upstream.eos_head,
    )
    for dst, src in zip(lm.transformer.layers, backbone.layers, strict=True):
        attn = src.self_attn
        dst.self_attn.in_proj.weight = torch.nn.Parameter(
            torch.cat(
                [
                    proj.weight.detach()
                    for proj in (attn.q_proj, attn.k_proj, attn.v_proj)
                ]
            )
        )
        dst.self_attn.out_proj = attn.o_proj
        dst.norm1, dst.norm2 = src.input_layernorm, src.post_attention_layernorm
        dst.linear1, dst.linear2 = src.mlp.fc1, src.mlp.fc2

    head = upstream.flow_head
    flow = lm.flow_net
    flow.input_proj, flow.cond_embed = head.input_proj, head.cond_proj
    for dst, src in zip(flow.time_embed, head.timestep_embeddings, strict=True):
        dst.freqs = torch.nn.Parameter(src.freqs)
        dst.mlp[0], dst.mlp[2], dst.mlp[3].alpha = src.fc1, src.fc2, src.norm.weight
    for dst, src in zip(flow.res_blocks, head.layers, strict=True):
        dst.in_ln.weight, dst.in_ln.bias = src.norm.weight, src.norm.bias
        dst.mlp[0], dst.mlp[2] = src.fc1, src.fc2
        dst.adaLN_modulation[1] = src.adaln_proj
    flow.final_layer.linear = head.final_layer.proj
    flow.final_layer.adaLN_modulation[1] = head.final_layer.adaln_proj

    # Transformers loads the language model. The original file also carries
    # the streaming codec, whose fused Q/K weights still use interleaved RoPE.
    with safe_open(checkpoint / "model.safetensors", framework="pt") as weights:
        model.mimi.load_state_dict(
            {
                key.removeprefix("mimi."): weights.get_tensor(key)
                for key in weights.keys()
                if key.startswith("mimi.")
            }
        )
    model.mimi.to_half_split_rope()
    model.rope_layout = "half_split"
    return model.eval().requires_grad_(False)
