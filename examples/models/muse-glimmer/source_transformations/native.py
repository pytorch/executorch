# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Export-time modules for ExecuTorch's native backend.

The target is Transformers' Muse Glimmer language model, as the native LLM
export builds it, with attention on an off-graph KV cache. ``NativeTarget``
adds the methods the batching worker's image and DFlash paths call. The DFlash
draft runs from its own package with its own off-graph cache: one owner per
call, whose context rows precede its block rows on one token axis, so
positions are consecutive and the cache masks the block bidirectionally.
"""

import torch
import torch.nn as nn

from executorch.examples.models.muse_glimmer.model.dflash_model import rotate_half
from executorch.extension.llm.cache.update_and_attend import update_and_attend


class NativeTarget(nn.Module):
    """Methods over one ``MuseGlimmerTextLM``. ``taps`` are the layers whose
    inputs, concatenated on the last axis, condition a DFlash draft; with
    taps, ``forward`` and ``forward_from_embeddings`` also return them for
    every token."""

    def __init__(self, lm: nn.Module, taps: list[int]) -> None:
        super().__init__()
        self.lm = lm
        self.taps = taps

    @property
    def text(self) -> nn.Module:
        return self.lm.model["language_model"]

    def _head(self, hidden: torch.Tensor) -> torch.Tensor:
        config = self.lm.config.text_config
        logits = self.lm.lm_head(hidden) * config.output_multiplier
        cap = config.final_logit_softcapping
        return torch.tanh(logits / cap) * cap

    def _decode(self, embeds, positions, selector):
        position_ids = positions.unsqueeze(0)
        if not self.taps:
            hidden = self.text(
                inputs_embeds=embeds, position_ids=position_ids, use_cache=False
            ).last_hidden_state
            return self._head(hidden[:, selector])
        # The text model's own loop, which also keeps the tapped layers'
        # inputs: its output_hidden_states hooks do not export. Off-graph
        # attention masks in the cache, so layers take no mask.
        text = self.text
        config = text.config
        hidden = embeds
        rope = text.rotary_emb(hidden, position_ids)
        tapped = []
        for i, layer in enumerate(text.layers[: config.num_hidden_layers]):
            if i in self.taps:
                tapped.append(hidden)
            hidden = layer(
                hidden,
                attention_mask=None,
                position_embeddings=rope if config.layer_rope_theta[i] else None,
                position_ids=position_ids,
                past_key_values=None,
            )
        hidden = text.norm(hidden)
        return self._head(hidden[:, selector]), torch.cat(tapped, dim=-1)

    def forward_tokens(self, tokens, positions, selector):
        return self._decode(self.embed_text(tokens), positions, selector)

    def forward_from_embeddings(self, embeds, positions, selector):
        return self._decode(embeds, positions, selector)

    def embed_text(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.text.embed_tokens(tokens)

    def embed_raw(self, tokens: torch.Tensor) -> torch.Tensor:
        """Embeddings without the weightless norm, which DFlash drafts take."""
        return nn.functional.embedding(tokens, self.text.embed_tokens.weight)

    def lm_head(self, hidden: torch.Tensor) -> torch.Tensor:
        return self._head(hidden)


class NativeDraft(nn.Module):
    """A DFlash draft over the rows of one or more owners:
    ``draft_forward(blocks [1, O * B, D] embeddings, target_hidden [1, C,
    taps * D], positions [C + O * B], order [C + O * B], step_positions
    [C + O * B])`` returns the blocks' hidden states [1, O * B, D] for the
    target's ``lm_head``. Rows are the context rows of every owner, then their
    blocks, at ``positions``. The cache step runs each owner's context rows
    then its block: step row ``i`` is row ``order[i]``, at
    ``step_positions[i]``. Context rows stay in the cache; block rows are
    attended, then discarded by the runtime."""

    def __init__(self, draft: nn.Module) -> None:
        super().__init__()
        self.draft = draft
        attn = draft.layers[0].self_attn
        inv_freq = 1.0 / (
            attn.rope_theta
            ** (torch.arange(0, attn.head_dim, 2, dtype=torch.float32) / attn.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _attend(self, attn, x, ctx, layer_id, cos, sin, order, step_positions):
        batch, width, _ = x.shape
        context = ctx.shape[1]
        rows = torch.cat([ctx, x], dim=1)
        k = attn.k_norm(
            attn.k_proj(rows).view(batch, context + width, attn.n_kv_heads, -1)
        )
        v = attn.v_proj(rows).view(batch, context + width, attn.n_kv_heads, -1)
        q = attn.q_norm(attn.q_proj(x).view(batch, width, attn.n_heads, -1))
        q = rotate_half(q.transpose(1, 2), cos[:, :, context:], sin[:, :, context:])
        k = rotate_half(k.transpose(1, 2), cos, sin).index_select(2, order)
        y = update_and_attend(
            q,
            k,
            v.transpose(1, 2).index_select(2, order),
            step_positions[:, None],
            layer_id,
            attn.attn_scale,
            q.dtype,
        )
        return attn.o_proj(y.transpose(1, 2).reshape(batch, width, -1))

    def forward(self, block, target_hidden, positions, order, step_positions):
        torch._check(positions.shape[0] == target_hidden.shape[1] + block.shape[1])
        torch._check(order.shape[0] == positions.shape[0])
        torch._check(step_positions.shape[0] == positions.shape[0])
        draft = self.draft
        phase = positions.float()[:, None] * self.inv_freq[None, :]
        cos, sin = phase.cos()[None, None], phase.sin()[None, None]
        x = block * draft.config.input_embedding_scale
        ctx = draft.hidden_norm(draft.fc(target_hidden))
        for i, layer in enumerate(draft.layers):
            h, _ = layer.prepare_attention(x)
            x = x + self._attend(
                layer.self_attn, h, ctx, i, cos, sin, order, step_positions
            )
            x = x + layer.feed_forward(x)
        return draft.norm(x)
