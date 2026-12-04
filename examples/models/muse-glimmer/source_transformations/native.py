# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Export-time modules for ExecuTorch's native backend.

The target is Transformers' Muse Glimmer language model, as the native LLM
export builds it, with attention on an off-graph KV cache. ``NativeTarget``
adds the methods the batching worker's image path calls.
"""

import torch
import torch.nn as nn


class NativeTarget(nn.Module):
    """Methods over one ``MuseGlimmerTextLM``."""

    def __init__(self, lm: nn.Module) -> None:
        super().__init__()
        self.lm = lm

    @property
    def text(self) -> nn.Module:
        return self.lm.model["language_model"]

    def _head(self, hidden: torch.Tensor) -> torch.Tensor:
        config = self.lm.config.text_config
        logits = self.lm.lm_head(hidden) * config.output_multiplier
        cap = config.final_logit_softcapping
        return torch.tanh(logits / cap) * cap

    def _decode(self, embeds, positions, selector):
        hidden = self.text(
            inputs_embeds=embeds, position_ids=positions.unsqueeze(0), use_cache=False
        ).last_hidden_state
        return self._head(hidden[:, selector])

    def forward_tokens(self, tokens, positions, selector):
        return self._decode(self.embed_text(tokens), positions, selector)

    def forward_from_embeddings(self, embeds, positions, selector):
        return self._decode(embeds, positions, selector)

    def embed_text(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.text.embed_tokens(tokens)
