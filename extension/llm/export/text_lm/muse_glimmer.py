# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Muse Glimmer's text-only causal LM."""

import torch
import torch.nn as nn
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput


class MuseGlimmerTextLM(nn.Module):
    """Muse Glimmer's language model and LM head, under their Hugging Face
    parameter names, without the vision tower. Text-only, so it skips the
    multimodal model's scan of input_ids for image and video tokens."""

    def __init__(self, model: PreTrainedModel) -> None:
        super().__init__()
        self.config = model.config
        self.generation_config = model.generation_config
        self.model = nn.ModuleDict({"language_model": model.model.language_model})
        self.lm_head = model.lm_head

    def get_input_embeddings(self) -> nn.Module:
        return self.model["language_model"].get_input_embeddings()

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        inputs_embeds: torch.Tensor | None = None,
        **_,
    ) -> CausalLMOutput:
        text_config = self.config.text_config
        hidden = self.model["language_model"](
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            use_cache=False,
        ).last_hidden_state
        if isinstance(logits_to_keep, torch.Tensor):
            hidden = hidden[:, logits_to_keep]
        elif logits_to_keep:
            hidden = hidden[:, -logits_to_keep:]
        logits = self.lm_head(hidden) * text_config.output_multiplier
        cap = text_config.final_logit_softcapping
        return CausalLMOutput(logits=torch.tanh(logits / cap) * cap)
