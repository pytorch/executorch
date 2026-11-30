# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Weights and candidate scores for predictable DFlash acceptance across backends."""

import torch
from executorch.examples.models.muse_glimmer.model.model import RMSNorm


class RejectByAnchor(torch.nn.Module):
    """Keep the first proposal for anchor 7 and the first three for anchor 8."""

    def __init__(self, selector):
        super().__init__()
        self.selector = selector

    def forward(self, candidate_ids, unary_logits, hidden_states, anchor_token_ids):
        scores = self.selector(
            candidate_ids, unary_logits, hidden_states, anchor_token_ids
        )
        steps = torch.arange(candidate_ids.shape[1], device=candidate_ids.device)
        anchors = anchor_token_ids[:, None]
        selected = torch.where(steps[None] < anchors * 2 - 13, anchors, 15 - anchors)
        chosen = candidate_ids == selected.unsqueeze(-1)
        # Only the actual predecessor row favors the requested token. All other
        # rows retain their unary scores, so a walk down the wrong row can diverge.
        first_row = (
            torch.arange(candidate_ids.shape[-1], device=candidate_ids.device) == 0
        )
        predecessor = torch.cat(
            (first_row.expand_as(chosen[:, :1]), chosen[:, :-1]), dim=1
        )
        return scores + (predecessor.unsqueeze(-1) & chosen.unsqueeze(-2)).float() * 100


def initialize_controlled_weights(target, draft, owner_sensitive):
    """Make target predictions repeatable while retaining the real draft and verifier."""
    with torch.no_grad():
        for model in (target, draft):
            for parameter in model.parameters():
                parameter.zero_()
            for module in model.modules():
                if isinstance(module, RMSNorm):
                    module.weight.fill_(1)
        target.embed_tokens.weight.fill_(1)
        target.lm_head.weight[7].fill_(1)
        target.lm_head.weight[8].fill_(63 / 64)
        target.lm_head.weight[9].fill_(31 / 32)
        if owner_sensitive:
            target.embed_tokens.weight[7, 0] = 2
            target.embed_tokens.weight[8, 1] = 2
            target.lm_head.weight.zero_()
            target.lm_head.weight[7, 0] = 32
            target.lm_head.weight[8, 1] = 31
            target.lm_head.weight[9, 2] = 30
