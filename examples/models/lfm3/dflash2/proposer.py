# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The DFlash2 drafter as one exportable method that returns token ids."""

import copy
from typing import Optional

import torch
from executorch.examples.models.muse_glimmer.model.dflash_model import DFlashDraftModel
from torch import nn


class DraftProposer(nn.Module):
    """Propose ``block_size - 1`` tokens after an anchor token.

    ``forward(anchor, new_taps, input_pos)``:

    - ``anchor``: ``[1]`` the last committed token.
    - ``new_taps``: ``[1, n, n_taps * dim]`` target taps for the committed
      positions the drafter has not seen yet, ``input_pos[0]`` onwards. The
      drafter caches its context, so each committed position is sent once.
    - ``input_pos``: ``[1]`` position of the first row of ``new_taps``.

    Returns ``[block_size - 1]`` token ids: for each drafted position, the
    candidate the selector scores highest after the previous choice
    (the greedy chain of ``dflash2_sampling.h``).

    The drafter has no embeddings or LM head of its own; this module holds
    copies of the target's, so the method is self-contained.

    ``max_context_len`` is the drafter's KV cache length. The drafter runs
    through ``draft_forward``, which is ``DFlashDraftModel.forward`` with the
    bound export needs and precomputed RoPE frequencies.

    With ``draft_vocab`` (token ids, see ``reduced_lm_head``), ``lm_head`` scores
    only those tokens and the drafter can only propose them. Verification is
    unchanged, so the output stays exact; a target token outside the set just
    ends the accepted run early.
    """

    def __init__(
        self,
        draft: DFlashDraftModel,
        embeddings: nn.Module,
        lm_head: nn.Module,
        max_context_len: int,
        draft_vocab: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        if draft.candidate_selector is None:
            raise ValueError("DraftProposer needs a DFlash2 drafter with a selector")
        self.draft = draft
        self.embeddings = copy.deepcopy(embeddings)
        self.lm_head = copy.deepcopy(lm_head)
        self.max_context_len = max_context_len
        if draft_vocab is not None:
            if draft_vocab.numel() < draft.config.selector_top_k:
                raise ValueError("draft_vocab is smaller than the selector's top_k")
            draft_vocab = draft_vocab.long()
        self.register_buffer("draft_vocab", draft_vocab, persistent=False)
        # Computed here as DFlashDraftModel.forward computes it, so the values
        # are the same; inside the export, pow with a Python base would become
        # aten.pow.Scalar, which MLX does not lower. A plain attribute, not a
        # buffer, so it stays fp32 when the module is cast.
        self.inv_freq = 1.0 / (
            draft.rope_theta
            ** (
                torch.arange(0, draft.head_dim, 2, dtype=torch.float32) / draft.head_dim
            )
        )
        config = draft.config
        self.register_buffer(
            "masks",
            torch.full(
                (config.block_size - 1,), config.mask_token_id, dtype=torch.long
            ),
            persistent=False,
        )

    def lattice(
        self, anchor: torch.Tensor, new_taps: torch.Tensor, input_pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Candidates ``[block_size - 1, k]``, selector scores
        ``[block_size - 1, k, k]`` (previous candidate, candidate) and the
        log-probability ``[block_size - 1]`` that the head gives to the k
        candidates together."""
        block = torch.cat([anchor, self.masks])[None]
        hidden = self.draft_forward(self.embeddings(block), new_taps, input_pos)[:, 1:]
        logits = self.lm_head(hidden).float()
        unary, candidates = torch.topk(logits, self.draft.config.selector_top_k)
        if self.draft_vocab is not None:
            candidates = torch.index_select(
                self.draft_vocab, 0, candidates.reshape(-1)
            ).view(candidates.shape)
        scores = self.draft.candidate_selector(candidates, unary, hidden, block[:, 0])
        coverage = torch.logsumexp(unary, dim=-1) - torch.logsumexp(logits, dim=-1)
        return candidates[0], scores[0], coverage[0]

    def forward(
        self, anchor: torch.Tensor, new_taps: torch.Tensor, input_pos: torch.Tensor
    ) -> torch.Tensor:
        candidates, scores, _ = self.lattice(anchor, new_taps, input_pos)
        previous = torch.zeros(1, dtype=torch.long, device=anchor.device)
        chosen = []
        for step in range(scores.shape[0]):
            previous = torch.index_select(scores[step], 0, previous).argmax(-1)
            chosen.append(torch.index_select(candidates[step], 0, previous))
        return torch.cat(chosen)

    def draft_forward(
        self,
        noise_embedding: torch.Tensor,
        target_hidden: torch.Tensor,
        input_pos: torch.Tensor,
    ) -> torch.Tensor:
        draft = self.draft
        ctx = draft.hidden_norm(draft.fc(target_hidden))
        n_new = ctx.shape[1]
        ctx_start = input_pos[0].item()
        torch._check_is_size(ctx_start)
        torch._check(ctx_start + n_new <= self.max_context_len)
        total_ctx = ctx_start + n_new
        total_len = total_ctx + noise_embedding.shape[1]
        freqs = torch.outer(
            torch.arange(total_len, device=input_pos.device, dtype=torch.float32),
            self.inv_freq.to(input_pos.device),
        )
        cos = torch.cos(freqs).unsqueeze(0).unsqueeze(0)
        sin = torch.sin(freqs).unsqueeze(0).unsqueeze(0)
        x = noise_embedding
        for layer in draft.layers:
            x = layer(x, ctx, cos, sin, ctx_start, total_ctx)
        return draft.norm(x)


class DraftLattice(DraftProposer):
    """Like ``DraftProposer``, but returns the selector's whole lattice for tree
    verification: the top-k candidates of each drafted position
    ``[block_size - 1, k]`` and the log-probability of each candidate given the
    previous position's ``[block_size - 1, k, k]`` (row 0 of the first position
    is given the anchor).
    """

    def forward(
        self, anchor: torch.Tensor, new_taps: torch.Tensor, input_pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        candidates, scores, coverage = self.lattice(anchor, new_taps, input_pos)
        # The softmax alone is over the k candidates, so it overrates positions
        # where the right token may not be among them.
        log_probs = torch.log_softmax(scores.float(), dim=-1)
        return candidates, log_probs + coverage[:, None, None]


def reduced_lm_head(weight: torch.Tensor, draft_vocab: torch.Tensor) -> nn.Linear:
    """An LM head over ``draft_vocab`` only, from the rows of an unquantized
    ``[vocab, dim]`` output (or tied embedding) weight."""
    head = nn.Linear(weight.shape[1], draft_vocab.numel(), bias=False)
    head.weight = nn.Parameter(weight.detach()[draft_vocab.long()].clone())
    return head.to(weight.dtype)
