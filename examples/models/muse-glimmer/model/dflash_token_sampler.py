# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Exportable DFlash sampling.

The CUDA methods sample draft proposals and verify them against the target.
For sampled requests without top-k or top-p, DFlash2 drafts, verification and
target rows share Gumbel noise keyed by seed, position and token, and a
proposal is accepted when it equals the target's Gumbel-max sample. Requests with top-k
or top-p are verified by rejection sampling, which uses the filtering and
inverse-CDF rules in ``runtime/engine/sampling.h``. The DFlash2 sampler walks
conditional scores in predecessor order, as in
``runtime/engine/dflash2_sampling.h``.
"""

from __future__ import annotations

import torch
from executorch.examples.models.muse_glimmer.source_transformations.sampler import (
    argmax_last_dim,
)
from torch import nn


def sampling_probabilities(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    *,
    batching_policy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns ``[R, V]`` filtered probabilities and ``[R]`` argmax tokens."""
    vocab_size = logits.shape[-1]
    logits = logits.float()
    greedy_tokens = torch.argmax(logits, dim=-1)

    safe_temperature = torch.where(
        temperature > 0.0, temperature, torch.ones_like(temperature)
    )
    sorted_logits, sorted_indices = torch.sort(
        logits / safe_temperature, dim=-1, descending=True, stable=True
    )
    ranks = torch.arange(vocab_size, device=logits.device)
    effective_top_k = torch.where(
        (top_k > 0) & (top_k < vocab_size), top_k, torch.full_like(top_k, vocab_size)
    )
    sorted_logits = torch.where(
        ranks < effective_top_k,
        sorted_logits,
        torch.full_like(sorted_logits, float("-inf")),
    )
    sorted_probabilities = torch.softmax(sorted_logits, dim=-1)

    mass_before_token = (
        torch.cumsum(sorted_probabilities, dim=-1) - sorted_probabilities
    )
    top_p_enabled = (top_p > 0.0) & (top_p < 1.0)
    if batching_policy:
        # Match BatchSampler's top-k precedence and inclusive nucleus cutoff.
        top_p_enabled = top_p_enabled & ~((top_k > 0) & (top_k < vocab_size))
        nucleus = mass_before_token <= top_p
    else:
        nucleus = mass_before_token < top_p
    sorted_probabilities = torch.where(
        ~top_p_enabled | nucleus,
        sorted_probabilities,
        torch.zeros_like(sorted_probabilities),
    )
    sorted_probabilities = sorted_probabilities / sorted_probabilities.sum(
        dim=-1, keepdim=True
    )
    probabilities = torch.zeros_like(sorted_probabilities).scatter(
        -1, sorted_indices, sorted_probabilities
    )

    greedy_probabilities = torch.nn.functional.one_hot(
        greedy_tokens, num_classes=vocab_size
    ).to(probabilities.dtype)
    probabilities = torch.where(temperature > 0.0, probabilities, greedy_probabilities)
    return probabilities, greedy_tokens


def categorical_sample(
    probabilities: torch.Tensor, uniforms: torch.Tensor
) -> torch.Tensor:
    """First token whose inclusive CDF reaches the row's uniform."""
    cumulative = torch.cumsum(probabilities, dim=-1)
    return torch.sum(
        cumulative < uniforms.unsqueeze(-1), dim=-1, dtype=torch.int64
    ).clamp(max=probabilities.shape[-1] - 1)


def strict_categorical_sample(
    probabilities: torch.Tensor, uniforms: torch.Tensor
) -> torch.Tensor:
    """First supported token whose CDF exceeds the uniform, else the last one."""
    vocab_size = probabilities.shape[-1]
    supported = probabilities > 0.0
    token_ids = torch.arange(vocab_size, device=probabilities.device)
    crossing = torch.where(
        supported & (torch.cumsum(probabilities, dim=-1) > uniforms.unsqueeze(-1)),
        token_ids,
        torch.full_like(token_ids, vocab_size),
    ).amin(dim=-1)
    last_supported = torch.where(
        supported, token_ids, torch.zeros_like(token_ids)
    ).amax(dim=-1)
    return torch.where(crossing < vocab_size, crossing, last_supported)


def sample_tokens(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    uniforms: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    probabilities, greedy_tokens = sampling_probabilities(
        logits, temperature, top_k, top_p
    )
    tokens = torch.where(
        temperature > 0.0, categorical_sample(probabilities, uniforms), greedy_tokens
    )
    return tokens, probabilities


def verify_speculative(
    target_logits: torch.Tensor,
    draft_probabilities: torch.Tensor,
    candidates: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    draft_argmax: torch.Tensor,
    accept_uniforms: torch.Tensor,
    correction_uniform: torch.Tensor,
) -> torch.Tensor:
    """Verifies ``R`` proposals against ``R + 1`` target rows.

    Returns ``[committed_count, correction_token, *candidates]`` so the host
    reads one cycle result with a single copy.
    """
    num_proposals = draft_probabilities.shape[0]
    target_probabilities, target_greedy = sampling_probabilities(
        target_logits, temperature, top_k, top_p
    )
    proposals = candidates[1:]
    proposal_index = proposals.unsqueeze(-1)
    p = target_probabilities[:num_proposals].gather(-1, proposal_index).squeeze(-1)
    q = torch.where(
        draft_argmax,
        torch.ones_like(p),
        draft_probabilities.gather(-1, proposal_index).squeeze(-1),
    )
    acceptance = torch.where(q > 0.0, torch.clamp(p / q, max=1.0), torch.ones_like(p))
    accepted = torch.where(
        temperature > 0.0,
        accept_uniforms < acceptance,
        target_greedy[:num_proposals] == proposals,
    )

    rows = torch.arange(num_proposals, device=candidates.device)
    # Row of the first rejection, or num_proposals (the bonus row) if none.
    decision_row = (
        torch.where(accepted, torch.full_like(rows, num_proposals), rows)
        .amin()
        .reshape(1)
    )
    rejected = decision_row < num_proposals
    proposal_row = decision_row.clamp(max=num_proposals - 1)

    row_target = target_probabilities.index_select(0, decision_row).squeeze(0)
    row_draft = draft_probabilities.index_select(0, proposal_row).squeeze(0)

    excluded = row_target.scatter(0, proposals.index_select(0, proposal_row), 0.0)
    excluded_sum = excluded.sum()
    excluded = excluded / torch.where(
        excluded_sum > 0.0, excluded_sum, torch.ones_like(excluded_sum)
    )
    residual = torch.clamp_min(row_target - row_draft, 0.0)
    residual_sum = residual.sum()
    residual = torch.where(
        residual_sum > 0.0,
        residual
        / torch.where(residual_sum > 0.0, residual_sum, torch.ones_like(residual_sum)),
        row_target,
    )

    rejection_correction = torch.where(
        draft_argmax,
        strict_categorical_sample(excluded.unsqueeze(0), correction_uniform),
        categorical_sample(residual.unsqueeze(0), correction_uniform),
    )
    stochastic_correction = torch.where(
        rejected,
        rejection_correction,
        categorical_sample(row_target.unsqueeze(0), correction_uniform),
    )
    correction = torch.where(
        temperature > 0.0,
        stochastic_correction,
        target_greedy.index_select(0, decision_row),
    )
    return torch.cat([decision_row + 1, correction, candidates])


def verify_owners(
    target_logits: torch.Tensor,
    candidates: torch.Tensor,
    params: torch.Tensor,
) -> torch.Tensor:
    """Verifies each owner's greedy draft block against its target rows.

    ``target_logits`` is ``[O, W, V]`` and ``candidates`` ``[O, W]``: the anchor
    then ``W - 1`` proposals. ``params`` is float32 ``[O, W + 3]``: temperature,
    top_k, top_p, ``W - 1`` acceptance uniforms, then one correction uniform.
    Greedy proposals have q = 1, so a proposal is accepted with its target
    probability and a rejection resamples the target without that token.
    Returns int64 ``[O, 2]``: accepted proposals and the correction or bonus.
    """
    owners, width, vocab_size = target_logits.shape
    rows = owners * width

    def per_row(column: int) -> torch.Tensor:
        return params[:, column : column + 1].expand(owners, width).reshape(rows, 1)

    probabilities, greedy = sampling_probabilities(
        target_logits.reshape(rows, vocab_size),
        per_row(0),
        per_row(1),
        per_row(2),
        batching_policy=True,
    )
    probabilities = probabilities.view(owners, width, vocab_size)
    greedy = greedy.view(owners, width)
    proposals = candidates[:, 1:]
    stochastic = params[:, 0] > 0.0
    proposal_probability = (
        probabilities[:, :-1].gather(-1, proposals.unsqueeze(-1)).squeeze(-1)
    )
    accepted = torch.where(
        stochastic.unsqueeze(-1),
        params[:, 3:-1] < proposal_probability,
        greedy[:, :-1] == proposals,
    )
    count = torch.cumprod(accepted.to(torch.int64), dim=1).sum(dim=1)
    decision = count.view(owners, 1, 1).expand(owners, 1, vocab_size)
    row = probabilities.gather(1, decision).squeeze(1)
    excluded_token = proposals.gather(1, count.clamp(max=width - 2).unsqueeze(1))
    excluded = row.scatter(1, excluded_token, 0.0)
    excluded_sum = excluded.sum(dim=-1, keepdim=True)
    excluded = excluded / torch.where(
        excluded_sum > 0.0, excluded_sum, torch.ones_like(excluded_sum)
    )
    coin = params[:, -1]
    sampled = torch.where(
        count < width - 1,
        strict_categorical_sample(excluded, coin),
        strict_categorical_sample(row, coin),
    )
    correction = torch.where(
        stochastic, sampled, greedy.gather(1, count.unsqueeze(1)).squeeze(1)
    )
    return torch.stack([count, correction], dim=1)


def verify_owners_greedy(
    target_logits: torch.Tensor, candidates: torch.Tensor
) -> torch.Tensor:
    """``verify_owners`` at temperature 0, without sorting the vocabulary."""
    greedy = argmax_last_dim(target_logits.float()).squeeze(-1)
    accepted = greedy[:, :-1] == candidates[:, 1:]
    count = torch.cumprod(accepted.to(torch.int64), dim=1).sum(dim=1)
    return torch.stack([count, greedy.gather(1, count.unsqueeze(1)).squeeze(1)], 1)


_MASK32 = 0xFFFFFFFF


def _mul32(value: torch.Tensor, factor: int) -> torch.Tensor:
    """``value * factor`` modulo 2**32, with no int64 intermediate overflow."""
    low = (value & 0xFFFF) * factor
    high = ((value >> 16) * factor) & 0xFFFF
    return (low + (high << 16)) & _MASK32


def _mix32(value: torch.Tensor) -> torch.Tensor:
    """MurmurHash3's 32-bit finalizer."""
    value = value ^ (value >> 16)
    value = _mul32(value, 0x85EBCA6B)
    value = value ^ (value >> 13)
    value = _mul32(value, 0xC2B2AE35)
    return value ^ (value >> 16)


def gumbel_noise(
    seed: torch.Tensor, position: torch.Tensor, token: torch.Tensor
) -> torch.Tensor:
    """Standard Gumbel noise keyed by a session seed, absolute position and token.

    The int64 arguments broadcast together; ``seed`` carries the session's
    64-bit seed bit for bit. Two lanes each mix the position with a different
    combination of the seed halves, so seeds sharing a half get neither equal
    nor XOR-shifted rows. A row is a bijection of the token.
    """
    key = _mix32(seed & _MASK32)
    low = _mix32(key ^ (position & _MASK32))
    high = _mix32(
        (
            _mix32(_mix32(((seed >> 32) & _MASK32) ^ 0x9E3779B9) ^ (position & _MASK32))
            + key
        )
        & _MASK32
    )
    bits = _mix32((_mix32(low ^ token) + high) & _MASK32)
    # u = (bits + 0.5) / 2**32 lies strictly inside (0, 1). Upper-half draws
    # take log1p of the exact complement, so -log(u) stays accurate near 1.
    scale = 2.0**-32
    lower = -torch.log((bits.float() + 0.5) * scale)
    upper = -torch.log1p((((1 << 32) - bits).float() - 0.5) * -scale)
    return -torch.log(torch.where(bits < (1 << 31), lower, upper))


def gumbel_scores(
    scores: torch.Tensor, temperature: torch.Tensor, noise: torch.Tensor
) -> torch.Tensor:
    """Scores whose last-axis argmax samples softmax(scores / T).

    As in the solo sampler (``source_transformations/sampler.py``), one graph
    serves every temperature: a zero temperature returns the scores unchanged,
    so the argmax is greedy, and positive temperatures below 1e-6 count as
    1e-6. Centering before dividing keeps the noise visible at tiny
    temperatures and finite at huge ones.
    """
    scores = scores.float()
    sampled = temperature > 0.0
    safe = torch.where(
        sampled, temperature.clamp(min=1e-6), torch.ones_like(temperature)
    )
    centered = scores - scores.amax(dim=-1, keepdim=True)
    return torch.where(sampled, centered / safe + noise, scores)


def sample_rows_gumbel(
    logits: torch.Tensor, temperature: torch.Tensor, keys: torch.Tensor
) -> torch.Tensor:
    """Gumbel-max tokens for ``[R, V]`` logits.

    ``keys`` is int64 ``[R, 2]``: each row's seed and the position it samples.
    """
    tokens = torch.arange(logits.shape[-1], device=logits.device)
    noise = gumbel_noise(keys[:, :1], keys[:, 1:], tokens)
    scores = gumbel_scores(logits, temperature.unsqueeze(-1), noise)
    return argmax_last_dim(scores).squeeze(-1)


def verify_owners_gumbel(
    target_logits: torch.Tensor,
    candidates: torch.Tensor,
    temperature: torch.Tensor,
    keys: torch.Tensor,
) -> torch.Tensor:
    """Accepts each proposal that equals the target's Gumbel-max sample.

    Row ``i`` takes the target's Gumbel-max sample at position
    ``keys[:, 1] + i``, accepts the proposal equal to it, and emits it at the
    first mismatch or the bonus row. The noise for a position does not depend
    on whether earlier rows were emitted, so discarded rows reuse theirs next
    round and committed tokens follow softmax(logits / T). Returns int64
    ``[O, 2]`` like :func:`verify_owners`.
    """
    owners, width, vocab_size = target_logits.shape
    positions = keys[:, 1:] + torch.arange(width, device=keys.device)
    tokens = torch.arange(vocab_size, device=keys.device)
    noise = gumbel_noise(keys[:, :1, None], positions.unsqueeze(-1), tokens)
    scores = gumbel_scores(target_logits, temperature.view(owners, 1, 1), noise)
    return verify_owners_greedy(scores, candidates)


def dflash2_gumbel_scores(
    candidate_ids: torch.Tensor,
    scores: torch.Tensor,
    temperature: torch.Tensor,
    keys: torch.Tensor,
) -> torch.Tensor:
    """Couples DFlash2 conditional scores to :func:`verify_owners_gumbel`.

    ``candidate_ids`` is ``[O, N, K]`` and ``scores`` ``[O, N, K, K]``; step
    ``n`` proposes the token at position ``keys[:, 1] + n``.
    """
    owners, steps, _ = candidate_ids.shape
    positions = keys[:, 1:] + torch.arange(steps, device=keys.device)
    noise = gumbel_noise(keys[:, :1, None], positions.unsqueeze(-1), candidate_ids)
    return gumbel_scores(scores, temperature.view(owners, 1, 1, 1), noise.unsqueeze(2))


class DFlash2Sampler(nn.Module):
    """DFlash2 proposals; see :func:`dflash2_gumbel_scores`. T = 0 is greedy."""

    def forward(
        self,
        candidate_ids: torch.Tensor,
        scores: torch.Tensor,
        temperature: torch.Tensor,
        keys: torch.Tensor,
    ) -> torch.Tensor:
        """Return one token per owner and proposal, starting from the anchor."""
        return torch.ops.triton.dflash2_sample_argmax(
            candidate_ids,
            dflash2_gumbel_scores(candidate_ids, scores, temperature, keys),
        )


class DFlashTargetSampler(nn.Module):
    """Row sampler; see :func:`sample_rows_gumbel`. T = 0 is greedy.

    Samples coupled sessions' target rows outside verification.
    """

    def forward(
        self, logits: torch.Tensor, temperature: torch.Tensor, keys: torch.Tensor
    ) -> torch.Tensor:
        return sample_rows_gumbel(logits, temperature, keys)


class DFlashOwnerVerifier(nn.Module):
    """Batched draft verification; see :func:`verify_owners`."""

    def forward(
        self,
        target_logits: torch.Tensor,
        candidates: torch.Tensor,
        params: torch.Tensor,
    ) -> torch.Tensor:
        return verify_owners(target_logits, candidates, params)


class DFlashOwnerArgmaxVerifier(nn.Module):
    """Greedy batched draft verification; see :func:`verify_owners_greedy`."""

    def forward(
        self, target_logits: torch.Tensor, candidates: torch.Tensor
    ) -> torch.Tensor:
        return verify_owners_greedy(target_logits, candidates)


class DFlashOwnerGumbelVerifier(nn.Module):
    """Coupled batched draft verification; see :func:`verify_owners_gumbel`."""

    def forward(
        self,
        target_logits: torch.Tensor,
        candidates: torch.Tensor,
        temperature: torch.Tensor,
        keys: torch.Tensor,
    ) -> torch.Tensor:
        return verify_owners_gumbel(target_logits, candidates, temperature, keys)


class DFlashTokenSampler(nn.Module):
    """Samples ``[R, V]`` logits; returns ``[R]`` tokens and ``[R, V]`` probs."""

    def forward(
        self,
        logits: torch.Tensor,
        temperature: torch.Tensor,
        top_k: torch.Tensor,
        top_p: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        uniforms = torch.rand_like(logits[:, 0], dtype=torch.float32)
        return sample_tokens(logits, temperature, top_k, top_p, uniforms)


class DFlashSpeculativeVerifier(nn.Module):
    """Verifies ``R`` proposals; see :func:`verify_speculative`."""

    def forward(
        self,
        target_logits: torch.Tensor,
        draft_probabilities: torch.Tensor,
        candidates: torch.Tensor,
        temperature: torch.Tensor,
        top_k: torch.Tensor,
        top_p: torch.Tensor,
        draft_argmax: torch.Tensor,
    ) -> torch.Tensor:
        accept_uniforms = torch.rand_like(draft_probabilities[:, 0])
        correction_uniform = torch.rand_like(target_logits[:1, 0], dtype=torch.float32)
        return verify_speculative(
            target_logits,
            draft_probabilities,
            candidates,
            temperature,
            top_k,
            top_p,
            draft_argmax,
            accept_uniforms,
            correction_uniform,
        )
