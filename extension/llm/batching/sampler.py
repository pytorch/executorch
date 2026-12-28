# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Exportable per-row token sampler for batched decoding.

A batched step yields one logits row per sequence that samples, each with its
own policy. ``BatchSampler`` draws all of them in one call so the logits never
leave the device: an exporter adds it as a method next to the forward methods
and keeps the forward's logits output and the sampler's inputs device-resident
(``PropagateDeviceConfig``), and the runtime copies back only ``[R]`` tokens.

Each row samples softmax(logits / temperature):

- temperature 0 is exact argmax of the raw logits;
- without top-k or top-p, the token is the Gumbel-max sample of
  ``logits / temperature`` under noise keyed by the row's seed, the position
  it samples and the token (:func:`gumbel_noise`), so a seed reproduces the
  generation however its requests are batched, with no vocabulary sort;
- with top-k (0 < k < vocab) or else top-p (0 < p < 1), the row samples the
  kept prefix of the descending-probability order, keeping the tokens up to
  and including the one where the cumulative probability first exceeds p, as
  the host sampler in ``extension/llm/sampler/sampler.cpp`` does, with the
  uniform ``coin`` the runtime draws from the sequence's seeded generator.
  Only a step with such a row sorts the vocabulary.

With ``top_k_then_top_p`` a row that sets both applies both: top-k first,
then top-p over the renormalized top-k distribution, keeping each token whose
preceding mass is still below p times the kept mass (the smallest prefix
reaching p). A row that sets only top-k samples as by default. A row that sets
only top-p takes the same exclusive cutoff, so it can differ from the default
where the preceding mass lands on p or within float32 rounding of it.

Both modes apply the temperature before the cuts. Applying it after the cuts
instead can change the tokens top-p keeps; top-k keeps the same tokens at
every positive temperature.

``params`` packs each row's policy as float32 ``[temperature, top_p, top_k,
coin]`` and ``keys`` its int64 ``[seed, position]``, so a step uploads two
small tensors. Ties between equal probabilities break toward the lower token
id (stable sort), which the host's ``std::partial_sort`` does not specify.

In ``sample_rows`` only rows that need the descending order of the whole
vocabulary sort it: rows with top-p and no top-k, or a top-k above
``FAST_TOP_K``, and the sort runs only on steps that have such a row. A row
with a top-k up to ``FAST_TOP_K`` takes its candidates from per-tile top-k
passes, ranks them among themselves and maps the drawn rank back to a token id
with the same tie-breaking, so it draws what the sorted path would.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

PARAM_TEMPERATURE = 0
PARAM_TOP_P = 1
PARAM_TOP_K = 2
PARAM_COIN = 3
NUM_PARAMS = 4

FAST_TOP_K = 64
# Top-k candidates come from per-tile top-k passes: tiles of this many
# probabilities first, then groups of up to TOP_K_TILE candidates (the widest
# row the CUDA backend's Triton top-k kernel takes).
FIRST_TOP_K_TILE = 512
TOP_K_TILE = 4096
# Scans over the vocabulary run per tile of this many tokens, then over tiles.
SCAN_TILE = 512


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

    One graph serves every temperature: a zero temperature returns the scores
    unchanged, so the argmax is greedy, and positive temperatures below 1e-6
    count as 1e-6. Centering before dividing keeps the noise visible at tiny
    temperatures and finite at huge ones.
    """
    scores = scores.float()
    sampled = temperature > 0.0
    safe = torch.where(
        sampled, temperature.clamp(min=1e-6), torch.ones_like(temperature)
    )
    centered = scores - scores.amax(dim=-1, keepdim=True)
    return torch.where(sampled, centered / safe + noise, scores)


def argmax_last_dim(values: torch.Tensor) -> torch.Tensor:
    """``values.argmax(dim=-1, keepdim=True)`` as two reductions.

    Ties and NaN resolve as in ``torch.argmax``: the first index of the maximum
    wins within each tile, and the first such tile wins across tiles.
    """
    vocab = values.shape[-1]
    tile = _argmax_tile(vocab)
    tiles = -(-vocab // tile)
    padded = F.pad(values, (0, tiles * tile - vocab), value=float("-inf"))
    # Not reshape(-1, vocab).view(-1, tiles, tile): Inductor's pointless-view-pair
    # check guards a dynamic leading size to `tiles` when their example sizes match.
    tile_max, tile_arg = padded.unflatten(-1, (tiles, tile)).max(dim=-1)
    best_tile = tile_max.argmax(dim=-1, keepdim=True)
    # A masked sum, not `gather`: Inductor guards an indirect load with a
    # device-side assert, whose first launch stalls the first prefill.
    tile_ids = torch.arange(tiles, device=values.device)
    offset = torch.where(tile_ids == best_tile, tile_arg, 0).sum(dim=-1, keepdim=True)
    return best_tile * tile + offset


def _argmax_tile(vocab: int) -> int:
    """The power of two at or above sqrt(vocab).

    A single [B, V] argmax runs on one thread block per row. About sqrt(V)
    tiles of about sqrt(V) entries give the first reduction enough thread blocks
    and leave the second one short, for any vocabulary; the split depends on V
    alone, and Inductor picks each reduction's launch configuration for the GPU.
    """
    return 1 << math.isqrt(max(vocab - 1, 0)).bit_length()


def _probabilities(logits: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
    temperature = params[:, PARAM_TEMPERATURE : PARAM_TEMPERATURE + 1]
    safe_temperature = torch.where(
        temperature > 0.0, temperature, torch.ones_like(temperature)
    )
    return torch.softmax(logits / safe_temperature, dim=-1)


def _filter(
    probabilities: torch.Tensor,
    params: torch.Tensor,
    use_top_k: torch.Tensor,
    use_top_p: torch.Tensor,
    top_k_then_top_p: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns the descending order of ``probabilities`` (values and token ids)
    and the kept prefix of that order, for the ``_use_cuts`` masks."""
    vocab_size = probabilities.shape[-1]
    top_p = params[:, PARAM_TOP_P : PARAM_TOP_P + 1]
    top_k = params[:, PARAM_TOP_K : PARAM_TOP_K + 1]
    sorted_probabilities, sorted_indices = torch.sort(
        probabilities, dim=-1, descending=True, stable=True
    )
    ranks = torch.arange(vocab_size, device=probabilities.device).unsqueeze(0)
    if top_k_then_top_p:
        in_top_k = ~use_top_k | (ranks < top_k)
        top_k_probabilities = torch.where(
            in_top_k, sorted_probabilities, torch.zeros_like(sorted_probabilities)
        )
        top_k_cumulative = torch.cumsum(top_k_probabilities, dim=-1)
        in_nucleus = (
            top_k_cumulative - top_k_probabilities
        ) < top_p * top_k_cumulative[:, -1:]
        kept = in_top_k & (~use_top_p | in_nucleus)
    else:
        cumulative = torch.cumsum(sorted_probabilities, dim=-1)
        # The kept prefix of the sorted distribution: k tokens for top-k; for
        # top-p, every token whose preceding mass has not yet exceeded p.
        kept = torch.where(
            use_top_k,
            ranks < top_k,
            torch.where(use_top_p, (cumulative - sorted_probabilities) <= top_p, True),
        )
    return sorted_probabilities, sorted_indices, kept


def _use_cuts(
    params: torch.Tensor, vocab_size: int, top_k_then_top_p: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """``[R, 1]`` masks of the rows that cut with top-k and with top-p. Every
    path takes its cuts from these masks, so a top-k or top-p outside its
    range (NaN included) disables that cut everywhere."""
    top_p = params[:, PARAM_TOP_P : PARAM_TOP_P + 1]
    top_k = params[:, PARAM_TOP_K : PARAM_TOP_K + 1]
    use_top_k = (top_k > 0.0) & (top_k < vocab_size)
    use_top_p = (top_p > 0.0) & (top_p < 1.0)
    if not top_k_then_top_p:
        use_top_p = use_top_p & ~use_top_k
    return use_top_k, use_top_p


def _tiles(values: torch.Tensor, tile: int, fill: float) -> torch.Tensor:
    """``[R, N]`` as ``[R, ceil(N / tile), tile]``, padded with ``fill``."""
    width = values.shape[-1]
    tiles = -(-width // tile)
    padded = F.pad(values, (0, tiles * tile - width), value=fill)
    return padded.unflatten(-1, (tiles, tile))


def _top_probabilities(probabilities: torch.Tensor, count: int) -> torch.Tensor:
    """The ``count`` largest values of each row, in no particular order."""
    candidates = probabilities
    tile = max(FIRST_TOP_K_TILE, count)
    while candidates.shape[-1] > tile:
        candidates = (
            _tiles(candidates, tile, -1.0)
            .topk(count, dim=-1, sorted=False)
            .values.flatten(-2)
        )
        tile = TOP_K_TILE
    return candidates.topk(count, dim=-1, sorted=False).values


def _cumsum(values: torch.Tensor) -> torch.Tensor:
    """``torch.cumsum(values, -1)`` over ``[R, V]`` as a scan within tiles plus
    a scan over the tile sums: a single scan over the vocabulary runs on one
    thread block per row."""
    vocab_size = values.shape[-1]
    if vocab_size <= SCAN_TILE:
        return torch.cumsum(values, dim=-1)
    tiles = _tiles(values, SCAN_TILE, 0)
    within = torch.cumsum(tiles, dim=-1)
    totals = within[..., -1]
    before = torch.cumsum(totals, dim=-1) - totals
    return (within + before.unsqueeze(-1)).flatten(-2)[:, :vocab_size]


def _fast_cut(
    candidates: torch.Tensor, params: torch.Tensor, use_top_p: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Orders ``[R, C]`` candidate probabilities and cuts them.

    Returns the candidates in descending order and the kept prefix, computed
    as the sorted path computes the head of the sorted vocabulary.
    """
    count = candidates.shape[-1]
    slots = torch.arange(count, device=candidates.device)
    before, after = candidates.unsqueeze(-1), candidates.unsqueeze(-2)
    precedes = (before > after) | (
        (before == after) & (slots.unsqueeze(-1) < slots.unsqueeze(0))
    )
    position = precedes.sum(dim=-2)
    # Places each candidate at its position without an indirect store.
    ordered = torch.where(
        position.unsqueeze(-2) == slots.unsqueeze(-1), candidates.unsqueeze(-2), 0.0
    ).sum(dim=-1)
    top_k = params[:, PARAM_TOP_K : PARAM_TOP_K + 1]
    top_p = params[:, PARAM_TOP_P : PARAM_TOP_P + 1]
    in_top_k = slots < top_k
    top_k_values = torch.where(in_top_k, ordered, torch.zeros_like(ordered))
    cumulative = torch.cumsum(top_k_values, dim=-1)
    in_nucleus = (cumulative - top_k_values) < top_p * cumulative[:, -1:]
    return ordered, in_top_k & (~use_top_p | in_nucleus)


def _nth_equal(
    probabilities: torch.Tensor, value: torch.Tensor, occurrence: torch.Tensor
) -> torch.Tensor:
    """The id of the ``occurrence``-th (from 0) token of each row equal to
    ``value``, ``[R]``."""
    equal = probabilities == value
    count = equal.to(torch.int32)
    before = _cumsum(count) - count
    ids = torch.arange(probabilities.shape[-1], device=probabilities.device)
    match = equal & (before == occurrence)
    return torch.where(match, ids, torch.zeros_like(ids)).sum(dim=-1)


def _fast_draw(
    probabilities: torch.Tensor,
    candidates: torch.Tensor,
    params: torch.Tensor,
    use_top_p: torch.Tensor,
) -> torch.Tensor:
    """Draws a top-k row (k up to ``FAST_TOP_K``) as the sorted path would,
    from its ``_top_probabilities`` candidates."""
    count = candidates.shape[-1]
    ordered, kept = _fast_cut(candidates, params, use_top_p)
    ranks = torch.arange(count, device=probabilities.device)
    coin = params[:, PARAM_COIN : PARAM_COIN + 1]
    kept_cumulative = torch.cumsum(
        torch.where(kept, ordered, torch.zeros_like(ordered)), dim=-1
    )
    # First kept position whose cumulative mass passes coin * mass, else the
    # last kept one with mass (a coin of 1, or rounding).
    passes = kept & (coin * kept_cumulative[:, -1:] < kept_cumulative)
    first = torch.where(passes, ranks, torch.full_like(ranks, count)).amin(
        dim=-1, keepdim=True
    )
    last = torch.where(kept & (ordered > 0.0), ranks, torch.zeros_like(ranks)).amax(
        dim=-1, keepdim=True
    )
    chosen = torch.where(first < count, first, last)
    value = torch.where(ranks == chosen, ordered, 0.0).sum(dim=-1, keepdim=True)
    # Equal probabilities break toward the lower token id.
    occurrence = ((ordered == value) & (ranks < chosen)).sum(dim=-1, keepdim=True)
    return _nth_equal(probabilities, value, occurrence)


def _sorted_draw(
    probabilities: torch.Tensor,
    params: torch.Tensor,
    use_top_k: torch.Tensor,
    use_top_p: torch.Tensor,
    top_k_then_top_p: bool,
) -> torch.Tensor:
    """Draws every row from the sorted vocabulary."""
    vocab_size = probabilities.shape[-1]
    sorted_probabilities, sorted_indices, kept = _filter(
        probabilities, params, use_top_k, use_top_p, top_k_then_top_p
    )
    ranks = torch.arange(vocab_size, device=probabilities.device).unsqueeze(0)
    coin = params[:, PARAM_COIN : PARAM_COIN + 1]
    kept_probabilities = torch.where(
        kept, sorted_probabilities, torch.zeros_like(sorted_probabilities)
    )
    kept_cumulative = torch.cumsum(kept_probabilities, dim=-1)
    kept_mass = kept_cumulative[:, -1:]
    # First kept position whose cumulative mass passes coin * mass, else the
    # last kept one with mass (a coin of 1, or rounding).
    passes = kept & (coin * kept_mass < kept_cumulative)
    # No arithmetic with Python scalars: inside `torch.cond` the CUDA backend
    # fails to trace the tensor constants Edge lifts them to.
    last_kept = torch.where(
        kept & (sorted_probabilities > 0.0), ranks, torch.zeros_like(ranks)
    ).amax(dim=-1, keepdim=True)
    first_pass = torch.where(passes, ranks, torch.full_like(ranks, vocab_size)).amin(
        dim=-1, keepdim=True
    )
    sorted_choice = torch.where(first_pass < vocab_size, first_pass, last_kept)
    # A masked sum, not `gather`: tracing a gather inside `torch.cond` for the
    # CUDA backend fails.
    return torch.where(ranks == sorted_choice, sorted_indices, 0).sum(dim=-1)


def _routes(
    params: torch.Tensor, use_top_k: torch.Tensor, use_top_p: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``[R, 1]`` masks: rows drawn from the top-k candidates, rows that need
    the sorted vocabulary, and rows that cut at all."""
    top_k = params[:, PARAM_TOP_K : PARAM_TOP_K + 1]
    fast = use_top_k & (top_k <= FAST_TOP_K)
    truncates = use_top_k | use_top_p
    return fast, truncates & ~fast, truncates


def sample_rows(
    logits: torch.Tensor,
    params: torch.Tensor,
    keys: torch.Tensor,
    *,
    top_k_then_top_p: bool = False,
) -> torch.Tensor:
    """Draws one token per row of ``logits`` ``[R, V]``; returns int64 ``[R]``.

    ``params`` is float32 ``[R, 4]`` and ``keys`` int64 ``[R, 2]``, as the
    module docstring describes. The ``torch.cond`` predicate is read back to
    the host, so the method cannot be captured in a CUDA graph.
    """
    vocab_size = logits.shape[-1]
    logits = logits.float()
    temperature = params[:, PARAM_TEMPERATURE : PARAM_TEMPERATURE + 1]
    tokens = torch.arange(vocab_size, device=logits.device)
    noise = gumbel_noise(keys[:, :1], keys[:, 1:], tokens)
    # Greedy rows and sampled rows without a cut.
    untruncated = argmax_last_dim(gumbel_scores(logits, temperature, noise)).squeeze(-1)
    probabilities = _probabilities(logits, params)
    use_top_k, use_top_p = _use_cuts(params, vocab_size, top_k_then_top_p)
    fast, slow, truncates = _routes(params, use_top_k, use_top_p)
    sampled_cut = (temperature > 0.0) & truncates

    # Only the sorted path sits inside `torch.cond`: Inductor miscompiles the
    # candidate path in a `cond` branch, and the CUDA backend swaps its Triton
    # top-k in only in the method's own graph. The branch recomputes the
    # softmax: the CUDA sort shim refuses the strides a `cond` operand can
    # arrive with.
    def sorted_rows(
        logits: torch.Tensor,
        params: torch.Tensor,
        use_top_k: torch.Tensor,
        use_top_p: torch.Tensor,
    ) -> torch.Tensor:
        return _sorted_draw(
            _probabilities(logits, params),
            params,
            use_top_k,
            use_top_p,
            top_k_then_top_p,
        )

    def no_rows(
        logits: torch.Tensor,
        params: torch.Tensor,
        use_top_k: torch.Tensor,
        use_top_p: torch.Tensor,
    ) -> torch.Tensor:
        return torch.zeros_like(logits[:, 0], dtype=torch.int64)

    sorted_tokens = torch.cond(
        (slow & sampled_cut).any(),
        sorted_rows,
        no_rows,
        (logits, params, use_top_k, use_top_p),
    )
    candidates = _top_probabilities(probabilities, min(FAST_TOP_K, vocab_size))
    fast_tokens = _fast_draw(probabilities, candidates, params, use_top_p)
    truncated = torch.where(fast.squeeze(-1), fast_tokens, sorted_tokens)
    return torch.where(sampled_cut.squeeze(-1), truncated, untruncated)


def sampling_probabilities(
    logits: torch.Tensor,
    params: torch.Tensor,
    *,
    top_k_then_top_p: bool = False,
    greedy: torch.Tensor | None = None,
) -> torch.Tensor:
    """The ``[R, V]`` distribution ``sample_rows`` draws each row from: the
    kept tokens renormalized, or one-hot argmax at temperature 0. A caller
    that already has the ``[R]`` argmax tokens passes them as ``greedy``.

    It cuts every row from the sorted vocabulary: lowered for CUDA, the
    verifiers and ``dflash_sample_tokens`` hit an illegal address during
    autotuning when the distribution comes out of ``torch.cond``.
    """
    logits = logits.float()
    if greedy is None:
        greedy = argmax_last_dim(logits).squeeze(-1)
    use_top_k, use_top_p = _use_cuts(params, logits.shape[-1], top_k_then_top_p)
    sorted_probabilities, sorted_indices, kept = _filter(
        _probabilities(logits, params), params, use_top_k, use_top_p, top_k_then_top_p
    )
    kept_probabilities = torch.where(
        kept, sorted_probabilities, torch.zeros_like(sorted_probabilities)
    )
    kept_probabilities = kept_probabilities / kept_probabilities.sum(
        dim=-1, keepdim=True
    )
    probabilities = torch.zeros_like(kept_probabilities).scatter(
        -1, sorted_indices, kept_probabilities
    )
    one_hot = torch.nn.functional.one_hot(greedy, num_classes=logits.shape[-1]).to(
        probabilities.dtype
    )
    stochastic = params[:, PARAM_TEMPERATURE : PARAM_TEMPERATURE + 1] > 0.0
    return torch.where(stochastic, probabilities, one_hot)


class BatchSampler(nn.Module):
    """``(logits [R, V], params [R, 4] float32, keys [R, 2] int64) -> [R] int64``."""

    def __init__(self, top_k_then_top_p: bool = False) -> None:
        super().__init__()
        self.top_k_then_top_p = top_k_then_top_p

    def forward(
        self, logits: torch.Tensor, params: torch.Tensor, keys: torch.Tensor
    ) -> torch.Tensor:
        return sample_rows(logits, params, keys, top_k_then_top_p=self.top_k_then_top_p)


class BatchArgmax(nn.Module):
    """``logits [R, V] -> tokens [R] int64``: the greedy-only sampler.

    A step whose rows are all greedy needs no sort over the vocabulary; a
    runtime may call this instead of ``BatchSampler`` for such steps.
    """

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return argmax_last_dim(logits.float()).squeeze(-1)
