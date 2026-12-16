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

By default it mirrors the host sampler in ``extension/llm/sampler/sampler.cpp``
row by row, so a runtime may use either:

- temperature 0 is exact argmax of the raw logits;
- otherwise softmax(logits / temperature), then top-k when 0 < k < vocab,
  else top-p when 0 < p < 1, else the full distribution;
- top-k and top-p sample in descending-probability order, keeping the tokens
  up to and including the one where the cumulative probability first exceeds
  p; the full distribution samples in token order;
- the uniform ``coin`` is an input, so the runtime draws it from the
  sequence's own seeded generator and a seed reproduces the generation.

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
coin]`` so a step uploads one small tensor. Ties between equal probabilities
break toward the lower token id (stable sort), which the host's
``std::partial_sort`` does not specify.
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
    # device-side assert, whose first launch stalls the method's first call.
    tile_ids = torch.arange(tiles, device=values.device)
    offset = torch.where(tile_ids == best_tile, tile_arg, 0).sum(dim=-1, keepdim=True)
    return best_tile * tile + offset


def _argmax_tile(vocab: int) -> int:
    """The power of two at or above sqrt(vocab).

    A single [R, V] argmax runs on one thread block per row, so a decode step
    that samples one row reads the whole vocabulary on one SM. About sqrt(V)
    tiles of about sqrt(V) entries give the first reduction enough thread blocks
    and leave the second one short, for any vocabulary; the split depends on V
    alone, and Inductor picks each reduction's launch configuration for the GPU.
    """
    return 1 << math.isqrt(max(vocab - 1, 0)).bit_length()


def _filter(
    logits: torch.Tensor, params: torch.Tensor, top_k_then_top_p: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns the softmax, its descending order (probabilities and token
    ids), the kept prefix of that order, and which rows truncate."""
    vocab_size = logits.shape[-1]
    temperature = params[:, PARAM_TEMPERATURE : PARAM_TEMPERATURE + 1]
    top_p = params[:, PARAM_TOP_P : PARAM_TOP_P + 1]
    top_k = params[:, PARAM_TOP_K : PARAM_TOP_K + 1]

    safe_temperature = torch.where(
        temperature > 0.0, temperature, torch.ones_like(temperature)
    )
    probabilities = torch.softmax(logits / safe_temperature, dim=-1)
    sorted_probabilities, sorted_indices = torch.sort(
        probabilities, dim=-1, descending=True, stable=True
    )
    ranks = torch.arange(vocab_size, device=logits.device).unsqueeze(0)

    use_top_k = (top_k > 0.0) & (top_k < vocab_size)
    top_p_in_range = (top_p > 0.0) & (top_p < 1.0)
    if top_k_then_top_p:
        use_top_p = top_p_in_range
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
        use_top_p = ~use_top_k & top_p_in_range
        cumulative = torch.cumsum(sorted_probabilities, dim=-1)
        # The kept prefix of the sorted distribution: k tokens for top-k; for
        # top-p, every token whose preceding mass has not yet exceeded p.
        kept = torch.where(
            use_top_k,
            ranks < top_k,
            torch.where(use_top_p, (cumulative - sorted_probabilities) <= top_p, True),
        )
    return (
        probabilities,
        sorted_probabilities,
        sorted_indices,
        kept,
        (use_top_k | use_top_p).squeeze(-1),
    )


def sample_rows(
    logits: torch.Tensor, params: torch.Tensor, *, top_k_then_top_p: bool = False
) -> torch.Tensor:
    """Draws one token per row of ``logits`` ``[R, V]``; returns int64 ``[R]``."""
    vocab_size = logits.shape[-1]
    logits = logits.float()
    stochastic = params[:, PARAM_TEMPERATURE] > 0.0
    coin = params[:, PARAM_COIN : PARAM_COIN + 1]
    greedy = argmax_last_dim(logits).squeeze(-1)
    probabilities, sorted_probabilities, sorted_indices, kept, truncates = _filter(
        logits, params, top_k_then_top_p
    )
    ranks = torch.arange(vocab_size, device=logits.device).unsqueeze(0)

    kept_probabilities = torch.where(
        kept, sorted_probabilities, torch.zeros_like(sorted_probabilities)
    )
    kept_cumulative = torch.cumsum(kept_probabilities, dim=-1)
    kept_mass = kept_cumulative[:, -1:]
    # First kept position whose cumulative mass passes coin * mass, else the
    # last kept one (rounding).
    passes = kept & (coin * kept_mass < kept_cumulative)
    last_kept = torch.sum(kept, dim=-1, keepdim=True) - 1
    first_pass = torch.where(passes, ranks, torch.full_like(ranks, vocab_size)).amin(
        dim=-1, keepdim=True
    )
    # The valid distribution always keeps a token. Explicit bounds also
    # protect Inductor's masked reduction lanes from an unused gather index.
    sorted_choice = torch.where(first_pass < vocab_size, first_pass, last_kept).clamp(
        min=0, max=vocab_size - 1
    )
    truncated = sorted_indices.gather(-1, sorted_choice).squeeze(-1)

    # The full distribution samples in token order, as the host does.
    full_cumulative = torch.cumsum(probabilities, dim=-1)
    full = torch.sum(full_cumulative <= coin, dim=-1).clamp(max=vocab_size - 1)

    sampled = torch.where(truncates, truncated, full)
    return torch.where(stochastic, sampled, greedy)


def sampling_probabilities(
    logits: torch.Tensor,
    params: torch.Tensor,
    *,
    top_k_then_top_p: bool = False,
    greedy: torch.Tensor | None = None,
) -> torch.Tensor:
    """The ``[R, V]`` distribution ``sample_rows`` draws each row from: the
    kept tokens renormalized, or one-hot argmax at temperature 0. A caller
    that already has the ``[R]`` argmax tokens passes them as ``greedy``."""
    logits = logits.float()
    if greedy is None:
        greedy = argmax_last_dim(logits).squeeze(-1)
    _, sorted_probabilities, sorted_indices, kept, _ = _filter(
        logits, params, top_k_then_top_p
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
    """``(logits [R, V], params [R, 4] float32) -> tokens [R] int64``."""

    def __init__(self, top_k_then_top_p: bool = False) -> None:
        super().__init__()
        self.top_k_then_top_p = top_k_then_top_p

    def forward(self, logits: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
        return sample_rows(logits, params, top_k_then_top_p=self.top_k_then_top_p)


class BatchArgmax(nn.Module):
    """``logits [R, V] -> tokens [R] int64``: the greedy-only sampler.

    A step whose rows are all greedy needs no sort over the vocabulary; a
    runtime may call this instead of ``BatchSampler`` for such steps.
    """

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return argmax_last_dim(logits.float()).squeeze(-1)
