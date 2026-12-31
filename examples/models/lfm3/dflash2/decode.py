# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Greedy decoding loops over a cached target and a DFlash2 proposer.

Both take plain callables so the same loop runs eager modules and the methods
of an exported program:

- ``target(tokens [1, S], input_pos [1]) -> (out, taps [1, S, T])`` where
  ``out`` is the logits ``[1, S, V]`` or the argmax tokens ``[1, S]``, with KV
  and convolution state that rolls back by position
  (see ``target.RewindableShortConv``).
- ``draft(anchor [1], new_taps [1, n, T], input_pos [1]) -> tokens [block - 1]``
  (see ``proposer.DraftProposer``).
"""

from collections.abc import Callable, Sequence

import torch

Target = Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
Draft = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def _pos(position: int) -> torch.Tensor:
    return torch.tensor([position], dtype=torch.long)


def check_context(prompt_len: int, max_new: int, block: int, max_context: int) -> None:
    """Raise unless ``max_new`` tokens after the prompt fit the caches.

    The last verification starts at the last committed position and writes
    ``block`` rows. Nothing checks this on the device: writes past the end of
    a cache are not reported.
    """
    needed = prompt_len + max_new + block - 1
    if needed > max_context:
        raise ValueError(
            f"{prompt_len} prompt tokens + {max_new} new tokens need {needed} "
            f"cache positions with block size {block}; the program has {max_context}"
        )


def _greedy(out: torch.Tensor) -> torch.Tensor:
    """Argmax tokens ``[S]`` from logits ``[1, S, V]`` or tokens ``[1, S]``."""
    return out[0].argmax(-1) if out.dim() == 3 else out[0]


def prefill(
    target: Target, prompt: Sequence[int], chunk: int
) -> tuple[int, torch.Tensor]:
    """Run the prompt in chunks; return the first generated token and the taps
    of every prompt position."""
    if not prompt:
        raise ValueError("empty prompt")
    taps = []
    for start in range(0, len(prompt), chunk):
        piece = torch.tensor([list(prompt[start : start + chunk])], dtype=torch.long)
        out, piece_taps = target(piece, _pos(start))
        taps.append(piece_taps)
    return int(_greedy(out)[-1]), torch.cat(taps, dim=1)


def plain_greedy(
    target: Target,
    prompt: Sequence[int],
    max_new: int,
    eos: set[int],
    chunk: int,
    max_context: int | None = None,
) -> list[int]:
    if max_context is not None:
        check_context(len(prompt), max_new, 1, max_context)
    token, _ = prefill(target, prompt, chunk)
    out = [token]
    while len(out) < max_new and out[-1] not in eos:
        step, _ = target(torch.tensor([[out[-1]]]), _pos(len(prompt) + len(out) - 1))
        out.append(int(_greedy(step)[-1]))
    return out


def speculative_greedy(
    target: Target,
    draft: Draft,
    prompt: Sequence[int],
    max_new: int,
    eos: set[int],
    chunk: int,
    max_context: int | None = None,
    block: int | None = None,
) -> tuple[list[int], list[int]]:
    """Return the generated tokens (equal to ``plain_greedy``) and the number
    of tokens committed per verification. With ``max_context`` and ``block``,
    first check that the generation fits the caches."""
    if max_context is not None and block is not None:
        check_context(len(prompt), max_new, block, max_context)
    token, new_taps = prefill(target, prompt, chunk)
    out, committed, draft_pos = [token], [], 0
    while len(out) < max_new and not eos.intersection(out):
        anchor_pos = len(prompt) + len(out) - 1
        anchor = torch.tensor([out[-1]], dtype=torch.long)
        proposal = draft(anchor, new_taps, _pos(draft_pos)).tolist()
        draft_pos = anchor_pos
        block = torch.tensor([[out[-1]] + proposal], dtype=torch.long)
        verified, taps = target(block, _pos(anchor_pos))
        greedy = _greedy(verified).tolist()
        accepted = 0
        while accepted < len(proposal) and proposal[accepted] == greedy[accepted]:
            accepted += 1
        out += proposal[:accepted] + [greedy[accepted]]
        # Taps of the anchor and the accepted tokens; rejected rows are dropped
        # and the next target call overwrites their state.
        new_taps = taps[:, : accepted + 1]
        committed.append(accepted + 1)
    for i, token in enumerate(out):
        if token in eos:
            out = out[: i + 1]
            break
    return out[:max_new], committed
