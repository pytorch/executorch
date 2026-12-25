# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""LFM3 target pieces for exported DFlash2 speculative decoding.

Speculative decoding verifies a block of drafted tokens in one target call and
then keeps only an accepted prefix. Attention KV caches roll back on their own:
the next call starts at the first rejected position and overwrites it, and the
causal mask hides anything later. LFM3's short convolutions do not, because
``ShortConv`` replaces its state with the tail of every call.

``RewindableShortConv`` makes the convolution roll back the same way. It
stores its inputs (the ``B * x`` rows) in a small ring indexed by absolute
position, like a KV cache, and reads the state for a call starting at ``p``
from positions ``p - L_cache + 1`` to ``p - 1``. A verification call writes
rows for its rejected tokens too, but they sit at positions the next call
overwrites before anything reads them. Plain decoding behaves exactly like
``ShortConv``, and rollback needs no extra method, input or replay.
"""

from collections.abc import Sequence

import torch
from executorch.examples.models.lfm2.short_conv import ShortConv
from executorch.examples.models.llama.llama_transformer import Transformer
from torch import nn


class RewindableShortConv(ShortConv):
    """``ShortConv`` whose state is read by position, so it rolls back like a KV cache."""

    def __init__(self, dim: int, L_cache: int, max_seq_len: int, bias: bool = False):
        super().__init__(dim, L_cache, bias=bias)
        del self.conv_state
        # A call writes up to max_seq_len rows and reads the L_cache - 1 rows
        # before its start, so this many slots never overwrite a row still read.
        self.ring_size = L_cache - 1 + max_seq_len
        self.register_buffer("history", torch.zeros(1, self.ring_size, dim))
        self.max_seq_len = max_seq_len

    @classmethod
    def from_short_conv(
        cls, conv: ShortConv, max_seq_len: int
    ) -> "RewindableShortConv":
        new = cls(conv.dim, conv.L_cache, max_seq_len, bias=conv.bias)
        for name in ("conv", "B_proj", "C_proj", "x_proj", "out_proj"):
            setattr(new, name, getattr(conv, name))
        new.history = new.history.to(conv.conv_state.dtype)
        return new

    def forward(
        self, x: torch.Tensor, input_pos: torch.Tensor | None = None
    ) -> torch.Tensor:
        batch_size, seqlen, dim = x.size()
        assert batch_size == 1, "batch_size must be 1"
        if input_pos is None:
            raise ValueError("RewindableShortConv needs input_pos")
        torch._check(seqlen <= self.max_seq_len)

        start = input_pos[:1]
        before = start + torch.arange(-(self.L_cache - 1), 0, device=x.device)
        state = torch.index_select(self.history, 1, before % self.ring_size)
        # Positions before 0 belong to no token: a new sequence starts from zeros.
        state = state * (before >= 0).to(state.dtype)[None, :, None]

        B = self.B_proj(x)
        C = self.C_proj(x)
        x = self.x_proj(x)
        Bx = torch.cat([state, B * x], dim=1)
        written = (start + torch.arange(seqlen, device=x.device)) % self.ring_size
        with torch.no_grad():
            self.history.index_copy_(1, written, Bx[:, self.L_cache - 1 :])

        conv_out = self.conv(Bx.transpose(-1, -2)).transpose(-1, -2)
        return self.out_proj((C * conv_out).contiguous())

    def reset_cache(self):
        self.history.zero_()


def use_rewindable_short_convs(model: nn.Module, max_seq_len: int) -> nn.Module:
    """Replace every ``ShortConv`` in ``model`` with a ``RewindableShortConv``."""
    for name, child in list(model.named_children()):
        if isinstance(child, ShortConv) and not isinstance(child, RewindableShortConv):
            setattr(
                model, name, RewindableShortConv.from_short_conv(child, max_seq_len)
            )
        else:
            use_rewindable_short_convs(child, max_seq_len)
    return model


class TargetWithTaps(nn.Module):
    """LFM3 ``Transformer`` returning every position's logits and the residual
    stream after the drafter's tap layers.

    ``forward(tokens, input_pos)`` serves prefill chunks, plain decoding and
    block verification. With ``use_kv_cache=False`` the model recomputes the
    whole sequence and ``input_pos`` must be ``None``. With ``greedy=True`` it
    returns each position's argmax token instead of its logits, which is all
    greedy decoding needs and avoids copying ``S x vocab`` logits out.
    """

    def __init__(
        self, model: Transformer, tap_layers: Sequence[int], greedy: bool = False
    ):
        super().__init__()
        self.greedy = greedy
        if not model.generate_full_logits:
            raise ValueError("TargetWithTaps needs generate_full_logits=True")
        self.model = model
        self.tap_layers = list(tap_layers)
        self._taps: dict[int, torch.Tensor] = {}
        for layer in self.tap_layers:
            model.layers[layer].register_forward_hook(self._hook(layer))

    def _hook(self, layer: int):
        def save(_module, _inputs, output):
            self._taps[layer] = output[0] if isinstance(output, tuple) else output

        return save

    def forward(
        self, tokens: torch.Tensor, input_pos: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        options = None if input_pos is None else {"input_pos": input_pos}
        logits = self.model(tokens, options)
        logits = logits[0] if isinstance(logits, tuple) else logits
        taps = torch.cat([self._taps[layer] for layer in self.tap_layers], dim=-1)
        self._taps.clear()
        if self.greedy:
            return logits.argmax(-1), taps
        return logits, taps
