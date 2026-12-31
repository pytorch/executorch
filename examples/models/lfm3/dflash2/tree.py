# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tree verification for exported DFlash2 speculative decoding.

The chain verifies one drafted continuation. A tree verifies several: the
drafter's selector scores every candidate given the previous one, so the
likeliest branches form a tree, and one target call checks all of its nodes.
Each node attends to the committed context and to its own ancestors, sits at
position ``start + depth``, and convolves its parent's and grandparent's
inputs.

Cache rows are written in node order, so after a cycle the accepted path's
rows are scattered: position ``keep_start + i`` is in row ``keep_start +
keep[i]``. The next call moves the KV rows into place before attention reads
them; convolutions only need the last few inputs, so they read those from
where they are. Prefill and plain decoding pass a chain (``depth =
arange``, a causal mask, identity ``keep``), so one method serves every call.
"""

import heapq
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from executorch.backends.mlx.llm.et_attention import MLXAttentionMHA
from executorch.examples.models.lfm3.dflash2 import decode
from executorch.examples.models.lfm3.dflash2.target import (
    RewindableShortConv,
    TargetWithTaps,
)
from torch import nn


class _TreeState:
    """Per-call tree inputs, shared by every layer of one ``TreeTarget``."""

    start = None
    positions = None
    mask = None
    conv_prev = None
    keep = None
    keep_start = None
    keep_start_int = None
    rope = None
    masks = None


def _rope(x, tree, dims, base, traditional):
    """``mlx::rope`` at a position per row instead of a contiguous range. The
    tables are computed once per call for each (dims, base)."""
    half = dims // 2
    key = (dims, base, x.dtype)
    if key not in tree.rope:
        inv_freq = torch.tensor(
            [base ** (-2.0 * i / dims) for i in range(half)], dtype=torch.float32
        )
        angles = tree.positions.to(torch.float32)[:, None] * inv_freq[None, :]
        tree.rope[key] = (
            angles.cos().to(x.dtype)[None, None],
            angles.sin().to(x.dtype)[None, None],
        )
    cos, sin = tree.rope[key]
    x_rot, x_pass = x[..., :dims], x[..., dims:]
    if traditional:
        x1, x2 = x_rot[..., 0::2], x_rot[..., 1::2]
        rotated = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)
        rotated = rotated.flatten(-2)
    else:
        x1, x2 = x_rot[..., :half], x_rot[..., half:]
        rotated = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)
    return torch.cat([rotated, x_pass], -1) if x_pass.shape[-1] else rotated


class TreeAttention(MLXAttentionMHA):
    def forward(self, x, freqs_cos, freqs_sin, **kwargs):
        tree = self.tree
        bsz, seqlen, _ = x.shape
        start = tree.start
        torch._check(start + seqlen <= self.max_context_len)
        torch._check(tree.keep_start_int + tree.keep.shape[0] <= self.max_context_len)
        q = self.wq(x).view(bsz, seqlen, self.n_local_heads, self.head_dim)
        k = self.wk(x).view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)
        v = self.wv(x).view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)
        if self.use_qk_norm and self.qk_norm_before_rope:
            q, k = self.q_norm_fn(q), self.k_norm_fn(k)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q = _rope(q, tree, self.rope_dims, self.rope_base, self.rope_traditional)
        k = _rope(k, tree, self.rope_dims, self.rope_base, self.rope_traditional)
        if self.use_qk_norm and not self.qk_norm_before_rope:
            q, k = self.q_norm_fn(q), self.k_norm_fn(k)

        # Move the last cycle's accepted rows into place, then write this call's.
        slots = tree.keep_start + tree.keep
        kept_k = self.kv_cache.k_cache.index_select(2, slots)
        kept_v = self.kv_cache.v_cache.index_select(2, slots)
        self.kv_cache.update(tree.keep_start_int, kept_k, kept_v)
        k, v = self.kv_cache.update(start, k, v)

        key = (self.window_size, q.dtype)
        if key not in tree.masks:
            tree.masks[key] = self._mask(tree, seqlen, q.dtype)
        mask = tree.masks[key]

        out = torch.ops.mlx.custom_sdpa(
            q,
            k,
            v,
            start_pos=start,
            attn_mask=mask,
            is_causal=False,
            scale=self.head_dim**-0.5,
        )
        out = out.transpose(1, 2)
        if self.headwise_attn_output_gate:
            out = out * torch.sigmoid(self.og(x).unsqueeze(-1).to(out.dtype))
        return self.wo(out.contiguous().view(bsz, seqlen, -1)), None

    def _mask(self, tree, seqlen, dtype):
        start = tree.start
        keys = torch.arange(start + seqlen)
        visible = (keys < start)[None, :].expand(seqlen, -1)
        if self.window_size:
            visible = visible & (
                keys[None, :] > tree.positions[:, None] - self.window_size
            )
        in_block = keys >= start
        offset = torch.where(in_block, keys - start, 0)
        tree_bias = tree.mask.to(dtype).index_select(1, offset)
        blocked = torch.tensor(float("-inf"), dtype=dtype)
        return torch.where(
            visible,
            torch.zeros((), dtype=dtype),
            torch.where(in_block[None, :], tree_bias, blocked),
        )


class TreeShortConv(RewindableShortConv):
    def forward(self, x, input_pos=None):
        tree = self.tree
        _, seqlen, _ = x.size()
        ring = self.ring_size
        start = input_pos[:1]
        before = start + torch.arange(-(self.L_cache - 1), 0, device=x.device)
        # Read the last cycle's accepted inputs from the rows they were written to.
        offset = before - tree.keep_start
        last = tree.keep.shape[0] - 1
        moved = tree.keep_start + tree.keep.index_select(0, offset.clamp(0, last))
        slots = torch.where((offset >= 0) & (offset <= last), moved, before)
        state = torch.index_select(self.history, 1, slots % ring)
        state = state * (before >= 0).to(state.dtype)[None, :, None]
        B, C, xx = self.B_proj(x), self.C_proj(x), self.x_proj(x)
        Bx = B * xx
        # Node i convolves its L_cache - 1 nearest ancestors (oldest first) and
        # itself; conv_prev indexes [state rows, Bx rows]. The state is written
        # back in order, for a next call that starts less than a state later.
        ext = torch.cat([state, Bx], dim=1)
        written = torch.arange(1 - self.L_cache, seqlen, device=x.device)
        with torch.no_grad():
            self.history.index_copy_(1, (start + written) % ring, ext)

        w = self.conv.weight[:, 0, :]  # [dim, L_cache]
        out = Bx * w[:, -1]
        for j in range(self.L_cache - 1):
            out = out + torch.index_select(ext, 1, tree.conv_prev[:, j]) * w[:, j]
        if self.conv.bias is not None:
            out = out + self.conv.bias
        return self.out_proj((C * out).contiguous())


class TreeTarget(nn.Module):
    """``forward(tokens, input_pos, depth, tree_mask, conv_prev, keep, keep_start)``.

    - ``depth`` ``[S]``: each row's depth below the first row.
    - ``tree_mask`` ``[S, S]``: 0 where row i may see row j (j is i or an
      ancestor of i), -inf elsewhere.
    - ``conv_prev`` ``[S, L_cache - 1]``: each row's nearest ancestors, oldest
      first, indexing ``[the L_cache - 1 inputs before input_pos, rows 0 .. S-1]``
      (row r is at L_cache - 1 + r).
    - ``keep`` ``[K]`` and ``keep_start`` ``[1]``: where the last cycle's accepted
      rows are (position ``keep_start + i`` in row ``keep_start + keep[i]``).
    Returns the greedy token after every row and the taps.
    """

    def __init__(self, target: TargetWithTaps):
        super().__init__()
        if (
            len(
                {
                    m.L_cache
                    for m in target.modules()
                    if isinstance(m, RewindableShortConv)
                }
            )
            != 1
        ):
            raise ValueError("expected one convolution width")
        self.target = target
        self.state = _TreeState()
        for module in target.modules():
            if isinstance(module, MLXAttentionMHA):
                module.__class__ = TreeAttention
            elif isinstance(module, RewindableShortConv):
                module.__class__ = TreeShortConv
            else:
                continue
            object.__setattr__(module, "tree", self.state)

    def forward(self, tokens, input_pos, depth, tree_mask, conv_prev, keep, keep_start):
        start = input_pos[0].item()
        torch._check(start >= 0)
        keep_start_int = keep_start[0].item()
        torch._check(keep_start_int >= 0)
        state = self.state
        state.start = start
        state.positions = input_pos[0] + depth
        state.mask = tree_mask
        state.conv_prev = conv_prev
        state.keep = keep
        state.keep_start = keep_start[0]
        state.keep_start_int = keep_start_int
        state.rope, state.masks = {}, {}
        return self.target(tokens, input_pos)


@dataclass
class Tree:
    tokens: list[int]  # nodes after the anchor
    parents: list[int]  # parent row of each node (0 is the anchor)
    depths: list[int]  # anchor 0


def build_tree(candidates, log_probs, nodes: int) -> Tree:
    """Best-first tree of the ``nodes`` likeliest paths through the selector's
    lattice (``candidates`` [steps, K], ``log_probs`` [steps, K, K])."""
    steps, k = candidates.shape
    heap = [(-float(log_probs[0, 0, c]), 0, c, 0) for c in range(k)]
    heapq.heapify(heap)
    tree = Tree([], [], [0])
    while heap and len(tree.tokens) < nodes:
        neg, step, c, parent = heapq.heappop(heap)
        tree.tokens.append(int(candidates[step, c]))
        tree.parents.append(parent)
        tree.depths.append(step + 1)
        row = len(tree.tokens)
        if step + 1 < steps:
            for c2 in range(k):
                heapq.heappush(
                    heap, (neg - float(log_probs[step + 1, c, c2]), step + 1, c2, row)
                )
    return tree


def chain_inputs(n: int, keep_size: int, conv_width: int):
    """Inputs that make a ``TreeTarget`` call a plain causal call of n tokens."""
    mask = torch.full((n, n), float("-inf")).triu(1)
    rows = torch.arange(n)
    conv_prev = torch.stack([rows + j for j in range(conv_width - 1)], dim=1)
    return rows, mask, conv_prev, torch.arange(keep_size), torch.tensor([0])


def tree_inputs(tree: Tree, conv_width: int):
    rows = [-1] + tree.parents  # parent row of every row, anchor included
    n = len(rows)
    mask = torch.full((n, n), float("-inf"))
    for r in range(n):
        a = r
        while a >= 0:
            mask[r, a] = 0.0
            a = rows[a]
    # Row r is at index h + r, where h = conv_width - 1; the inputs before the
    # anchor are rows -h .. -1.
    h = conv_width - 1
    conv_prev = []
    for r in range(n):
        ancestors, a = [], r
        for _ in range(h):
            a = rows[a] if a >= 0 else a - 1
            ancestors.append(h + a)
        conv_prev.append(ancestors[::-1])
    return torch.tensor(tree.depths), mask, torch.tensor(conv_prev)


def accept(tree: Tree, greedy: list[int]) -> list[int]:
    """Rows of the accepted path (anchor first), following the target's greedy
    token through the tree."""
    path = [0]
    while True:
        want = greedy[path[-1]]
        child = next(
            (
                i + 1
                for i, (t, p) in enumerate(zip(tree.tokens, tree.parents))
                if p == path[-1] and t == want
            ),
            None,
        )
        if child is None:
            return path
        path.append(child)


class TreeCalls:
    """Calls a ``TreeTarget`` (the module or its exported method).

    Without a tree it is a plain ``decode.Target``, so ``decode.prefill`` and
    ``decode.plain_greedy`` work on a tree program too. ``keep_path`` records
    the accepted rows, which the next call moves into place.
    """

    def __init__(self, target: Callable, keep_size: int, conv_width: int):
        self.target = target
        self.keep_size = keep_size
        self.conv_width = conv_width
        self._reset()

    def _reset(self) -> None:
        self.keep = torch.arange(self.keep_size)
        self.keep_start = torch.tensor([0])

    def keep_path(self, start: int, path: Sequence[int]) -> None:
        self.keep = torch.arange(self.keep_size)
        self.keep[: len(path)] = torch.tensor(path)
        self.keep_start = torch.tensor([start])

    def __call__(self, tokens, input_pos, tree: Tree | None = None):
        if tree is None:
            layout = chain_inputs(tokens.shape[1], self.keep_size, self.conv_width)[:3]
        else:
            layout = tree_inputs(tree, self.conv_width)
        out = self.target(tokens, input_pos, *layout, self.keep, self.keep_start)
        self._reset()
        return out


def speculative_greedy(
    target: TreeCalls,
    lattice: Callable,
    nodes: int,
    prompt: Sequence[int],
    max_new: int,
    eos: set[int],
    chunk: int,
    max_context: int | None = None,
) -> tuple[list[int], list[int]]:
    """``decode.speculative_greedy`` with a tree of ``nodes`` drafted tokens per
    verification; ``lattice`` is ``proposer.DraftLattice``."""
    if max_context is not None:
        # A call writes the anchor and the nodes, and moves keep_size rows.
        rows = max(nodes + 1, target.keep_size)
        decode.check_context(len(prompt), max_new, rows, max_context)
    token, new_taps = decode.prefill(target, prompt, chunk)
    out, committed, draft_pos = [token], [], 0
    while len(out) < max_new and not eos.intersection(out):
        anchor_pos = len(prompt) + len(out) - 1
        candidates, log_probs = lattice(
            torch.tensor([out[-1]]), new_taps, torch.tensor([draft_pos])
        )
        draft_pos = anchor_pos
        tree = build_tree(candidates, log_probs, nodes)
        rows = torch.tensor([[out[-1]] + tree.tokens])
        verified, taps = target(rows, torch.tensor([anchor_pos]), tree)
        greedy = decode._greedy(verified).tolist()
        path = accept(tree, greedy)
        out += [greedy[row] for row in path]
        new_taps = taps[:, path]
        target.keep_path(anchor_pos, path)
        committed.append(len(path))
    for i, token in enumerate(out):
        if token in eos:
            out = out[: i + 1]
            break
    return out[:max_new], committed
