# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Step plans the batched-sequence off-graph KV tests feed the lowered steps."""

import torch

# (seq, start position, tokens) per step: two sequences prefilling in one
# step, decoding together, then one decoding beside the other's chunk, then a
# third joining late.
BATCHED_SEQUENCE_STEPS = (
    ((0, 0, 5), (1, 0, 3)),
    ((0, 5, 1), (1, 3, 1)),
    ((1, 4, 4), (0, 6, 1)),
    ((2, 0, 6), (0, 7, 1), (1, 8, 1)),
    ((0, 8, 1), (2, 6, 1)),
)


def batched_sequence_plan(seq_ids, position, width, max_segments, scratch):
    """The runtime's step buffers, sequence s in column s: each token's column
    and one (q_start, q_len, col, kv_end) row per run of one sequence. Also
    returns those runs."""
    seq_cols = seq_ids + [scratch] * (width - len(seq_ids))
    segments, start, positions = [], 0, position.tolist()
    while start < len(seq_ids):
        end = start
        while end < len(seq_ids) and seq_ids[end] == seq_ids[start]:
            end += 1
        segments.append((start, end - start, seq_ids[start], positions[end - 1] + 1))
        start = end
    info = segments + [(0, 0, 0, 0)] * (max_segments - len(segments))
    return (
        torch.tensor(seq_cols, dtype=torch.long, device="cuda"),
        torch.tensor(info, dtype=torch.int32, device="cuda"),
        segments,
    )
