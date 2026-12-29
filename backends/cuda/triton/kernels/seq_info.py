# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The field layout of the off-graph KV cache's ``seq_info`` table, as the Helion attention swap and ``kv_scratch`` read it.

The off-graph KV lowering declares the table (``OFFGRAPH_KV_SEQ_INFO_FQN`` in
``backends/cuda/passes/lower_offgraph_kv.py``) and the CUDA runtime fills it
before each step (``cuda_kv_cache.cpp``): ``Int32[S, SEQ_INFO_WIDTH]``, one row
per segment of consecutive query rows of one sequence, ``(q_start, q_len, col,
kv_end, columns)``:

* ``q_start``, ``q_len``: the segment's rows on the packed query axis;
* ``col``: the sequence's column of every layer's storage;
* ``kv_end``: one past the logical position of the segment's last row;
* ``columns``: the storage's physical columns, read from the first row: a row of
  the storage is that many columns (its pitch), however many the program
  declares (the runtime grows them up to the declared width).

The swap (``helion_attention_swap``), ``sdpa_varlen``'s kernels and
``triton::kv_scratch``, and the lowering's declaration of the table
(``lower_offgraph_kv.py``) read the width and field positions from here. What
the swap checks against them: the declared shape and dtype of the table (``helion_attention_swap.eligibility``, which
reports any other as a layout change), and the plan's kernel source
(``backends/cuda/helion/kernels/bf16_kv_attention.py``), which keeps the literal
reads that Helion's proof of it (``helion/_compiler/cute/bf16_kv_attention.py``,
``bf16_kv_attention_sm120.py`` before the plan's rename) expects: the first
row's ``seq_info[0, 1]``, ``[0, 2]`` and ``[0, 3]`` in its one-segment spelling;
its varlen spelling, for several sequences, reads ``seq_info``'s columns and the
columns field of the first row as the swap passes them
(``helion_attention_swap.plan_source``).

The layout is also hard-coded, and not checked against these constants, in the
runtime that fills the table (``cuda_kv_cache.cpp``, five ``int32`` per row). A
layout change edits it and these constants; the swap and the Muse Glimmer
export planning test catch a change to the declared shape or to the kernel
source's reads.
"""

SEQ_INFO_Q_START = 0
SEQ_INFO_Q_LEN = 1
SEQ_INFO_COL = 2
SEQ_INFO_KV_END = 3
SEQ_INFO_COLUMNS = 4
SEQ_INFO_WIDTH = 5
SEQ_INFO_FIELDS = ("q_start", "q_len", "col", "kv_end", "columns")

assert len(SEQ_INFO_FIELDS) == SEQ_INFO_WIDTH
assert tuple(
    SEQ_INFO_FIELDS.index(name)
    for name in ("q_start", "q_len", "col", "kv_end", "columns")
) == (SEQ_INFO_Q_START, SEQ_INFO_Q_LEN, SEQ_INFO_COL, SEQ_INFO_KV_END, SEQ_INFO_COLUMNS)
