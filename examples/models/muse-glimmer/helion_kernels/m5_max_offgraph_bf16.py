# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pinned Helion chains for Apple M5 Max with BF16 Q/K/V: target
``apple-m5-max-offgraph-bf16``.

The off-graph cache's attention (``cache_attention``) over BF16 queries and
caches, for exports whose activations are BF16, such as the TorchAO 8da4w
checkpoint's, as shape-generic chains, each a split-K partial and its combine:
a chain serves a range of row counts, any buffer size of a full-attention
layer (or the ring of a sliding-window one), at starts in a band. They were
chosen from a sweep on an M5 Max, over FP16 Q/K/V, of every candidate partial
(tile config, chunk count) and combine against MLX's SDPA, by GPU time, at row
counts 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32, 48, 64 and contexts 512, 1K,
2K, 4K, 8K, 16K, 32K, 64K, 128K. The runtime matches a chain only on its exact
dtype.

``m5_max_offgraph_bf16_kernels.cpp`` is generated from it, with Helion at
``b36ebfa3d`` on main::

    python -m executorch.backends.mlx.helion.tools.generate_cache_kernels \
        executorch.examples.models.muse_glimmer.helion_kernels.m5_max_offgraph_bf16 \
        examples/models/muse-glimmer/helion_kernels/m5_max_offgraph_bf16_kernels.cpp
"""

import math

import executorch.backends.mlx.helion.interfaces  # noqa: F401
import torch
from executorch.backends.mlx.helion.registry import (
    Dim,
    HelionOp,
    HelionTarget,
    IntRange,
    KernelRef,
    Output,
    PinnedLaunch,
    Positions,
    register_helion_target,
    TensorSpec,
    Variant,
    View,
)

KERNELS = "executorch.backends.mlx.helion.codegen.kernels"
HEADS, GROUPS, HEAD_DIM = 32, 2, 128
HPG = HEADS // GROUPS
#: The attention scale the export passes, which a chain matches exactly: with
#: QK norm the model scales the query before RoPE and attends at SDPA's
#: default 1/sqrt(head_dim).
SCALE = 1.0 / math.sqrt(HEAD_DIM)
WINDOW = 2048
INT32_MAX = 2**31 - 1
# Leave headroom above start + rows for padded 256-key tiles in signed int32
# index arithmetic inside cache_ring_attention_partial.
RING_MAX_START = INT32_MAX - 512
# MLX sizes arrays in 32 bits: a full layer's K holds GROUPS * slots * HEAD_DIM.
MAX_SLOTS = INT32_MAX // (GROUPS * HEAD_DIM)
# A full layer's last start: below the band edge above the sweep's last
# context, sqrt(128K * 256K).
LAST_START = 185362

PARTIALS = {
    "C": {
        "block_sizes": [1, 16, 64],
        "loop_orders": [[1, 2, 0]],
        "num_warps": 4,
        "metal_matmul": "mpp",
    },
    "D": {
        "block_sizes": [1, 16, 256],
        "loop_orders": [[1, 0, 2]],
        "num_warps": 8,
        "metal_matmul": "mpp",
    },
    "E": {
        "block_sizes": [1, 32, 64],
        "loop_orders": [[2, 1, 0]],
        "num_warps": 4,
        "metal_matmul": "mpp",
    },
    "G": {
        "block_sizes": [1, 16, 64],
        "loop_orders": [[1, 0, 2]],
        "num_warps": 2,
        "metal_matmul": "mpp",
    },
    "H": {
        "block_sizes": [1, 16, 64],
        "loop_orders": [[1, 2, 0]],
        "num_warps": 2,
        "metal_matmul": "mpp",
    },
}
COMBINES = {
    "c2": {
        "block_sizes": [1, 2, 1],
        "num_threads": [1, 16, 0],
        "loop_orders": [[0, 1, 2]],
        "num_warps": 16,
        "pid_type": "flat",
    },
}


def chain(window, rows, start, partial, chunks, combine) -> Variant:
    """The chain for rows in ``rows`` at starts in ``start`` (inclusive): the
    partials over a full layer's buffer of 2 to ``MAX_SLOTS`` slots (the
    partials' compilation excludes 1; window 0), or a ring of any size holding
    its window and rows (``window + rows_hi - 1`` to ``MAX_SLOTS``), at config
    ``partial`` in ``chunks`` chunks, then combine ``combine``."""
    r = Dim("rows", *rows)
    slots = (
        Dim("slots", window + rows[1] - 1, MAX_SLOTS)
        if window
        else Dim("slots", 2, MAX_SLOTS)
    )
    q_view = (GROUPS, HPG * r, HEAD_DIM)
    kv_view = (GROUPS, slots, HEAD_DIM)
    bf, f32 = "bfloat16", "float32"
    partials = PinnedLaunch(
        KernelRef(
            KERNELS,
            (
                "cache_ring_attention_partial"
                if window
                else "cache_flat_attention_partial"
            ),
        ),
        PARTIALS[partial],
        (
            TensorSpec(q_view, bf),
            TensorSpec(kv_view, bf),
            TensorSpec(kv_view, bf),
            TensorSpec((r,), "int64"),
            SCALE,
            chunks,
        )
        + ((window,) if window else ()),
        (
            ("q", View("q", q_view, bf)),
            ("k", View("k", kv_view, bf)),
            ("v", View("v", kv_view, bf)),
            ("pos", Positions("start", r)),
        ),
    )
    merge = PinnedLaunch(
        KernelRef(KERNELS, "attention_combine"),
        COMBINES[combine],
        (
            TensorSpec((chunks, GROUPS, HPG * r, HEAD_DIM), f32),
            TensorSpec((chunks, GROUPS, HPG * r), f32),
            TensorSpec((GROUPS, HPG, r, HEAD_DIM), bf),
        ),
        (("o", Output(0, "o")), ("lse", Output(0, "lse"))),
    )
    kv = TensorSpec((1, GROUPS, slots, HEAD_DIM), bf)
    call = (
        ("q", TensorSpec((1, HEADS, r, HEAD_DIM), bf)),
        ("k", kv),
        ("v", kv),
        ("start", IntRange(*start)),
        ("window", window),
        ("scale", SCALE),
    )
    return Variant(call, (partials, merge), (Output(1, "out"),))


# (window, rows, start, partial, chunks, combine)
CHAINS = (
    (0, (10, 64), (11585, LAST_START), "E", 16, "c2"),
    (0, (10, 24), (0, 5791), "C", 8, "c2"),
    (0, (32, 64), (724, 11584), "H", 4, "c2"),
    (0, (1, 5), (724, 2895), "D", 8, "c2"),
    (0, (1, 2), (11585, LAST_START), "C", 64, "c2"),
    (0, (1, 3), (2896, 11584), "D", 16, "c2"),
    (0, (8, 9), (23170, LAST_START), "G", 16, "c2"),
    (0, (5, 5), (23170, LAST_START), "G", 32, "c2"),
    (0, (10, 23), (5792, 11584), "G", 16, "c2"),
    (0, (24, 31), (5792, 11584), "E", 8, "c2"),
    (WINDOW, (10, 31), (724, RING_MAX_START), "G", 8, "c2"),
    (WINDOW, (2, 9), (2040, RING_MAX_START), "D", 12, "c2"),
    (WINDOW, (1, 1), (2896, RING_MAX_START), "D", 12, "c2"),
    (WINDOW, (32, 64), (724, RING_MAX_START), "G", 4, "c2"),
    (WINDOW, (10, 48), (0, 723), "D", 2, "c2"),
    (WINDOW, (2, 2), (0, 2039), "D", 12, "c2"),
)

TARGET = HelionTarget(
    "apple-m5-max-offgraph-bf16",
    chip="Apple M5 Max",
    also_runs_on=("Apple M5 Ultra", "Apple M5 Pro", "Apple M5"),
    ops=(
        HelionOp(
            torch.ops.mlx_helion.cache_attention.default,
            tuple(chain(*c) for c in CHAINS),
        ),
    ),
)
register_helion_target(TARGET)
