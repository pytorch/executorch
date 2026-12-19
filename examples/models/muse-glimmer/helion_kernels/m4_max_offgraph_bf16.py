# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pinned Helion chains for Apple M4 Max with BF16 Q/K/V: target
``apple-m4-max-offgraph-bf16``.

Chains for the Muse Glimmer 8da4w build's BF16 cache, for 1-row decode from
2048 live keys only, where Helion's attention measured faster than MLX's on an
M4 Max: over a full layer's buffer of any size in 16, 32 and 128 chunks per
range of live keys, and over the 2559-slot ring in 16 chunks. Each is a
flash-decoding partial of ``m4_max_attention_kernels`` (BF16 Q, K, V and P
operands, FP32 accumulation, the online softmax in FP32) and its combine, at
the kernel config an M4 Max sweep picked (compiled without fast math). Shorter
decodes and every call of more rows (prefill, DFlash verify) run the cache's
own attention.

``m4_max_offgraph_bf16_kernels.cpp`` is generated from it on an Apple M4 Max:
Helion writes a matrix product's register operands in the layout of the GPU it
captures on, and the M4's differs from the M5's::

    python -m executorch.backends.mlx.helion.tools.generate_cache_kernels \\
        executorch.examples.models.muse_glimmer.helion_kernels.m4_max_offgraph_bf16 \\
        examples/models/muse-glimmer/helion_kernels/m4_max_offgraph_bf16_kernels.cpp
"""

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
from executorch.examples.models.muse_glimmer.helion_kernels.m5_max_offgraph_bf16 import (
    GROUPS,
    HEAD_DIM,
    HEADS,
    HPG,
    MAX_SLOTS,
    RING,
    SCALE,
    WINDOW,
)

KERNELS = (
    "executorch.examples.models.muse_glimmer.helion_kernels.m4_max_attention_kernels"
)

PARTIALS = {
    "P1": {
        "block_sizes": [1, 16, 128],
        "metal_matmul": "mpp",
        "num_threads": [0, 16, 16],
        "num_warps": 1,
        "pid_type": "flat",
    },
    "P6": {
        "block_sizes": [1, 16, 128],
        "metal_matmul": "mpp",
        "num_sm_multiplier": 1,
        "num_threads": [1, 16, 16],
        "num_warps": 1,
        "pid_type": "persistent_interleaved",
    },
}
COMBINES = {
    "C0": {
        "block_sizes": [1, 2],
        "num_threads": [0, 1],
        "num_warps": 4,
        "pid_type": "flat",
    },
}
#: (window, rows, start, kernel, partial config, chunks, combine config): 1-row
#: decode from 2048 live keys (start 2047).
CHAINS = (
    (0, 1, (2047, 8190), "gqa_causal_attention_partial", "P1", 16, "C0"),
    (0, 1, (8191, 65534), "gqa_causal_attention_partial", "P1", 32, "C0"),
    (0, 1, (65535, 262142), "gqa_causal_attention_partial", "P1", 128, "C0"),
    (WINDOW, 1, (2047, 262142), "gqa_ring_window_attention_partial", "P6", 16, "C0"),
)


def gqa_chain(window, rows, start, kernel, partial, chunks, combine) -> Variant:
    """The chain for ``rows`` rows at starts in ``start`` (inclusive): over a
    full layer's buffer of any size (``window`` 0) or the ring, ``kernel`` at
    config ``partial`` in ``chunks`` chunks, then the combine at config
    ``combine``."""
    bf, f32 = "bfloat16", "float32"
    slots = RING if window else Dim("slots", 2, MAX_SLOTS)
    q_view = (GROUPS, HPG * rows, HEAD_DIM)
    kv_view = (GROUPS, slots, HEAD_DIM)
    partials = PinnedLaunch(
        KernelRef(KERNELS, kernel),
        partial,
        (
            TensorSpec(q_view, bf),
            TensorSpec(kv_view, bf),
            TensorSpec(kv_view, bf),
            TensorSpec((rows,), "int64"),
            SCALE,
            chunks,
            *((window,) if window else ()),
        ),
        (
            ("q", View("q", q_view, bf)),
            ("k", View("k", kv_view, bf)),
            ("v", View("v", kv_view, bf)),
            ("pos", Positions("start", rows)),
        ),
    )
    merge = PinnedLaunch(
        KernelRef(KERNELS, "gqa_attention_combine"),
        combine,
        (
            TensorSpec((chunks, GROUPS, HPG * rows, HEAD_DIM), f32),
            TensorSpec((chunks, GROUPS, HPG * rows), f32),
            TensorSpec(q_view, bf),
        ),
        (("o", Output(0, "o")), ("lse", Output(0, "lse"))),
    )
    kv = TensorSpec((1, GROUPS, slots, HEAD_DIM), bf)
    call = (
        ("q", TensorSpec((1, HEADS, rows, HEAD_DIM), bf)),
        ("k", kv),
        ("v", kv),
        ("start", IntRange(*start)),
        ("window", window),
        ("scale", SCALE),
    )
    return Variant(call, (partials, merge), (Output(1, "out"),))


TARGET = HelionTarget(
    "apple-m4-max-offgraph-bf16",
    chip="Apple M4 Max",
    also_runs_on=("Apple M4 Pro", "Apple M4"),
    ops=(
        HelionOp(
            torch.ops.mlx_helion.cache_attention.default,
            tuple(
                gqa_chain(w, t, start, kernel, PARTIALS[p], chunks, COMBINES[c])
                for w, t, start, kernel, p, chunks, c in CHAINS
            ),
        ),
    ),
)
register_helion_target(TARGET)
