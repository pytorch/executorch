# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pinned Helion chains for Apple M4 Max over compressed 4-bit K/V: target
``apple-m4-max-offgraph-q4``.

Decode (one query row) from 2048 live keys, and the DFlash verify (8 or 16
rows: a draft block and its root), over a full-attention layer the cache keeps
compressed in Q4_GS32_ZPF16, as ``m5_max_offgraph_q4`` pins them for the M5
Max: the same partial and combine, at the tiles and chunk counts an M4 Max
sweep picks per range of live keys, over planes of any size. Other calls
attend with the cache's own attention. The runtime binds them only on an Apple
M4 Max.

``m4_max_offgraph_q4_kernels.cpp`` is generated from it on an Apple M4 Max,
with Helion at ``6b842c2cd`` (pytorch/helion#5278): Helion writes a matrix
product's register operands in the layout of the GPU it captures on, and the
M4's differs from the M5's::

    python -m executorch.backends.mlx.helion.tools.generate_cache_kernels \\
        executorch.examples.models.muse_glimmer.helion_kernels.m4_max_offgraph_q4 \\
        examples/models/muse-glimmer/helion_kernels/m4_max_offgraph_q4_kernels.cpp
"""

import torch
from executorch.backends.mlx.helion.registry import (
    HelionOp,
    HelionTarget,
    register_helion_target,
)
from executorch.examples.models.muse_glimmer.helion_kernels.m5_max_offgraph_q4 import (
    COMBINE,
    decode_chain,
    PARTIAL,
)


def tile(rows: int, keys: int, warps: int) -> dict:
    """The partial's config: tiles of ``rows`` query rows by ``keys`` keys,
    ``warps`` warps."""
    return {
        "block_sizes": [rows, keys],
        "loop_orders": [[1, 0, 2]],
        "metal_matmul": "mpp",
        "num_warps": warps,
    }


WIDE = tile(16, 64, 4)
#: Per range of live keys (inclusive): the chunks and the partial's config.
LIVES = (
    (2048, 3071, 32, WIDE),
    (3072, 12287, 64, WIDE),
    (12288, 98303, 128, PARTIAL),
    (98304, 1 << 30, 256, PARTIAL),
)
#: The verify's query rows: for each, per range of live keys (inclusive), the
#: chunks and the partial's config.
VERIFY = {
    8: (
        (8, 4095, 16, tile(16, 32, 4)),
        (4096, 65535, 32, tile(16, 32, 4)),
        (65536, 1 << 30, 64, tile(16, 32, 4)),
    ),
    16: (
        (16, 4095, 8, tile(16, 32, 4)),
        (4096, 16383, 16, tile(16, 32, 4)),
        (16384, 65535, 32, tile(16, 32, 4)),
        (65536, 1 << 30, 64, tile(16, 32, 4)),
    ),
}


def decode_chains():
    """A decode chain per range of live keys, then the verify's: for each
    row count, a chain per range of live keys."""
    return tuple(
        decode_chain(lo, hi, chunks, partial, COMBINE)
        for lo, hi, chunks, partial in LIVES
    ) + tuple(
        decode_chain(lo, hi, chunks, partial, COMBINE, rows)
        for rows, lives in VERIFY.items()
        for lo, hi, chunks, partial in lives
    )


TARGET = HelionTarget(
    "apple-m4-max-offgraph-q4",
    chip="Apple M4 Max",
    also_runs_on=("Apple M4 Pro", "Apple M4"),
    ops=(
        HelionOp(
            torch.ops.mlx_helion.cache_attention_compressed.default, decode_chains()
        ),
    ),
)
register_helion_target(TARGET)
