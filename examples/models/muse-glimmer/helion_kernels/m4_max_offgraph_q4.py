# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pinned Helion chains for Apple M4 Max over compressed 4-bit K/V: target
``apple-m4-max-offgraph-q4``.

Decode (one query row) from 2048 live keys over a full-attention layer the
cache keeps compressed in Q4_GS32_ZPF16, as ``m5_max_offgraph_q4`` pins it for
the M5 Max: the same partial and combine, at the tiles and chunk counts an M4
Max sweep picks per range of live keys ([16, 64] tiles of 4 warps to 12287
live keys, 256 chunks from 98304), over planes of any size. Shorter decodes,
and every call of more rows, attend with the cache's own attention. The
runtime binds them only on an Apple M4 Max. The M4 Max is not measured here.

``m4_max_offgraph_q4_kernels.cpp`` is generated from it, with Helion at
``6b842c2cd`` (pytorch/helion#5278)::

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

WIDE = {
    "block_sizes": [16, 64],
    "loop_orders": [[1, 0, 2]],
    "metal_matmul": "mpp",
    "num_warps": 4,
}
#: Per range of live keys (inclusive): the chunks and the partial's config.
LIVES = (
    (2048, 3071, 32, WIDE),
    (3072, 12287, 64, WIDE),
    (12288, 98303, 128, PARTIAL),
    (98304, 1 << 30, 256, PARTIAL),
)

TARGET = HelionTarget(
    "apple-m4-max-offgraph-q4",
    chip="Apple M4 Max",
    ops=(
        HelionOp(
            torch.ops.mlx_helion.cache_attention_compressed.default,
            tuple(
                decode_chain(lo, hi, chunks, partial, COMBINE)
                for lo, hi, chunks, partial in LIVES
            ),
        ),
    ),
)
register_helion_target(TARGET)
