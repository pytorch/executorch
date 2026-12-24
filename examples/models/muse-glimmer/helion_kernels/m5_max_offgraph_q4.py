# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pinned Helion chains for Apple M5 Max over compressed 4-bit K/V: target
``apple-m5-max-offgraph-q4``.

Decode (one query row) and the DFlash verify (8 or 16 rows: a draft block and
its root) over a full-attention layer the cache keeps compressed
(``kv_quant_impl = auto``) in Q4_GS32_ZPF16, the BF16 activations' queries of
the TorchAO 8da4w checkpoint: a 4-bit flash-decoding partial
(``compressed_kv_attention_kernels``, decoding the codes in registers) in the
chunks an M5 Max sweep of 4-bit storage picks per range of live keys, and the
combine of ``m5_max_attention_kernels``, at the sweep's configs. Every other
call over such a layer decodes its codes to BF16 and attends with the BF16
chains or the cache's own attention.

Each chain serves planes of any size: the partial specializes every size and
stride but the slots, and Helion stages its decoded K tile for the matrix
units over the specialized head dim with the slots known only at run time
(pytorch/helion#5278).

``m5_max_offgraph_q4_kernels.cpp`` is generated from it, with Helion at
``6b842c2cd`` (pytorch/helion#5278)::

    python -m executorch.backends.mlx.helion.tools.generate_cache_kernels \\
        executorch.examples.models.muse_glimmer.helion_kernels.m5_max_offgraph_q4 \\
        examples/models/muse-glimmer/helion_kernels/m5_max_offgraph_q4_kernels.cpp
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
    SCALE,
)

PARTIAL_KERNELS = (
    "executorch.examples.models.muse_glimmer.helion_kernels."
    "compressed_kv_attention_kernels"
)
COMBINE_KERNELS = (
    "executorch.examples.models.muse_glimmer.helion_kernels.m5_max_attention_kernels"
)
#: Per range of live keys (inclusive), the chunks the sweep picks there.
LIVES = (
    (64, 1023, 8),
    (1024, 2047, 32),
    (2048, 12287, 64),
    (12288, 1 << 30, 128),
)
PARTIAL = {
    "block_sizes": [16, 32],
    "loop_orders": [[1, 0, 2]],
    "metal_matmul": "mpp",
    "num_warps": 2,
}
COMBINE = {
    "block_sizes": [1, 2],
    "num_threads": [0, 1],
    "num_warps": 4,
    "pid_type": "flat",
}
#: The partial with 64-row tiles of 4 warps: decodes each K and V tile for
#: more rows at long contexts.
WIDE = {
    "block_sizes": [64, 32],
    "loop_orders": [[1, 0, 2]],
    "metal_matmul": "mpp",
    "num_warps": 4,
}
#: The verify's query rows: for each, per range of live keys (inclusive), the
#: chunks and the partial's config.
VERIFY = {
    8: ((8, 4095, 8, PARTIAL), (4096, 65535, 16, PARTIAL), (65536, 1 << 30, 128, WIDE)),
    16: (
        (16, 4095, 8, PARTIAL),
        (4096, 65535, 16, PARTIAL),
        (65536, 1 << 30, 64, WIDE),
    ),
}
#: ExecuTorch's KVStorage::Q4_GS32_ZPF16.
Q4_GS32_ZPF16 = 1


def decode_chain(
    lo: int, hi: int, chunks: int, partial=PARTIAL, combine=COMBINE, rows: int = 1
) -> Variant:
    """The partial at config ``partial`` in ``chunks`` chunks and the combine
    at config ``combine``, for ``rows`` query rows with ``lo`` to ``hi`` live
    keys (the last row's) over planes of any size."""
    bf, f16, f32 = "bfloat16", "float16", "float32"
    slots = Dim("slots", 2, MAX_SLOTS)
    q_view = (GROUPS, HPG * rows, HEAD_DIM)
    words = (GROUPS, slots, HEAD_DIM // 8)
    params = (GROUPS, slots, HEAD_DIM // 16)
    partial = PinnedLaunch(
        KernelRef(PARTIAL_KERNELS, "q4kv_partial"),
        partial,
        (
            TensorSpec(q_view, bf),
            TensorSpec(words, "int32"),
            TensorSpec(params, f16),
            TensorSpec(words, "int32"),
            TensorSpec(params, f16),
            TensorSpec((rows,), "int64"),
            SCALE,
            chunks,
        ),
        (
            ("q", View("q", q_view, bf)),
            ("kc", View("k", words, "int32")),
            ("kp", View("k_params", params, f16)),
            ("vc", View("v", words, "int32")),
            ("vp", View("v_params", params, f16)),
            ("pos", Positions("start", rows)),
        ),
    )
    merge = PinnedLaunch(
        KernelRef(COMBINE_KERNELS, "gqa_attention_combine"),
        combine,
        (
            TensorSpec((chunks, GROUPS, HPG * rows, HEAD_DIM), f32),
            TensorSpec((chunks, GROUPS, HPG * rows), f32),
            TensorSpec(q_view, bf),
        ),
        (("o", Output(0, "o")), ("lse", Output(0, "lse"))),
    )
    codes = TensorSpec((1, GROUPS, slots, HEAD_DIM // 2), "uint8")
    scales = TensorSpec((1, GROUPS, slots, HEAD_DIM // 16), f16)
    call = (
        ("q", TensorSpec((1, HEADS, rows, HEAD_DIM), bf)),
        ("k", codes),
        ("k_params", scales),
        ("v", codes),
        ("v_params", scales),
        ("start", IntRange(lo - rows, hi - rows)),
        ("window", 0),
        ("scale", SCALE),
        ("storage", Q4_GS32_ZPF16),
    )
    return Variant(call, (partial, merge), (Output(1, "out"),))


def decode_chains():
    """A decode chain per range of live keys, then the verify's: for each
    row count, a chain per range of live keys."""
    return tuple(decode_chain(*lives) for lives in LIVES) + tuple(
        decode_chain(lo, hi, chunks, partial, COMBINE, rows)
        for rows, lives in VERIFY.items()
        for lo, hi, chunks, partial in lives
    )


TARGET = HelionTarget(
    "apple-m5-max-offgraph-q4",
    chip="Apple M5 Max",
    also_runs_on=("Apple M5 Ultra", "Apple M5 Pro", "Apple M5"),
    ops=(
        HelionOp(
            torch.ops.mlx_helion.cache_attention_compressed.default, decode_chains()
        ),
    ),
)
register_helion_target(TARGET)
