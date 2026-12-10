# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The off-graph cache's real attention kernels against the reference.

A small target pins chains of the flat partial (a full-attention layer's
buffer) and the ring partial (a sliding-window layer's ring), each with the
combine. tools/generate_cache_kernels.py captures each chain with Helion, and
each runs through MLX's metal_kernel as run_cache_kernel in MLXInterpreter.h
wires it: at starts that open, fill and end a full layer's buffer, and at
starts whose window or rows wrap a ring. Needs Helion, MLX and an MPS device;
skips otherwise. CI's test-mlx-helion job installs Helion and MLX to run it.

    python -m pytest backends/mlx/helion/test/test_cache_kernels.py
"""

import importlib.util
import unittest

import numpy as np
import torch
from executorch.backends.mlx.helion import (
    helion_target,
    HelionOp,
    HelionTarget,
    KernelRef,
    PinnedLaunch,
    register_helion_target,
    TensorSpec,
    Variant,
)
from executorch.backends.mlx.helion.interfaces import cache_attention, CACHE_ATTENTION
from executorch.backends.mlx.helion.registry import IntRange, Output, Positions, View

RUNS = (
    all(importlib.util.find_spec(m) is not None for m in ("helion", "mlx"))
    and torch.backends.mps.is_available()
)

KERNELS = "executorch.backends.mlx.helion.codegen.kernels"
HEADS, GROUPS, HEAD_DIM = 32, 2, 128
HPG = HEADS // GROUPS
SCALE = HEAD_DIM**-0.5
CHUNKS = 4
#: A full layer's buffer, and a ring of a window plus 16 rows less one.
SLOTS, WINDOW = 512, 256
RING = WINDOW + 16 - 1
#: The partials name no metal_matmul, so Helion lowers their matmuls on MPP
#: where the OS has it (macOS 26) and on SIMD-group matrices elsewhere.
PARTIAL = {
    "block_sizes": [1, 16, 64],
    "loop_orders": [[1, 2, 0]],
    "num_warps": 4,
}
COMBINE = {
    "block_sizes": [1, 2, 1],
    "num_threads": [1, 16, 0],
    "loop_orders": [[0, 1, 2]],
    "num_warps": 16,
    "pid_type": "flat",
}
#: (rows, window) of each chain: one row and an odd row count, each over a
#: full layer's buffer and a ring.
CHAINS = ((1, 0), (9, 0), (1, WINDOW), (9, WINDOW))


def variant(rows: int, window: int) -> Variant:
    """The chain for ``rows`` rows over a full layer's buffer (window 0) or
    the ring: the layout's partials in ``CHUNKS`` chunks, then the combine."""
    slots = RING if window else SLOTS
    q_view = (GROUPS, HPG * rows, HEAD_DIM)
    kv_view = (GROUPS, slots, HEAD_DIM)
    f16, f32 = "float16", "float32"
    kernel = (
        "cache_ring_attention_partial" if window else "cache_flat_attention_partial"
    )
    partials = PinnedLaunch(
        KernelRef(KERNELS, kernel),
        PARTIAL,
        (
            TensorSpec(q_view, f16),
            TensorSpec(kv_view, f16),
            TensorSpec(kv_view, f16),
            TensorSpec((rows,), "int64"),
            SCALE,
            CHUNKS,
        )
        + ((window,) if window else ()),
        (
            ("q", View("q", q_view, f16)),
            ("k", View("k", kv_view, f16)),
            ("v", View("v", kv_view, f16)),
            ("pos", Positions("start", rows)),
        ),
    )
    combine = PinnedLaunch(
        KernelRef(KERNELS, "attention_combine"),
        COMBINE,
        (
            TensorSpec((CHUNKS, GROUPS, HPG * rows, HEAD_DIM), f32),
            TensorSpec((CHUNKS, GROUPS, HPG * rows), f32),
            TensorSpec((GROUPS, HPG, rows, HEAD_DIM), f16),
        ),
        (("o", Output(0, "o")), ("lse", Output(0, "lse"))),
    )
    kv = TensorSpec((1, GROUPS, slots, HEAD_DIM), f16)
    call = (
        ("q", TensorSpec((1, HEADS, rows, HEAD_DIM), f16)),
        ("k", kv),
        ("v", kv),
        ("start", IntRange(0, 2**31 - 1)),
        ("window", window),
        ("scale", SCALE),
    )
    return Variant(call, (partials, combine), (Output(1, "out"),))


def starts(rows: int, window: int) -> list[int]:
    """Where to check a chain: a full layer's buffer from its start to its
    end; a ring before its window fills, where its rows cross its end, and
    where its window wraps once and many times."""
    if not window:
        return [0, 100, SLOTS - rows - 3, SLOTS - rows]
    return [0, 200, RING - rows // 2 - 1, RING + 10, 10 * RING + 7]


def run_chain(chain, q, k, v, start: int):
    """``chain`` (``generate_cache_kernels.Chain``) over MLX arrays, as
    ``run_cache_kernel`` in ``MLXInterpreter.h`` runs it: its shapes and
    grid at the call's rows and the buffer's slots."""
    import mlx.core as mx
    from executorch.backends.mlx.helion.tools import generate_cache_kernels as gen

    rows, slots = q.shape[2], k.shape[2]
    values = {gen.SYMBOLS["rows"]: rows, gen.SYMBOLS["slots"]: slots}

    def at(shape):
        return [int(d.xreplace(values)) for d in shape]

    outputs = []
    for launch in chain.launches:
        fn = mx.fast.metal_kernel(
            name=launch.name,
            input_names=list(launch.input_names),
            output_names=list(launch.output_names),
            source=launch.source,
            header=launch.header,
        )
        inputs = []
        for i in launch.inputs:
            if i.source == "Output":
                x = outputs[i.launch][i.index]
            elif i.source == "Positions":
                x = mx.arange(start, start + rows, dtype=mx.int64)
            else:
                x = {"Q": q, "K": k, "V": v}[i.source]
            inputs.append(x.reshape(at(i.shape)))
        outputs.append(
            fn(
                inputs=inputs,
                grid=tuple(at(launch.grid)),
                threadgroup=launch.threadgroup,
                output_shapes=[at(s) for s in launch.output_shapes],
                output_dtypes=[getattr(mx, d) for d in launch.output_dtypes],
            )
        )
    return outputs[chain.result_launch][chain.result_index].reshape(q.shape)


@unittest.skipUnless(RUNS, "needs Helion, MLX and an MPS device")
class TestCacheKernels(unittest.TestCase):
    def test_chains_compute_the_cache_attention(self) -> None:
        import mlx.core as mx
        from executorch.backends.mlx.helion.tools import generate_cache_kernels as gen

        register_helion_target(
            HelionTarget(
                "test-cache-kernels",
                "test-chip",
                (HelionOp(CACHE_ATTENTION, tuple(variant(*c) for c in CHAINS)),),
            )
        )
        target = helion_target("test-cache-kernels")
        rng = torch.Generator().manual_seed(0)
        for (rows, window), pinned in zip(CHAINS, target.variants_for(CACHE_ATTENTION)):
            chain = gen.chain(target, pinned)
            slots = RING if window else SLOTS
            for start in starts(rows, window):
                with self.subTest(rows=rows, window=window, start=start):
                    q, k, v = (
                        torch.randn(1, n, length, HEAD_DIM, generator=rng).half()
                        for n, length in (
                            (HEADS, rows),
                            (GROUPS, slots),
                            (GROUPS, slots),
                        )
                    )
                    out = run_chain(
                        chain,
                        *(mx.array(x.numpy()) for x in (q, k, v)),
                        start,
                    )
                    torch.testing.assert_close(
                        torch.from_numpy(np.array(out.astype(mx.float32))),
                        cache_attention(
                            q.float(), k.float(), v.float(), start, window, SCALE
                        ),
                        atol=1e-2,
                        rtol=1e-2,
                    )


if __name__ == "__main__":
    unittest.main()
