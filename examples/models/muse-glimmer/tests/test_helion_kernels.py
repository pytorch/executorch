# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Muse Glimmer's pinned Helion target and the kernels built from it.

The target registers (needs neither Helion nor a GPU). With Helion and an MPS
device, the checked-in m5_max_offgraph_kernels.cpp is what the generator
writes. Where MLX can compile Metal, each chain, run as the runtime wires it,
computes the cache's attention.

    python -m pytest examples/models/muse-glimmer/tests/test_helion_kernels.py
"""

import importlib.util
import unittest
from pathlib import Path

import numpy as np
import torch
from executorch.backends.mlx.helion import helion_target
from executorch.backends.mlx.helion.interfaces import cache_attention, CACHE_ATTENTION
from executorch.examples.models.muse_glimmer.helion_kernels import m5_max_offgraph

MODULE = m5_max_offgraph.__name__
SOURCE = Path(m5_max_offgraph.__file__).with_name("m5_max_offgraph_kernels.cpp")
CAPTURE = (
    importlib.util.find_spec("helion") is not None and torch.backends.mps.is_available()
)


def run_chain(chain, q, k, v, start: int):
    """``chain`` (``generate_cache_kernels.Chain``) over MLX arrays, as
    ``run_cache_kernel`` in ``MLXInterpreter.h`` runs it."""
    import mlx.core as mx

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
                x = mx.arange(start, start + chain.rows, dtype=mx.int64)
            else:
                x = {"Q": q, "K": k, "V": v}[i.source]
            inputs.append(x.reshape(i.shape))
        outputs.append(
            fn(
                inputs=inputs,
                grid=launch.grid,
                threadgroup=launch.threadgroup,
                output_shapes=list(launch.output_shapes),
                output_dtypes=[getattr(mx, d) for d in launch.output_dtypes],
            )
        )
    return outputs[chain.result_launch][chain.result_index].reshape(q.shape)


class TestM5MaxTarget(unittest.TestCase):
    def test_target_registers(self) -> None:
        target = helion_target(m5_max_offgraph.TARGET.name)
        self.assertEqual(target.chip, "Apple M5 Max")
        self.assertTrue(target.variants_for(CACHE_ATTENTION))

    @unittest.skipUnless(CAPTURE, "needs Helion and an MPS device")
    def test_generated_source_is_current(self) -> None:
        from executorch.backends.mlx.helion.tools import generate_cache_kernels

        self.assertEqual(
            generate_cache_kernels.generate(MODULE),
            SOURCE.read_text(),
            f"regenerate {SOURCE.name} (generate_cache_kernels.py)",
        )

    @unittest.skipUnless(CAPTURE, "needs Helion and an MPS device")
    def test_chains_compute_the_cache_attention(self) -> None:
        """Each chain, at a position near the start and one near the end of a
        flat buffer, or past a ring's first wrap, matches the reference."""
        import mlx.core as mx
        from executorch.backends.mlx.helion.tools import generate_cache_kernels as gen

        target = helion_target(m5_max_offgraph.TARGET.name)
        rng = torch.Generator().manual_seed(0)
        for variant in target.variants_for(CACHE_ATTENTION):
            c = gen.chain(target, variant)
            for start in (5, c.slots - c.rows - 3) if not c.window else (100, 3000):
                with self.subTest(
                    rows=c.rows, slots=c.slots, window=c.window, start=start
                ):
                    q = torch.randn(
                        1, c.heads, c.rows, c.head_dim, generator=rng
                    ).half()
                    k = torch.randn(
                        1, c.groups, c.slots, c.head_dim, generator=rng
                    ).half()
                    v = torch.randn(
                        1, c.groups, c.slots, c.head_dim, generator=rng
                    ).half()
                    out = run_chain(
                        c,
                        *(
                            mx.array(x.float().numpy()).astype(mx.float16)
                            for x in (q, k, v)
                        ),
                        start,
                    )
                    expected = cache_attention(
                        q.float(), k.float(), v.float(), start, c.window, c.scale
                    )
                    torch.testing.assert_close(
                        torch.from_numpy(np.array(out.astype(mx.float32))),
                        expected,
                        atol=1e-2,
                        rtol=1e-2,
                    )


if __name__ == "__main__":
    unittest.main()
