# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Muse Glimmer's pinned Helion targets and the kernels built from them.

The M5 Max BF16 target registers, and each checked-in source records the
current digest of every input it was generated from (neither needs Helion nor
a GPU). With the Helion commit a source records and an MPS device, it is what
the generator writes. Where MLX can compile Metal, each chain, run as the
runtime wires it, computes the cache's attention.

    python -m pytest examples/models/muse-glimmer/tests/test_helion_kernels.py
"""

import importlib.util
import unittest
from pathlib import Path

import numpy as np
import torch
from executorch.backends.mlx.helion import helion_target
from executorch.backends.mlx.helion.interfaces import cache_attention, CACHE_ATTENTION
from executorch.examples.models.muse_glimmer.helion_kernels import m5_max_offgraph_bf16

#: The generated sources, beside the target modules in the checkout: an installed
#: package does not ship them.
HELION_KERNELS = Path(__file__).resolve().parents[1] / "helion_kernels"

# (target module, its generated source, the dtype of its Q/K/V)
TARGETS = tuple(
    (m, HELION_KERNELS / (m.__name__.rsplit(".", 1)[1] + "_kernels.cpp"), d)
    for m, d in ((m5_max_offgraph_bf16, torch.bfloat16),)
)


def this_gpu() -> str:
    """The Metal device name of the GPU running the tests."""
    import mlx.core as mx

    return str(mx.device_info(mx.Device(mx.gpu)).get("device_name", ""))


CAPTURE = (
    importlib.util.find_spec("helion") is not None and torch.backends.mps.is_available()
)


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


def cases(c):
    """(rows, slots, start) to check chain ``c`` at: the ends of its row
    range, each at two starts of its band. A ring's rows also start where they
    cross its end; a full layer's also at the band's last start, past the
    sweep's 128K for the last bands. A full layer's buffer is the one a growing
    layer would have there, within the chain's slot range and holding the rows;
    an exact buffer is also checked with its last rows a few slots short of its
    end."""
    for rows in sorted({c.rows_lo, c.rows_hi}):
        if c.window:
            n = c.slots_lo
            starts = {c.start_lo, min(c.start_hi, c.start_lo + 2500)}
            starts.add(n * (c.start_lo // n + 1) - rows // 2)
            last = c.start_hi
        else:
            last = min(c.start_hi, c.slots_hi - rows)
            starts = {c.start_lo, min(last, c.start_lo + 2500), last}
            if c.slots_lo == c.slots_hi:
                starts.add(last - 3)
        for start in sorted(s for s in starts if c.start_lo <= s <= last):
            slots = c.slots_lo
            if not c.window:
                slots = max(512, c.slots_lo)
                while slots < start + rows:
                    slots *= 2
                slots = min(slots, c.slots_hi)
            yield rows, slots, start


class TestM5MaxTarget(unittest.TestCase):
    def test_targets_register(self) -> None:
        for module, _, _ in TARGETS:
            with self.subTest(module=module.__name__):
                target = helion_target(module.TARGET.name)
                self.assertEqual(target.chip, "Apple M5 Max")
                self.assertTrue(target.variants_for(CACHE_ATTENTION))

    def test_sources_record_current_inputs(self) -> None:
        from executorch.backends.mlx.helion.tools import generate_cache_kernels as gen

        for module, source, _ in TARGETS:
            with self.subTest(module=module.__name__):
                self.assertEqual(
                    gen.stale_inputs(source.read_text()),
                    [],
                    f"these inputs changed since {source.name} was generated: "
                    "generate it again (generate_cache_kernels.py)",
                )

    @unittest.skipUnless(
        CAPTURE and importlib.util.find_spec("mlx") is not None,
        "needs Helion, MLX and an MPS device",
    )
    def test_generated_source_is_current(self) -> None:
        """At the Helion commit a source records, the generator writes it."""
        from executorch.backends.mlx.helion.tools import generate_cache_kernels as gen

        installed = gen.helion_commit()
        checked = 0
        for module, source, _ in TARGETS:
            recorded = gen.Provenance.of(source.read_text())
            self.assertIsNotNone(recorded, f"{source.name} records no provenance")
            if recorded.helion != installed:
                continue
            if helion_target(module.TARGET.name).chip != this_gpu():
                continue
            checked += 1
            with self.subTest(module=module.__name__):
                self.assertEqual(
                    gen.generate(module.__name__),
                    source.read_text(),
                    f"Helion {installed} with torch {torch.__version__} captures "
                    f"other code than {source.name} (torch {recorded.torch})",
                )
        if not checked:
            self.skipTest(f"no source was generated with Helion {installed}")

    def test_source_records_its_target_chip(self) -> None:
        """A source is captured on the chip its target pins: Helion writes a
        register operand's element indices from the layout it probes on the
        capture GPU, and the chips differ, so a source captured on another
        chip computes other values on this one."""
        from executorch.backends.mlx.helion.tools import generate_cache_kernels as gen

        for module, source, _ in TARGETS:
            with self.subTest(source=source.name):
                recorded = gen.Provenance.of(source.read_text())
                self.assertIsNotNone(recorded, f"{source.name} records no provenance")
                if not recorded.gpu:
                    self.skipTest(f"{source.name} predates the recorded capture GPU")
                self.assertEqual(recorded.gpu, helion_target(module.TARGET.name).chip)

    @unittest.skipUnless(
        CAPTURE and importlib.util.find_spec("mlx") is not None,
        "needs Helion, MLX and an MPS device",
    )
    def test_chains_compute_the_cache_attention(self) -> None:
        """Each chain of each target, at each of its ``cases``, in the
        target's dtype, matches the reference."""
        import mlx.core as mx
        from executorch.backends.mlx.helion.tools import generate_cache_kernels as gen

        rng = torch.Generator().manual_seed(0)
        for module, _, dtype in TARGETS:
            target = helion_target(module.TARGET.name)
            if target.chip != this_gpu():
                continue
            mx_dtype = getattr(mx, str(dtype).removeprefix("torch."))
            for variant in target.variants_for(CACHE_ATTENTION):
                c = gen.chain(target, variant)
                for rows, slots, start in cases(c):
                    with self.subTest(
                        dtype=dtype,
                        rows=rows,
                        slots=slots,
                        window=c.window,
                        start=start,
                    ):
                        q, k, v = (
                            torch.randn(1, n, t, c.head_dim, generator=rng).to(dtype)
                            for n, t in (
                                (c.heads, rows),
                                (c.groups, slots),
                                (c.groups, slots),
                            )
                        )
                        out = run_chain(
                            c,
                            *(
                                mx.array(x.float().numpy()).astype(mx_dtype)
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
