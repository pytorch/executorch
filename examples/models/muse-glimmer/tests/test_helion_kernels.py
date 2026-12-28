# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Muse Glimmer's pinned Helion targets and the kernels built from them.

The M5 Max and M4 Max BF16 and compressed 4-bit targets register, and each
checked-in source records the current digest of every input it was generated
from (needing neither Helion nor a GPU). With the Helion commit a source records
and an MPS device, it is what the generator writes. Where MLX can compile
Metal, each chain, run as the runtime wires it, computes the cache's attention.

    python -m pytest examples/models/muse-glimmer/tests/test_helion_kernels.py
"""

import importlib.util
import unittest
from pathlib import Path

import numpy as np
import torch
from executorch.backends.mlx.helion import helion_target
from executorch.backends.mlx.helion.interfaces import (
    cache_attention,
    CACHE_ATTENTION,
    cache_attention_compressed,
    CACHE_ATTENTION_COMPRESSED,
    decompress,
    Q4_GS32_ZPF16,
)
from executorch.examples.models.muse_glimmer.helion_kernels import (
    m4_max_offgraph_bf16,
    m4_max_offgraph_q4,
    m5_max_offgraph_bf16,
    m5_max_offgraph_q4,
)

#: The generated sources, beside the target modules in the checkout: an installed
#: package does not ship them.
HELION_KERNELS = Path(__file__).resolve().parents[1] / "helion_kernels"

# (target module, its generated source, the dtype of its Q/K/V, its chip)
TARGETS = tuple(
    (
        m,
        HELION_KERNELS / (m.__name__.rsplit(".", 1)[1] + "_kernels.cpp"),
        d,
        chip,
    )
    for m, d, chip in (
        (m5_max_offgraph_bf16, torch.bfloat16, "Apple M5 Max"),
        (m5_max_offgraph_q4, torch.bfloat16, "Apple M5 Max"),
        (m4_max_offgraph_bf16, torch.bfloat16, "Apple M4 Max"),
        (m4_max_offgraph_q4, torch.bfloat16, "Apple M4 Max"),
    )
)
#: The other chips of a target chip's GPU generation that run its chains.
ALSO_RUNS_ON = {
    "Apple M5 Max": ("Apple M5 Ultra", "Apple M5 Pro", "Apple M5"),
    "Apple M4 Max": ("Apple M4 Pro", "Apple M4"),
}
#: A 4-bit chain's absolute tolerance against the codec reference, over the
#: test's values (|K|, |V| < 1): BF16's rounding of P in P.V.
ATOL_Q4 = 2e-3
#: The largest buffer the numerical checks build, start and rows within it:
#: their reference decodes K/V to float32, 16 GiB at the cache's limit
#: (m5_max_offgraph_bf16.MAX_SLOTS), which test_q4_chains_take_the_largest_buffer
#: covers without decoding.
NUMERIC_SLOTS = 1 << 17
#: The logit (natural log, after the scale) of a key the query is built to
#: match, against about 0 for the test's other keys: such keys outweigh every
#: other at the test's lengths by more than the tolerance resolves.
PLANTED_LOGIT = 32.0


def this_gpu() -> str:
    """The Metal device name of the GPU running the tests."""
    import mlx.core as mx

    return str(mx.device_info(mx.Device(mx.gpu)).get("device_name", ""))


def runs_here(module) -> bool:
    """Whether the runtime runs ``module``'s chains on the GPU running the
    tests: the chip its target pins, or one it also runs on."""
    target = helion_target(module.TARGET.name)
    return this_gpu() in (target.chip, *target.also_runs_on)


CAPTURE = (
    importlib.util.find_spec("helion") is not None and torch.backends.mps.is_available()
)


def run_chain(chain, q, k, v, start: int, k_params=None, v_params=None):
    """``chain`` (``generate_cache_kernels.Chain``) over MLX arrays, as
    ``run_cache_kernel`` in ``MLXInterpreter.h`` runs it: its shapes and
    grid at the call's rows and the buffer's slots (compressed K/V: their
    codes, beside their parameters)."""
    outputs = run_launches(chain, q, k, v, start, k_params, v_params)
    return outputs[chain.result_launch][chain.result_index].reshape(q.shape)


def run_launches(chain, q, k, v, start: int, k_params=None, v_params=None):
    """Every launch's outputs of ``chain``, run as ``run_chain`` runs it."""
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
                x = {"Q": q, "K": k, "V": v, "KParams": k_params, "VParams": v_params}[
                    i.source
                ]
                if i.view_dtype:
                    x = x.view(getattr(mx, i.view_dtype))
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
    return outputs


def planted_query(key, heads: int, rows: int, scale: float):
    """Q ``[1, heads, rows, D]`` whose logit (``scale`` q.k) against
    ``key`` ``[G, D]``, its group's, is PLANTED_LOGIT."""
    q = PLANTED_LOGIT / (scale * (key * key).sum(-1, keepdim=True)) * key
    q = q.repeat_interleave(heads // key.size(0), 0)
    return q[None, :, None, :].expand(1, heads, rows, key.size(-1)).contiguous()


def cases(c):
    """(rows, slots, start) to check chain ``c`` at: the ends of its row
    range, each at two starts of its band. A ring's rows also start where they
    cross its end; a full layer's also at the band's last start, or the last
    within NUMERIC_SLOTS for the open-ended bands. A full layer's buffer is the
    one a growing layer would have there, within the chain's slot range and
    holding the rows; an exact buffer is also checked with its last rows a few
    slots short of its end."""
    for rows in sorted({c.rows_lo, c.rows_hi}):
        if c.window:
            solo_ring, dflash2_ring, large_ring = 2559, 2575, 3071
            slot_sizes = sorted(
                {
                    c.slots_lo,
                    *(
                        s
                        for s in (solo_ring, dflash2_ring, large_ring)
                        if c.slots_lo <= s <= c.slots_hi
                    ),
                }
            )
            for ring_slots in slot_sizes:
                high_start = min(c.start_hi, (2**31 - 1) - rows)
                starts = {
                    c.start_lo,
                    min(high_start, c.start_lo + 2500),
                    ring_slots * (c.start_lo // ring_slots + 1) - rows // 2,
                    high_start,
                }
                for start in sorted(s for s in starts if c.start_lo <= s <= high_start):
                    yield rows, ring_slots, start
            continue
        last = min(c.start_hi, c.slots_hi - rows, max(c.start_lo, NUMERIC_SLOTS - rows))
        starts = {c.start_lo, min(last, c.start_lo + 2500), last}
        if c.slots_lo == c.slots_hi:
            starts.add(last - 3)
        for start in sorted(s for s in starts if c.start_lo <= s <= last):
            slots = max(512, c.slots_lo)
            while slots < start + rows:
                slots *= 2
            slots = min(slots, c.slots_hi)
            yield rows, slots, start


class TestTargets(unittest.TestCase):
    def test_m4_full_verify_dispatch(self) -> None:
        """M4 BF16 multi-row full-attention chains match per-sequence row/start
        boundaries and the M4 R=1 ring keeps its 262142 start cap."""
        from executorch.backends.mlx.helion.registry import Dim, IntRange

        def matches(window, rows, slots, start):
            hits = 0
            for v in m4_max_offgraph_bf16.TARGET.ops[0].variants:
                call = dict(v.call)
                if call["window"] != window:
                    continue
                r = call["q"].shape[2]
                s = call["k"].shape[2]
                st = call["start"]
                r_lo, r_hi = (r.lo, r.hi) if isinstance(r, Dim) else (r, r)
                s_lo, s_hi = (s.lo, s.hi) if isinstance(s, Dim) else (s, s)
                st_lo, st_hi = (st.lo, st.hi) if isinstance(st, IntRange) else (st, st)
                if (
                    r_lo <= rows <= r_hi
                    and s_lo <= slots <= s_hi
                    and st_lo <= start <= st_hi
                ):
                    hits += 1
            return hits

        # R=9..24 full attention starts at 2040; R=8 stays on MLX sdpa_vector.
        self.assertEqual(matches(0, 8, 8192, 4096), 0)
        self.assertEqual(matches(0, 9, 8192, 2039), 0)
        self.assertEqual(matches(0, 9, 8192, 2040), 1)
        self.assertEqual(matches(0, 16, 32768, 16384), 1)
        self.assertEqual(matches(0, 24, 32768, 262142), 1)
        self.assertEqual(matches(0, 24, 32768, 262143), 0)
        # R=25..64 full attention starts at 8192 (leaves 2K-4K on MLX).
        self.assertEqual(matches(0, 25, 16384, 8191), 0)
        self.assertEqual(matches(0, 25, 16384, 8192), 1)
        self.assertEqual(matches(0, 32, 65536, 32000), 1)
        self.assertEqual(matches(0, 64, 65536, 262142), 1)
        # M4 R=1 ring keeps its original 262142 start cap (does not dispatch at 262143).
        self.assertEqual(matches(m5_max_offgraph_bf16.WINDOW, 1, 2559, 262142), 1)
        self.assertEqual(matches(m5_max_offgraph_bf16.WINDOW, 1, 2559, 262143), 0)

    def test_ring_dispatch_contract(self) -> None:
        """Sliding-window ring chains match solo (2559), DFlash1 (2567), and
        DFlash2 (2575) rings at key boundaries, reject undersized rings, keep
        M5 solo R=1 unchained below 2896, and bound M4 GQA R=1 rings."""
        from executorch.backends.mlx.helion.registry import Dim, IntRange

        def matches(module, rows, slots, start):
            hits = 0
            for v in module.TARGET.ops[0].variants:
                call = dict(v.call)
                if call["window"] != m5_max_offgraph_bf16.WINDOW:
                    continue
                r = call["q"].shape[2]
                s = call["k"].shape[2]
                st = call["start"]
                r_lo, r_hi = (r.lo, r.hi) if isinstance(r, Dim) else (r, r)
                s_lo, s_hi = (s.lo, s.hi) if isinstance(s, Dim) else (s, s)
                st_lo, st_hi = (st.lo, st.hi) if isinstance(st, IntRange) else (st, st)
                if (
                    r_lo <= rows <= r_hi
                    and s_lo <= slots <= s_hi
                    and st_lo <= start <= st_hi
                ):
                    hits += 1
            return hits

        for mod in (m5_max_offgraph_bf16, m4_max_offgraph_bf16):
            for slots in (2559, 2567, 2575):
                for rows, start in (
                    (4, 2040),
                    (8, 2040),
                    (16, 724),
                    (32, 724),
                    (64, 724),
                ):
                    self.assertEqual(matches(mod, rows, slots, start), 1)
            # Undersized rings (< window + rows - 1) must miss.
            self.assertEqual(matches(mod, 8, 2048, 2048), 0)
            self.assertEqual(matches(mod, 16, 2060, 2048), 0)
        # M5 R=1 uses cache_ring_attention_partial (dynamic slots, start >= 2896).
        for slots in (2559, 2567, 2575):
            self.assertEqual(matches(m5_max_offgraph_bf16, 1, slots, 2896), 1)
        self.assertEqual(matches(m5_max_offgraph_bf16, 1, 2559, 2048), 0)
        self.assertEqual(matches(m5_max_offgraph_bf16, 1, 2559, 2895), 0)
        # M4 1-row gqa_ring_window_attention_partial keeps its 2559-slot solo
        # restriction (does not dispatch on 2575-slot DFlash rings).
        self.assertEqual(matches(m4_max_offgraph_bf16, 1, 2559, 2559), 1)
        self.assertEqual(matches(m4_max_offgraph_bf16, 1, 2575, 2575), 0)
        self.assertEqual(matches(m4_max_offgraph_bf16, 1, 4095, 2896), 0)
        # Multi-row cache_ring_attention_partial handles larger rings (3071).
        self.assertEqual(matches(m5_max_offgraph_bf16, 8, 3071, 2048), 1)
        self.assertEqual(matches(m4_max_offgraph_bf16, 8, 3071, 2048), 1)

    def test_targets_register(self) -> None:
        for module, _, _, chip in TARGETS:
            with self.subTest(module=module.__name__):
                target = helion_target(module.TARGET.name)
                self.assertEqual(target.chip, chip)
                self.assertEqual(target.also_runs_on, ALSO_RUNS_ON.get(chip, ()))
                self.assertTrue(
                    target.variants_for(CACHE_ATTENTION)
                    + target.variants_for(CACHE_ATTENTION_COMPRESSED)
                )

    def test_sources_record_current_inputs(self) -> None:
        from executorch.backends.mlx.helion.tools import generate_cache_kernels as gen

        for module, source, _, _ in TARGETS:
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
        for module, source, _, chip in TARGETS:
            recorded = gen.Provenance.of(source.read_text())
            self.assertIsNotNone(recorded, f"{source.name} records no provenance")
            if recorded.helion != installed:
                continue
            if chip != this_gpu():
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

        for _, source, _, chip in TARGETS:
            with self.subTest(source=source.name):
                recorded = gen.Provenance.of(source.read_text())
                self.assertIsNotNone(recorded, f"{source.name} records no provenance")
                if not recorded.gpu:
                    self.skipTest(f"{source.name} predates the recorded capture GPU")
                self.assertEqual(recorded.gpu, chip)

    @unittest.skipUnless(
        CAPTURE and importlib.util.find_spec("mlx") is not None,
        "needs Helion, MLX and an MPS device",
    )
    def test_chains_compute_the_cache_attention(self) -> None:
        """Each chain of each target whose source records the installed
        Helion, at each of its ``cases``, in the target's dtype, matches the
        reference. Over compressed K/V the query matches one key strongly,
        stored at slot 0 and at the call's first position, in the first and
        the last chunk: the output, about the mean of their V, is large enough
        for the tolerance to fail a chain that drops either chunk."""
        import mlx.core as mx
        from executorch.backends.mlx.helion.tools import generate_cache_kernels as gen

        rng = torch.Generator().manual_seed(0)
        installed = gen.helion_commit()
        checked = 0
        for module, source, dtype, _ in TARGETS:
            if gen.Provenance.of(source.read_text()).helion != installed:
                continue
            checked += 1
            if not runs_here(module):
                continue
            target = helion_target(module.TARGET.name)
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
            for variant in target.variants_for(CACHE_ATTENTION_COMPRESSED):
                c = gen.chain(target, variant)
                for rows, slots, start in cases(c):
                    with self.subTest(
                        storage=c.kv_storage, rows=rows, slots=slots, start=start
                    ):
                        planes = [
                            (
                                torch.randint(
                                    256,
                                    (1, c.groups, slots, c.head_dim // 2),
                                    dtype=torch.uint8,
                                    generator=rng,
                                ),
                                torch.stack(
                                    (
                                        torch.rand(
                                            1,
                                            c.groups,
                                            slots,
                                            c.head_dim // 32,
                                            generator=rng,
                                        )
                                        * 0.05
                                        + 0.01,
                                        -torch.rand(
                                            1,
                                            c.groups,
                                            slots,
                                            c.head_dim // 32,
                                            generator=rng,
                                        )
                                        * 15,
                                    ),
                                    -1,
                                )
                                .flatten(-2)
                                .half(),
                            )
                            for _ in range(2)
                        ]
                        (k, kp), (v, vp) = planes
                        k[0, :, start], kp[0, :, start] = k[0, :, 0], kp[0, :, 0]
                        key = decompress(k[0, :, 0], kp[0, :, 0], c.kv_storage)
                        q = planted_query(key.float(), c.heads, rows, c.scale).to(dtype)
                        out = run_chain(
                            c,
                            mx.array(q.float().numpy()).astype(mx_dtype),
                            mx.array(k.numpy()),
                            mx.array(v.numpy()),
                            start,
                            mx.array(kp.numpy()),
                            mx.array(vp.numpy()),
                        )
                        expected = cache_attention_compressed(
                            q.float(), k, kp, v, vp, start, 0, c.scale, c.kv_storage
                        )
                        # The chain attends over the values the codec decodes
                        # to: it differs by the BF16 rounding of P in P.V and
                        # of its output.
                        torch.testing.assert_close(
                            torch.from_numpy(np.array(out.astype(mx.float32))),
                            expected,
                            atol=ATOL_Q4,
                            rtol=2**-8,
                        )
        if not checked:
            self.skipTest(f"no source was generated with Helion {installed}")

    @unittest.skipUnless(
        CAPTURE and importlib.util.find_spec("mlx") is not None,
        "needs Helion, MLX and an MPS device",
    )
    def test_q4_chains_decode_like_the_codec(self) -> None:
        """Each Q4_GS32_ZPF16 chain decodes K/V to the values the codec does
        (``decompress``: (code + zero point) * scale rounded to BF16), bit for
        bit. From start 0 a call's first row attends to slot 0 alone, so its
        output is that slot's decoded V and the partial's log2-sum-exp in the
        first chunk is the row's one logit: with a one-hot query, the decoded
        K at that dim times scale * LOG2E. Each run gives each head of a group
        another dim, until every dim of each group's K is read."""
        import mlx.core as mx
        from executorch.backends.mlx.helion.tools import generate_cache_kernels as gen
        from executorch.examples.models.muse_glimmer.helion_kernels.compressed_kv_attention_kernels import (
            LOG2E,
        )

        rng = torch.Generator().manual_seed(0)
        installed = gen.helion_commit()
        checked = 0
        for module, source, dtype, _ in TARGETS:
            if gen.Provenance.of(source.read_text()).helion != installed:
                continue
            if not runs_here(module):
                continue
            target = helion_target(module.TARGET.name)
            mx_dtype = getattr(mx, str(dtype).removeprefix("torch."))
            for variant in target.variants_for(CACHE_ATTENTION_COMPRESSED):
                c = gen.chain(target, variant)
                if c.kv_storage != Q4_GS32_ZPF16:
                    continue
                checked += 1
                rows, slots, d = c.rows_lo, max(512, c.slots_lo), c.head_dim
                hpg = c.heads // c.groups
                k, v = (
                    torch.randint(
                        256,
                        (1, c.groups, slots, d // 2),
                        dtype=torch.uint8,
                        generator=rng,
                    )
                    for _ in range(2)
                )
                kp, vp = (
                    torch.stack(
                        (
                            torch.rand(1, c.groups, slots, d // 32, generator=rng)
                            * 0.05
                            + 0.01,
                            -torch.rand(1, c.groups, slots, d // 32, generator=rng)
                            * 15,
                        ),
                        -1,
                    )
                    .flatten(-2)
                    .half()
                    for _ in range(2)
                )
                key = decompress(k[0, :, 0], kp[0, :, 0], Q4_GS32_ZPF16).float()
                value = decompress(v[0, :, 0], vp[0, :, 0], Q4_GS32_ZPF16)
                partial = c.launches[0]
                lse_index = list(partial.output_names).index("lse")
                for offset in range(d // hpg):
                    with self.subTest(rows=rows, start_lo=c.start_lo, offset=offset):
                        dims = torch.arange(hpg) * (d // hpg) + offset
                        q = torch.zeros(1, c.heads, rows, d)
                        for h in range(c.heads):
                            q[0, h, :, dims[h % hpg]] = 1.0
                        q_mx, k_mx, v_mx, kp_mx, vp_mx = (
                            mx.array(x.numpy()) for x in (q, k, v, kp, vp)
                        )
                        outputs = run_launches(
                            c, q_mx.astype(mx_dtype), k_mx, v_mx, 0, kp_mx, vp_mx
                        )
                        out = outputs[c.result_launch][c.result_index].reshape(q.shape)
                        got = torch.from_numpy(np.array(out.astype(mx.float32)))
                        self.assertTrue(
                            torch.equal(got[0, :, 0], value.repeat_interleave(hpg, 0))
                        )
                        # [chunks, G, R], row j * rows + t of head g * hpg + j.
                        lse = torch.from_numpy(
                            np.array(outputs[0][lse_index].astype(mx.float32))
                        )[0, :, ::rows]
                        torch.testing.assert_close(
                            lse,
                            key[:, dims] * np.float32(c.scale * LOG2E),
                            rtol=1e-6,
                            atol=1e-7,
                        )
        if not checked:
            self.skipTest(f"no source was generated with Helion {installed}")

    @unittest.skipUnless(
        CAPTURE and importlib.util.find_spec("mlx") is not None,
        "needs Helion, MLX and an MPS device",
    )
    def test_q4_chains_take_the_largest_buffer(self) -> None:
        """Each Q4_GS32_ZPF16 chain runs at its largest buffer, the cache's
        limit, from the last start of its band there. Every slot but three
        decodes to zero; those three hold one key the query matches, with V of
        their own, at slot 0, halfway and at the call's first position, so the
        output is the mean of their V, computed without decoding the buffer."""
        import mlx.core as mx
        from executorch.backends.mlx.helion.tools import generate_cache_kernels as gen

        rng = torch.Generator().manual_seed(0)
        installed = gen.helion_commit()
        checked = 0
        for module, source, dtype, _ in TARGETS:
            if gen.Provenance.of(source.read_text()).helion != installed:
                continue
            if not runs_here(module):
                continue
            target = helion_target(module.TARGET.name)
            mx_dtype = getattr(mx, str(dtype).removeprefix("torch."))
            for variant in target.variants_for(CACHE_ATTENTION_COMPRESSED):
                c = gen.chain(target, variant)
                if c.kv_storage != Q4_GS32_ZPF16 or c.window:
                    continue
                self.assertEqual(c.slots_hi, m5_max_offgraph_bf16.MAX_SLOTS)
                rows, slots, d = c.rows_hi, c.slots_hi, c.head_dim
                start = min(c.start_hi, slots - rows)
                if start < c.start_lo:
                    continue
                checked += 1
                planted = (0, start // 2, start)
                codes = torch.randint(
                    256,
                    (len(planted) + 1, c.groups, d // 2),
                    dtype=torch.uint8,
                    generator=rng,
                )
                params = (
                    torch.stack(
                        (
                            torch.rand(
                                len(planted) + 1, c.groups, d // 32, generator=rng
                            )
                            * 0.05
                            + 0.01,
                            -torch.rand(
                                len(planted) + 1, c.groups, d // 32, generator=rng
                            )
                            * 15,
                        ),
                        -1,
                    )
                    .flatten(-2)
                    .half()
                )
                # Codes 0 at scale 0 decode to 0: a logit of 0, and V 0.
                k, v = (
                    mx.zeros((1, c.groups, slots, d // 2), dtype=mx.uint8)
                    for _ in range(2)
                )
                kp, vp = (
                    mx.zeros((1, c.groups, slots, d // 16), dtype=mx.float16)
                    for _ in range(2)
                )
                for i, s in enumerate(planted):
                    k[0, :, s] = mx.array(codes[0].numpy())
                    kp[0, :, s] = mx.array(params[0].numpy())
                    v[0, :, s] = mx.array(codes[i + 1].numpy())
                    vp[0, :, s] = mx.array(params[i + 1].numpy())
                key = decompress(codes[0], params[0], Q4_GS32_ZPF16).float()
                values = decompress(codes[1:], params[1:], Q4_GS32_ZPF16).float()
                q = planted_query(key, c.heads, rows, c.scale).to(dtype)
                with self.subTest(rows=rows, slots=slots, start=start):
                    out = run_chain(
                        c,
                        mx.array(q.float().numpy()).astype(mx_dtype),
                        k,
                        v,
                        start,
                        kp,
                        vp,
                    )
                    expected = values.mean(0).repeat_interleave(c.heads // c.groups, 0)
                    torch.testing.assert_close(
                        torch.from_numpy(np.array(out.astype(mx.float32))),
                        expected[None, :, None, :].expand(1, c.heads, rows, d),
                        atol=ATOL_Q4,
                        rtol=2**-8,
                    )
        if not checked:
            self.skipTest(f"no source was generated with Helion {installed}")

    @unittest.skipUnless(
        CAPTURE and importlib.util.find_spec("mlx") is not None,
        "needs Helion, MLX and an MPS device",
    )
    def test_expired_ring_slot_nan_ignored(self) -> None:
        """Dynamic sliding-window ring chains dispatching at slots=2575,
        start=2575 (after wrap, where physical slot 0..rows-1 hold the current
        tokens and physical slot ``rows`` is outside the visible window) must
        never read expired V slots: poisoning that expired slot with NaN must
        yield finite all-ones output matching ``cache_attention``."""
        import mlx.core as mx
        from executorch.backends.mlx.helion.tools import generate_cache_kernels as gen

        installed = gen.helion_commit()
        checked = 0
        slots, start = 2575, 2575
        for module, source, dtype, _ in TARGETS:
            if gen.Provenance.of(source.read_text()).helion != installed:
                continue
            if not runs_here(module):
                continue
            target = helion_target(module.TARGET.name)
            mx_dtype = getattr(mx, str(dtype).removeprefix("torch."))
            for variant in target.variants_for(CACHE_ATTENTION):
                c = gen.chain(target, variant)
                if not c.window or not (c.slots_lo <= slots <= c.slots_hi):
                    continue
                if not (c.start_lo <= start <= c.start_hi):
                    continue
                checked += 1
                rows = c.rows_lo
                expired_slot = (start + rows) % slots
                q = torch.zeros(1, c.heads, rows, c.head_dim, dtype=dtype)
                k = torch.zeros(1, c.groups, slots, c.head_dim, dtype=dtype)
                v = torch.ones(1, c.groups, slots, c.head_dim, dtype=dtype)
                v[:, :, expired_slot, :] = float("nan")
                with self.subTest(
                    module=module.__name__, rows=rows, expired_slot=expired_slot
                ):
                    out = run_chain(
                        c,
                        *(
                            mx.array(x.float().numpy()).astype(mx_dtype)
                            for x in (q, k, v)
                        ),
                        start,
                    )
                    got = torch.from_numpy(np.array(out.astype(mx.float32)))
                    expected = cache_attention(
                        q.float(), k.float(), v.float(), start, c.window, c.scale
                    )
                    self.assertTrue(torch.isfinite(got).all())
                    torch.testing.assert_close(got, expected, atol=1e-2, rtol=1e-2)
        if not checked:
            self.skipTest(f"no ring chain captured with Helion {installed} runs here")


if __name__ == "__main__":
    unittest.main()
