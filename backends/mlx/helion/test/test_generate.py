# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for tools/generate_cache_kernels.py: a target's cache_attention
variants as the chains the runtime runs, and the C++ source that registers
them. Each launch's capture is faked, so they need neither Helion nor a GPU;
the emitted source is compiled with the system C++ compiler where there is
one.

    python -m pytest backends/mlx/helion/test/test_generate.py
"""

import dataclasses
import importlib
import importlib.metadata
import importlib.util
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

import sympy
from executorch.backends.mlx.helion import (
    Dim,
    helion_target,
    HelionOp,
    HelionTarget,
    KernelRef,
    PinnedLaunch,
    register_helion_target,
    TensorSpec,
    Variant,
)
from executorch.backends.mlx.helion.interfaces import (
    CACHE_ATTENTION,
    CACHE_ATTENTION_COMPRESSED,
)
from executorch.backends.mlx.helion.registry import IntRange, Output, Positions, View
from executorch.backends.mlx.helion.tools import generate_cache_kernels as gen

G, HPG, HEAD_DIM = 2, 4, 64
#: A flat buffer of 64 slots, or a ring of 16 + 8 - 1.
SLOTS, WINDOW, RING, CHUNKS = 64, 16, 23, 4
FLAT, RING_PARTIAL = "cache_flat_attention_partial", "cache_ring_attention_partial"
COMPRESSED = "q4kv_partial"
RUNTIME = Path(__file__).resolve().parents[2] / "runtime"

#: Each kernel's parameters.
PARAMS = {
    FLAT: ("q", "k", "v", "pos", "scale", "chunks"),
    RING_PARTIAL: ("q", "k", "v", "pos", "scale", "chunks", "window"),
    "attention_combine": ("o", "lse", "out"),
    COMPRESSED: ("q", "kc", "kp", "vc", "vp", "pos", "scale", "chunks"),
}


def cache_variant(
    window=0, kernel=None, q_view=None, scale=HEAD_DIM**-0.5, rows=1, slots=None
) -> Variant:
    """A variant for ``rows`` rows (an int, or a ``Dim`` of them) over
    ``slots`` slots: ``kernel``'s partials (the layout's own by default) and
    their combine."""
    kernel = kernel or (RING_PARTIAL if window else FLAT)
    slots = slots or (RING if window else SLOTS)
    qv, kv = (G, HPG * rows, HEAD_DIM), (G, slots, HEAD_DIM)
    q_view = q_view or View("q", qv, "float16")

    def launch(name, args, inputs):
        return PinnedLaunch(KernelRef("test", name), {}, args, inputs)

    f16, f32 = "float16", "float32"
    partial = launch(
        kernel,
        (
            TensorSpec(qv, f16),
            TensorSpec(kv, f16),
            TensorSpec(kv, f16),
            TensorSpec((rows,), "int64"),
            scale,
            CHUNKS,
        )
        + ((window,) if kernel == RING_PARTIAL else ()),
        (
            ("q", q_view),
            ("k", View("k", kv, f16)),
            ("v", View("v", kv, f16)),
            ("pos", Positions("start", rows)),
        ),
    )
    combine = launch(
        "attention_combine",
        (
            TensorSpec((CHUNKS, G, HPG * rows, HEAD_DIM), f32),
            TensorSpec((CHUNKS, G, HPG * rows), f32),
            TensorSpec((G, HPG, rows, HEAD_DIM), f16),
        ),
        (("o", Output(0, "o")), ("lse", Output(0, "lse"))),
    )
    kv_spec = TensorSpec((1, *kv), f16)
    call = (
        ("q", TensorSpec((1, G * HPG, rows, HEAD_DIM), f16)),
        ("k", kv_spec),
        ("v", kv_spec),
        ("start", IntRange(0, 2**31 - 1)),
        ("window", window),
        ("scale", HEAD_DIM**-0.5),
    )
    return Variant(call, (partial, combine), (Output(1, "out"),))


#: The guards fake_capture gives a combine of ranged rows, as Helion's view of
#: o assumes more than one row.
COMBINE_GUARDS = (sympy.Ne(gen.SYMBOLS["rows"], 1),)


def fake_capture(launch: PinnedLaunch) -> gen.Captured:
    """A launch as Helion captures it: the partials read q, k, v and pos and
    allocate o and lse; the combine reads views of o and lse, which Helion
    names o5 and lse4, and writes its out parameter."""
    fn = launch.kernel.function
    args = dict(zip(PARAMS[fn], launch.args))
    if fn == "attention_combine":
        inputs = (("lse4", "lse"), ("o5", "o"))
        outputs = {"out": args["out"]}
    elif fn == COMPRESSED:
        g, r, d = args["q"].shape
        chunks = args["chunks"]
        inputs = (
            ("pos", "pos"),
            ("q", "q"),
            ("kc", "kc"),
            ("kp", "kp"),
            ("vc", "vc"),
            ("vp", "vp"),
        )
        outputs = {
            "o": TensorSpec((chunks, g, r, d), "float32"),
            "lse": TensorSpec((chunks, g, r), "float32"),
        }
    else:
        g, r, d = args["q"].shape
        chunks = args["chunks"]
        inputs = (("pos", "pos"), ("q", "q"), ("k", "k"), ("v", "v"))
        outputs = {
            "o": TensorSpec((chunks, g, r, d), "float32"),
            "lse": TensorSpec((chunks, g, r), "float32"),
        }
    # A grid of a threadgroup per query row, as the partials' grows with rows.
    rows = gen.size(args["out" if fn == "attention_combine" else "q"].shape[-2])
    return gen.Captured(
        gen.Launch(
            name=f"_helion_{fn}",
            source=f"{fn}_body();\n",
            header=f"#include <metal_stdlib>\n\ninline void {fn}_body() {{}}",
            input_names=tuple(n for n, _ in inputs),
            output_names=tuple(outputs),
            inputs=(),
            output_shapes=tuple(gen.shape_of(s.shape) for s in outputs.values()),
            output_dtypes=tuple(s.dtype for s in outputs.values()),
            grid=(32 * rows, sympy.Integer(1), sympy.Integer(1)),
            threadgroup=(32, 1, 1),
        ),
        tuple(gen.shape_of(args[p].shape) for _, p in inputs),
        tuple(p for _, p in inputs),
        tuple(outputs),
        PARAMS[fn],
        COMBINE_GUARDS if fn == "attention_combine" and rows.free_symbols else (),
    )


def compressed_variant(storage=1, rows=1, slots=None) -> Variant:
    """A variant over a compressed full layer: the partials read the codes
    as int32 words beside their parameters, then the combine."""
    slots = slots or SLOTS
    qv = (G, HPG * rows, HEAD_DIM)
    words, params = (G, slots, HEAD_DIM // 8), (G, slots, HEAD_DIM // 16)
    f16, f32 = "float16", "float32"
    partial = PinnedLaunch(
        KernelRef("test", COMPRESSED),
        {},
        (
            TensorSpec(qv, f16),
            TensorSpec(words, "int32"),
            TensorSpec(params, f16),
            TensorSpec(words, "int32"),
            TensorSpec(params, f16),
            TensorSpec((rows,), "int64"),
            HEAD_DIM**-0.5,
            CHUNKS,
        ),
        (
            ("q", View("q", qv, f16)),
            ("kc", View("k", words, "int32")),
            ("kp", View("k_params", params, f16)),
            ("vc", View("v", words, "int32")),
            ("vp", View("v_params", params, f16)),
            ("pos", Positions("start", rows)),
        ),
    )
    combine = PinnedLaunch(
        KernelRef("test", "attention_combine"),
        {},
        (
            TensorSpec((CHUNKS, G, HPG * rows, HEAD_DIM), f32),
            TensorSpec((CHUNKS, G, HPG * rows), f32),
            TensorSpec((G, HPG, rows, HEAD_DIM), f16),
        ),
        (("o", Output(0, "o")), ("lse", Output(0, "lse"))),
    )
    codes = TensorSpec((1, G, slots, HEAD_DIM // 2), "uint8")
    scales = TensorSpec((1, G, slots, HEAD_DIM // 16), f16)
    call = (
        ("q", TensorSpec((1, G * HPG, rows, HEAD_DIM), f16)),
        ("k", codes),
        ("k_params", scales),
        ("v", codes),
        ("v_params", scales),
        ("start", IntRange(0, 2**31 - 1)),
        ("window", 0),
        ("scale", HEAD_DIM**-0.5),
        ("storage", storage),
    )
    return Variant(call, (partial, combine), (Output(1, "out"),))


def target(name: str, *variants: Variant, compressed=()) -> HelionTarget:
    ops = (HelionOp(CACHE_ATTENTION, variants),)
    if compressed:
        ops += (HelionOp(CACHE_ATTENTION_COMPRESSED, tuple(compressed)),)
    register_helion_target(HelionTarget(name, "test-chip", ops))
    return helion_target(name)


def with_call(variant: Variant, **args) -> Variant:
    """``variant`` pinned for a call with ``args`` in place of its own."""
    call = tuple((k, args.get(k, a)) for k, a in variant.call)
    return dataclasses.replace(variant, call=call)


def with_arg(variant: Variant, launch: int, index: int, value) -> Variant:
    """``variant`` with argument ``index`` of launch ``launch`` pinned as
    ``value``."""
    launches = list(variant.launches)
    args = list(launches[launch].args)
    args[index] = value
    launches[launch] = dataclasses.replace(launches[launch], args=tuple(args))
    return dataclasses.replace(variant, launches=tuple(launches))


@mock.patch.object(gen, "capture", fake_capture)
class TestChains(unittest.TestCase):
    def test_flat_chain(self) -> None:
        t = target("test-gen-flat", cache_variant())
        c = gen.chain(t, t.variants_for(CACHE_ATTENTION)[0])
        self.assertEqual(
            (c.heads, c.rows_lo, c.rows_hi, c.head_dim, c.q_dtype, c.groups),
            (G * HPG, 1, 1, HEAD_DIM, "float16", G),
        )
        self.assertEqual(
            (c.slots_lo, c.slots_hi, c.kv_dtype), (SLOTS, SLOTS, "float16")
        )
        self.assertEqual((c.window, c.start_lo, c.start_hi), (0, 0, 2**31 - 1))
        self.assertEqual(c.scale, gen.float32(HEAD_DIM**-0.5))
        self.assertEqual((c.result_launch, c.result_index), (1, 0))
        partial, combine = c.launches
        self.assertEqual(
            partial.inputs,
            (
                gen.Input("Positions", gen.shape_of((1,))),
                gen.Input("Q", gen.shape_of((G, HPG, HEAD_DIM))),
                gen.Input("K", gen.shape_of((G, SLOTS, HEAD_DIM))),
                gen.Input("V", gen.shape_of((G, SLOTS, HEAD_DIM))),
            ),
        )
        # The combine reads lse4 and o5: the partials' outputs 1 and 0.
        self.assertEqual(
            combine.inputs,
            (
                gen.Input("Output", gen.shape_of((CHUNKS, G, HPG)), 0, 1),
                gen.Input("Output", gen.shape_of((CHUNKS, G, HPG, HEAD_DIM)), 0, 0),
            ),
        )

    def test_compressed_chain(self) -> None:
        t = target("test-gen-compressed", compressed=(compressed_variant(),))
        (v,) = t.variants_for(CACHE_ATTENTION_COMPRESSED)
        c = gen.chain(t, v)
        self.assertEqual((c.kv_storage, c.head_dim, c.window), (1, HEAD_DIM, 0))
        partial, _ = c.launches
        words, params = (G, SLOTS, HEAD_DIM // 8), (G, SLOTS, HEAD_DIM // 16)
        self.assertEqual(
            partial.inputs,
            (
                gen.Input("Positions", gen.shape_of((1,))),
                gen.Input("Q", gen.shape_of((G, HPG, HEAD_DIM))),
                gen.Input("K", gen.shape_of(words), view_dtype="int32"),
                gen.Input("KParams", gen.shape_of(params)),
                gen.Input("V", gen.shape_of(words), view_dtype="int32"),
                gen.Input("VParams", gen.shape_of(params)),
            ),
        )
        source = gen.emit(t, [c], "test")
        self.assertIn("/*kv_storage=*/1}", source)
        self.assertIn("CacheKernelSource::KParams", source)
        # The codes' bytes are read as int32 (ScalarType Int) words.
        self.assertIn("0, 0, 3}", source)

    def test_compressed_calls_the_cache_cannot_run_rejected(self) -> None:
        v = compressed_variant()
        call = dict(v.call)
        for i, bad in enumerate(
            (
                with_call(v, storage=0),
                with_call(v, window=WINDOW),
                with_call(v, k_params=TensorSpec(call["k_params"].shape, "float32")),
            )
        ):
            with self.subTest(i):
                t = target(f"test-gen-compressed-bad-{i}", compressed=(bad,))
                with self.assertRaises(ValueError):
                    gen.chain(t, t.variants_for(CACHE_ATTENTION_COMPRESSED)[0])

    def test_ring_chain_of_several_rows(self) -> None:
        t = target("test-gen-ring", cache_variant(WINDOW, rows=4))
        c = gen.chain(t, t.variants_for(CACHE_ATTENTION)[0])
        self.assertEqual(
            (c.rows_lo, c.rows_hi, c.window, c.slots_lo, c.slots_hi),
            (4, 4, WINDOW, RING, RING),
        )
        self.assertEqual(
            c.launches[0].inputs[0], gen.Input("Positions", gen.shape_of((4,)))
        )
        self.assertEqual(c.launches[0].name, f"_helion_{RING_PARTIAL}")

    def test_chain_over_ranges_of_rows_and_slots(self) -> None:
        """A variant over ranges of rows and slots is one chain, whose shapes
        and grid are functions of the call's rows and slots."""
        rows, slots = Dim("rows", 2, 16), Dim("slots", 1, 2**31 - 1)
        t = target("test-gen-ranges", cache_variant(rows=rows, slots=slots))
        c = gen.chain(t, t.variants_for(CACHE_ATTENTION)[0])
        self.assertEqual((c.rows_lo, c.rows_hi), (2, 16))
        self.assertEqual((c.slots_lo, c.slots_hi), (1, 2**31 - 1))
        r, s = gen.SYMBOLS["rows"], gen.SYMBOLS["slots"]
        partial, combine = c.launches
        self.assertEqual(
            partial.inputs,
            (
                gen.Input("Positions", (r,)),
                gen.Input("Q", gen.shape_of((G, HPG * rows, HEAD_DIM))),
                gen.Input("K", (sympy.Integer(G), s, sympy.Integer(HEAD_DIM))),
                gen.Input("V", (sympy.Integer(G), s, sympy.Integer(HEAD_DIM))),
            ),
        )
        self.assertEqual(
            partial.output_shapes[0], gen.shape_of((CHUNKS, G, HPG * rows, HEAD_DIM))
        )
        self.assertEqual(combine.grid[0], 32 * r)

    def test_ranges_must_satisfy_the_kernels_guards(self) -> None:
        """A chain's ranges hold every guard of its kernels: a combine that
        assumes more than one row serves no range with one."""
        t = target(
            "test-gen-guarded",
            cache_variant(rows=Dim("rows", 1, 4), slots=Dim("slots", 2, 64)),
        )
        with self.assertRaisesRegex(ValueError, "Ne\\(rows, 1\\)"):
            gen.chain(t, t.variants_for(CACHE_ATTENTION)[0])

    def test_ranges_the_cache_cannot_run_rejected(self) -> None:
        """Only the call's rows and slots range, each unscaled."""
        cases = {
            "not Dim\\('rows'": cache_variant(rows=Dim("slots", 2, 4)),
            "varying in rows and slots only": with_call(
                cache_variant(),
                q=TensorSpec((1, G * HPG, 1, Dim("head_dim", 32, 64)), "float16"),
            ),
        }
        for i, (error, variant) in enumerate(cases.items()):
            with self.subTest(error):
                try:
                    t = target(f"test-gen-bad-range-{i}", variant)
                except ValueError as e:
                    self.assertRegex(str(e), "size no argument|ranges over")
                    continue
                with self.assertRaisesRegex(ValueError, error):
                    gen.chain(t, t.variants_for(CACHE_ATTENTION)[0])

    def test_variants_the_cache_cannot_run_rejected(self) -> None:
        f32 = "float32"
        cases = {
            "the cache only reshapes it": cache_variant(
                q_view=View("q", (G, HPG, HEAD_DIM // 2), f32)
            ),
            "at an exact window": with_call(cache_variant(), window=IntRange(0, 16)),
            "scale captured as": cache_variant(scale=0.25),
            "o of launch 1 is wired as": with_arg(
                cache_variant(), 1, 0, TensorSpec((2 * CHUNKS, G, HPG, HEAD_DIM), f32)
            ),
            "pos of launch 0 is wired as": with_arg(
                cache_variant(), 0, 3, TensorSpec((1,), "int32")
            ),
            "0 chunks": with_arg(cache_variant(), 0, 5, 0),
            "1 chunks": with_arg(cache_variant(WINDOW), 0, 5, 1),
            "window captured as": with_arg(cache_variant(WINDOW), 0, 6, 8),
            "do not attend over window 16": cache_variant(WINDOW, kernel=FLAT),
            "do not attend over window 0": cache_variant(0, kernel=RING_PARTIAL),
        }
        for i, (error, variant) in enumerate(cases.items()):
            with self.subTest(error):
                t = target(f"test-gen-cannot-run-{i}", variant)
                with self.assertRaisesRegex(ValueError, error):
                    gen.chain(t, t.variants_for(CACHE_ATTENTION)[0])


KERNEL_MODULE = """
SCALE = 2.0


def helper(x):
    return x * SCALE


def kernel(x):
    \"\"\"Doc.\"\"\"
    return helper(x)  # comment


def other(x):
    return x
"""


class TestProvenance(unittest.TestCase):
    def test_helion_commit_is_the_imported_copys(self) -> None:
        """pip's record names the commit only of the install it describes: an
        unpacked copy of Helion imported ahead of it is refused."""
        commit = "a" * 40
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for copy in ("unpacked", "site"):
                (root / copy / "helion").mkdir(parents=True)
                (root / copy / "helion" / "__init__.py").write_text("")
            info = root / "site" / "helion-0.0.0.dist-info"
            info.mkdir()
            (info / "METADATA").write_text(
                "Metadata-Version: 2.1\nName: helion\nVersion: 0.0.0\n"
            )
            (info / "RECORD").write_text(
                "helion/__init__.py,,\nhelion-0.0.0.dist-info/METADATA,,\n"
            )
            (info / "direct_url.json").write_text(
                '{"url": "https://github.com/pytorch/helion.git", '
                f'"vcs_info": {{"vcs": "git", "commit_id": "{commit}"}}}}'
            )
            dist = importlib.metadata.PathDistribution(info)

            def imported_from(copy):
                spec = importlib.util.spec_from_file_location(
                    "helion", root / copy / "helion" / "__init__.py"
                )
                return (
                    mock.patch.object(
                        gen.importlib.util, "find_spec", return_value=spec
                    ),
                    mock.patch.object(
                        gen.importlib.metadata, "distribution", return_value=dist
                    ),
                )

            spec, distribution = imported_from("site")
            with spec, distribution:
                self.assertEqual(gen.helion_commit(), commit)
            spec, distribution = imported_from("unpacked")
            with spec, distribution:
                with self.assertRaisesRegex(RuntimeError, "not the pip install"):
                    gen.helion_commit()

    @mock.patch.object(gen, "capture", fake_capture)
    def test_source_records_its_provenance(self) -> None:
        t = target("test-gen-provenance", cache_variant())
        chains = [gen.chain(t, v, "sig") for v in t.variants_for(CACHE_ATTENTION)]
        p = gen.Provenance(
            "test.module",
            "0" * 40,
            "2.15.0",
            {"kernel k": "0123456789abcdef", "target": "fedcba9876543210"},
        )
        self.assertEqual(gen.Provenance.of(gen.emit(t, chains, "test.module", p)), p)
        self.assertIsNone(gen.Provenance.of(gen.emit(t, chains, "test.module")))

    def test_kernel_code_is_what_the_kernel_runs(self) -> None:
        """A kernel's code covers it and the module-level code it reads, not
        comments, docstrings or code it does not read."""
        same = {
            "docs": KERNEL_MODULE.replace("Doc.", "Other doc.").replace(
                "# comment", "# other comment"
            ),
            "unread": KERNEL_MODULE.replace("    return x\n", "    return -x\n"),
        }
        changed = {
            "helper": KERNEL_MODULE.replace("x * SCALE", "x + SCALE"),
            "constant": KERNEL_MODULE.replace("SCALE = 2.0", "SCALE = 3.0"),
            "kernel": KERNEL_MODULE.replace("helper(x)  #", "helper(x) + 1  #"),
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, text in {"base": KERNEL_MODULE, **same, **changed}.items():
                Path(tmp, f"kernels_{name}.py").write_text(textwrap.dedent(text))
            sys.path.insert(0, tmp)
            importlib.invalidate_caches()
            try:
                base = gen.kernel_code("kernels_base", "kernel")
                for name in same:
                    self.assertEqual(gen.kernel_code(f"kernels_{name}", "kernel"), base)
                for name in changed:
                    self.assertNotEqual(
                        gen.kernel_code(f"kernels_{name}", "kernel"), base
                    )
            finally:
                sys.path.remove(tmp)

    def test_inputs_cover_a_compressed_only_target(self) -> None:
        """A target of compressed variants only records its variants and its
        kernels' code, as one of floats does: a change to either makes its
        source stale."""
        module = "kernels_inputs_compressed"

        def target_inputs(text: str, chunks: int) -> dict:
            v = with_arg(compressed_variant(), 0, 7, chunks)
            partial, combine = v.launches
            v = dataclasses.replace(
                v,
                launches=(
                    dataclasses.replace(partial, kernel=KernelRef(module, "kernel")),
                    dataclasses.replace(combine, kernel=KernelRef(module, "other")),
                ),
            )
            ops = (HelionOp(CACHE_ATTENTION_COMPRESSED, (v,)),)
            t = HelionTarget("test-gen-inputs-compressed", "test-chip", ops)
            with tempfile.TemporaryDirectory() as tmp:
                Path(tmp, f"{module}.py").write_text(textwrap.dedent(text))
                sys.path.insert(0, tmp)
                sys.modules.pop(module, None)
                importlib.invalidate_caches()
                try:
                    return gen.inputs(t)
                finally:
                    sys.path.remove(tmp)
                    sys.modules.pop(module, None)

        base = target_inputs(KERNEL_MODULE, CHUNKS)
        chunks = target_inputs(KERNEL_MODULE, 2 * CHUNKS)
        code = target_inputs(
            KERNEL_MODULE.replace("x * SCALE", "x * SCALE + 1"), CHUNKS
        )

        def changed(other: dict) -> list:
            return sorted(
                k for k in base.keys() | other.keys() if base.get(k) != other.get(k)
            )

        self.assertIn("kernel kernel", base)
        self.assertIn("kernel other", base)
        self.assertEqual(changed(chunks), ["target"])
        self.assertEqual(changed(code), ["kernel kernel"])


@mock.patch.object(gen, "capture", fake_capture)
class TestEmit(unittest.TestCase):
    def test_cxx_expressions(self) -> None:
        r, s = gen.SYMBOLS["rows"], gen.SYMBOLS["slots"]
        from torch.utils._sympy.functions import FloorDiv

        self.assertEqual(gen.cxx(16 * r), "(16 * rows)")
        self.assertEqual(
            gen.cxx(FloorDiv(16 * r + 31, 32) * 64), "(64 * ((31 + (16 * rows)) / 32))"
        )
        self.assertEqual(gen.cxx(128 * s), "(128 * slots)")
        with self.assertRaises(ValueError):
            gen.cxx(r / 3)
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            gen.cxx(FloorDiv(5 - r, 3))

    def test_helion_size_expressions(self) -> None:
        """Helion's runtime sizes, stated in the kernel's arguments' sizes,
        as expressions of the chain's symbols."""
        r, s = gen.SYMBOLS["rows"], gen.SYMBOLS["slots"]
        from torch.utils._sympy.functions import PythonMod

        sizes = {"q": (2, 16 * r, 128), "k": (2, s, 128)}
        grid = ("mul", 128, ("floordiv", ("add", 15, ("size", "q", 1)), 16))
        self.assertEqual(gen.size_expr(grid, sizes), 128 * r)
        self.assertEqual(
            gen.size_expr(("mod", ("size", "k", 1), 4), sizes), PythonMod(s, 4)
        )
        self.assertEqual(
            gen.size_expr(("max", ("size", "k", 1), 3), sizes), sympy.Max(s, 3)
        )
        fits = ("le", ("mul", 256, ("size", "k", 1)), 2**31 - 1)
        self.assertEqual(gen.size_guard(fits, sizes), sympy.Le(256 * s, 2**31 - 1))
        self.assertIs(gen.size_guard(("eq", ("size", "q", 0), 2), sizes), sympy.true)

    def source(self) -> str:
        ranged = cache_variant(
            rows=Dim("rows", 2, 16), slots=Dim("slots", 1, 2**31 - 1)
        )
        t = target("test-gen-emit", cache_variant(), cache_variant(WINDOW), ranged)
        chains = [gen.chain(t, v, "sig") for v in t.variants_for(CACHE_ATTENTION)]
        return gen.emit(t, chains, "test.module")

    def test_registers_the_chains(self) -> None:
        src = self.source()
        self.assertIn("register_cache_kernels", src)
        self.assertIn('"test-gen-emit"', src)
        self.assertIn('"test-chip"', src)
        self.assertEqual(src.count("// sig\n"), 3)
        # Exact chains give exact shapes; the ranged one gives functions.
        self.assertIn(f"exact_shape({{{G}, {SLOTS}, {HEAD_DIM}}})", src)
        self.assertIn(
            "[](int64_t, int64_t slots) -> std::vector<int32_t> "
            f"{{ return {{{G}, static_cast<int32_t>(slots), {HEAD_DIM}}}; }}",
            src,
        )
        self.assertIn("/*rows_lo=*/2, /*rows_hi=*/16", src)
        # Header parts shared by launches are emitted once.
        self.assertEqual(src.count('R"helion(#include <metal_stdlib>)helion"'), 1)

    def test_registers_the_chips_it_also_runs_on(self) -> None:
        t = target("test-gen-emit-also", cache_variant())
        t = dataclasses.replace(t, also_runs_on=("test-chip-pro", "test-chip-base"))
        chains = [gen.chain(t, v, "sig") for v in t.variants_for(CACHE_ATTENTION)]
        src = gen.emit(t, chains, "test.module")
        self.assertIn(
            "// pinned for test-chip, and run on test-chip-pro and test-chip-base too.",
            src,
        )
        self.assertIn('    },\n    {"test-chip-pro", "test-chip-base"}});', src)
        self.assertNotIn("run on", self.source())

    @unittest.skipUnless(shutil.which("c++"), "needs a C++ compiler")
    def test_compiles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "kernels.cpp"
            path.write_text(self.source())
            subprocess.run(
                ["c++", "-std=c++17", "-fsyntax-only", f"-I{RUNTIME}", str(path)],
                check=True,
                capture_output=True,
            )

    @unittest.skipUnless(
        shutil.which("c++") and shutil.which("ar"), "needs a C++ toolchain"
    )
    def test_registers_when_linked_as_the_backend_is(self) -> None:
        """A generated source registers its chains from a static library linked
        whole, as executorch_target_link_options_shared_lib links mlxdelegate,
        whose sources it is built into; nothing references it, so a plain link
        drops it."""
        src = self.source()
        main = (
            '#include "MLXCacheKernels.h"\n#include <cstdio>\n'
            "int main() {\n"
            "  for (const auto& s : executorch::backends::mlx::cache_kernel_sets()) {\n"
            '    std::printf("%s %zu\\n", std::string(s.target).c_str(), s.chains.size());\n'
            "  }\n}\n"
        )
        with tempfile.TemporaryDirectory() as tmp:

            def run(*cmd):
                return subprocess.run(
                    cmd, cwd=tmp, check=True, capture_output=True, text=True
                ).stdout

            Path(tmp, "kernels.cpp").write_text(src)
            Path(tmp, "main.cpp").write_text(main)
            cxx = ("c++", "-std=c++17", f"-I{RUNTIME}")
            run(*cxx, "-c", "kernels.cpp", "-o", "kernels.o")
            run("ar", "rcs", "libkernels.a", "kernels.o")
            if sys.platform == "darwin":
                whole = ("-Wl,-force_load,libkernels.a",)
            else:
                whole = (
                    "-Wl,--whole-archive",
                    "libkernels.a",
                    "-Wl,--no-whole-archive",
                )
            run(*cxx, "main.cpp", *whole, "-o", "whole")
            run(*cxx, "main.cpp", "libkernels.a", "-o", "plain")
            self.assertEqual(run("./whole"), f"test-gen-emit {src.count('// sig')}\n")
            self.assertEqual(run("./plain"), "")


if __name__ == "__main__":
    unittest.main()
