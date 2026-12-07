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
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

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
from executorch.backends.mlx.helion.interfaces import CACHE_ATTENTION
from executorch.backends.mlx.helion.registry import IntRange, Output, Positions, View
from executorch.backends.mlx.helion.tools import generate_cache_kernels as gen

G, HPG, HEAD_DIM = 2, 4, 64
#: A flat buffer of 64 slots, or a ring of 16 + 8 - 1.
SLOTS, WINDOW, RING, CHUNKS = 64, 16, 23, 4
FLAT, RING_PARTIAL = "cache_flat_attention_partial", "cache_ring_attention_partial"
RUNTIME = Path(__file__).resolve().parents[2] / "runtime"

#: Each kernel's parameters.
PARAMS = {
    FLAT: ("q", "k", "v", "pos", "scale", "chunks"),
    RING_PARTIAL: ("q", "k", "v", "pos", "scale", "chunks", "window"),
    "attention_combine": ("o", "lse", "out"),
}


def cache_variant(
    window=0, kernel=None, q_view=None, scale=HEAD_DIM**-0.5, rows=1
) -> Variant:
    """A variant for ``rows`` rows: ``kernel``'s partials (the layout's own by
    default) and their combine."""
    kernel = kernel or (RING_PARTIAL if window else FLAT)
    slots = RING if window else SLOTS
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


def fake_capture(launch: PinnedLaunch) -> gen.Captured:
    """A launch as Helion captures it: the partials read q, k, v and pos and
    allocate o and lse; the combine reads views of o and lse, which Helion
    names o5 and lse4, and writes its out parameter."""
    fn = launch.kernel.function
    args = dict(zip(PARAMS[fn], launch.args))
    if fn == "attention_combine":
        inputs = (("lse4", "lse"), ("o5", "o"))
        outputs = {"out": args["out"]}
    else:
        g, r, d = args["q"].shape
        chunks = args["chunks"]
        inputs = (("pos", "pos"), ("q", "q"), ("k", "k"), ("v", "v"))
        outputs = {
            "o": TensorSpec((chunks, g, r, d), "float32"),
            "lse": TensorSpec((chunks, g, r), "float32"),
        }
    return gen.Captured(
        gen.Launch(
            name=f"_helion_{fn}",
            source=f"{fn}_body();\n",
            header=f"#include <metal_stdlib>\n\ninline void {fn}_body() {{}}",
            input_names=tuple(n for n, _ in inputs),
            output_names=tuple(outputs),
            inputs=(),
            output_shapes=tuple(s.shape for s in outputs.values()),
            output_dtypes=tuple(s.dtype for s in outputs.values()),
            grid=(32, 1, 1),
            threadgroup=(32, 1, 1),
        ),
        tuple(args[p].shape for _, p in inputs),
        tuple(p for _, p in inputs),
        tuple(outputs),
        PARAMS[fn],
    )


def target(name: str, *variants: Variant) -> HelionTarget:
    register_helion_target(
        HelionTarget(name, "test-chip", (HelionOp(CACHE_ATTENTION, variants),))
    )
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
            (c.heads, c.rows, c.head_dim, c.q_dtype, c.groups, c.slots, c.kv_dtype),
            (G * HPG, 1, HEAD_DIM, "float16", G, SLOTS, "float16"),
        )
        self.assertEqual((c.window, c.start_lo, c.start_hi), (0, 0, 2**31 - 1))
        self.assertEqual(c.scale, gen.float32(HEAD_DIM**-0.5))
        self.assertEqual((c.result_launch, c.result_index), (1, 0))
        partial, combine = c.launches
        self.assertEqual(
            partial.inputs,
            (
                gen.Input("Positions", (1,)),
                gen.Input("Q", (G, HPG, HEAD_DIM)),
                gen.Input("K", (G, SLOTS, HEAD_DIM)),
                gen.Input("V", (G, SLOTS, HEAD_DIM)),
            ),
        )
        # The combine reads lse4 and o5: the partials' outputs 1 and 0.
        self.assertEqual(
            combine.inputs,
            (
                gen.Input("Output", (CHUNKS, G, HPG), 0, 1),
                gen.Input("Output", (CHUNKS, G, HPG, HEAD_DIM), 0, 0),
            ),
        )

    def test_ring_chain_of_several_rows(self) -> None:
        t = target("test-gen-ring", cache_variant(WINDOW, rows=4))
        c = gen.chain(t, t.variants_for(CACHE_ATTENTION)[0])
        self.assertEqual((c.rows, c.window, c.slots), (4, WINDOW, RING))
        self.assertEqual(c.launches[0].inputs[0], gen.Input("Positions", (4,)))
        self.assertEqual(c.launches[0].name, f"_helion_{RING_PARTIAL}")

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


@mock.patch.object(gen, "capture", fake_capture)
class TestEmit(unittest.TestCase):
    def source(self) -> str:
        t = target("test-gen-emit", cache_variant(), cache_variant(WINDOW))
        chains = [gen.chain(t, v, "sig") for v in t.variants_for(CACHE_ATTENTION)]
        return gen.emit(t, chains, "test.module")

    def test_registers_the_chains(self) -> None:
        src = self.source()
        self.assertIn("register_cache_kernels", src)
        self.assertIn('"test-gen-emit"', src)
        self.assertIn('"test-chip"', src)
        self.assertEqual(src.count("// sig\n"), 2)
        # Header parts shared by launches are emitted once.
        self.assertEqual(src.count('R"helion(#include <metal_stdlib>)helion"'), 1)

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
