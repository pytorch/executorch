# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Generate the C++ source that builds a Helion target's off-graph cache
attention chains into the MLX backend.

    python -m executorch.backends.mlx.helion.tools.generate_cache_kernels \\
        <target module> <generated>.cpp

Imports the target's module (its ``TARGET``), captures each launch of its
``cache_attention`` variants with Helion at the pinned config
(``codegen/capture.py``: the Metal source and grid, nothing compiled or run;
needs Helion and an MPS device), checks that the cache can run each chain as
wired, and writes a source that registers the chains
(``runtime/MLXCacheKernels.h``). A backend built with it
(``-DET_MLX_CACHE_KERNEL_SOURCES=<source>``) runs them on the target's chip;
export and the .pte are unchanged.

A source records what it was generated from (``Provenance``): the Helion
commit and torch version that captured it, and a digest of each other input
(``inputs``: each kernel its target launches, the target's variants, and the
capture, registry and generator code, without comments or docstrings). So a
source stays pinned to its own Helion when Helion moves on for anything else,
and ``stale_inputs`` (no Helion needed) tells when an input changed and the
source must be generated again. ::

    python -m executorch.backends.mlx.helion.tools.generate_cache_kernels \\
        --check <generated>.cpp ...

checks a source: its inputs are current, the installed Helion is the one it
records, and capturing again writes the same bytes.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from executorch.backends.mlx.builder.op_helpers import torch_dtype_to_scalar_type
from executorch.backends.mlx.helion.interfaces import CACHE_ATTENTION
from executorch.backends.mlx.helion.registry import (
    Arg,
    bounds,
    float32,
    helion_target,
    HelionTarget,
    Output,
    PinnedLaunch,
    Positions,
    TensorSpec,
    thaw,
    Variant,
    View,
)

INT32_MAX = 2**31 - 1


@dataclass(frozen=True)
class Input:
    source: str  # "Q", "K", "V", "Positions" or "Output"
    shape: Tuple[int, ...]
    launch: int = 0
    index: int = 0


@dataclass(frozen=True)
class Launch:
    name: str
    source: str
    header: str
    input_names: Tuple[str, ...]
    output_names: Tuple[str, ...]
    inputs: Tuple[Input, ...]
    output_shapes: Tuple[Tuple[int, ...], ...]
    output_dtypes: Tuple[str, ...]
    grid: Tuple[int, int, int]
    threadgroup: Tuple[int, int, int]


@dataclass(frozen=True)
class Chain:
    """A ``CacheAttentionKernel``: see ``runtime/MLXCacheKernels.h``."""

    signature: str
    heads: int
    rows: int
    head_dim: int
    q_dtype: str
    scale: float
    groups: int
    slots: int
    kv_dtype: str
    window: int
    start_lo: int
    start_hi: int
    launches: Tuple[Launch, ...]
    result_launch: int
    result_index: int


@dataclass(frozen=True)
class Captured:
    """One pinned launch as MLX runs it (its inputs not yet wired), the shape
    it reads each input as, and the kernel parameter each buffer is or views
    (None for an input, its own name for an output, the kernel allocates)."""

    launch: Launch
    input_shapes: Tuple[Tuple[int, ...], ...]
    input_params: Tuple[Optional[str], ...]
    output_params: Tuple[str, ...]
    params: Tuple[str, ...]


def capture(launch: PinnedLaunch) -> Captured:
    from executorch.backends.mlx.helion.codegen import capture as helion_capture

    module, fn = launch.kernel.module, launch.kernel.function
    req = {
        "module": module,
        "kernel": fn,
        "args": [
            (
                {"shape": list(a.shape), "dtype": a.dtype}
                if isinstance(a, TensorSpec)
                else {"value": a}
            )
            for a in launch.args
        ],
        "config": thaw(launch.config),
    }
    args = helion_capture.placeholder_args(req["args"])
    metal = helion_capture.capture_launch(req, args)
    k = metal.to_mlx(init_value=None)
    params = tuple(
        inspect.signature(vars(importlib.import_module(module))[fn]).parameters
    )
    if len(params) != len(launch.args):
        raise ValueError(
            f"{fn} takes {list(params)}, pinned with {len(launch.args)} arguments"
        )
    storage = {
        a.untyped_storage().data_ptr(): p
        for p, a in zip(params, args)
        if isinstance(a, torch.Tensor)
    }

    def param(t: torch.Tensor) -> Optional[str]:
        return storage.get(t.untyped_storage().data_ptr())

    # MLX's name for a buffer is its own, with "_" appended where MLX declares it.
    buffers = {a.name: a.value for a in metal.arguments if a.binding == "buffer"}

    def buffer(mlx_name: str) -> Tuple[str, torch.Tensor]:
        name = mlx_name
        while name not in buffers and name.endswith("_"):
            name = name[:-1]
        return name, buffers[name]

    outputs = []
    for mlx_name in k.output_names:
        name, t = buffer(mlx_name)
        outputs.append(param(t) or name)
    return Captured(
        Launch(
            name=k.name,
            source=k.source,
            header=k.header,
            input_names=tuple(k.input_names),
            output_names=tuple(k.output_names),
            inputs=(),
            output_shapes=tuple(tuple(s) for s in k.output_shapes),
            output_dtypes=tuple(str(d).removeprefix("torch.") for d in k.output_dtypes),
            grid=tuple(k.grid),
            threadgroup=tuple(k.threadgroup),
        ),
        tuple(tuple(t.shape) for t in k.inputs),
        tuple(param(t) for t in k.inputs),
        tuple(outputs),
        params,
    )


def chain(  # noqa: C901
    target: HelionTarget, variant: Variant, signature: str = ""
) -> Chain:
    """``variant`` as the cache runs it. Raises when the cache cannot: a call
    of more than one sequence, or a launch that reads anything but the call's
    q, staged K/V or positions, reshaped, or an earlier launch's output."""
    call = dict(variant.call)
    qs, ks = call["q"], call["k"]
    t = qs.shape[2]
    where = f"{target.name}: cache_attention variant at {t} rows"
    window = call["window"]
    if (
        qs.shape[0] != 1
        or ks.shape[0] != 1
        or call["v"] != ks
        or ks.shape[3] != qs.shape[3]
        or not isinstance(window, int)
    ):
        raise ValueError(
            f"{where}: the cache runs one sequence's call with v like k, of q's "
            "head dim, at an exact window"
        )
    captured = [capture(launch) for launch in variant.launches]
    # A ring's partials take its window; a full layer's take none.
    if bool(window) != any("window" in c.params for c in captured):
        raise ValueError(f"{where}: its launches do not attend over window {window}")
    launches: List[Launch] = []
    for j, (pinned, c) in enumerate(zip(variant.launches, captured)):
        args = dict(zip(c.params, pinned.args))
        for name, expected in (("scale", float32(call["scale"])), ("window", window)):
            if name in args and float32(args[name]) != expected:
                raise ValueError(f"{where}: {name} captured as {args[name]}")
        if args.get("chunks", 2) < (2 if window else 1):
            raise ValueError(f"{where}: {args['chunks']} chunks")
        wires = dict(pinned.inputs)
        inputs = []
        for mlx_name, p, read in zip(
            c.launch.input_names, c.input_params, c.input_shapes
        ):
            if p not in wires:
                raise ValueError(
                    f"{where}: input {mlx_name!r} of launch {j} is unwired"
                )
            w = wires[p]
            if isinstance(w, (Arg, View)) and w.name in ("q", "k", "v"):
                arg = call[w.name]
                seen = w if isinstance(w, View) else arg
                if seen.dtype != arg.dtype or math.prod(seen.shape) != math.prod(
                    arg.shape
                ):
                    raise ValueError(
                        f"{where}: views {w.name} {arg.dtype}{list(arg.shape)} as "
                        f"{seen.dtype}{list(seen.shape)}; the cache only reshapes it"
                    )
                wired, source, launch_of, index = seen, w.name.upper(), 0, 0
            elif isinstance(w, Positions) and w.start == "start" and w.length == t:
                wired, source, launch_of, index = (
                    TensorSpec((t,), "int64"),
                    "Positions",
                    0,
                    0,
                )
            elif isinstance(w, Output) and 0 <= w.launch < j:
                if w.name not in captured[w.launch].output_params:
                    raise ValueError(
                        f"{where}: launch {w.launch} has no output {w.name!r}"
                    )
                index = captured[w.launch].output_params.index(w.name)
                produced = launches[w.launch]
                wired = TensorSpec(
                    produced.output_shapes[index], produced.output_dtypes[index]
                )
                source, launch_of = "Output", w.launch
            else:
                raise ValueError(
                    f"{where}: {p!r} of launch {j} reads {w}, which the cache lacks"
                )
            if args[p] != TensorSpec(tuple(wired.shape), wired.dtype):
                raise ValueError(
                    f"{where}: {p} of launch {j} is wired as {wired.dtype}"
                    f"{list(wired.shape)}, pinned as {args[p]}"
                )
            if math.prod(read) != math.prod(wired.shape):
                raise ValueError(f"{where}: launch {j} reads {p} as {list(read)}")
            inputs.append(Input(source, read, launch_of, index))
        launches.append(replace(c.launch, inputs=tuple(inputs)))
    (result,) = variant.results
    if result.name not in captured[result.launch].output_params:
        raise ValueError(
            f"{where}: launch {result.launch} has no output {result.name!r}"
        )
    result_index = captured[result.launch].output_params.index(result.name)
    produced = launches[result.launch]
    if (
        math.prod(produced.output_shapes[result_index]) != math.prod(qs.shape)
        or produced.output_dtypes[result_index] != qs.dtype
    ):
        raise ValueError(f"{where}: result {result} is not q's size and dtype")
    start_lo, start_hi = bounds(call["start"])
    return Chain(
        signature=signature,
        heads=qs.shape[1],
        rows=t,
        head_dim=qs.shape[3],
        q_dtype=qs.dtype,
        scale=float32(call["scale"]),
        groups=ks.shape[1],
        slots=ks.shape[2],
        kv_dtype=ks.dtype,
        window=window,
        start_lo=start_lo,
        start_hi=min(start_hi, INT32_MAX),
        launches=tuple(launches),
        result_launch=result.launch,
        result_index=result_index,
    )


def _signature(variant: Variant) -> str:
    """``kernel(float16[2, 16, 128], ..., 16) + ...``: a chain's launches."""

    def arg(a) -> str:
        return f"{a.dtype}{list(a.shape)}" if isinstance(a, TensorSpec) else repr(a)

    return " + ".join(
        f"{p.kernel.function}({', '.join(arg(a) for a in p.args)})"
        for p in variant.launches
    )


def _scalar_type(dtype: str) -> int:
    return torch_dtype_to_scalar_type(getattr(torch, dtype))


def _ints(xs: Sequence[int]) -> str:
    return "{" + ", ".join(str(int(x)) for x in xs) + "}"


def _strings(xs: Sequence[str]) -> str:
    return "{" + ", ".join(json.dumps(x) for x in xs) + "}"


def _raw(text: str) -> str:
    if ')helion"' in text:
        raise ValueError("a kernel's text ends the raw string delimiter")
    return f'R"helion({text})helion"'


#: The code besides a target's kernels that decides what a source holds.
CODE = {
    "capture": "executorch.backends.mlx.helion.codegen.capture",
    "generator": "executorch.backends.mlx.helion.tools.generate_cache_kernels",
    "registry": "executorch.backends.mlx.helion.registry",
}


def _tree(module: str) -> ast.Module:
    """``module``'s syntax tree, read without importing it (the kernels and
    the capture import Helion)."""
    spec = importlib.util.find_spec(module)
    if spec is None or spec.origin is None:
        raise ValueError(f"no module {module}")
    return ast.parse(Path(spec.origin).read_text())


def _code(node: ast.AST) -> str:
    """``node`` as code, without comments, formatting or docstrings."""
    node = copy.deepcopy(node)
    for n in ast.walk(node):
        body = getattr(n, "body", None)
        if (
            isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef))
            and body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            n.body = body[1:] or [ast.Pass()]
    return ast.dump(node)


def kernel_code(module: str, function: str) -> str:
    """Kernel ``function`` of ``module`` as code, with the module-level
    functions, classes and assignments it reads, transitively."""
    defs: Dict[str, ast.stmt] = {}
    for node in _tree(module).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            defs[node.name] = node
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                for n in ast.walk(t):
                    if isinstance(n, ast.Name):
                        defs[n.id] = node
    if function not in defs:
        raise ValueError(f"{module} defines no {function}")
    seen, todo, parts = set(), [function], set()
    while todo:
        name = todo.pop()
        if name in seen or name not in defs:
            continue
        seen.add(name)
        parts.add(_code(defs[name]))
        todo.extend(n.id for n in ast.walk(defs[name]) if isinstance(n, ast.Name))
    return "\n".join(sorted(parts))


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def inputs(target: HelionTarget) -> Dict[str, str]:
    """A digest of each input that, with the Helion and torch that capture
    it, decides ``target``'s source: each kernel its variants launch, the
    variants, and the capture, registry and generator code."""
    variants = target.variants_for(CACHE_ATTENTION)
    out = {"target": _digest(repr((target.name, target.chip, variants)))}
    for ref in {launch.kernel for v in variants for launch in v.launches}:
        out[f"kernel {ref.function}"] = _digest(kernel_code(ref.module, ref.function))
    for name, module in CODE.items():
        out[name] = _digest(_code(_tree(module)))
    return dict(sorted(out.items()))


def helion_commit() -> str:
    """The installed Helion's commit, from its git checkout (``-dirty`` with
    local changes to the package) or from pip's record of a git install."""
    spec = importlib.util.find_spec("helion")
    if spec is None or spec.origin is None:
        raise RuntimeError("Helion is not installed")
    root = Path(spec.origin).resolve().parent.parent

    def git(*args: str) -> str:
        r = subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True
        )
        return r.stdout.strip() if r.returncode == 0 else ""

    if (
        git("rev-parse", "--show-toplevel")
        and Path(git("rev-parse", "--show-toplevel")).resolve() == root
    ):
        dirty = git("status", "--porcelain", "--untracked-files=no", "--", "helion")
        return git("rev-parse", "HEAD") + ("-dirty" if dirty else "")
    try:
        record = importlib.metadata.distribution("helion").read_text("direct_url.json")
    except importlib.metadata.PackageNotFoundError:
        record = None
    commit = json.loads(record or "{}").get("vcs_info", {}).get("commit_id")
    if not commit:
        raise RuntimeError(
            f"cannot tell which Helion commit is installed at {root}: use a git "
            "checkout or pip install it from git"
        )
    return commit


@dataclass(frozen=True)
class Provenance:
    """What a source was generated from: its target's module, the Helion
    commit and torch version that captured it, and its ``inputs``."""

    module: str
    helion: str
    torch: str
    inputs: Dict[str, str]

    def lines(self) -> List[str]:
        return [
            f"// Captured with Helion {self.helion} and torch {self.torch},",
            "// from these inputs (generate_cache_kernels.inputs):",
            *(f"//   {name} {digest}" for name, digest in self.inputs.items()),
        ]

    @staticmethod
    def of(source: str) -> Optional[Provenance]:
        """The provenance ``source`` records, or None."""
        module = re.search(r"^// (\S+); regenerate rather than edit\.$", source, re.M)
        captured = re.search(
            r"^// Captured with Helion (\S+) and torch (\S+),$", source, re.M
        )
        if not module or not captured:
            return None
        found = re.findall(r"^//   (\S+(?: \S+)?) ([0-9a-f]{16})$", source, re.M)
        return Provenance(
            module.group(1), captured.group(1), captured.group(2), dict(found)
        )


def stale_inputs(source: str) -> List[str]:
    """The inputs of ``source``'s target whose digests differ from the ones
    it records (every input when it records none). Needs no Helion."""
    recorded = Provenance.of(source)
    if recorded is None:
        raise ValueError("the source records no provenance: generate it again")
    target = helion_target(importlib.import_module(recorded.module).TARGET.name)
    current = inputs(target)
    return sorted(
        k
        for k in current.keys() | recorded.inputs.keys()
        if current.get(k) != recorded.inputs.get(k)
    )


def emit(
    target: HelionTarget,
    chains: Sequence[Chain],
    module: str,
    provenance: Optional[Provenance] = None,
) -> str:
    """The C++ source that registers ``chains``."""
    texts: Dict[str, str] = {}

    def text(value: str) -> str:
        if value not in texts:
            texts[value] = f"kText{len(texts)}"
        return texts[value]

    def header(value: str) -> str:
        """Its parts, deduplicated: chains share most of their headers."""
        return "{" + ", ".join(text(p) for p in value.split("\n\n")) + "}"

    body = []
    for c in chains:
        launches = []
        for launch in c.launches:
            inputs = ", ".join(
                f"{{CacheKernelSource::{i.source}, {_ints(i.shape)}, {i.launch}, {i.index}}}"
                for i in launch.inputs
            )
            launches.append(
                "          {"
                f"{json.dumps(launch.name)}, {text(launch.source)},\n"
                f"           {header(launch.header)},\n"
                f"           {_strings(launch.input_names)}, {_strings(launch.output_names)},\n"
                f"           {{{inputs}}},\n"
                f"           {{{', '.join(_ints(s) for s in launch.output_shapes)}}}, "
                f"{_ints(_scalar_type(d) for d in launch.output_dtypes)}, "
                f"{_ints(launch.grid)}, {_ints(launch.threadgroup)}}},"
            )
        body.append(
            f"      // {c.signature}\n"
            "      {"
            f"/*heads=*/{c.heads}, /*rows=*/{c.rows}, /*head_dim=*/{c.head_dim}, "
            f"/*q_dtype=*/{_scalar_type(c.q_dtype)}, /*scale=*/{c.scale!r}f, "
            f"/*groups=*/{c.groups}, /*slots=*/{c.slots}, "
            f"/*kv_dtype=*/{_scalar_type(c.kv_dtype)}, /*window=*/{c.window}, "
            f"/*start_lo=*/{c.start_lo}, /*start_hi=*/{c.start_hi},\n"
            "       {\n" + "\n".join(launches) + "\n       },\n"
            f"       /*result_launch=*/{c.result_launch}, "
            f"/*result_index=*/{c.result_index}}},"
        )
    constants = [
        f"constexpr std::string_view {name} = {_raw(value)};"
        for value, name in texts.items()
    ]
    return "\n".join(
        [
            "// @"
            "generated by backends/mlx/helion/tools/generate_cache_kernels.py from",
            f"// {module}; regenerate rather than edit.",
            "//",
            f"// Target {target.name}: {len(chains)} off-graph cache attention chains,",
            f"// pinned for {target.chip}.",
            *(["//", *provenance.lines()] if provenance else []),
            "",
            '#include "MLXCacheKernels.h"',
            "",
            "#include <string_view>",
            "",
            "namespace {",
            "",
            "using ::executorch::backends::mlx::CacheKernelSource;",
            "",
            *constants,
            "",
            "const bool kRegistered = ::executorch::backends::mlx::register_cache_kernels({",
            f"    {json.dumps(target.name)},",
            f"    {json.dumps(target.chip)},",
            "    {",
            *body,
            "    }});",
            "",
            "} // namespace",
            "",
        ]
    )


def generate(module: str) -> str:
    target = helion_target(importlib.import_module(module).TARGET.name)
    variants = target.variants_for(CACHE_ATTENTION)
    if not variants:
        raise ValueError(f"{target.name} pins no cache_attention variant")
    provenance = Provenance(module, helion_commit(), torch.__version__, inputs(target))
    return emit(
        target, [chain(target, v, _signature(v)) for v in variants], module, provenance
    )


def check(path: Path) -> List[str]:
    """What is wrong with generated source ``path``: inputs changed since it
    was generated, a Helion other than the one it records, or other bytes
    when captured again."""
    source = path.read_text()
    recorded = Provenance.of(source)
    if recorded is None:
        return [f"{path}: records no provenance; generate it again"]
    problems = [
        f"{path}: {name} changed since it was generated; generate it again"
        for name in stale_inputs(source)
    ]
    installed = helion_commit()
    if installed != recorded.helion:
        problems.append(
            f"{path}: generated with Helion {recorded.helion}; {installed} is installed"
        )
    elif generate(recorded.module) != source:
        problems.append(
            f"{path}: Helion {installed} with torch {torch.__version__} captures "
            f"other code (it was generated with torch {recorded.torch})"
        )
    return problems


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "module", nargs="?", help="the target's module, which defines TARGET"
    )
    parser.add_argument("output", nargs="?", type=Path, help="the C++ source to write")
    parser.add_argument(
        "--check",
        nargs="+",
        type=Path,
        metavar="SOURCE",
        help="check generated sources instead: their inputs are current, the "
        "installed Helion is the one they record, and they capture the same again",
    )
    args = parser.parse_args(argv)
    if args.check:
        problems = [p for path in args.check for p in check(path)]
        print("\n".join(problems) or f"{len(args.check)} sources are current")
        sys.exit(1 if problems else 0)
    if not args.module or not args.output:
        parser.error("give the target's module and the source to write, or --check")
    args.output.write_text(generate(args.module))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
