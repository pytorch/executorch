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

A variant whose call's rows or slots are a ``Dim`` (``Dim("rows", 4, 16)``)
is captured shape-generically, its kernels compiled for dynamic shapes: one
MLX kernel per launch for every value in the range, which reads the sizes
that vary from its inputs' shapes at run time (Helion's
``MLXKernel.runtime_sizes``), and the source gives each launch's shapes and
grid as functions of the call's rows and slots.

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
records, and capturing again writes the same bytes. Only the GPU a source
records can capture it again (``Provenance``), so on another GPU the bytes go
unchecked.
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
import re
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import sympy
import torch
from executorch.backends.mlx.builder.op_helpers import torch_dtype_to_scalar_type
from executorch.backends.mlx.helion.interfaces import (
    CACHE_ATTENTION,
    CACHE_ATTENTION_COMPRESSED,
)
from executorch.backends.mlx.helion.registry import (
    Arg,
    bounds,
    Dim,
    dims,
    float32,
    helion_target,
    HelionTarget,
    Output,
    PinnedLaunch,
    Positions,
    Size,
    size_bounds,
    TensorSpec,
    thaw,
    Variant,
    View,
)
from torch.utils._sympy.functions import CeilDiv, CleanDiv, FloorDiv, Mod, PythonMod
from torch.utils._sympy.value_ranges import bound_sympy, ValueRanges

INT32_MAX = 2**31 - 1

#: The sizes a chain's call may vary in, as the runtime passes them to a
#: chain's shape and grid functions: q's rows and the staged storage's slots.
SYMBOLS = {
    name: sympy.Symbol(name, integer=True, positive=True) for name in ("rows", "slots")
}
#: The value each symbol takes in a shape-generic capture, whatever its
#: range: Helion captures the launch there and states it at every size.
HINTS = {"rows": 3, "slots": 3001}

Shape = Tuple[sympy.Expr, ...]

_ITEMSIZE = {"uint8": 1, "int16": 2, "int32": 4}
#: The ``CacheKernelSource`` of each call argument a launch may read.
SOURCES = {"q": "Q", "k": "K", "v": "V", "k_params": "KParams", "v_params": "VParams"}


def size(d: Size) -> sympy.Expr:
    """A size as an expression of the chain's symbols: a ``Dim`` of one
    value is that value."""
    if not isinstance(d, Dim):
        return sympy.Integer(d)
    if d.lo == d.hi:
        return sympy.Integer(d.lo * d.coeff)
    if d.name not in SYMBOLS:
        raise ValueError(f"{d}: a chain's call varies only in {sorted(SYMBOLS)}")
    return d.coeff * SYMBOLS[d.name]


def shape_of(shape: Sequence[Size]) -> Shape:
    return tuple(size(d) for d in shape)


def numel(shape: Sequence[sympy.Expr]) -> sympy.Expr:
    return sympy.expand(sympy.Mul(*shape))


@dataclass(frozen=True)
class Input:
    source: str  # "Q", "K", "V", "KParams", "VParams", "Positions" or "Output"
    shape: Shape
    launch: int = 0
    index: int = 0
    view_dtype: Optional[str] = None  # compressed K/V's bytes read as this dtype


@dataclass(frozen=True)
class Launch:
    name: str
    source: str
    header: str
    input_names: Tuple[str, ...]
    output_names: Tuple[str, ...]
    inputs: Tuple[Input, ...]
    output_shapes: Tuple[Shape, ...]
    output_dtypes: Tuple[str, ...]
    grid: Shape
    threadgroup: Tuple[int, int, int]


@dataclass(frozen=True)
class Chain:
    """A ``CacheAttentionKernel``: see ``runtime/MLXCacheKernels.h``."""

    signature: str
    heads: int
    rows_lo: int
    rows_hi: int
    head_dim: int
    q_dtype: str
    scale: float
    groups: int
    slots_lo: int
    slots_hi: int
    kv_dtype: str
    window: int
    start_lo: int
    start_hi: int
    launches: Tuple[Launch, ...]
    result_launch: int
    result_index: int
    kv_storage: int = 0


@dataclass(frozen=True)
class Captured:
    """One pinned launch as MLX runs it (its inputs not yet wired), the shape
    it reads each input as, and the kernel parameter each buffer is or views
    (None for an input, its own name for an output, the kernel allocates).
    Sizes are expressions of the chain's symbols, and ``guards`` the
    conditions on them the kernel holds under (``size_guard``)."""

    launch: Launch
    input_shapes: Tuple[Shape, ...]
    input_params: Tuple[Optional[str], ...]
    output_params: Tuple[str, ...]
    params: Tuple[str, ...]
    guards: Tuple[sympy.Basic, ...] = ()


def size_expr(e: object, sizes: Dict[str, Shape]) -> sympy.Expr:
    """Helion's ``SizeExpr`` (``export.SizeExpr``) as an expression of the
    chain's symbols, ``sizes`` the kernel arguments' shapes by parameter."""
    if isinstance(e, int):
        return sympy.Integer(e)
    op, *xs = e
    if op == "size":
        name, d = xs
        return sizes[name][d]
    a = [size_expr(x, sizes) for x in xs]
    ops = {
        "add": sympy.Add,
        "mul": sympy.Mul,
        "max": sympy.Max,
        "min": sympy.Min,
        "floordiv": FloorDiv,
        "mod": PythonMod,
    }
    return ops[op](*a)


def size_guard(g: object, sizes: Dict[str, Shape]) -> sympy.Basic:
    """Helion's ``SizeGuard`` as a condition on the chain's symbols."""
    rel, a, b = g
    ops = {"eq": sympy.Eq, "ne": sympy.Ne, "lt": sympy.Lt, "le": sympy.Le}
    return ops[rel](size_expr(a, sizes), size_expr(b, sizes))


def _hint(d: Size) -> int:
    """``d`` where a shape-generic capture takes it."""
    if not isinstance(d, Dim):
        return d
    return (d.lo if d.lo == d.hi else HINTS[d.name]) * d.coeff


def capture(launch: PinnedLaunch) -> Captured:
    from executorch.backends.mlx.helion.codegen import capture as helion_capture

    module, fn = launch.kernel.module, launch.kernel.function
    params = tuple(
        inspect.signature(vars(importlib.import_module(module))[fn]).parameters
    )
    if len(params) != len(launch.args):
        raise ValueError(
            f"{fn} takes {list(params)}, pinned with {len(launch.args)} arguments"
        )
    req = {
        "module": module,
        "kernel": fn,
        "args": [
            (
                {"shape": [_hint(d) for d in a.shape], "dtype": a.dtype}
                if isinstance(a, TensorSpec)
                else {"value": a}
            )
            for a in launch.args
        ],
        "config": thaw(launch.config),
    }
    sizes = {
        p: shape_of(a.shape)
        for p, a in zip(params, launch.args)
        if isinstance(a, TensorSpec)
    }
    dynamic = any(e.free_symbols for shape in sizes.values() for e in shape)
    args = helion_capture.placeholder_args(req["args"])
    metal = helion_capture.capture_launch(req, args, dynamic)
    k = metal.to_mlx(init_value=None)
    if dynamic and k.runtime_sizes is None:
        raise ValueError(
            f"{fn}: Helion exported the launch with its sizes baked in; a "
            "shape-generic chain needs MLXKernel.runtime_sizes"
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
    ints = lambda xs: tuple(sympy.Integer(x) for x in xs)  # noqa: E731
    guards: Tuple[sympy.Basic, ...] = ()
    if not dynamic:
        grid = ints(k.grid)
        input_shapes = tuple(ints(t.shape) for t in k.inputs)
        output_shapes = tuple(ints(s) for s in k.output_shapes)
    else:
        rs = k.runtime_sizes
        grid = tuple(size_expr(e, sizes) for e in rs.grid)
        input_shapes = tuple(
            tuple(size_expr(e, sizes) for e in s) for s in rs.input_shapes
        )
        output_shapes = tuple(
            tuple(size_expr(e, sizes) for e in s) for s in rs.output_shapes
        )
        conditions = [size_guard(g, sizes) for g in rs.guards]
        if sympy.false in conditions:
            raise ValueError(f"{fn}: a guard of its launch fails at every size")
        guards = tuple(g for g in conditions if g is not sympy.true)
    return Captured(
        Launch(
            name=k.name,
            source=k.source,
            header=k.header,
            input_names=tuple(k.input_names),
            output_names=tuple(k.output_names),
            inputs=(),
            output_shapes=output_shapes,
            output_dtypes=tuple(str(d).removeprefix("torch.") for d in k.output_dtypes),
            grid=grid,
            threadgroup=tuple(k.threadgroup),
        ),
        input_shapes,
        tuple(param(t) for t in k.inputs),
        tuple(outputs),
        params,
        guards,
    )


def _range(d: Size, name: str, where: str) -> Tuple[int, int]:
    """The values the call's size ``d`` takes: exact, or a ``Dim`` of the
    chain's symbol ``name``, unscaled."""
    if isinstance(d, Dim) and (d.name != name or d.coeff != 1):
        raise ValueError(f"{where}: the call's {name} is {d}, not Dim({name!r}, ...)")
    lo, hi = size_bounds(d)
    return lo, min(hi, INT32_MAX)


def chain(  # noqa: C901
    target: HelionTarget, variant: Variant, signature: str = ""
) -> Chain:
    """``variant`` (of ``cache_attention``, or of
    ``cache_attention_compressed``) as the cache runs it. Raises when the
    cache cannot: a call of more than one sequence, or a launch that reads
    anything but the call's q, staged K/V (compressed: their codes and
    parameters) or positions, reshaped, or an earlier launch's output."""
    call = dict(variant.call)
    qs, ks = call["q"], call["k"]
    t = qs.shape[2]
    compressed = "storage" in call
    op = "cache_attention_compressed" if compressed else "cache_attention"
    where = f"{target.name}: {op} variant at {t} rows"
    window = call["window"]
    # Compressed K/V hold their codes two to a byte, beside parameters of the
    # same slots, two per 32 values.
    packing = 2 if compressed else 1
    if (
        qs.shape[0] != 1
        or ks.shape[0] != 1
        or call["v"] != ks
        or ks.shape[3] * packing != qs.shape[3]
        or not isinstance(window, int)
        or any(
            isinstance(d, Dim)
            for d in (*qs.shape[:2], qs.shape[3], *ks.shape[:2], ks.shape[3])
        )
    ):
        raise ValueError(
            f"{where}: the cache runs one sequence's call with v like k, of q's "
            "head dim, at an exact window, varying in rows and slots only"
        )
    if compressed and (
        ks.dtype != "uint8"
        or window
        or call["storage"] not in (1, 2)
        or call["k_params"] != call["v_params"]
        or call["k_params"] != TensorSpec((*ks.shape[:3], qs.shape[3] // 16), "float16")
    ):
        raise ValueError(
            f"{where}: compressed K/V are a full layer's uint8 codes and float16 "
            "parameters of one of its formats"
        )
    rows_lo, rows_hi = _range(t, "rows", where)
    slots_lo, slots_hi = _range(ks.shape[2], "slots", where)
    captured = [capture(launch) for launch in variant.launches]
    ranges = {
        SYMBOLS["rows"]: ValueRanges(rows_lo, rows_hi),
        SYMBOLS["slots"]: ValueRanges(slots_lo, slots_hi),
    }
    for guard in dict.fromkeys(g for c in captured for g in c.guards):
        if bound_sympy(guard, ranges).lower is not sympy.true:
            raise ValueError(
                f"{where}: its kernels hold where {guard}, which rows in "
                f"[{rows_lo}, {rows_hi}] and slots in [{slots_lo}, {slots_hi}] "
                "need not satisfy; narrow the ranges"
            )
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
            view_dtype = None
            if isinstance(w, (Arg, View)) and w.name in SOURCES:
                arg = call[w.name]
                seen = w if isinstance(w, View) else arg
                # Compressed codes may be read as wider integer words: the
                # same bytes along the last dim.
                ratio = _ITEMSIZE.get(seen.dtype, 0) // max(
                    _ITEMSIZE.get(arg.dtype, 0), 1
                )
                as_words = (
                    compressed
                    and w.name in ("k", "v")
                    and seen.dtype in ("int16", "int32")
                    and ratio > 1
                )
                if (seen.dtype != arg.dtype and not as_words) or numel(
                    shape_of(seen.shape)
                ) * (ratio if as_words else 1) != numel(shape_of(arg.shape)):
                    raise ValueError(
                        f"{where}: views {w.name} {arg.dtype}{list(arg.shape)} as "
                        f"{seen.dtype}{list(seen.shape)}; the cache only reshapes it"
                    )
                wired = (shape_of(seen.shape), seen.dtype)
                source, launch_of, index = SOURCES[w.name], 0, 0
                view_dtype = seen.dtype if as_words else None
            elif (
                isinstance(w, Positions)
                and w.start == "start"
                and size(w.length) == size(t)
            ):
                wired, source, launch_of, index = (
                    ((size(t),), "int64"),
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
                wired = (produced.output_shapes[index], produced.output_dtypes[index])
                source, launch_of = "Output", w.launch
            else:
                raise ValueError(
                    f"{where}: {p!r} of launch {j} reads {w}, which the cache lacks"
                )
            pinned_arg = args[p]
            if (
                not isinstance(pinned_arg, TensorSpec)
                or tuple(map(sympy.expand, shape_of(pinned_arg.shape)))
                != tuple(map(sympy.expand, wired[0]))
                or pinned_arg.dtype != wired[1]
            ):
                raise ValueError(
                    f"{where}: {p} of launch {j} is wired as {wired[1]}"
                    f"{list(wired[0])}, pinned as {pinned_arg}"
                )
            if numel(read) != numel(wired[0]):
                raise ValueError(f"{where}: launch {j} reads {p} as {list(read)}")
            inputs.append(Input(source, read, launch_of, index, view_dtype))
        launches.append(replace(c.launch, inputs=tuple(inputs)))
    (result,) = variant.results
    if result.name not in captured[result.launch].output_params:
        raise ValueError(
            f"{where}: launch {result.launch} has no output {result.name!r}"
        )
    result_index = captured[result.launch].output_params.index(result.name)
    produced = launches[result.launch]
    if (
        numel(produced.output_shapes[result_index]) != numel(shape_of(qs.shape))
        or produced.output_dtypes[result_index] != qs.dtype
    ):
        raise ValueError(f"{where}: result {result} is not q's size and dtype")
    start_lo, start_hi = bounds(call["start"])
    return Chain(
        signature=signature,
        heads=qs.shape[1],
        rows_lo=rows_lo,
        rows_hi=rows_hi,
        head_dim=qs.shape[3],
        q_dtype=qs.dtype,
        scale=float32(call["scale"]),
        groups=ks.shape[1],
        slots_lo=slots_lo,
        slots_hi=slots_hi,
        kv_dtype=ks.dtype,
        window=window,
        start_lo=start_lo,
        start_hi=min(start_hi, INT32_MAX),
        launches=tuple(launches),
        result_launch=result.launch,
        result_index=result_index,
        kv_storage=call["storage"] if compressed else 0,
    )


def _size_text(d: Size) -> str:
    if not isinstance(d, Dim):
        return str(d)
    scale = f"{d.coeff}*" if d.coeff != 1 else ""
    return f"{scale}{d.name}" if d.lo != d.hi else str(d.lo * d.coeff)


def _signature(variant: Variant) -> str:
    """``kernel(float16[2, 16*rows, 128], ..., 16) + ...``: a chain's
    launches, with the rows and slots its call ranges over."""

    def arg(a) -> str:
        if isinstance(a, TensorSpec):
            return f"{a.dtype}[{', '.join(map(_size_text, a.shape))}]"
        return repr(a)

    ranges = {
        d.name: (d.lo, d.hi)
        for d in dims(
            tuple(a.shape for _, a in variant.call if isinstance(a, TensorSpec))
        )
        if d.lo != d.hi
    }
    where = "".join(f", {n} in [{lo}, {hi}]" for n, (lo, hi) in sorted(ranges.items()))
    start = dict(variant.call)["start"]
    lo, hi = bounds(start)
    return (
        " + ".join(
            f"{p.kernel.function}({', '.join(arg(a) for a in p.args)})"
            for p in variant.launches
        )
        + f"; start in [{lo}, {min(hi, INT32_MAX)}]{where}"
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


def cxx(e: sympy.Expr) -> str:
    """``e``, an integer expression of the positive ``rows`` and ``slots``,
    in C++ over ``int64_t``: a division or remainder only of operands sympy
    proves nonnegative, where C's agree with Python's."""

    def c(x: sympy.Basic) -> str:
        if isinstance(x, sympy.Integer):
            return str(int(x))
        if isinstance(x, sympy.Symbol):
            return x.name
        if isinstance(x, sympy.Add):
            return "(" + " + ".join(c(a) for a in x.args) + ")"
        if isinstance(x, sympy.Mul) and all(
            isinstance(a, sympy.Integer) or not a.is_Number for a in x.args
        ):
            return "(" + " * ".join(c(a) for a in x.args) + ")"
        if isinstance(x, (FloorDiv, CleanDiv, CeilDiv, Mod, PythonMod, sympy.Mod)):
            a, b = x.args
            if not (a.is_nonnegative and b.is_positive):
                raise ValueError(
                    f"{x}: C divides as Python does only for nonnegative operands"
                )
            if isinstance(x, CeilDiv):
                return f"(({c(a)} + {c(b)} - 1) / {c(b)})"
            op = "/" if isinstance(x, (FloorDiv, CleanDiv)) else "%"
            return f"({c(a)} {op} {c(b)})"
        raise ValueError(f"size {x} ({type(x).__name__}) has no C++ form here")

    return c(sympy.sympify(e))


def _function(values: Sequence[sympy.Expr], returns: str) -> str:
    """A captureless lambda of the call's rows and slots returning
    ``values``, or the exact shape or grid when none varies."""
    free = {s.name for e in values for s in sympy.sympify(e).free_symbols}
    if not free:
        exact = "exact_shape" if returns == "shape" else "exact_grid"
        return f"{exact}({_ints(values)})"
    params = ", ".join(f"int64_t {n}" if n in free else "int64_t" for n in SYMBOLS)
    body = ", ".join(
        (
            f"static_cast<int32_t>({cxx(e)})"
            if sympy.sympify(e).free_symbols
            else str(int(e))
        )
        for e in values
    )
    ret = "std::vector<int32_t>" if returns == "shape" else "std::array<int32_t, 3>"
    return f"[]({params}) -> {ret} {{ return {{{body}}}; }}"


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


def cache_variants(target: HelionTarget) -> Tuple[Variant, ...]:
    """The variants ``target``'s source holds: of ``cache_attention``, then of
    ``cache_attention_compressed``."""
    return target.variants_for(CACHE_ATTENTION) + target.variants_for(
        CACHE_ATTENTION_COMPRESSED
    )


def inputs(target: HelionTarget) -> Dict[str, str]:
    """A digest of each input that, with the Helion and torch that capture
    it, decides ``target``'s source: each kernel its variants launch, the
    variants, and the capture, registry and generator code."""
    variants = cache_variants(target)
    chip = (target.chip, *target.also_runs_on) if target.also_runs_on else target.chip
    out = {"target": _digest(repr((target.name, chip, variants)))}
    for ref in {launch.kernel for v in variants for launch in v.launches}:
        out[f"kernel {ref.function}"] = _digest(kernel_code(ref.module, ref.function))
    for name, module in CODE.items():
        out[name] = _digest(_code(_tree(module)))
    return dict(sorted(out.items()))


def capture_gpu() -> str:
    """The Metal device name of the GPU this capture runs on, which a target's
    source must match: see :class:`Provenance`."""
    import mlx.core as mx

    info = mx.device_info(mx.Device(mx.gpu))
    return str(info.get("device_name", ""))


def helion_commit() -> str:
    """The imported Helion's commit, from its git checkout (``-dirty`` with
    local changes to the package) or from pip's record of a git install, which
    must be the install the imported package comes from."""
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
        dist = importlib.metadata.distribution("helion")
    except importlib.metadata.PackageNotFoundError:
        dist = None
    origin = Path(spec.origin).resolve()
    if dist is not None and not any(
        f.as_posix() == "helion/__init__.py"
        and Path(dist.locate_file(f)).resolve() == origin
        for f in dist.files or ()
    ):
        raise RuntimeError(
            f"the Helion imported from {origin} is not the pip install whose "
            "record names its commit: put that install or a git checkout first "
            "on the path"
        )
    record = dist.read_text("direct_url.json") if dist is not None else None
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
    commit, torch version and GPU that captured it, and its ``inputs``.

    The GPU matters: Helion writes a register operand's element indices from
    the cooperative-tensor layout it probes on the capture GPU, and the chips
    lay them out differently, so a source captured on another chip computes
    other values on this target's chip. ``gpu`` is empty in a source generated
    before this was recorded."""

    module: str
    helion: str
    torch: str
    inputs: Dict[str, str]
    gpu: str = ""

    def lines(self) -> List[str]:
        on = f" on {self.gpu}" if self.gpu else ""
        return [
            f"// Captured with Helion {self.helion} and torch {self.torch}{on},",
            "// from these inputs (generate_cache_kernels.inputs):",
            *(f"//   {name} {digest}" for name, digest in self.inputs.items()),
        ]

    @staticmethod
    def of(source: str) -> Optional[Provenance]:
        """The provenance ``source`` records, or None."""
        module = re.search(r"^// (\S+); regenerate rather than edit\.$", source, re.M)
        captured = re.search(
            r"^// Captured with Helion (\S+) and torch (\S+)(?: on (.+))?,$",
            source,
            re.M,
        )
        if not module or not captured:
            return None
        found = re.findall(r"^//   (\S+(?: \S+)?) ([0-9a-f]{16})$", source, re.M)
        return Provenance(
            module.group(1),
            captured.group(1),
            captured.group(2),
            dict(found),
            captured.group(3) or "",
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
            inputs = ",\n            ".join(
                f"{{CacheKernelSource::{i.source}, {_function(i.shape, 'shape')}, "
                f"{i.launch}, {i.index}"
                + (f", {_scalar_type(i.view_dtype)}" if i.view_dtype else "")
                + "}"
                for i in launch.inputs
            )
            outputs = ", ".join(_function(s, "shape") for s in launch.output_shapes)
            launches.append(
                "          {"
                f"{json.dumps(launch.name)}, {text(launch.source)},\n"
                f"           {header(launch.header)},\n"
                f"           {_strings(launch.input_names)}, {_strings(launch.output_names)},\n"
                f"           {{{inputs}}},\n"
                f"           {{{outputs}}},\n"
                f"           {_ints(_scalar_type(d) for d in launch.output_dtypes)},\n"
                f"           {_function(launch.grid, 'grid')}, {_ints(launch.threadgroup)}}},"
            )
        body.append(
            f"      // {c.signature}\n"
            "      {"
            f"/*heads=*/{c.heads}, /*rows_lo=*/{c.rows_lo}, /*rows_hi=*/{c.rows_hi}, "
            f"/*head_dim=*/{c.head_dim}, "
            f"/*q_dtype=*/{_scalar_type(c.q_dtype)}, /*scale=*/{c.scale!r}f, "
            f"/*groups=*/{c.groups}, /*slots_lo=*/{c.slots_lo}, "
            f"/*slots_hi=*/{c.slots_hi}, "
            f"/*kv_dtype=*/{_scalar_type(c.kv_dtype)}, /*window=*/{c.window}, "
            f"/*start_lo=*/{c.start_lo}, /*start_hi=*/{c.start_hi},\n"
            "       {\n" + "\n".join(launches) + "\n       },\n"
            f"       /*result_launch=*/{c.result_launch}, "
            f"/*result_index=*/{c.result_index}"
            + (f", /*kv_storage=*/{c.kv_storage}" if c.kv_storage else "")
            + "},"
        )
    constants = [
        f"constexpr std::string_view {name} = {_raw(value)};"
        for value, name in texts.items()
    ]
    also = target.also_runs_on
    return "\n".join(
        [
            "// @"
            "generated by backends/mlx/helion/tools/generate_cache_kernels.py from",
            f"// {module}; regenerate rather than edit.",
            "//",
            f"// Target {target.name}: {len(chains)} off-graph cache attention chains,",
            f"// pinned for {target.chip}"
            + (f", and run on {' and '.join(also)} too." if also else "."),
            *(["//", *provenance.lines()] if provenance else []),
            "",
            '#include "MLXCacheKernels.h"',
            "",
            "#include <array>",
            "#include <cstdint>",
            "#include <string_view>",
            "#include <vector>",
            "",
            "namespace {",
            "",
            "using ::executorch::backends::mlx::CacheKernelSource;",
            "using ::executorch::backends::mlx::exact_grid;",
            "using ::executorch::backends::mlx::exact_shape;",
            "",
            *constants,
            "",
            "const bool kRegistered = ::executorch::backends::mlx::register_cache_kernels({",
            f"    {json.dumps(target.name)},",
            f"    {json.dumps(target.chip)},",
            "    {",
            *body,
            "    }" + (f",\n    {_strings(also)}" if also else "") + "});",
            "",
            "} // namespace",
            "",
        ]
    )


def generate(module: str) -> str:
    target = helion_target(importlib.import_module(module).TARGET.name)
    variants = cache_variants(target)
    if not variants:
        raise ValueError(f"{target.name} pins no cache_attention variant")
    provenance = Provenance(
        module, helion_commit(), torch.__version__, inputs(target), capture_gpu()
    )
    return emit(
        target, [chain(target, v, _signature(v)) for v in variants], module, provenance
    )


def check(path: Path) -> List[str]:
    """What is wrong with generated source ``path``: inputs changed since it
    was generated, a Helion other than the one it records, or other bytes
    when captured again on the GPU it records (on another GPU it is not
    captured again)."""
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
    elif recorded.gpu != capture_gpu():
        print(
            f"{path}: not captured again: it was captured on "
            f"{recorded.gpu or 'an unrecorded GPU'}, and this is {capture_gpu()}",
            file=sys.stderr,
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
        "installed Helion is the one they record, and, on the GPU they record, "
        "they capture the same again",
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
