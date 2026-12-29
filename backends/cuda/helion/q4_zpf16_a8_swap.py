# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Route the q4_zpf16_a8 prefill linears to Helion's CuTe backend.

``CompileSpec("helion_q4_zpf16_a8_kernel_mode", ...)``, a method's compile spec,
selects whether ``ReplaceQ4Zpf16A8PrefillWithHelionPass`` swaps the
``triton::q4_zpf16_a8_gemm_prefill`` and ``triton::q4_zpf16_a8_gate_up_prefill``
calls for the Helion CuTe kernels of ``helion/kernels/q4_zpf16_a8.py``:

- ``OFF`` (default): none; the program is the one the CUDA backend builds
  without this module.
- ``ON``: on an SM120 GPU (the configs were picked and tested there; other
  GPUs keep the Triton ops), every call whose M is static and whose tensors
  stay within 32-bit indexing, each with a kernel built for its sizes, and
  every call whose M is dynamic (at least 2 in the program's own range,
  bounded, its tensors within 32-bit indexing at the largest M) at group
  size 256, with a
  kernel that takes M at run time: one config per M range
  (``q4_zpf16_a8.make_dynamic_kernel``), the ranges named in the Helion call's
  ``helion_m_ranges`` metadata, which ``LowerHelionPass`` exports as one
  launch per config behind one shim that dispatches by M. On an SM89 GPU
  (RTX 4090) only the dynamic-M calls of a weight with SM89 configs
  (``q4_zpf16_a8.M_RANGE_CONFIGS_SM89``) swap, for their small M: each becomes
  a ``torch.cond`` on M, the Helion kernel up to the weight's
  ``SM89_MAX_M`` and the Triton op above it, where it is as fast or
  faster; the static-M calls keep their Triton ops there.

Other calls with a dynamic M (smaller group sizes, whose kernels take Helion's
default lowering; an M without an upper bound, or one at which a call would
index past 32 bits) keep ExecuTorch's Triton ops, and so do the calls inside a
``torch.cond`` branch: the swap serves the program's root graph only. The
swap needs Helion's ahead-of-time C export (``lower_helion.require_cute_export``).

The swap makes each such call a native Helion call, the call strict
``torch.export`` records when a model calls the Helion kernel itself, and
leaves its lowering to ``LowerHelionPass``, the CUDA backend's last pass:
the pass exports the Helion kernel alone with strict ``torch.export`` on
example tensors with the call's sizes, strides and dtypes, and splices the
captured Helion higher-order op into the program in place of the call,
reading the call's own operands. Everything else (``triton::int8_act_quant``,
the decode GEMV and the small-M buckets) keeps its Triton kernel.

The swap names the operands that start at their allocation, the activation
quantizer's three outputs, in the Helion call's ``helion_aligned_operands``
metadata, so ``LowerHelionPass`` compiles the launch for their 16-byte alignment,
which the exported launch checks on every call (the CuTe kernels load their
operands through TMA, whose tensor maps need 16-byte-aligned bases). The weights
are program inputs, whose alignment the lowering reads from the program.
"""

from __future__ import annotations

import logging
import operator
import os
import threading
from collections import Counter
from typing import Any, Callable, cast

import sympy
import torch
import torch._inductor.inductor_prims  # noqa: F401 (registers prims.inductor_force_stride_order)

from executorch.backends.cuda.passes.lower_helion import (
    ALIGNED_OPERANDS_META,
    DYNAMIC_MIN_SIZE,
    HELION_HOP_NAMES,
    keep_triton_side_tables,
    M_RANGES_META,
    require_cute_export,
)
from torch._subclasses.fake_tensor import unset_fake_temporarily
from torch.export.graph_signature import ExportGraphSignature, InputKind
from torch.fx import GraphModule, Node
from torch.utils import _pytree as pytree

logger: logging.Logger = logging.getLogger(__name__)

COMPILE_SPEC_KEY = "helion_q4_zpf16_a8_kernel_mode"
MODES = ("OFF", "ON")

_LINEAR = "triton.q4_zpf16_a8_gemm_prefill.default"
_GATE_UP = "triton.q4_zpf16_a8_gate_up_prefill.default"

# Calls swapped by every pass run in this process, by op.
SWAP_COUNTS: Counter[str] = Counter()

# The group size of the dynamic-M kernels (q4_zpf16_a8.m_ranges).
DYNAMIC_GROUP_SIZE = 256
# On SM89, the largest M at which each weight's Helion kernel runs, by (gated,
# N or F, K); the cond keeps the Triton op above it (q4_zpf16_a8's
# M_RANGE_CONFIGS_SM89, which has these weights' configs, explains the cutoffs).
# Here so the swap decides which calls swap without importing Helion.
SM89_MAX_M: dict[tuple[bool, int, int], int] = {
    (False, 8704, 6656): 352,
    (False, 6656, 4096): 224,
    (False, 6656, 19968): 512,
    (True, 19968, 6656): 128,
}


def kernel_mode(compile_specs: Any) -> str:
    """The mode the compile specs select (OFF without the spec)."""
    value = next(
        (
            spec.value.decode("utf-8")
            for spec in compile_specs
            if spec.key == COMPILE_SPEC_KEY
        ),
        "OFF",
    ).upper()
    if value not in MODES:
        raise ValueError(
            f"Invalid {COMPILE_SPEC_KEY}: {value}. Expected one of {', '.join(MODES)}."
        )
    return value


# Helion kernel objects by (op, autotune effort, operand layouts): a CuTe
# kernel specializes its operands' sizes and strides, and its config is chosen
# for them, by the effort's search.
_KERNELS: dict[tuple[object, ...], Any] = {}
# Dynamic-M kernel objects and their M ranges by (op, weight sizes and M
# bounds).
_DYNAMIC_KERNELS: dict[tuple[object, ...], Any] = {}
# Guards both maps: lowerings on several threads build each kernel once.
_KERNELS_LOCK = threading.Lock()


# The export GPUs the kernels' configs were picked and tested on, by compute
# capability: SM120 (RTX 5080 / 5090) and SM89 (RTX 4090; small M only, below).
_ARCHS = {(12, 0): "sm120", (8, 9): "sm89"}


def _export_arch() -> str | None:
    """``q4_zpf16_a8.SM120`` or ``SM89`` for the export GPU, else None (read
    without importing Helion)."""
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return None
    return _ARCHS.get(torch.cuda.get_device_capability())


def _kernel_for(name: str, fakes: tuple[torch.Tensor, ...]) -> Any:
    # Helion is imported only when a program has a call to swap.
    from executorch.backends.cuda.helion.kernels import q4_zpf16_a8

    effort = os.environ.get(q4_zpf16_a8.CUTE_AUTOTUNE_ENVIRONMENT_VARIABLE, "none")
    key = (
        name,
        effort,
        *((tuple(f.shape), tuple(f.stride()), f.dtype) for f in fakes),
    )
    with _KERNELS_LOCK:
        if key in _KERNELS:
            return _KERNELS[key]
        with unset_fake_temporarily():
            # An autotuner runs and compares the candidate configs on these;
            # the default config reads no data. One generator of their own for
            # all six leaves the process's random streams alone and gives
            # each operand its own values.
            generator = (
                None
                if effort == "none"
                else torch.Generator(device="cuda").manual_seed(0)
            )
            examples = tuple(_example(f, generator=generator) for f in fakes)
            _KERNELS[key] = q4_zpf16_a8.make_kernel(name == _GATE_UP, examples)
            del examples
        return _KERNELS[key]


def _weight_key(
    name: str, fakes: tuple[torch.Tensor, ...]
) -> tuple[bool, int, int, int]:
    """(gated, N or F, K, group size) of the call's weight."""
    codes, qdata, scale = fakes[0], fakes[3], fakes[4]
    k = int(codes.shape[1])
    gated = name == _GATE_UP
    n = int(qdata.shape[0]) // 2 if gated else int(qdata.shape[0])
    return gated, n, k, k // int(scale.shape[1])


def _dynamic_offered(
    name: str, fakes: tuple[torch.Tensor, ...], low: int, arch: str
) -> bool:
    """Whether a dynamic-M Helion kernel serves the call, without importing
    Helion: group size DYNAMIC_GROUP_SIZE and M of at least DYNAMIC_MIN_SIZE
    (``q4_zpf16_a8.m_ranges``), and on SM89 a weight of ``SM89_MAX_M`` whose
    cutoff the program's M range reaches."""
    gated, n, k, group_size = _weight_key(name, fakes)
    if group_size != DYNAMIC_GROUP_SIZE or low < DYNAMIC_MIN_SIZE:
        return False
    if arch == "sm89":
        max_m = SM89_MAX_M.get((gated, n, k))
        return max_m is not None and max_m >= low
    return True


def _dynamic_kernel_for(
    name: str,
    fakes: tuple[torch.Tensor, ...],
    low: int,
    high: int | None,
    arch: str = "sm120",
) -> Any:
    """``(kernel, ranges)`` of the dynamic-M kernel for the call's weight and M
    bounds, or None where none is offered (``q4_zpf16_a8.make_dynamic_kernel``)."""
    from executorch.backends.cuda.helion.kernels import q4_zpf16_a8

    gated, n, k, group_size = _weight_key(name, fakes)
    key = (name, n, k, group_size, low, high, arch)
    with _KERNELS_LOCK:
        if key not in _DYNAMIC_KERNELS:
            _DYNAMIC_KERNELS[key] = q4_zpf16_a8.make_dynamic_kernel(
                gated, n, k, group_size, low, high, arch
            )
        return _DYNAMIC_KERNELS[key]


def _m_bounds(m: torch.SymInt) -> tuple[int, int, int | None]:
    """(example, min, max or None) of a dynamic M."""
    from torch.utils._sympy.numbers import int_oo

    shape_env = m.node.shape_env
    bounds = shape_env.bound_sympy(m.node.expr)
    low = int(bounds.lower)
    # torch's int_oo reports is_finite (it is an integer); compare with it.
    upper = bounds.upper
    high = None if upper == int_oo or not upper.is_finite else int(upper)
    hint = m.node.hint if m.node.hint is not None else low
    return int(hint), low, high


def _fits_int32(fakes: tuple[torch.Tensor, ...], m: int) -> bool:
    """Whether every element offset of the call's tensors and its output at M
    rows stays below 2**31 (the 32-bit index range LowerHelionPass checks)."""
    codes, qdata = fakes[0], fakes[3]
    k, n_out = int(codes.shape[1]), int(qdata.shape[0])
    largest = max(
        m * max(k, n_out),
        *(
            1
            + sum(
                ((m if not isinstance(s, int) else s) - 1) * st
                for s, st in zip(f.shape, f.stride())
            )
            for f in fakes
        ),
    )
    return largest <= 2**31 - 1


def _target_name(node: Node) -> str:
    return str(getattr(node.target, "_op", node.target))


def _quantizer_outputs(operands: tuple[Node, ...]) -> frozenset[str]:
    """The names of the operands that are outputs of ``triton::int8_act_quant``,
    each a fresh allocation, so at its start."""
    return frozenset(
        n.name
        for n in operands
        if n.op == "call_function"
        and n.target is operator.getitem
        and isinstance(n.args[0], Node)
        and n.args[0].op == "call_function"
        and _target_name(n.args[0]) == "triton.int8_act_quant.default"
    )


class _HelionCall(torch.nn.Module):
    def __init__(self, kernel: Callable[..., torch.Tensor]) -> None:
        super().__init__()
        self.kernel = kernel

    def forward(self, codes, a_scale, group_sum, qdata, scale, offset):
        return self.kernel(codes, a_scale, group_sum, qdata, scale, offset)


class _DynamicHelionCall(_HelionCall):
    def forward(self, codes, a_scale, group_sum, qdata, scale, offset):
        # One M for the activation's three tensors, as in the program, where
        # they come from one int8_act_quant.
        torch._check(a_scale.size(0) == codes.size(0))
        torch._check(group_sum.size(0) == codes.size(0))
        return self.kernel(codes, a_scale, group_sum, qdata, scale, offset)


def _example(
    fake: torch.Tensor,
    m: int | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """A CUDA tensor with ``fake``'s sizes, strides and dtype; with ``m``, a
    contiguous one with ``m`` rows (the ops take contiguous operands).
    Uninitialized, or with a ``generator`` random finite values drawn from it
    in the operands' ranges (codes, group sums, small positive scales), on
    which an autotuner's runs and accuracy check are meaningful."""
    if m is not None:
        tensor = torch.empty((m, *fake.shape[1:]), dtype=fake.dtype, device="cuda")
    else:
        tensor = torch.empty_strided(
            tuple(fake.shape), fake.stride(), dtype=fake.dtype, device="cuda"
        )
    if generator is not None:
        if tensor.dtype.is_floating_point:
            tensor.uniform_(2**-10, 2**-6, generator=generator)
        elif tensor.dtype == torch.uint8:
            tensor.random_(0, 256, generator=generator)
        elif tensor.dtype == torch.int8:
            tensor.random_(-127, 128, generator=generator)
        else:
            tensor.random_(-(2**15), 2**15, generator=generator)
    return tensor


def capture_helion_call(
    kernel: Callable[..., torch.Tensor],
    fakes: tuple[torch.Tensor, ...],
    m_bounds: tuple[int, int, int | None] | None = None,
) -> GraphModule:
    """The graph strict ``torch.export`` records for ``kernel`` alone on tensors
    like ``fakes``: placeholders, one Helion call and its output getitems.
    With ``m_bounds`` (example, min, max) the activation's rows are dynamic."""
    with unset_fake_temporarily():
        if m_bounds is None:
            examples = tuple(_example(f) for f in fakes)
            module, dynamic_shapes = _HelionCall(kernel), None
        else:
            hint, low, high = m_bounds
            examples = tuple(
                _example(f, hint if i < 3 else None) for i, f in enumerate(fakes)
            )
            rows = torch.export.Dim("q4_zpf16_a8_rows", min=low, max=high)
            dynamic_shapes = ({0: rows}, {0: rows}, {0: rows}, None, None, None)
            module = _DynamicHelionCall(kernel)
        # Strict export resets Dynamo's side tables, which the program being
        # lowered indexes into (keep_triton_side_tables).
        with keep_triton_side_tables():
            program = torch.export.export(
                module, examples, dynamic_shapes=dynamic_shapes, strict=True
            )
        del examples
    graph_module = program.graph_module
    needed = _output_ancestors(graph_module)
    calls = [n for n in needed if str(n.target) in HELION_HOP_NAMES]
    others = [
        n
        for n in needed
        if n not in calls
        and n.target not in (operator.getitem, torch.ops.aten.sym_size.int)
    ]
    if len(calls) != 1 or others:
        raise RuntimeError(
            f"Expected one Helion call from exporting {kernel.name}, got "
            f"{len(calls)} and other nodes {[str(n.target) for n in others]}"
        )
    return graph_module


def _output_ancestors(graph_module: GraphModule) -> set[Node]:
    """The call_function nodes the output is computed from."""
    needed: set[Node] = set()
    pending = list(graph_module.graph.output_node().all_input_nodes)
    while pending:
        n = pending.pop()
        if n.op == "call_function" and n not in needed:
            needed.add(n)
            pending.extend(n.all_input_nodes)
    return needed


def _with_layout(output_spec: Any, output: torch.Tensor) -> Any:
    """The captured output spec with the call's own output sizes and strides."""
    leaves = output_spec["leaf_specs"]
    if [leaf["type"] for leaf in leaves] != ["tensor"]:
        raise RuntimeError("The captured Helion call must have one tensor output")
    leaf = {**leaves[0], "shape": list(output.shape), "stride": list(output.stride())}
    return {**output_spec, "leaf_specs": [leaf]}


def splice_helion_call(
    graph: torch.fx.Graph,
    node: Node,
    captured: GraphModule,
    operands: tuple[Node, ...],
    aligned: frozenset[str] = frozenset(),
    m_ranges: tuple[tuple[int, int | None], ...] | None = None,
    signature: ExportGraphSignature | None = None,
) -> Node:
    """Replace ``node`` with the captured Helion call on ``operands``, naming the
    ``aligned`` ones in its ``ALIGNED_OPERANDS_META`` (and a dynamic-M kernel's
    ``m_ranges`` in its ``M_RANGES_META``). In the program's root graph,
    ``signature`` (the program's graph signature) names the replacement where
    it named ``node``, a program output."""
    placeholders = [n for n in captured.graph.nodes if n.op == "placeholder"]
    if len(placeholders) != len(operands):
        raise RuntimeError("The captured Helion call has unexpected inputs")
    environment: dict[Node, Any] = dict(zip(placeholders, operands))
    output = node.meta["val"]
    needed = _output_ancestors(captured)

    def as_output(value: Any) -> Any:
        return pytree.tree_map(
            lambda leaf: output if isinstance(leaf, torch.Tensor) else leaf, value
        )

    result = None
    with graph.inserting_before(node):
        for captured_node in captured.graph.nodes:
            if captured_node.op == "output":
                (result,) = [environment[n] for n in captured_node.args[0]]
                continue
            if captured_node not in needed:
                continue
            is_size = captured_node.target is torch.ops.aten.sym_size.int
            copied = graph.node_copy(captured_node, environment.__getitem__)
            copied.meta = {
                key: node.meta[key]
                for key in (
                    "stack_trace",
                    "nn_module_stack",
                    "from_node",
                    "source_fn_stack",
                )
                if key in node.meta
            }
            if is_size:
                tensor, dim = copied.args
                copied.meta["val"] = tensor.meta["val"].shape[dim]
            else:
                copied.meta["val"] = as_output(captured_node.meta.get("val"))
            if str(copied.target) in HELION_HOP_NAMES:
                copied.kwargs = {
                    **copied.kwargs,
                    "output_spec": _with_layout(copied.kwargs["output_spec"], output),
                }
                copied.meta[ALIGNED_OPERANDS_META] = aligned
                if m_ranges is not None:
                    copied.meta[M_RANGES_META] = m_ranges
            environment[captured_node] = copied
    if not isinstance(result, Node):
        raise RuntimeError("The captured Helion call has no single tensor output")
    node.replace_all_uses_with(result)
    if signature is not None:
        signature.replace_all_uses(node.name, result.name)
    graph.erase_node(node)
    return result


def _call_branch(
    operands: tuple[Node, ...],
    emit: Callable[[torch.fx.Graph, tuple[Node, ...]], Node],
) -> GraphModule:
    """A torch.cond branch over the call's operands: its placeholders carry
    their fakes, and ``emit`` computes its one output."""
    graph = torch.fx.Graph()
    placeholders = []
    for operand in operands:
        placeholder = graph.placeholder(operand.name)
        placeholder.meta["val"] = operand.meta["val"]
        placeholders.append(placeholder)
    graph.output((emit(graph, tuple(placeholders)),))
    return GraphModule(torch.nn.Module(), graph)


def _pinned(graph: torch.fx.Graph, operand: Node) -> Node:
    """``operand`` with its layout pinned to its fake's strides, for a
    torch.cond operand: Inductor lowers each branch for the operands' fakes,
    so a branch's kernels read an operand with the fake's strides, but it
    realizes the operand itself in whatever layout its producer prefers.
    ``inductor_force_stride_order`` gives it the fake's stride order (a no-op
    for a buffer already in that order). The swap's operands have static
    strides: its kernels specialize every stride."""
    fake = operand.meta.get("val")
    if not isinstance(fake, torch.Tensor):
        return operand
    stride = list(fake.stride())
    if not all(isinstance(s, int) for s in stride):
        raise NotImplementedError(
            f"a small-M torch.cond operand needs static strides, got {fake.stride()}"
        )
    pinned = graph.call_function(
        torch.ops.prims.inductor_force_stride_order.default, (operand, stride)
    )
    pinned.meta = {**operand.meta, "val": fake}
    return pinned


def splice_small_m_helion_call(
    root: GraphModule,
    node: Node,
    captured: GraphModule,
    operands: tuple[Node, ...],
    aligned: frozenset[str],
    m_ranges: tuple[tuple[int, int | None], ...],
    max_m: int,
    signature: ExportGraphSignature | None = None,
) -> Node:
    """Replace the dynamic-M call ``node`` with ``torch.cond(M <= max_m,
    helion, triton, operands)``: the true branch the captured Helion call (one
    launch per range of ``m_ranges``), the false branch the original Triton
    op. ``signature`` names the cond's output where it named ``node``, a
    program output."""
    graph = root.graph
    out_fake = node.meta["val"]
    # A buffer passed as two operands (a scale as the offset too) is one branch
    # input: a branch's placeholders take their operands' names.
    unique = tuple(dict.fromkeys(operands))
    kept = {
        k: node.meta[k]
        for k in ("stack_trace", "nn_module_stack", "from_node", "source_fn_stack")
        if k in node.meta
    }

    def triton(g: torch.fx.Graph, ops: tuple[Node, ...]) -> Node:
        mapping = dict(zip(unique, ops))
        call = g.call_function(
            cast(Callable[..., Any], node.target),
            torch.fx.node.map_arg(node.args, lambda n: mapping.get(n, n)),
            torch.fx.node.map_arg(node.kwargs, lambda n: mapping.get(n, n)),
        )
        call.meta = {**kept, "val": out_fake}
        return call

    def helion(g: torch.fx.Graph, ops: tuple[Node, ...]) -> Node:
        call = triton(g, ops)
        mapping = dict(zip(unique, ops))
        branch_aligned = frozenset(
            mapping[operand].name for operand in unique if operand.name in aligned
        )
        return splice_helion_call(
            g,
            call,
            captured,
            tuple(mapping[operand] for operand in operands),
            branch_aligned,
            m_ranges,
        )

    names = []
    for kind in ("true", "false"):
        index = 0
        while hasattr(root, f"q4_zpf16_a8_small_m_{kind}_{index}"):
            index += 1
        names.append(f"q4_zpf16_a8_small_m_{kind}_{index}")
    root.register_module(names[0], _call_branch(unique, helion))
    root.register_module(names[1], _call_branch(unique, triton))
    rows_fake = operands[0].meta["val"].shape[0]
    with graph.inserting_before(node):
        rows = graph.call_function(torch.ops.aten.sym_size.int, (operands[0], 0))
        rows.meta = {**kept, "val": rows_fake}
        predicate = graph.call_function(operator.le, (rows, max_m))
        predicate.meta = {**kept, "val": rows_fake <= max_m}
        branches = [graph.get_attr(name) for name in names]
        cond = graph.call_function(
            torch.ops.higher_order.cond,
            (predicate, *branches, tuple(_pinned(graph, o) for o in unique)),
        )
        cond.meta = {**kept, "val": (out_fake,)}
        out = graph.call_function(operator.getitem, (cond, 0))
        out.meta = {**kept, "val": out_fake}
    node.replace_all_uses_with(out)
    if signature is not None:
        signature.replace_all_uses(node.name, out.name)
    graph.erase_node(node)
    return out


class ReplaceQ4Zpf16A8PrefillWithHelionPass:
    """Swap q4_zpf16_a8 prefill calls for native Helion CuTe calls (module
    docstring)."""

    requires_exported_program = True

    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()
        # Captures by kernel and call layout: every decoder layer's call of a
        # linear has the same one, and splicing copies the captured nodes.
        self._captured: dict[tuple[object, ...], GraphModule] = {}

    def _capture(
        self,
        name: str,
        kernel: Any,
        fakes: tuple[torch.Tensor, ...],
        m_bounds: tuple[int, int, int | None] | None = None,
    ):
        layout = tuple(
            (
                tuple(s if isinstance(s, int) else "M" for s in f.shape),
                f.stride(),
                f.dtype,
            )
            for f in fakes
        )
        key = (name, layout, m_bounds)
        if key not in self._captured:
            self._captured[key] = capture_helion_call(kernel, fakes, m_bounds)
        return self._captured[key]

    def _dynamic_swap(
        self,
        name: str,
        fakes: tuple[torch.Tensor, ...],
        m: Any,
        range_constraints: dict[Any, Any],
        arch: str = "sm120",
    ) -> (
        tuple[Any, tuple[tuple[int, int | None], ...], tuple[int, int, int | None]]
        | None
    ):
        """The dynamic-M kernel, its M ranges and the call's M bounds, or None
        where the call keeps ExecuTorch's Triton op: M is not the only runtime
        size of the activation's three tensors, a stride is a runtime one, M
        can be below 2 in the program's range (Helion specializes sizes 0 and
        1; the shape env's own bound on a size symbol starts at 2), M has no upper
        bound or a call at its largest M would index past 32 bits (the
        kernels index in int32), or the weight's group size has no dynamic-M
        kernel."""
        if not isinstance(m, torch.SymInt):
            return None
        activation, weight = fakes[:3], fakes[3:]
        if any(not isinstance(s, int) for f in weight for s in (*f.shape, *f.stride())):
            return None
        for f in activation:
            if (
                not isinstance(f.shape[0], torch.SymInt)
                or f.shape[0].node.expr != m.node.expr
                or any(not isinstance(s, int) for s in f.shape[1:])
                or any(not isinstance(s, int) for s in f.stride())
            ):
                return None
        if not isinstance(m.node.expr, sympy.Symbol):
            return None
        declared = range_constraints.get(m.node.expr)
        if declared is not None and int(declared.lower) < DYNAMIC_MIN_SIZE:
            return None
        m_bounds = _m_bounds(m)
        hint, low, high = m_bounds
        if high is None or not _fits_int32(fakes, high):
            # LowerHelionPass needs a bounded M within 32-bit indexing.
            return None
        if not _dynamic_offered(name, fakes, low, arch):
            return None
        require_cute_export("The q4_zpf16_a8 Helion swap")
        dynamic = _dynamic_kernel_for(name, fakes, low, high, arch)
        if dynamic is None:
            return None
        kernel, m_ranges = dynamic
        return kernel, m_ranges, m_bounds

    @staticmethod
    def _sm89_max_m(name: str, fakes: tuple[torch.Tensor, ...]) -> int | None:
        """The largest M at which the call's Helion kernel runs on SM89."""
        gated, n, k, _group_size = _weight_key(name, fakes)
        return SM89_MAX_M.get((gated, n, k))

    def __call__(self, exported_program) -> None:
        # The root graph only: a call inside a torch.cond branch keeps its
        # Triton op (its weights are branch placeholders, whose alignment
        # LowerHelionPass does not know, and a branch's placeholder names are
        # not in its graph's namespace).
        module = exported_program.graph_module
        signature = exported_program.graph_signature
        arch = _export_arch()
        if arch is None:
            logger.info(
                "q4_zpf16_a8 Helion swap skipped: the export GPU is not an SM120 "
                "or SM89 part, where its kernels' configs were picked and tested"
            )
            return
        stored = {
            spec.arg.name
            for spec in signature.input_specs
            if spec.kind
            in (InputKind.PARAMETER, InputKind.BUFFER, InputKind.CONSTANT_TENSOR)
        }
        modified = False
        for node in list(module.graph.nodes):
            name = _target_name(node) if node.op == "call_function" else ""
            if name not in (_LINEAR, _GATE_UP):
                continue
            operands = tuple(node.args[:6])
            fakes = tuple(a.meta["val"] for a in operands)
            aligned = _quantizer_outputs(operands)
            m = fakes[0].shape[0]
            if all(isinstance(s, int) for f in fakes for s in f.shape):
                if arch != "sm120":
                    # SM89 serves the dynamic-M prefill calls' small M only.
                    continue
                if not _fits_int32(fakes, m):
                    # The kernels index in int32.
                    continue
                require_cute_export("The q4_zpf16_a8 Helion swap")
                captured = self._capture(name, _kernel_for(name, fakes), fakes)
                splice_helion_call(
                    module.graph, node, captured, operands, aligned, None, signature
                )
            else:
                dynamic = self._dynamic_swap(
                    name, fakes, m, exported_program.range_constraints, arch
                )
                if dynamic is None:
                    continue
                kernel, m_ranges, m_bounds = dynamic
                captured = self._capture(name, kernel, fakes, m_bounds)
                max_m = self._sm89_max_m(name, fakes) if arch == "sm89" else None
                if max_m is not None and (m_bounds[2] or 0) > max_m:
                    # The Helion kernel above max_m is slower than the Triton
                    # op on SM89: the cond keeps the op for larger M. In its
                    # branch the weights are placeholders, whose alignment
                    # LowerHelionPass does not know: the program's stored
                    # tensors start at their allocations.
                    weights = frozenset(
                        n.name
                        for n in operands[3:]
                        if n.op == "placeholder"
                        and n.name in stored
                        and n.meta["val"].storage_offset() == 0
                    )
                    splice_small_m_helion_call(
                        module,
                        node,
                        captured,
                        operands,
                        aligned | weights,
                        m_ranges,
                        max_m,
                        signature,
                    )
                else:
                    splice_helion_call(
                        module.graph,
                        node,
                        captured,
                        operands,
                        aligned,
                        m_ranges,
                        signature,
                    )
            op = name.split(".")[1]
            self.counts[op] += 1
            SWAP_COUNTS[op] += 1
            modified = True
        if modified:
            module.graph.lint()
            module.recompile()
        if self.counts:
            logger.warning(
                "helion_q4_zpf16_a8_swap: %s",
                ", ".join(f"{op}={n}" for op, n in sorted(self.counts.items())),
            )
