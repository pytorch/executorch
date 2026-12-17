# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Lower native Helion kernel calls to launches AOTInductor can compile.

AOTInductor cannot compile Helion's higher-order ops into a standalone C++
wrapper. This pass renders each Helion call with its explicitly selected
config (a dynamic CuTe call's kernel has one per range of its runtime size,
``M_RANGES_META``), traces the generated host code with fake tensors and splices
the result into the exported program:

- Triton kernels become ordinary ``wrap_triton`` launches, which AOTInductor
  compiles like any user Triton kernel.
- CuTe kernels are compiled now, through Helion's ahead-of-time C export, and
  become calls to a custom op whose C implementation AOTInductor links into its
  ``.so`` (see ``helion_cute.py``).

Helion is imported only when a Helion call is found.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import functools
import importlib
import importlib.metadata
import inspect
import operator
import sys
import threading
import warnings
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from types import ModuleType
from typing import Any, cast, NamedTuple, NoReturn

import sympy
import torch
import triton.language as tl

from executorch.backends.cuda.passes import helion_cute
from executorch.exir.dialects.edge._ops import EdgeOpOverload
from torch._guards import detect_fake_mode
from torch._inductor.codecache import PyCodeCache
from torch._library.triton import set_wrap_triton_enabled
from torch._subclasses.fake_tensor import FakeTensor
from torch.export import ExportedProgram
from torch.export.graph_signature import ExportGraphSignature, InputKind
from torch.fx import Graph, GraphModule, Node
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.symbolic_shapes import ShapeEnv, statically_known_true
from torch.fx.node import map_arg
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils import _pytree as pytree
from torch.utils._sympy.value_ranges import ValueRanges
from triton.runtime.jit import JITFunction

# Launch options AOTI reproduces; anything else would be silently dropped.
# wrap_triton records launch kwargs by name on the captured kernel call, and
# Inductor materializes them as backend options for the AOTI compilation.
_SUPPORTED_LAUNCH_OPTIONS = ("num_warps", "num_stages", "maxnreg", "enable_fp_fusion")

# Helion has no public API for a call that torch.export captured: the HOPs, their
# side table and their output spec belong to Helion's private torch.compile
# integration, and so does the launcher parameter of a standalone entrypoint. The
# pass reads that contract through this section and otherwise uses Helion's
# public API (Kernel.bind, BoundKernel.to_code) and, for CuTe kernels, its
# experimental ahead-of-time C export (helion.experimental.cute_export, checked
# in helion_cute.cute_export). The one other private trait the pass relies on
# is the functional HOP's (outputs, {name: clone}) return layout, which
# _make_hop_replacement mirrors and _reroute_hop_outputs indexes into; a pass
# that splices a captured Helion call writes the HOP's output_spec in that layout.
HELION_HOP_NAMES = (
    "helion_kernel_wrapper_mutation",
    "helion_kernel_wrapper_functional",
)
# The node metadata naming a Helion call's operand nodes that start at their
# allocation beyond the program's inputs (see _weakest_aligned_arguments).
ALIGNED_OPERANDS_META = "helion_aligned_operands"
# The node metadata naming a Helion CuTe call's read-only operand nodes whose
# declared span may run past their allocation over other tensors the call never
# reads there (the off-graph KV storage views): its exported launch leaves them
# out of its overlap checks (see helion_cute.export_cute_call).
DISJOINT_OPERANDS_META = "helion_disjoint_operands"
# The node metadata of a dynamic-shape Helion CuTe call naming the range of its
# runtime size each of its kernel's configs serves: ((first, last or None), ...)
# in the order of ``kernel.configs`` (see helion_cute.export_cute_call).
# Without it a dynamic CuTe call's kernel has one config, for every size >= 2.
M_RANGES_META = "helion_m_ranges"
# The smallest runtime size a dynamic Helion call serves: Helion specializes
# sizes 0 and 1.
DYNAMIC_MIN_SIZE = 2


# Held for the whole of a nested capture (``keep_triton_side_tables``), so the
# captures of different threads take turns installing and removing the
# side tables' no-op resets; reentrant, for a capture inside a capture.
_CAPTURE_LOCK = threading.RLock()


def _keep_side_table() -> None:
    """A side table's ``reset_table`` during a capture: keeps the table."""


def _dynamo_side_tables() -> list[Any]:
    """The process-wide side tables ``torch._dynamo.reset()`` empties: Triton
    kernels and their constant arguments, Inductor code, and CuTeDSL kernels
    (when torch has loaded that module; importing it would register the
    CuTeDSL user-kernel DSL)."""
    from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table
    from torch._higher_order_ops.wrap import inductor_code_side_table

    tables = [kernel_side_table, inductor_code_side_table]
    cutedsl = sys.modules.get("torch._higher_order_ops.cutedsl_kernel_wrap")
    if cutedsl is not None:
        tables.append(cutedsl.cutedsl_kernel_side_table)
    return tables


@contextlib.contextmanager
def keep_triton_side_tables():
    """Keep the process-wide side tables that captured programs index into
    (``triton_kernel_wrapper`` kernels and constant arguments, Inductor code,
    CuTeDSL kernels) across a nested strict ``torch.export``, as a pass that
    captures a call through one makes inside the backend's lowering. Strict
    export resets Dynamo, and Dynamo's reset empties those tables (each
    table's ``reset_table``, which torch meant for unit tests and calls safe
    only single-threaded): the program being lowered, and any program that
    another thread traces, replays or compiles meanwhile, would then name
    indices that are gone or that name other entries. For the capture's
    duration a reset keeps the tables instead, on every thread: honoring
    another thread's reset would break the program being lowered the same
    way. The tables only grow (entries are appended under each table's own
    lock and no index is reused), so every index stays valid on every
    thread, the capture's own entries included. The no-op is installed on
    each table object, over its method, and the previous attribute is
    restored when the capture ends; ``_CAPTURE_LOCK`` is held throughout, so
    captures on different threads take turns and a capture may nest.

    Temporary: pytorch/pytorch#209701 (landed) fixes this in PyTorch. Drop this
    workaround once ExecuTorch's PyTorch pin includes it."""
    with _CAPTURE_LOCK:
        missing = object()
        installed = []
        try:
            for table in _dynamo_side_tables():
                installed.append((table, vars(table).get("reset_table", missing)))
                table.reset_table = _keep_side_table
            yield
        finally:
            for table, previous in reversed(installed):
                if previous is missing:
                    del table.reset_table
                else:
                    table.reset_table = previous


def require_cute_export(what: str) -> None:
    """Raise unless Helion has its ahead-of-time C export, which ``what``'s
    CuTe calls are lowered through (``helion_cute.cute_export``)."""
    try:
        helion_cute.cute_export()
    except RuntimeError as error:
        raise RuntimeError(f"{what}: {error}") from error


_LAUNCHER_PARAMETER = "_launcher"
_TRITON_BACKEND = "triton"
_CUTE_BACKEND = "cute"
_HELION_RUNTIME_PREFIX = "helion."
# The oldest Helion the pass takes, and the one the CUDA CI installs and tests:
# the first release with what the pass and the CUDA backend's Helion attention
# swap read (the ahead-of-time C export by ranges of a runtime size with strides
# in it, and the BF16-KV plan's varlen spelling). A newer Helion is untested (a
# warning).
_MIN_HELION_VERSION = "1.6.4"
_HELION_REQUIREMENT = f"Helion {_MIN_HELION_VERSION} or newer"


class _CapturedHelionCall(NamedTuple):
    kernel: Any
    is_functional: bool
    tensor_args: Mapping[str, Node]
    has_constant_args: bool
    tensors_to_clone: tuple[str, ...]
    tensor_output_count: int
    aliases_inputs: bool
    mutates_inputs: bool
    output_spec: Mapping[str, Any]


def _check_helion_version() -> None:
    try:
        version: str | None = importlib.metadata.version("helion")
    except importlib.metadata.PackageNotFoundError:
        # A Helion importable without distribution metadata (for example a
        # source checkout) may still name its version on the module. When no
        # version is discoverable, the attribute probes in
        # _helion_capture_modules are the version evidence available.
        helion = importlib.import_module("helion")
        version = getattr(helion, "__version__", None)
    if version is None:
        return
    from torch._vendor.packaging.version import InvalidVersion, Version

    minimum = Version(_MIN_HELION_VERSION)
    try:
        found = Version(version)
    except InvalidVersion:
        found = None
    # By the whole public version: a development build or release candidate of
    # the minimum (1.6.4.devN, from Helion main before the release) is older.
    if found is None or Version(found.public) < Version(minimum.public):
        raise RuntimeError(
            f"Lowering Helion calls needs {_HELION_REQUIREMENT}; "
            f"found Helion {version}"
        )
    # A newer Helion, or a build of the minimum with a local version (a source
    # build), is untested.
    if Version(found.public) > Version(minimum.public) or found.local != minimum.local:
        warnings.warn(
            f"Helion {version} is newer than the tested version "
            f"({_MIN_HELION_VERSION}); the pass reads Helion's private capture "
            "state, whose meaning may have changed",
            stacklevel=2,
        )


@functools.cache
def _helion_capture_modules() -> tuple[ModuleType, ModuleType]:
    _check_helion_version()
    try:
        hops = importlib.import_module("helion._compiler._dynamo.higher_order_ops")
        variables = importlib.import_module("helion._compiler._dynamo.variables")
    except ImportError as error:
        raise RuntimeError(
            f"Lowering Helion calls needs {_HELION_REQUIREMENT}"
        ) from error
    required = (
        (hops, "helion_kernel_side_table"),
        (hops, "helion_kernel_wrapper_functional"),
        (variables, "_get_flat_output"),
    )
    missing = [f"{m.__name__}.{name}" for m, name in required if not hasattr(m, name)]
    if missing:
        raise RuntimeError(
            f"Lowering Helion calls needs {_HELION_REQUIREMENT}; "
            f"this Helion lacks {', '.join(missing)}"
        )
    return hops, variables


def _read_captured_call(node: Node) -> _CapturedHelionCall:
    hops, _ = _helion_capture_modules()
    kwargs = cast(Mapping[str, Any], node.kwargs)
    # Read the private fields strictly: a Helion that renames one must fail
    # with the requirement error instead of surfacing a bare KeyError. The
    # two exceptions are direct_aliases and mutated_inputs: Helion omits them
    # from a capture its functionalization rebuilt when they are empty, so a
    # missing entry means "none". For Triton launches the traced replacement
    # cross-checks both (torch's mutation analysis plus the placeholder and
    # aliasing checks below), with one exception: an output that aliases a
    # mutated input aliases the clone the trace launches on, which neither
    # post-trace check sees, so only direct_aliases rejects that case. CuTe
    # launches rely on Helion's report entirely: their op schema's writes
    # come from the same tensors_to_clone set, so an unreported CuTe kernel
    # write cannot be caught after tracing.
    try:
        spec = kwargs["output_spec"]
        is_functional = node.target is hops.helion_kernel_wrapper_functional
        return _CapturedHelionCall(
            kernel=hops.helion_kernel_side_table.get_kernel(kwargs["kernel_idx"]),
            is_functional=is_functional,
            tensor_args=kwargs["tensor_args"],
            has_constant_args=bool(kwargs["constant_args"]),
            tensors_to_clone=(
                tuple(kwargs["tensors_to_clone"]) if is_functional else ()
            ),
            tensor_output_count=sum(
                leaf["type"] == "tensor" for leaf in spec["leaf_specs"]
            ),
            aliases_inputs=bool(spec.get("direct_aliases")),
            mutates_inputs=bool(spec.get("mutated_inputs")),
            output_spec=spec,
        )
    except KeyError as error:
        raise RuntimeError(
            f"Lowering Helion calls needs {_HELION_REQUIREMENT}; "
            f"this capture lacks the expected field {error}"
        ) from error


def _check_capture_semantics(bound: Any, captured: _CapturedHelionCall) -> None:
    """Reject a kernel whose host code or environment changed since export."""
    _, variables = _helion_capture_modules()
    expected = captured.output_spec.get("_host_semantic_fingerprint")
    if expected is None or not hasattr(bound, "_get_host_semantic_fingerprint"):
        raise RuntimeError(
            f"Lowering Helion calls needs {_HELION_REQUIREMENT}, which records "
            "host-semantic fingerprints"
        )
    leaves, _, _ = variables._get_flat_output(bound.host_function)
    normalization = captured.output_spec.get("_host_semantic_input_normalization", ())
    actual = bound._get_host_semantic_fingerprint(
        leaves, input_normalization=normalization
    )
    if actual != expected:
        raise RuntimeError(
            "Helion capture and CUDA lowering have different host semantics"
        )


# ---------------------------------------------------------------------------


class _HelionCall(NamedTuple):
    captured: _CapturedHelionCall
    argument_names: list[str]
    argument_nodes: tuple[Node, ...]
    fake_arguments: tuple[torch.Tensor, ...]


def _check_single_launch_site(source: str, entrypoint: str) -> None:
    module = ast.parse(source)
    entry = next(
        (
            n
            for n in module.body
            if isinstance(n, ast.FunctionDef) and n.name == entrypoint
        ),
        None,
    )
    if entry is None:
        raise ValueError(f"Generated Triton source has no entrypoint {entrypoint!r}")
    launches = [
        n
        for n in ast.walk(entry)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == _LAUNCHER_PARAMETER
    ]
    if len(launches) != 1:
        raise NotImplementedError(
            "Helion lowering requires a single Triton launch site"
        )
    for keyword in launches[0].keywords:
        if keyword.arg in _SUPPORTED_LAUNCH_OPTIONS:
            continue
        if (
            keyword.arg == "launch_cooperative_grid"
            and isinstance(keyword.value, ast.Constant)
            and keyword.value.value is False
        ):
            continue
        raise NotImplementedError(
            f"Helion lowering does not support launch option {keyword.arg!r}; "
            "the CUDA/AOTI runtime must preserve its launch contract first"
        )


def _launch_through_wrap_triton(kernel, grid, *args, **kwargs):
    return torch.library.wrap_triton(kernel)[grid](*args, **kwargs)


def _parse_helion_call(captured: _CapturedHelionCall) -> _HelionCall:
    kernel = captured.kernel
    if kernel.settings.backend not in (_TRITON_BACKEND, _CUTE_BACKEND):
        raise NotImplementedError(
            "Helion lowering supports only the Triton and CuTe backends; this "
            f"kernel uses {kernel.settings.backend!r}"
        )
    # A dynamic-shape CuTe call (static_shapes=False, the call's sizes
    # symbolic) exports one launch per config, each serving a range of its
    # runtime size (helion_cute.export_cute_call); every other call has one
    # config, and a CuTe one static shapes.
    dynamic_cute = (
        kernel.settings.backend == _CUTE_BACKEND
        and not kernel.settings.static_shapes
        and any(
            isinstance(n, Node)
            and isinstance(n.meta.get("val"), torch.Tensor)
            and _has_symbolic_sizes(n.meta["val"])
            for n in captured.tensor_args.values()
        )
    )
    if (
        kernel.settings.backend == _CUTE_BACKEND
        and not kernel.settings.static_shapes
        and not dynamic_cute
    ):
        raise NotImplementedError(
            "Helion CuTe lowering requires a kernel defined with "
            "static_shapes=True for a call with static sizes; the CuTe DSL "
            "compiles one kernel for the exported sizes"
        )
    if len(kernel.configs) != 1 and not dynamic_cute:
        raise ValueError(
            "Select one Helion config offline with @helion.kernel(config=...) before CUDA lowering"
        )
    if dynamic_cute and not kernel.configs:
        raise ValueError(
            "Select at least one Helion config offline (one per range of the "
            "runtime size) with @helion.kernel(configs=[...]) before CUDA lowering"
        )
    if captured.aliases_inputs:
        raise NotImplementedError(
            "Helion lowering does not yet support aliased outputs"
        )
    if not captured.is_functional and captured.mutates_inputs:
        raise NotImplementedError(
            "Mutating Helion calls must be functionalized before CUDA lowering"
        )
    names = list(kernel.signature.parameters)
    if (
        captured.has_constant_args
        or set(names) != set(captured.tensor_args)
        or not all(isinstance(v, Node) for v in captured.tensor_args.values())
    ):
        raise NotImplementedError(
            "Helion lowering currently requires tensor-only arguments"
        )
    nodes = tuple(captured.tensor_args[name] for name in names)
    call = _HelionCall(captured, names, nodes, tuple(n.meta["val"] for n in nodes))
    _check_arguments(call)
    return call


def _has_symbolic_sizes(value: torch.Tensor) -> bool:
    return any(not isinstance(size, int) for size in (*value.shape, *value.stride()))


def _check_arguments(call: _HelionCall) -> None:
    for value in call.fake_arguments:
        if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
            raise NotImplementedError("Helion lowering requires strided tensor inputs")
    kernel = call.captured.kernel

    if any(_has_symbolic_sizes(fake) for fake in call.fake_arguments):
        # A CuTe call's strides may be expressions in its runtime size (a
        # [H, M, D] operand's H stride is M * D): Helion's C export by ranges
        # of M computes and checks them from M (helion_cute.export_cute_call).
        sizes = {
            symbol
            for fake in call.fake_arguments
            for size in fake.shape
            if isinstance(size, torch.SymInt)
            for symbol in size.node.expr.free_symbols
        }
        if kernel.settings.backend == _CUTE_BACKEND and any(
            not isinstance(stride, int) and not stride.node.expr.free_symbols <= sizes
            for fake in call.fake_arguments
            for stride in fake.stride()
        ):
            raise NotImplementedError(
                "Helion CuTe lowering of dynamic shapes needs every stride to be "
                "static or an expression in the runtime size; Helion's C export "
                "by ranges of M takes one runtime size (helion_cute.export_cute_call)"
            )
        written = [
            fake
            for name, fake in zip(call.argument_names, call.fake_arguments)
            if name in call.captured.tensors_to_clone
        ]
        if any(_has_symbolic_sizes(fake) for fake in written):
            raise NotImplementedError(
                "Helion lowering does not support dynamic shapes for "
                "written arguments"
            )
        if kernel.settings.static_shapes:
            raise NotImplementedError(
                "Helion lowering of dynamic shapes needs a kernel defined "
                "with static_shapes=False, so its sizes stay runtime arguments"
            )
    for name, value in zip(call.argument_names, call.fake_arguments):
        # The kernel is specialized to the strides of the uncloned argument.
        if name in call.captured.tensors_to_clone and (
            value.clone().stride() != value.stride()
        ):
            raise NotImplementedError(
                "Helion lowering does not support mutation clones that change strides"
            )


def _bind_helion_jit_helpers(source: str) -> str:
    """Call Helion's in-kernel Triton helpers through global names.

    Generated kernels call helpers such as ``helion_triton_helpers.<helper>``.
    When AOTInductor compiles a user Triton kernel it copies the JIT functions
    the kernel references by global name, but not those reached through a
    module, so each such helper gets a global binding of its own name.
    """
    namespace = vars(PyCodeCache.load(source))
    tree = ast.parse(source)
    module_of: dict[str, str] = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)):
            continue
        module = namespace.get(node.value.id)
        if not (
            inspect.ismodule(module)
            and module.__name__.startswith(_HELION_RUNTIME_PREFIX)
            and isinstance(getattr(module, node.attr, None), JITFunction)
        ):
            continue
        if node.attr in namespace or hasattr(builtins, node.attr):
            raise NotImplementedError(
                f"Helion helper {node.attr!r} clashes with a name in the generated module"
            )
        module_of[node.attr] = node.value.id
    if not module_of:
        return source

    class _Unqualify(ast.NodeTransformer):
        def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
            if (
                isinstance(node.value, ast.Name)
                and module_of.get(node.attr) == node.value.id
            ):
                return ast.copy_location(ast.Name(node.attr, ast.Load()), node)
            return self.generic_visit(node)

    tree = _Unqualify().visit(tree)
    for name, module_name in module_of.items():
        index = next(
            (
                i
                for i, stmt in enumerate(tree.body)
                if isinstance(stmt, (ast.Import, ast.ImportFrom))
                and any(
                    (alias.asname or alias.name) == module_name for alias in stmt.names
                )
            ),
            None,
        )
        if index is None:
            raise RuntimeError(
                f"Lowering Helion calls needs {_HELION_REQUIREMENT}; "
                f"generated source never imports {module_name}"
            )
        tree.body.insert(index + 1, ast.parse(f"{name} = {module_name}.{name}").body[0])
    return ast.unparse(ast.fix_missing_locations(tree))


def _render_triton_entrypoint(call: _HelionCall) -> Callable[..., Any]:
    """The entrypoint of a Triton kernel's one config, rendered from the
    call's fake arguments."""
    kernel = call.captured.kernel
    config = kernel.configs[0]
    if config.get("host_tensor_descriptors", False):
        raise NotImplementedError(
            "Helion lowering does not support host tensor descriptors"
        )
    try:
        bound = kernel.bind(call.fake_arguments)
    except Exception as error:
        _note_specialized_size(call, error)
        raise
    _check_capture_semantics(bound, call.captured)
    # The default output keeps Helion's runtime imports; with
    # allow_helion_deps=False Helion drops the import of its in-kernel helpers
    # without inlining them. AOTInductor compiles the kernels, so inference
    # still needs no Helion.
    source = bound.to_code(config)
    _check_single_launch_site(source, kernel.name)
    source = _bind_helion_jit_helpers(source)
    return getattr(PyCodeCache.load(source), kernel.name)


def _check_cute_capture(call: _HelionCall) -> None:
    """Reject a CuTe kernel whose host code or environment changed since
    export: the binding of the call's fake arguments, of the kernel without its
    configs (a config needs the facts of a real binding, such as its pointer
    alignments, which Helion's export makes), against the captured
    fingerprint."""
    kernel = call.captured.kernel
    kernel = type(kernel)(
        kernel.fn, configs=[], settings=kernel.settings, key=kernel._key_fn
    )
    try:
        bound = kernel.bind(call.fake_arguments)
    except Exception as error:
        _note_specialized_size(call, error)
        raise
    _check_capture_semantics(bound, call.captured)


def _note_specialized_size(call: _HelionCall, error: Exception) -> None:
    """Helion cannot bind a kernel that specializes a symbolic size: the
    specialized value would be baked into the compiled kernel for the example
    size. Kernels that specialize only static sizes bind fine, so keep
    Helion's error and name that cause."""
    if not any(_has_symbolic_sizes(fake) for fake in call.fake_arguments):
        return
    try:
        host_source = inspect.getsource(call.captured.kernel.fn)
    except (OSError, TypeError):
        host_source = ""
    if "specialize(" in host_source:
        error.add_note(
            "this can happen when the kernel specializes a dynamic size with "
            "hl.specialize"
        )


def _make_hop_replacement(
    call: _HelionCall,
    entrypoint: Callable[..., Any],
    launcher: Callable[..., Any],
) -> Callable[..., Any]:
    """Call the entrypoint and return outputs shaped like the Helion HOP's."""
    captured = call.captured
    # Placeholders at offset 0 start at their allocation, so a plain
    # clone is enough (and cheaper) for them; a view parameter keeps its
    # offset and goes through the gather like any other view.
    placeholders = {
        name
        for name, node in zip(call.argument_names, call.argument_nodes)
        if node.op == "placeholder"
    }

    def clone_for_write(name: str, tensor: torch.Tensor) -> torch.Tensor:
        # A plain clone of a view is materialized by Inductor as its own
        # kernel, which can drop the view's storage offset when the
        # consumer is an extern kernel call. Gathering through
        # index_select materializes the same copy with the load indexing
        # composed through the view. A dense tensor that is not
        # contiguous is gathered over its whole storage span and viewed
        # back with its own strides, so every dense layout is covered.
        if name not in placeholders or tensor.storage_offset() != 0:
            if tensor.is_contiguous():
                flat = tensor.reshape(-1)
                index = torch.arange(flat.numel(), device=flat.device)
                return flat.index_select(0, index).reshape(tensor.shape)
            if cast(Any, tensor).is_non_overlapping_and_dense():
                span = 1 + sum(
                    (size - 1) * stride
                    for size, stride in zip(tensor.shape, tensor.stride())
                )
                storage = tensor.as_strided((span,), (1,))
                index = torch.arange(span, device=tensor.device)
                copied = storage.index_select(0, index)
                return copied.as_strided(tensor.shape, tensor.stride())
        return tensor.clone()

    def run(*values):
        arguments = dict(zip(call.argument_names, values))
        cloned = {
            name: clone_for_write(name, arguments[name])
            for name in captured.tensors_to_clone
        }
        launch_args = (
            cloned.get(name, arguments[name]) for name in call.argument_names
        )
        outputs = entrypoint(*launch_args, **{_LAUNCHER_PARAMETER: launcher})
        flat = tuple(
            leaf
            for leaf in pytree.tree_leaves(outputs)
            if isinstance(leaf, torch.Tensor)
        )
        if len(flat) != captured.tensor_output_count:
            raise RuntimeError("Helion lowering changed the captured output structure")
        return (flat, cloned) if captured.is_functional else flat

    return run


def _check_no_placeholder_mutation(traced: GraphModule, kernel_name: str) -> None:
    placeholders = {n for n in traced.graph.nodes if n.op == "placeholder"}
    for node in traced.graph.nodes:
        if node.op != "call_function":
            continue
        schema = getattr(node.target, "_schema", None)
        if schema is None:
            continue
        for index, argument in enumerate(schema.arguments):
            if argument.alias_info is None or not argument.alias_info.is_write:
                continue
            if index < len(node.args):
                value = node.args[index]
            elif argument.name in node.kwargs:
                value = node.kwargs[argument.name]
            else:
                continue
            if any(leaf in placeholders for leaf in pytree.tree_leaves(value)):
                raise NotImplementedError(
                    f"Helion lowering traced a write to an input of kernel "
                    f"{kernel_name!r} that Helion did not report as mutated; "
                    "splicing it would mutate a graph input with no matching "
                    "graph-signature entry"
                )


class _CuteOperandFacts(NamedTuple):
    aligned: set[Node]
    stable_layouts: set[Node]


def _cute_getitem_alias_source(node: Node) -> tuple[Node, object] | None:
    if len(node.args) != 2:
        return None
    source, index = node.args
    if not isinstance(source, Node) or type(index) is not int:
        return None
    values = source.meta.get("val")
    if not isinstance(values, (list, tuple)) or not -len(values) <= index < len(values):
        return None
    return source, values[index]


def _cute_storage_alignment_checker(
    aligned_roots: set[Node], stale: set[Node]
) -> Callable[[Node, FakeTensor], bool]:
    """Trace operands back to storage known to be aligned."""
    aten = torch.ops.aten
    allocating_ops = {
        aten.empty.memory_format,
        aten.empty_like.default,
        aten.empty_strided.default,
        aten.clone.default,
        aten.index_select.default,
        aten.mm.default,
        aten.bmm.default,
        aten.addmm.default,
    }

    @functools.cache
    def has_aligned_storage(node: Node, fake: FakeTensor) -> bool:
        if (
            node in stale
            or fake.layout != torch.strided
            or fake.device.type != "cuda"
            or not isinstance(offset := fake.storage_offset(), int)
            or any(not isinstance(v, int) for v in (*fake.shape, *fake.stride()))
        ):
            return False
        if node in aligned_roots:
            return True
        if node.op != "call_function":
            return False
        target = node.target
        if isinstance(target, EdgeOpOverload):
            target = target._op
        if target is operator.getitem:
            alias = _cute_getitem_alias_source(node)
            if alias is None:
                return False
            source, value = alias
        elif isinstance(target, torch._ops.OpOverload) and target.namespace == "aten":
            if target.is_view:
                source = node.args[0] if node.args else node.kwargs.get("self")
                if not isinstance(source, Node):
                    return False
                value = source.meta.get("val")
            else:
                # A fake at offset zero is not proof that an opaque op allocates.
                return offset == 0 and (
                    target in allocating_ops
                    or (
                        torch.Tag.pointwise in target.tags
                        and all(
                            arg.alias_info is None
                            for arg in (
                                *target._schema.arguments,
                                *target._schema.returns,
                            )
                        )
                    )
                )
        else:
            return False
        return (
            isinstance(value, FakeTensor)
            and value.layout == torch.strided
            and value.dtype == fake.dtype
            and StorageWeakRef(value.untyped_storage())
            == StorageWeakRef(fake.untyped_storage())
            and has_aligned_storage(source, value)
        )

    return has_aligned_storage


def _cute_operand_facts(
    root: GraphModule, aligned_roots: set[Node], stale: set[Node]
) -> _CuteOperandFacts:
    """Find stable layouts and 16-byte aligned operands in the root graph."""
    has_aligned_storage = _cute_storage_alignment_checker(aligned_roots, stale)
    aligned = set()
    stable_layouts = set()
    unstable: set[Node] = set(stale)
    for node in root.graph.nodes:
        # Layouts downstream of an unlowered Helion call can still change
        # when it is spliced. Do not promise their alignment to a call group.
        if (
            node in stale
            or str(node.target) in HELION_HOP_NAMES
            or any(arg in unstable for arg in node.all_input_nodes)
        ):
            unstable.add(node)
            continue
        fake = node.meta.get("val")
        if not isinstance(fake, FakeTensor) or fake.layout != torch.strided:
            continue
        if any(not isinstance(v, int) for v in (*fake.shape, *fake.stride())):
            continue
        stable_layouts.add(node)
        offset = fake.storage_offset()
        if (
            isinstance(offset, int)
            and (offset * fake.element_size()) % 16 == 0
            and has_aligned_storage(node, fake)
        ):
            aligned.add(node)
    return _CuteOperandFacts(aligned, stable_layouts)


def _weakest_aligned_arguments(
    calls: list[Node],
    operand_facts: Callable[[], _CuteOperandFacts],
) -> dict[Node, frozenset[int]]:
    """Intersect the proven argument alignments of calls sharing a launch."""
    families: dict[Any, list[tuple[Node, Any, set[int]]]] = {}
    facts = None
    for node in calls:
        try:
            captured = _read_captured_call(node)
            if captured.kernel.settings.backend != _CUTE_BACKEND:
                continue
            call = _parse_helion_call(captured)
        except Exception:
            continue
        if facts is None:
            facts = operand_facts()
        # A pass that places a Helion call on operands it knows start at their
        # allocation (a fresh output of a custom op, which the graph inference
        # cannot see through, or an operand with a dynamic size) names them in
        # the call's ALIGNED_OPERANDS_META; the exported launch checks the
        # alignment of every operand on every call.
        known = node.meta.get(ALIGNED_OPERANDS_META, frozenset())
        aligned = {
            i
            for i, n in enumerate(call.argument_nodes)
            if n in facts.aligned or n.name in known
        }
        # Capture clones and separately configured Kernel objects can wrap the
        # same function. The function (not its name or code object) identifies
        # the implementation, including its closure.
        kernel = captured.kernel
        family_key = (
            kernel.fn,
            repr(kernel.configs),
            tuple(
                (tuple(s if isinstance(s, int) else str(s) for s in t.shape), t.dtype)
                for t in call.fake_arguments
            ),
        )
        strides = None
        if all(n in facts.stable_layouts for n in call.argument_nodes):
            strides = tuple(
                tuple(
                    1 if size == 1 else stride
                    for size, stride in zip(t.shape, t.stride())
                )
                for t in call.fake_arguments
            )
        families.setdefault(family_key, []).append((node, strides, aligned))

    result: dict[Node, frozenset[int]] = {}
    for family in families.values():
        # A branch input or earlier Helion result can acquire any of the
        # layouts in this family after splicing. Keep the whole family's
        # alignment common if even one call has such an operand.
        split_by_stride = all(strides is not None for _, strides, _ in family)
        weakest: dict[Any, set[int]] = {}
        for _, strides, aligned in family:
            stride_key = strides if split_by_stride else None
            weakest.setdefault(stride_key, aligned).intersection_update(aligned)
        for node, strides, _ in family:
            result[node] = frozenset(weakest[strides if split_by_stride else None])
    return result


def _cond_branch_paths(
    root: GraphModule,
) -> dict[int, tuple[tuple[Any, bool], ...]]:
    """Per torch.cond branch (its module's id), the conds on the way to it from
    ``root``, outermost first: each one's predicate (its sympy expression, or
    None for a predicate that is not a size's) and whether the branch is its
    true one."""
    paths: dict[int, tuple[tuple[Any, bool], ...]] = {}

    def visit(module: GraphModule, path: tuple[tuple[Any, bool], ...]) -> None:
        for node in module.graph.nodes:
            if (
                node.op != "call_function"
                or node.target is not torch.ops.higher_order.cond
            ):
                continue
            predicate = node.args[0]
            value = (
                predicate.meta.get("val") if isinstance(predicate, Node) else predicate
            )
            expr = value.node.expr if isinstance(value, torch.SymBool) else None
            for branch, taken in ((node.args[1], True), (node.args[2], False)):
                if not (isinstance(branch, Node) and branch.op == "get_attr"):
                    continue
                submodule = module.get_submodule(str(branch.target))
                if isinstance(submodule, GraphModule):
                    paths[id(submodule)] = (*path, (expr, taken))
                    visit(submodule, paths[id(submodule)])

    visit(root, ())
    return paths


_FLIPPED = {
    sympy.Ge: sympy.Le,
    sympy.Gt: sympy.Lt,
    sympy.Le: sympy.Ge,
    sympy.Lt: sympy.Gt,
}
_NEGATED = {
    sympy.Ge: sympy.Lt,
    sympy.Gt: sympy.Le,
    sympy.Le: sympy.Gt,
    sympy.Lt: sympy.Ge,
}


def _predicate_range(expr: Any, taken: bool) -> tuple[Any, ValueRanges] | None:
    """The size a torch.cond predicate compares with a constant, and the range
    of it the predicate sends to its true (``taken``) or false branch; None for
    any other predicate, which proves nothing of the sizes."""
    from torch.utils._sympy.numbers import int_oo

    relation = type(expr)
    if relation not in _FLIPPED:
        return None
    lhs, rhs = expr.lhs, expr.rhs
    if isinstance(lhs, sympy.Symbol) and rhs.is_Integer:
        symbol, bound = lhs, int(rhs)
    elif isinstance(rhs, sympy.Symbol) and lhs.is_Integer:
        symbol, bound, relation = rhs, int(lhs), _FLIPPED[relation]
    else:
        return None
    if not taken:
        relation = _NEGATED[relation]
    low, high = {
        sympy.Ge: (bound, int_oo),
        sympy.Gt: (bound + 1, int_oo),
        sympy.Le: (-int_oo, bound),
        sympy.Lt: (-int_oo, bound - 1),
    }[relation]
    return symbol, ValueRanges(low, high)


def _branch_ranges(
    declared: Any, path: tuple[tuple[Any, bool], ...]
) -> dict[Any, ValueRanges]:
    """The program's declared ranges (its ``range_constraints``) as a call in
    the torch.cond branch ``path`` leads to sees them: each declared size the
    path's predicates compare with a constant narrowed to the side they send
    there, from below (the attention swap's ``T >= min_query``) or above; any
    other predicate (a flag, a data-dependent one) leaves the declared range."""
    ranges = dict(declared or {})
    for expr, taken in path:
        found = _predicate_range(expr, taken)
        if found is None or found[0] not in ranges:
            continue
        symbol, narrowed = found
        try:
            ranges[symbol] = ranges[symbol] & narrowed
        except ValueError:
            # a branch no declared size reaches: its calls never run
            continue
    return ranges


def _trace_helion_call(
    node: Node,
    target_platform: str | None = None,
    aligned_arguments: frozenset[int] = frozenset(),
    declared_ranges: Any = None,
) -> tuple[GraphModule, tuple[Node, ...]]:
    captured = _read_captured_call(node)
    call = _parse_helion_call(captured)
    if (
        captured.kernel.settings.backend == _CUTE_BACKEND
        and target_platform == "windows"
    ):
        raise NotImplementedError(
            "Helion CuTe lowering is Linux-only; it cannot export a "
            "kernel for Windows"
        )
    triton_launches: list[tuple[JITFunction, Any, tuple[Any, ...], dict[str, Any]]] = []
    if call.captured.kernel.settings.backend == _CUTE_BACKEND:
        _check_cute_capture(call)
        mutated = frozenset(
            i
            for i, name in enumerate(call.argument_names)
            if name in call.captured.tensors_to_clone
        )
        ranges = None
        if any(_has_symbolic_sizes(fake) for fake in call.fake_arguments):
            ranges = node.meta.get(M_RANGES_META)
            if ranges is None and len(captured.kernel.configs) != 1:
                raise NotImplementedError(
                    "Helion CuTe lowering of a dynamic-shape kernel with "
                    f"several configs needs the call's {M_RANGES_META}"
                )
        disjoint = node.meta.get(DISJOINT_OPERANDS_META, frozenset())
        launcher, launch_op, entrypoint = helion_cute.export_cute_call(
            captured.kernel,
            call.fake_arguments,
            ranges,
            mutated,
            aligned_arguments,
            declared_ranges,
            frozenset(
                i for i, n in enumerate(call.argument_nodes) if n.name in disjoint
            ),
        )

        def is_launch(n: Node) -> bool:
            return n.target is launch_op

    else:
        entrypoint = _render_triton_entrypoint(call)

        def launch_triton(kernel, grid, *args, **kwargs):
            triton_launches.append((kernel, grid, args, kwargs))
            return _launch_through_wrap_triton(kernel, grid, *args, **kwargs)

        launcher = launch_triton

        def is_launch(n: Node) -> bool:
            return "triton_kernel_wrapper" in str(n.target)

    run = _make_hop_replacement(call, entrypoint, launcher)
    if call.captured.kernel.settings.backend == _TRITON_BACKEND:
        run = torch.func.functionalize(run)
    # torch.func.functionalize rejects custom ops that write their arguments, so
    # a CuTe launch stays a write. It only writes tensors the replacement
    # allocates or clones, and AOTInductor functionalizes it when it compiles.
    with set_wrap_triton_enabled(True):
        traced = make_fx(run, tracing_mode="fake")(*call.fake_arguments)
    if not any(is_launch(n) for n in traced.graph.nodes):
        raise RuntimeError("Helion lowering lost the kernel launch during capture")
    _check_no_placeholder_mutation(traced, captured.kernel.name)
    _check_outputs_do_not_alias_inputs(traced)
    if call.captured.kernel.settings.backend == _TRITON_BACKEND:
        _check_triton_launch_indices(call, traced, is_launch, triton_launches)
    return traced, call.argument_nodes


def _check_triton_launch_indices(
    call: _HelionCall,
    traced: GraphModule,
    is_launch: Callable[[Node], bool],
    triton_launches: list[tuple[JITFunction, Any, tuple[Any, ...], dict[str, Any]]],
) -> None:
    launch_tensors = [
        leaf.meta["val"]
        for n in traced.graph.nodes
        if is_launch(n)
        for leaf in pytree.tree_leaves((n.args, n.kwargs))
        if isinstance(leaf, Node) and isinstance(leaf.meta.get("val"), torch.Tensor)
    ]
    if not any(_has_symbolic_sizes(t) for t in (*call.fake_arguments, *launch_tensors)):
        return

    kernel = call.captured.kernel
    _check_index_range(kernel, launch_tensors)
    if kernel.settings.index_dtype is torch.int64:
        return
    if not triton_launches:
        raise NotImplementedError(
            "Helion lowering cannot prove int32 Triton indexing "
            "without the generated launch; set index_dtype=torch.int64"
        )
    for launch in triton_launches:
        _check_triton_index_arithmetic(*launch)


class _ShapeGuardSnapshot(NamedTuple):
    shape_env: ShapeEnv
    guard_count: int
    ranges: dict[sympy.Symbol, ValueRanges | None]
    deferred_assert_count: int


def _record_shape_guards(
    fake_arguments: tuple[torch.Tensor, ...],
) -> list[_ShapeGuardSnapshot]:
    # Binding can replace a symbol with a constant, so collect the symbols first.
    symbols_by_env: dict[ShapeEnv, set[sympy.Symbol]] = {}
    for fake in fake_arguments:
        if not isinstance(fake, torch.Tensor) or fake.layout != torch.strided:
            continue
        for value in (*fake.shape, *fake.stride(), fake.storage_offset()):
            if isinstance(value, torch.SymInt):
                shape_env = value.node.shape_env
                if shape_env is None:
                    raise NotImplementedError(
                        "Helion lowering cannot track guards for a symbolic "
                        "tensor layout without a shape environment"
                    )
                symbols_by_env.setdefault(shape_env, set()).update(
                    symbol
                    for symbol in value.node.expr.free_symbols
                    if isinstance(symbol, sympy.Symbol)
                )
    return [
        _ShapeGuardSnapshot(
            shape_env,
            len(shape_env.guards),
            {sym: shape_env.var_to_range.get(sym) for sym in symbols},
            shape_env.num_deferred_runtime_asserts,
        )
        for shape_env, symbols in symbols_by_env.items()
    ]


def _check_no_new_shape_guards(
    snapshots: list[_ShapeGuardSnapshot], *, replay: str | None = None
) -> None:
    """Reject shape assumptions that were not exported."""
    phase = replay or "Helion lowering"
    for shape_env, guard_count, ranges, deferred_assert_count in snapshots:
        for guard in shape_env.guards[guard_count:]:
            if replay is not None or any(
                isinstance(symbol, sympy.Symbol) and symbol in ranges
                for symbol in guard.expr.free_symbols
            ):
                raise NotImplementedError(
                    f"{phase} assumes {guard.expr}, which is not exported"
                )
        if shape_env.num_deferred_runtime_asserts != deferred_assert_count:
            raise NotImplementedError(
                f"{phase} added a deferred runtime assert that is not exported"
            )
        for sym, old_range in ranges.items():
            new_range = shape_env.var_to_range.get(sym)
            if new_range != old_range:
                raise NotImplementedError(
                    f"{phase} changed the range of {sym} from {old_range} to {new_range}"
                )


def _fake_shape_envs(nodes: Iterable[Node]) -> set[ShapeEnv]:
    envs = set()
    for node in nodes:
        for value in pytree.tree_leaves(node.meta.get("val")):
            if isinstance(value, FakeTensor) and value.fake_mode.shape_env is not None:
                envs.add(value.fake_mode.shape_env)
            elif isinstance(value, torch.SymInt):
                shape_env = value.node.shape_env
                if shape_env is not None:
                    envs.add(shape_env)
    return envs


@contextlib.contextmanager
def _check_fake_replay(shape_envs: set[ShapeEnv], phase: str) -> Iterator[None]:
    # Replay can affect any existing symbol in a shared environment, including
    # one first used by a later Helion call.
    snapshots = [
        _ShapeGuardSnapshot(
            env,
            len(env.guards),
            dict(env.var_to_range),
            env.num_deferred_runtime_asserts,
        )
        for env in shape_envs
    ]
    yield
    _check_no_new_shape_guards(snapshots, replay=phase)


def _check_triton_index_arithmetic(  # noqa: C901
    kernel: JITFunction, grid: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> None:
    """Prove int32 arithmetic on the generated address and mask paths."""
    launch_args = dict(zip(kernel.arg_names, args)) | kwargs
    scope = kernel.get_capture_scope()
    tree = kernel.parse()
    nodes = list(ast.walk(tree))
    annotations = {
        node.arg: node.annotation
        for node in nodes
        if isinstance(node, ast.arg) and node.annotation is not None
    }
    defs: dict[str, list[ast.expr]] = {}
    for node in nodes:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    defs.setdefault(target.id, []).append(node.value)
        elif isinstance(node, ast.For) and isinstance(node.target, ast.Name):
            defs.setdefault(node.target.id, []).append(node.iter)
    writes = Counter(
        node.id
        for node in nodes
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    )
    pointers = {
        name for name, val in launch_args.items() if isinstance(val, torch.Tensor)
    }

    def fail(reason: str) -> NoReturn:
        raise NotImplementedError(
            f"Helion lowering cannot prove int32 Triton indexing: {reason}; "
            "set index_dtype=torch.int64"
        )

    def checked(lo: int, hi: int, node: ast.AST) -> tuple[int, int]:
        if lo < -(2**31) or hi > 2**31 - 1:
            fail(f"{ast.unparse(node)} exceeds signed int32 (up to 2**31 - 1)")
        return lo, hi

    def scalar(value: Any, node: ast.AST) -> tuple[int, int]:
        if isinstance(value, tl.constexpr):
            value = value.value
        if type(value) is int:
            return checked(value, value, node)
        if isinstance(value, torch.SymInt):
            shape_env = value.node.shape_env
            if shape_env is None:
                fail(f"no shape environment for scalar {ast.unparse(node)}")
            expr = value.node.expr
            if not isinstance(expr, sympy.Expr):
                fail(f"unsupported symbolic scalar {ast.unparse(node)}")
            limits = shape_env.bound_sympy(expr)
            if isinstance(limits.lower, sympy.Integer) and isinstance(
                limits.upper, sympy.Integer
            ):
                return checked(int(limits.lower), int(limits.upper), node)
        fail(f"unbounded or unsupported scalar {ast.unparse(node)}")

    def triton_op(node: ast.expr) -> str | None:
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id == "tl":
                return node.attr
        return None

    active: set[str] = set()

    def definition(name: str) -> ast.expr:
        if writes[name] != 1 or name not in defs or name in active:
            fail(f"ambiguous definition of {name}")
        return defs[name][0]

    def broadcast_index(index: ast.expr) -> bool:
        indices = index.elts if isinstance(index, ast.Tuple) else [index]
        return all(
            (isinstance(i, ast.Constant) and i.value is None)
            or (isinstance(i, ast.Slice) and i.lower is i.upper is i.step is None)
            for i in indices
        )

    signed_dtypes = ("int32", "int64")

    @functools.cache
    def bounds(node: ast.expr) -> tuple[int, int]:
        # A final cast cannot make earlier floating-point or wrapping
        # arithmetic equivalent to signed 32/64-bit integer arithmetic.
        match node:
            case ast.Constant(value=value):
                return scalar(value, node)
            case ast.Name(id=name):
                if writes[name]:
                    value = definition(name)
                    active.add(name)
                    result = bounds(value)
                    active.remove(name)
                    return result
                if name in pointers:
                    return 0, 0  # A base pointer contributes no element offset.
                annotation = annotations.get(name)
                if annotation is not None and triton_op(annotation) not in (
                    "constexpr",
                    *signed_dtypes,
                ):
                    fail(
                        f"unsupported scalar type for {name}: {ast.unparse(annotation)}"
                    )
                return scalar(launch_args.get(name, scope.get(name)), node)
            case ast.UnaryOp(op=ast.USub(), operand=operand):
                lo, hi = bounds(operand)
                return checked(-hi, -lo, node)
            case ast.BinOp(
                left=ast.BinOp(
                    left=ast.Name() as extent,
                    op=ast.FloorDiv(),
                    right=ast.Name() as block,
                ),
                op=ast.Add(),
                right=ast.Compare(
                    left=ast.BinOp(
                        left=ast.Name(id=rem_extent),
                        op=ast.Mod(),
                        right=ast.Name(id=rem_block),
                    ),
                    ops=[ast.NotEq()],
                    comparators=[ast.Constant(value=zero)],
                ),
            ) if (
                (extent.id, block.id) == (rem_extent, rem_block)
                and type(zero) is int
                and zero == 0
            ):
                if (
                    scope.get("tl") is not tl
                    or "tl" in kernel.arg_names
                    or writes["tl"]
                ):
                    fail("unsupported Triton language binding")
                extent_value = launch_args.get(extent.id)
                if (
                    extent.id not in kernel.arg_names
                    or writes[extent.id]
                    or (
                        extent.id in kwargs
                        and extent.id in kernel.arg_names[: len(args)]
                    )
                    or not (
                        type(extent_value) is int
                        or isinstance(extent_value, torch.SymInt)
                    )
                ):
                    fail(
                        f"expected an unassigned integer launch argument for {extent.id}"
                    )
                annotation = annotations.get(extent.id)
                if (
                    annotation is not None
                    and triton_op(annotation) not in signed_dtypes
                ):
                    fail(
                        f"unsupported scalar type for {extent.id}: {ast.unparse(annotation)}"
                    )
                block_value = scope.get(block.id)
                if (
                    block.id in kernel.arg_names
                    or block.id in launch_args
                    or writes[block.id]
                    or not isinstance(block_value, tl.constexpr)
                    or type(block_value.value) is not int
                ):
                    fail(
                        "expected an unassigned integer constexpr capture "
                        f"for {block.id}"
                    )
                nlo, nhi = scalar(extent_value, extent)
                divisor, _ = scalar(block_value, block)
                if nlo < 0 or divisor <= 0:
                    fail(
                        "expected a nonnegative extent and positive divisor in "
                        f"{ast.unparse(node)}"
                    )
                # Triton zero-extends the int1 correction to the signed quotient's
                # type. Keeping them correlated proves the PID divisor is nonzero
                # when the extent is positive, even for an extent below one block.
                return checked(-(-nlo // divisor), -(-nhi // divisor), node)
            case ast.BinOp(left=left, op=op, right=right):
                lo, hi = bounds(left)
                rlo, rhi = bounds(right)
                match op:
                    case ast.Add():
                        return checked(lo + rlo, hi + rhi, node)
                    case ast.Sub():
                        return checked(lo - rhi, hi - rlo, node)
                    case ast.Mult():
                        products = (lo * rlo, lo * rhi, hi * rlo, hi * rhi)
                        return checked(min(products), max(products), node)
                    case ast.FloorDiv() if lo >= 0 and rlo > 0:
                        return lo // rhi, hi // rlo
                    case ast.Mod() if lo >= 0 and rlo > 0:
                        return 0, min(hi, rhi - 1)
            case ast.Subscript(value=value, slice=index) if broadcast_index(index):
                return bounds(value)
            case ast.Call(func=func, args=operands, keywords=keywords):
                op = triton_op(func)
                if keywords and (
                    op != "range"
                    or any(kw.arg in (None, "arg1", "arg2", "step") for kw in keywords)
                ):
                    fail(f"unsupported indexing expression {ast.unparse(node)}")
                if op == "arange" and len(operands) == 2:
                    start, _ = bounds(operands[0])
                    _, stop = bounds(operands[1])
                    return checked(start, max(start, stop - 1), node)
                if (
                    op == "program_id"
                    and len(operands) == 1
                    and isinstance(grid, (tuple, list))
                ):
                    axis, upper_axis = bounds(operands[0])
                    if axis == upper_axis and 0 <= axis < len(grid):
                        _, extent = scalar(grid[axis], node)
                        return 0, max(0, extent - 1)
                if (
                    op == "range" or isinstance(func, ast.Name) and func.id == "range"
                ) and 1 <= len(operands) <= 3:
                    low, first = bounds(operands[0]) if len(operands) > 1 else (0, 0)
                    end = operands[1] if len(operands) > 1 else operands[0]
                    _, stop = bounds(end)
                    step = bounds(operands[2])[0] if len(operands) == 3 else 1
                    if step > 0:
                        return low, max(first, stop - 1)
                if op == "cdiv" and len(operands) == 2:
                    lo, hi = bounds(operands[0])
                    rlo, rhi = bounds(operands[1])
                    if lo >= 0 and rlo > 0:
                        checked(lo, hi + rhi - 1, node)
                        return (lo + rhi - 1) // rhi, (hi + rlo - 1) // rlo
                if (
                    op == "zeros"
                    and len(operands) == 2
                    and triton_op(operands[1]) in signed_dtypes
                ):
                    return 0, 0
                if (
                    op == "full"
                    and len(operands) == 3
                    and triton_op(operands[2]) in signed_dtypes
                ):
                    return bounds(operands[1])
                if (
                    op in ("reshape", "broadcast_to", "expand_dims", "permute")
                    and operands
                ):
                    return bounds(operands[0])
                if (
                    op == "cast"
                    and len(operands) == 2
                    and triton_op(operands[1]) in signed_dtypes
                ):
                    return bounds(operands[0])
                if (
                    isinstance(func, ast.Attribute)
                    and func.attr == "to"
                    and len(operands) == 1
                    and triton_op(operands[0]) in signed_dtypes
                ):
                    return bounds(func.value)
        fail(f"unsupported indexing expression {ast.unparse(node)}")

    @functools.cache
    def check_mask(node: ast.expr) -> None:
        match node:
            case ast.Constant(value=True | False):
                return
            case ast.Name(id=name):
                value = definition(name)
                active.add(name)
                check_mask(value)
                active.remove(name)
            case ast.Compare(left=left, comparators=comparators):
                for expr in (left, *comparators):
                    bounds(expr)
            case ast.BinOp(left=left, op=ast.BitAnd() | ast.BitOr(), right=right):
                check_mask(left)
                check_mask(right)
            case ast.Subscript(value=value, slice=index) if broadcast_index(index):
                check_mask(value)
            case _:
                fail(f"unsupported mask expression {ast.unparse(node)}")

    address_names: set[ast.AST] = set()
    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        op = triton_op(node.func)
        if op not in ("load", "store") or not node.args:
            continue
        address = node.args[0]
        names = {
            name
            for name in ast.walk(address)
            if isinstance(name, ast.Name) and name.id in pointers
        }
        if len(names) != 1:
            fail(f"unsupported memory address {ast.unparse(address)}")
        # The only pointer operation proven here is base +/- an integer offset.
        # Parsing the address also checks all integer intermediates before the mask.
        expr = address
        while isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub)):
            expr = expr.left
        if expr not in names:
            fail(f"unsupported memory address {ast.unparse(address)}")
        address_names.update(names)
        bounds(address)
        mask_index = 1 if op == "load" else 2
        mask = (
            node.args[mask_index]
            if len(node.args) > mask_index
            else next((kw.value for kw in node.keywords if kw.arg == "mask"), None)
        )
        if mask is not None and not (
            isinstance(mask, ast.Constant) and mask.value is None
        ):
            check_mask(mask)
    if not address_names or any(
        isinstance(node, ast.Name)
        and isinstance(node.ctx, ast.Load)
        and node.id in pointers
        and node not in address_names
        for node in nodes
    ):
        fail("an unrecognized memory operation or pointer use")


def _check_index_range(kernel: Any, tensors: list[torch.Tensor]) -> None:
    """Check the exported range of each dynamic launch operand."""
    if kernel.settings.backend != _TRITON_BACKEND and not any(
        _has_symbolic_sizes(fake) for fake in tensors
    ):
        return
    measures = []
    for fake in tensors:
        offset: Any = 0
        for size, stride in zip(fake.shape, fake.stride(), strict=True):
            offset = offset + (size - 1) * stride
        measures.append((offset, "largest element offset"))
        measures.append((fake.numel(), "element count"))
    # An unbounded dimension is planned at the example size whatever
    # the index dtype, so it is rejected before the int64 exemption.
    bounds = []
    for measure, what in measures:
        if isinstance(measure, torch.SymInt):
            shape_env = measure.node.shape_env
            if shape_env is None:
                raise NotImplementedError(
                    f"Helion lowering cannot bound the {what} without a shape environment"
                )
            expr = measure.node.expr
            if not isinstance(expr, sympy.Expr):
                raise NotImplementedError(
                    f"Helion lowering cannot bound the {what}: expected a numeric expression"
                )
            upper = shape_env.bound_sympy(expr).upper
            if not upper <= 2**63:
                raise NotImplementedError(
                    "Helion lowering does not support dynamic shapes "
                    f"whose {what} is unbounded; give every dynamic "
                    "dimension a max="
                )
        else:
            upper = measure
        bounds.append((upper, what))
    if kernel.settings.index_dtype is torch.int64:
        return
    for upper, what in bounds:
        if upper > 2**31 - 1:
            raise NotImplementedError(
                "Helion lowering does not support dynamic shapes "
                f"whose {what} exceeds 2**31 - 1 without "
                "index_dtype=torch.int64; for bounded ranges that "
                "still exceed it, set index_dtype=torch.int64"
            )


def _check_outputs_do_not_alias_inputs(traced: GraphModule) -> None:
    inputs = {
        StorageWeakRef(n.meta["val"].untyped_storage())
        for n in traced.graph.nodes
        if n.op == "placeholder"
    }
    for output in pytree.tree_leaves(traced.graph.output_node().args[0]):
        if (
            isinstance(output, Node)
            and StorageWeakRef(output.meta["val"].untyped_storage()) in inputs
        ):
            raise NotImplementedError(
                "Helion lowering does not yet support outputs that alias inputs"
            )


def _splice_traced_graph(
    graph: Graph, before: Node, traced: GraphModule, inputs: tuple[Node, ...]
) -> Any:
    placeholders = [n for n in traced.graph.nodes if n.op == "placeholder"]
    environment = dict(zip(placeholders, inputs))
    result = None
    with graph.inserting_before(before):
        for traced_node in traced.graph.nodes:
            if traced_node.op == "placeholder":
                continue
            if traced_node.op == "output":
                result = map_arg(traced_node.args[0], environment.__getitem__)
            elif traced_node.op == "call_function":
                copied = graph.node_copy(traced_node, environment.__getitem__)
                # Keep the Helion call's provenance on the replacement region;
                # node_copy alone keeps only the make_fx metadata.
                for key in ("stack_trace", "nn_module_stack", "from_node"):
                    if key in before.meta:
                        copied.meta[key] = before.meta[key]
                environment[traced_node] = copied
            else:
                raise NotImplementedError(
                    f"Helion lowering cannot inline {traced_node.op} nodes"
                )
    return result


def _reroute_hop_outputs(
    graph: Graph, node: Node, replacement: Any, signature: ExportGraphSignature | None
) -> None:
    """Replace ``node`` and its ``getitem`` users with the matching replacement nodes."""
    if isinstance(replacement, Node):
        _check_same_tensor_layout(node, replacement)
        node.replace_all_uses_with(replacement)
        if signature is not None:
            signature.replace_all_uses(node.name, replacement.name)
    else:
        for user in list(node.users):
            if user.op != "call_function" or user.target is not operator.getitem:
                raise NotImplementedError(
                    "Helion lowering requires captured outputs to be accessed by getitem"
                )
            _reroute_hop_outputs(graph, user, replacement[user.args[1]], signature)
    graph.erase_node(node)


def _check_same_tensor_layout(original: Node, replacement: Node) -> None:
    # The fake recorded for a Helion output can be stale in the same way
    # view fakes are (an empty_like kernel on a restored view produces
    # the view's layout, not the contiguous layout recorded for the
    # call), so strides may differ; downstream fakes are refreshed from
    # the replacement after splicing. Only a shape or dtype change
    # means the replacement is not the captured output.
    expected, actual = original.meta.get("val"), replacement.meta["val"]
    if not isinstance(expected, torch.Tensor):
        raise NotImplementedError(
            f"Helion lowering replaced node {original.name!r}, whose exported "
            "value is missing or not a tensor, with a tensor; the captured "
            "output structure does not match what the pass expected"
        )
    if (
        expected.dim() != actual.dim()
        or expected.dtype != actual.dtype
        or not all(
            statically_known_true(recorded == produced)
            for recorded, produced in zip(expected.shape, actual.shape)
        )
    ):
        raise NotImplementedError(
            f"Helion lowering produced {tuple(actual.shape)}/{actual.stride()}/{actual.dtype} for an output "
            f"recorded for the call as {tuple(expected.shape)}/{expected.stride()}/{expected.dtype}"
        )


def _touched(operands: Any, changed: set[Node], stale: set[Node]) -> bool:
    return any(
        isinstance(leaf, Node) and (leaf in changed or leaf in stale)
        for leaf in pytree.tree_leaves(operands)
    )


def _refresh_view_fakes(
    module: GraphModule,
    seeds: set[Node] | None = None,
    stale_seeds: set[Node] | None = None,
    replay_views: bool = True,
    reasons: dict[Node, str] | None = None,
) -> tuple[set[Node], set[int]]:
    """Recompute view nodes' fake tensors from their arguments' fakes.

    `ReplaceViewCopyWithViewPass` in `backends/aoti/passes` turns the
    edge dialect's `*_copy` ops back into views by swapping only
    `node.target`, so a restored view keeps the copy's fake: contiguous,
    at offset 0, whatever the view's real layout. Specializing a kernel
    on that fake compiles it for the wrong strides and silently reads
    the wrong elements. Replaying each view op on its arguments' fakes
    restores the real layout, including the pieces of a restored
    `split` reached through `getitem`. Ops computed from a restored
    view were specialized on the stale fake too, so their fakes are
    recomputed as the change propagates downstream, through `torch.cond`
    branches and outputs in graph order. Fakes of other ops are trusted
    as recorded: this pass only repairs layouts that restored views (or
    replacements it splices in itself) can invalidate.

    Returns the nodes whose layout could not be recomputed (stale) and
    the ids of every module the walk refreshed, so the caller can
    reject Helion calls that read stale fakes or sit in control flow
    this walk does not reach.
    """
    changed: set[Node] = set(seeds) if seeds else set()
    stale: set[Node] = set(stale_seeds) if stale_seeds else set()
    if reasons is None:
        reasons = {}
    changed |= stale
    reached = {id(module)}
    # Replaying a data-dependent op mints fresh unbacked symbols; keep
    # them from leaking into the program's shape environment, where
    # the next trace would trip over the pending symbols.
    mode = detect_fake_mode(
        [
            node.meta["val"]
            for node in module.graph.nodes
            if "val" in node.meta and isinstance(node.meta["val"], torch.Tensor)
        ]
    )
    shape_env = mode.shape_env if mode is not None else None
    for node in module.graph.nodes:
        if node.op != "call_function" or "val" not in node.meta:
            continue
        # Helion calls themselves are replaced later, and their output
        # layouts are checked against the replacement then.
        if str(node.target) in HELION_HOP_NAMES:
            continue
        if node.target is torch.ops.higher_order.cond:
            operands = node.args[3] if len(node.args) >= 4 else ()
            if not replay_views and not _touched(operands, changed, stale):
                continue
            cond_changed, cond_reached = _refresh_cond(module, node, stale, reasons)
            reached |= cond_reached
            if cond_changed:
                changed.add(node)
            continue
        _refresh_node_layout(node, changed, stale, reasons, replay_views, shape_env)
    return stale, reached


def _refresh_node_layout(
    node: Node,
    changed: set[Node],
    stale: set[Node],
    reasons: dict[Node, str],
    replay_views: bool,
    shape_env: Any | None,
) -> None:
    leaves = [
        leaf
        for leaf in pytree.tree_leaves((node.args, node.kwargs))
        if isinstance(leaf, Node)
    ]
    if any(leaf in stale for leaf in leaves):
        stale.add(node)
        changed.add(node)
        for leaf in leaves:
            if leaf in reasons:
                reasons[node] = reasons[leaf]
                break
        return
    is_view = getattr(node.target, "is_view", False) or (
        node.target is operator.getitem
    )
    downstream = any(leaf in changed for leaf in leaves)
    if not ((is_view and replay_views) or downstream):
        return
    try:
        target = node.target
        if not callable(target):
            raise TypeError(f"Expected callable FX target, got {target!r}")
        args = map_arg(node.args, lambda n: n.meta["val"])
        kwargs = map_arg(node.kwargs, lambda n: n.meta["val"])
        with (
            shape_env.ignore_fresh_unbacked_symbols()
            if shape_env is not None
            else contextlib.nullcontext()
        ):
            value = target(*args, **kwargs)
    except Exception:
        stale.add(node)
        changed.add(node)
        return
    current = node.meta["val"]
    if _layout_differs(value, current):
        node.meta["val"] = value
        changed.add(node)
    elif (
        replay_views
        and is_view
        and any(
            isinstance(v, torch.Tensor)
            and isinstance(c, torch.Tensor)
            and v.layout == c.layout == torch.strided
            and StorageWeakRef(v.untyped_storage())
            != StorageWeakRef(c.untyped_storage())
            for v, c in zip(pytree.tree_leaves(value), pytree.tree_leaves(current))
        )
    ):
        # A restored view can have the copy's layout but not its storage.
        node.meta["val"] = value


def _layout_differs(value: Any, current: Any) -> bool:
    values = value if isinstance(value, (list, tuple)) else [value]
    currents = current if isinstance(current, (list, tuple)) else [current]
    try:
        matches = len(values) == len(currents) and all(
            isinstance(v, torch.Tensor)
            and isinstance(c, torch.Tensor)
            and v.dim() == c.dim()
            and all(
                statically_known_true(recorded == refreshed)
                for recorded, refreshed in zip(v.shape, c.shape)
            )
            and v.dtype == c.dtype
            for v, c in zip(values, currents)
        )
        return matches and any(
            not statically_known_true(v.storage_offset() == c.storage_offset())
            or any(
                not statically_known_true(a == b)
                for a, b in zip(v.stride(), c.stride())
            )
            for v, c in zip(values, currents)
        )
    except Exception:
        # Replaying a data-dependent op mints a fresh unbacked size,
        # and comparing it against the recorded one would guard on
        # data. Such an output has no fixed layout to refresh.
        return False


def _refresh_cond_branches(  # noqa: C901
    containing: GraphModule,
    node: Node,
    operands: Any,
    stale: set[Node],
    reasons: dict[Node, str],
) -> tuple[list[GraphModule] | None, set[int]]:
    """Refresh both branches of a cond; None if one cannot be resolved."""
    reached: set[int] = set()
    branch_modules = []
    for branch in node.args[1:3]:
        if not isinstance(branch, Node) or branch.op != "get_attr":
            stale.add(node)
            return None, reached
        try:
            branch_module = containing.get_submodule(cast(str, branch.target))
        except AttributeError:
            stale.add(node)
            return None, reached
        if not isinstance(branch_module, GraphModule):
            stale.add(node)
            return None, reached
        placeholders = [n for n in branch_module.graph.nodes if n.op == "placeholder"]
        stale_seeds = set()
        for placeholder, operand in zip(placeholders, operands):
            if isinstance(operand, Node) and "val" in operand.meta:
                placeholder.meta["val"] = operand.meta["val"]
                if operand in stale:
                    stale_seeds.add(placeholder)
                    if operand in reasons:
                        reasons[placeholder] = reasons[operand]
        branch_stale, branch_reached = _refresh_view_fakes(
            branch_module,
            seeds=set(placeholders),
            stale_seeds=stale_seeds,
            reasons=reasons,
        )
        stale |= branch_stale
        reached |= branch_reached
        branch_modules.append(branch_module)
        if any(
            n.op == "call_function" and str(n.target) in HELION_HOP_NAMES
            for n in branch_module.graph.nodes
        ):
            # The branch output's real layout is only known once the
            # branch call is lowered (_resolve_cond); a parent call reading
            # this cond's output cannot be specialized before.
            stale.add(node)
            reasons[node] = "cond"
        output = branch_module.graph.output_node().args[0]
        stale_outputs = [
            leaf
            for leaf in pytree.tree_leaves(output)
            if isinstance(leaf, Node) and leaf in branch_stale
        ]
        if stale_outputs:
            stale.add(node)
            # A nested cond whose branches call Helion: resolved with it.
            if any(reasons.get(leaf) == "cond" for leaf in stale_outputs):
                reasons[node] = "cond"
    return branch_modules, reached


def _refresh_cond(
    containing: GraphModule, node: Node, stale: set[Node], reasons: dict[Node, str]
) -> tuple[bool, set[int]]:
    """Refresh one cond's branches and output; True if its fake changed."""
    operands = node.args[3] if len(node.args) >= 4 else None
    if not isinstance(operands, (list, tuple)):
        stale.add(node)
        return True, set()
    branch_modules, reached = _refresh_cond_branches(
        containing, node, operands, stale, reasons
    )
    if branch_modules is None or node in stale:
        return True, reached
    return _merge_cond_output(node, branch_modules, stale), reached


def _merge_cond_output(
    node: Node, branch_modules: list[GraphModule], stale: set[Node]
) -> bool:
    """Set a cond's fake from its branches' output fakes; True if its layout
    changed, or if it is stale (the branches disagree)."""
    try:
        outputs = [
            map_arg(
                branch_module.graph.output_node().args[0],
                lambda n: n.meta["val"],
            )
            for branch_module in branch_modules
        ]
        first = pytree.tree_leaves(outputs[0])
        second = pytree.tree_leaves(outputs[1])
        disagree = len(first) != len(second) or any(
            isinstance(a, torch.Tensor)
            and isinstance(b, torch.Tensor)
            and (
                a.dim() != b.dim()
                or not all(
                    statically_known_true(x == y) for x, y in zip(a.shape, b.shape)
                )
                or not all(
                    statically_known_true(x == y)
                    for x, y in zip(a.stride(), b.stride())
                )
                or a.dtype != b.dtype
            )
            for a, b in zip(first, second)
        )
        # Keep the cond fake in this graph's mode: branch output fakes
        # belong to the branch graphs.
        converted = _in_recorded_mode(node.meta["val"], outputs[0])
    except Exception:
        stale.add(node)
        return True
    if disagree:
        stale.add(node)
        return True
    current = node.meta["val"]
    currents = current if isinstance(current, (list, tuple)) else [current]
    converted_values = (
        converted if isinstance(converted, (list, tuple)) else [converted]
    )
    changed = any(
        isinstance(v, torch.Tensor)
        and isinstance(c, torch.Tensor)
        and (
            not all(
                statically_known_true(a == b) for a, b in zip(v.stride(), c.stride())
            )
            or not statically_known_true(v.storage_offset() == c.storage_offset())
        )
        for v, c in zip(converted_values, currents)
    )
    node.meta["val"] = converted
    return changed


def _in_recorded_mode(recorded: Any, refreshed: Any) -> Any:
    if isinstance(recorded, torch.Tensor) and isinstance(refreshed, torch.Tensor):
        return recorded.as_strided(
            tuple(refreshed.shape),
            refreshed.stride(),
            refreshed.storage_offset(),
        )
    if isinstance(recorded, (list, tuple)) and isinstance(refreshed, (list, tuple)):
        return type(recorded)(
            _in_recorded_mode(r, f) for r, f in zip(recorded, refreshed)
        )
    return refreshed


def _reject_if_stale(
    node: Node,
    stale: set[Node],
    reasons: dict[Node, str] | None = None,
    defer_cond: bool = False,
) -> None:
    leaves = [
        leaf
        for leaf in pytree.tree_leaves((node.args, node.kwargs))
        if isinstance(leaf, Node) and leaf in stale
    ]
    if defer_cond and reasons is not None:
        # Stale only because a cond's branches call Helion: the main loop
        # resolves that cond before it reaches this call (_lowering_schedule).
        leaves = [leaf for leaf in leaves if reasons.get(leaf) != "cond"]
    if not leaves:
        return
    if reasons is not None and any(reasons.get(leaf) == "cond" for leaf in leaves):
        raise NotImplementedError(
            "Helion lowering does not support a Helion call on the "
            "output of a torch.cond whose branches call Helion and "
            "whose output layout it has not resolved when it reaches "
            "the call"
        )
    raise NotImplementedError(
        "Helion lowering cannot recompute the layout of "
        "an argument of the Helion call at "
        f"{node.name!r}, so it cannot specialize the "
        "kernel for its real strides"
    )


def _reject_stale_helion_calls(
    helion_modules: list[GraphModule],
    reached: set[int],
    stale: set[Node],
    reasons: dict[Node, str] | None = None,
) -> None:
    for module in helion_modules:
        if id(module) not in reached:
            raise NotImplementedError(
                "Helion lowering does not support Helion calls in "
                "nested control flow other than torch.cond branches"
            )
        for node in module.graph.nodes:
            if node.op == "call_function" and str(node.target) in HELION_HOP_NAMES:
                _reject_if_stale(node, stale, reasons, defer_cond=True)


def _reserve_node_names(graph: torch.fx.Graph) -> None:
    """Reserve every node's name in ``graph``'s namespace. torch.export names
    a cond branch's placeholders after the cond's operands by assigning
    ``node.name``, which the namespace does not record, so a node spliced in
    under such a name (a branch call's ``getitem_1`` beside a placeholder
    ``getitem_1``) would duplicate it. The namespace's ``_used_names`` is
    torch.fx's private record; a torch without it fails here, for a program
    with Helion calls."""
    used = getattr(getattr(graph, "_graph_namespace", None), "_used_names", None)
    if not isinstance(used, set):
        raise RuntimeError(
            "torch.fx.Graph has no _graph_namespace._used_names set, which "
            "LowerHelionPass reserves a cond branch's names in"
        )
    for node in graph.nodes:
        used.add(node.name)


def _cond_downstream(module: GraphModule, node: Node) -> set[Node]:
    """``node`` and the nodes computed from it, in any module: the closure of
    its users, entering a cond's branches through the placeholders of the
    operands it reaches."""
    seen = {node}
    pending = [(module, node)]
    while pending:
        owner, current = pending.pop()
        for user in current.users:
            if user not in seen:
                seen.add(user)
                pending.append((owner, user))
            if user.target is not torch.ops.higher_order.cond or len(user.args) < 4:
                continue
            # Each operand a cond is reached through, even one already seen.
            operands = user.args[3]
            if not isinstance(operands, (list, tuple)):
                continue
            positions = [i for i, operand in enumerate(operands) if operand is current]
            for branch in user.args[1:3]:
                if not isinstance(branch, Node) or branch.op != "get_attr":
                    continue
                branch_module = cast(
                    GraphModule, owner.get_submodule(cast(str, branch.target))
                )
                placeholders = [
                    n for n in branch_module.graph.nodes if n.op == "placeholder"
                ]
                for i in positions:
                    if i < len(placeholders) and placeholders[i] not in seen:
                        seen.add(placeholders[i])
                        pending.append(
                            (cast(GraphModule, branch_module), placeholders[i])
                        )
    return seen


def _lowering_schedule(
    modules: list[GraphModule], reasons: dict[Node, str]
) -> list[tuple[str, GraphModule, Node]]:
    """The order the main loop takes the Helion calls in: each module's
    calls in graph order, the modules in ``modules``' order, as before. A
    cond that is stale only because its branches call Helion (reason
    ``"cond"``) and whose output reaches a Helion call is taken where it
    stands: its branch modules' calls first (and those of the conds nested
    in them), then a ``"resolve"`` step (``_resolve_cond``), so the calls
    computed from its output see its real layout."""
    steps: list[tuple[str, GraphModule, Node]] = []
    scheduled: set[int] = set()

    def reaches_call(module: GraphModule, node: Node) -> bool:
        return any(
            n.op == "call_function" and str(n.target) in HELION_HOP_NAMES
            for n in _cond_downstream(module, node)
        )

    def visit(module: GraphModule, nested: bool) -> None:
        scheduled.add(id(module))
        for node in module.graph.nodes:
            if node.op != "call_function":
                continue
            if str(node.target) in HELION_HOP_NAMES:
                steps.append(("lower", module, node))
            elif (
                node.target is torch.ops.higher_order.cond
                and reasons.get(node) == "cond"
                and (nested or reaches_call(module, node))
            ):
                for branch in node.args[1:3]:
                    branch_module = module.get_submodule(
                        cast(str, cast(Node, branch).target)
                    )
                    if id(branch_module) not in scheduled:
                        visit(cast(GraphModule, branch_module), nested=True)
                steps.append(("resolve", module, node))

    for module in modules:
        if id(module) not in scheduled:
            visit(module, nested=False)
    return steps


def _resolve_cond(
    module: GraphModule, node: Node, stale: set[Node], reasons: dict[Node, str]
) -> set[Node]:
    """Once a cond's branch calls are lowered, set its output's fake from the
    branches' outputs and re-specialize the nodes computed from it; returns
    the stale set without the staleness those calls caused.

    The branch placeholders already hold the final operand fakes (the
    per-call refresh re-seeds them when a parent call before the cond is
    lowered), and each branch call's own refresh kept the branch current,
    so the branches are not replayed. The nodes computed from the cond, in
    any module, lose their ``"cond"`` staleness and are recomputed: the walk
    of the cond's module replays them, and refreshes a later cond they feed
    (its branches with it); it marks again whatever still cannot be
    recomputed (a later cond whose branches still call Helion marks its own
    output)."""
    resolved = {
        n
        for n in _cond_downstream(module, node)
        if n in stale and reasons.get(n) == "cond"
    }
    stale = stale - resolved
    for n in resolved:
        reasons.pop(n, None)
    branch_modules = [
        cast(GraphModule, module.get_submodule(cast(str, branch.target)))
        for branch in node.args[1:3]
        if isinstance(branch, Node)
    ]
    if any(
        isinstance(leaf, Node) and leaf in stale
        for branch_module in branch_modules
        for leaf in pytree.tree_leaves(branch_module.graph.output_node().args[0])
    ):
        stale.add(node)
    else:
        _merge_cond_output(node, branch_modules, stale)
    # The resolved nodes count as changed: the views among them still carry
    # the fakes recorded before the prepass skipped them, and a later cond
    # one of them feeds is refreshed through its operands.
    in_module = set(module.graph.nodes)
    rest, _ = _refresh_view_fakes(
        module,
        seeds={node} | (resolved & in_module),
        stale_seeds={n for n in in_module if n in stale},
        replay_views=False,
        reasons=reasons,
    )
    return stale | rest


def _has_helion_branch(
    module: GraphModule, node: Node, helion_modules: set[int]
) -> bool:
    if node.target is not torch.ops.higher_order.cond:
        return False
    for arg in node.args[1:3]:
        if isinstance(arg, Node) and arg.op == "get_attr":
            branch = module.get_submodule(cast(str, arg.target))
            if any(id(child) in helion_modules for child in branch.modules()):
                return True
    return False


def _cond_operand_pin_edge(operand: Node, cond: Node) -> tuple[Node, Node] | None:
    producer, consumer = operand, cond
    while producer.op == "call_function":
        fake = producer.meta.get("val")
        if not isinstance(fake, torch.Tensor) or fake.layout != torch.strided:
            return None
        view = producer
        if view.target is operator.getitem and isinstance(view.args[0], Node):
            view = view.args[0]
        is_view_op = getattr(view.target, "is_view", False)
        if is_view_op and view.args and isinstance(source := view.args[0], Node):
            base = source.meta.get("val")
            if (
                isinstance(base, torch.Tensor)
                and base.layout == torch.strided
                and StorageWeakRef(fake.untyped_storage())
                == StorageWeakRef(base.untyped_storage())
            ):
                producer, consumer = source, view
                continue

        offset = fake.storage_offset()
        if (
            fake._is_view()
            or is_view_op
            or fake.dim() == 0
            or producer.target is torch.ops.aten.as_strided.default
            or consumer.target is torch.ops.aten.as_strided.default
            or (consumer is not cond and (not isinstance(offset, int) or offset != 0))
        ):
            return None
        return producer, consumer
    return None


def _pin_cond_operands(graph: Graph, node: Node) -> bool:
    operands = node.args[3]
    if not isinstance(operands, (list, tuple)):
        return False
    pinned: set[tuple[Node, Node]] = set()
    for operand in operands:
        if not isinstance(operand, Node):
            continue
        edge = _cond_operand_pin_edge(operand, node)
        if edge is None or edge in pinned:
            continue
        producer, consumer = edge
        fake = producer.meta["val"]
        # Only a non-view source of as_strided gets an exact-stride constraint
        # in Inductor. Keep the original view chain downstream of the fence.
        with graph.inserting_before(consumer):
            shape, stride = tuple(fake.shape), fake.stride()
            if any(isinstance(s, torch.SymInt) for s in (*shape, *stride)):
                shape = tuple(graph.materialize_symints(shape))
                stride = tuple(graph.materialize_symints(stride))
            value = graph.call_function(
                torch.ops.aten.as_strided.default, (producer, shape, stride)
            )
        value.meta.update(producer.meta)
        consumer.replace_input_with(producer, value)
        pinned.add(edge)
    return bool(pinned)


def _refresh_program_fakes(
    root: GraphModule, modules: list[GraphModule]
) -> tuple[set[Node], dict[Node, str], set[int], set[ShapeEnv]]:
    """Refresh view fakes for the Helion calls in one program.

    Rejects Helion calls in control flow the cond walk does not reach
    (for example a `while_loop` or `scan` body) instead of specializing
    them on stale fakes.
    """
    helion_modules = [
        module
        for module in modules
        if any(
            node.op == "call_function" and str(node.target) in HELION_HOP_NAMES
            for node in module.graph.nodes
        )
    ]
    if not helion_modules:
        return set(), {}, set(), set()
    reasons: dict[Node, str] = {}
    replay_envs = _fake_shape_envs(n for module in modules for n in module.graph.nodes)
    with _check_fake_replay(replay_envs, "Initial fake layout replay"):
        stale, reached = _refresh_view_fakes(root, reasons=reasons)
    _reject_stale_helion_calls(helion_modules, reached, stale, reasons)
    return stale, reasons, {id(module) for module in helion_modules}, replay_envs


class LowerHelionPass:
    """Replace native Helion calls with launches of their selected config.

    Supported: Triton and CuTe kernels with one explicit config, strided
    tensor arguments (dynamic shapes on the Triton backend for kernels
    defined with static_shapes=False, except for written arguments and
    kernels that specialize a dynamic size with hl.specialize, ranges
    whose largest element offset or element count can exceed 2**31 - 1
    or whose generated address and mask arithmetic cannot be proven safe
    without index_dtype=torch.int64, and kernels that add unexported shape
    assumptions; CuTe kernels must be defined with static_shapes=True,
    except a static_shapes=False CuTe kernel whose one runtime size is a
    tensor dimension M >= 2, with one config per range of M named in the
    call's M_RANGES_META), multiple tensor outputs and functionalized input
    mutation.
    Any number of distinct launches may be lowered: each distinct CuTe
    launch is exported under its own prefix and linked from its own
    archive, and calls with the same config and argument layouts share
    one launch.
    Config selection stays offline; the pass neither tunes nor launches kernels
    (CuTe kernels are compiled for the export GPU), and inference needs neither
    Python nor Helion. CuTe kernels are rejected when ``target_platform`` is
    ``"windows"``: their shim and archive are Linux artifacts.
    """

    requires_exported_program = True

    def __init__(self, target_platform: str | None = None) -> None:
        self.target_platform = target_platform

    def __call__(self, exported_program: ExportedProgram) -> None:  # noqa: C901
        helion_cute.begin_program()
        root = exported_program.graph_module
        modules = [m for m in root.modules() if isinstance(m, GraphModule)]
        stale, reasons, helion_module_ids, replay_envs = _refresh_program_fakes(
            root, modules
        )
        if helion_module_ids:
            for module in modules:
                _reserve_node_names(module.graph)
        # A program an earlier pass run already lowered contains helion_cute
        # ops but no Helion calls; their archives still have to link.
        helion_cute.note_existing_launches(modules)
        if self.target_platform == "windows" and (
            helion_cute.current_program_launches()
        ):
            raise NotImplementedError(
                "Helion CuTe lowering is Linux-only; it cannot export a "
                "kernel for Windows"
            )
        signature = exported_program.graph_signature
        placeholders = {
            node.name: node for node in root.graph.nodes if node.op == "placeholder"
        }
        aligned_roots = {
            placeholders[spec.arg.name]
            for spec in signature.input_specs
            if spec.kind
            in (InputKind.USER_INPUT, InputKind.PARAMETER, InputKind.BUFFER)
            and spec.arg.name in placeholders
        }
        weakest = _weakest_aligned_arguments(
            [
                node
                for module in modules
                for node in module.graph.nodes
                if node.op == "call_function" and str(node.target) in HELION_HOP_NAMES
            ],
            lambda: _cute_operand_facts(root, aligned_roots, stale),
        )
        helion_conds = [
            (
                module,
                [
                    node
                    for node in module.graph.nodes
                    if _has_helion_branch(module, node, helion_module_ids)
                ],
            )
            for module in modules
        ]
        modified: dict[int, GraphModule] = {}
        branch_paths = _cond_branch_paths(root)
        for step, module, node in _lowering_schedule(modules, reasons):
            if step == "resolve":
                with _check_fake_replay(replay_envs, "Cond output layout replay"):
                    stale = _resolve_cond(module, node, stale, reasons)
                continue
            is_root = module is root
            try:
                _reject_if_stale(node, stale, reasons)
                guard_fakes = tuple(
                    arg.meta["val"]
                    for arg in _read_captured_call(node).tensor_args.values()
                    if isinstance(arg, Node) and "val" in arg.meta
                )
                shape_guards = _record_shape_guards(guard_fakes)
                traced, inputs = _trace_helion_call(
                    node,
                    self.target_platform,
                    weakest.get(node, frozenset()),
                    # A root-graph call runs at every size the program
                    # declares; one in a torch.cond branch at every declared
                    # size the predicates on its way let through, which only a
                    # predicate comparing the size with a constant narrows (the
                    # attention swap's length guard)
                    (
                        exported_program.range_constraints
                        if is_root
                        else _branch_ranges(
                            exported_program.range_constraints,
                            branch_paths.get(id(module), ()),
                        )
                    ),
                )
                _check_no_new_shape_guards(shape_guards)
            except Exception as error:
                kernel_name = "unknown"
                try:
                    kernel_name = _read_captured_call(node).kernel.name
                except Exception:
                    pass
                error.add_note(
                    f"while lowering Helion kernel {kernel_name!r} "
                    f"(node {node.name})"
                )
                raise
            replay_envs.update(_fake_shape_envs(traced.graph.nodes))
            with _check_fake_replay(replay_envs, "Downstream fake layout replay"):
                replacement = _splice_traced_graph(module.graph, node, traced, inputs)
                _reroute_hop_outputs(
                    module.graph,
                    node,
                    replacement,
                    signature if is_root else None,
                )
                # Nodes computed from the replacement were specialized
                # on the layout recorded for the call; refresh them
                # from the replacement before later calls trace.
                seeds = {
                    leaf
                    for leaf in pytree.tree_leaves(replacement)
                    if isinstance(leaf, Node)
                }
                new_stale, _ = _refresh_view_fakes(
                    module, seeds=seeds, replay_views=False, reasons=reasons
                )
                stale |= new_stale
            modified[id(module)] = module
        for module, conds in helion_conds:
            for node in conds:
                if _pin_cond_operands(module.graph, node):
                    modified[id(module)] = module
        for module in modified.values():
            module.graph.lint()
            module.recompile()
