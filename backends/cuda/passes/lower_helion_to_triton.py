# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Lower native Helion kernel calls to ordinary Triton launches for AOTI.

AOTInductor cannot compile Helion's higher-order ops into a standalone C++
wrapper, but it can compile Triton kernels wrapped by ``wrap_triton``. This pass
renders each Helion call with its single, explicitly selected config, traces the
generated host code with fake tensors and splices the resulting Triton launch
into the exported program. Helion is imported only when a Helion call is found.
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
import warnings
from collections.abc import Callable, Mapping
from types import ModuleType
from typing import Any, cast, NamedTuple

import torch
from torch._guards import detect_fake_mode
from torch._inductor.codecache import PyCodeCache
from torch._library.triton import set_wrap_triton_enabled
from torch.export import ExportedProgram
from torch.export.graph_signature import ExportGraphSignature
from torch.fx import Graph, GraphModule, Node
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.node import map_arg
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils import _pytree as pytree
from triton.runtime.jit import JITFunction

# Launch options AOTI reproduces; anything else would be silently dropped.
# wrap_triton records launch kwargs by name on the captured kernel call, and
# Inductor materializes them as backend options for the AOTI compilation.
_SUPPORTED_LAUNCH_OPTIONS = ("num_warps", "num_stages", "maxnreg", "enable_fp_fusion")

# Helion has no public API for a call that torch.export captured: the HOPs, their
# side table and their output spec belong to Helion's private torch.compile
# integration, and so does the launcher parameter of a standalone entrypoint. The
# pass reads that contract only through this section and otherwise uses Helion's
# public API (Kernel.bind, BoundKernel.to_code). The one other private trait the
# pass relies on is the functional HOP's (outputs, {name: clone}) return layout,
# which _make_hop_replacement mirrors and _reroute_hop_outputs indexes into.
_HELION_HOP_NAMES = (
    "helion_kernel_wrapper_mutation",
    "helion_kernel_wrapper_functional",
)
_LAUNCHER_PARAMETER = "_launcher"
_HELION_RUNTIME_PREFIX = "helion."
_HELION_REQUIREMENT = "Helion 1.5.2 or newer"
_MIN_HELION_VERSION = (1, 5, 2)
_TESTED_HELION_VERSION = (1, 5, 2)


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
    parsed = []
    for part in version.split(".")[:3]:
        digits = ""
        for character in part:
            if not character.isdigit():
                break
            digits += character
        if not digits:
            raise RuntimeError(
                f"Lowering Helion calls needs {_HELION_REQUIREMENT}; "
                f"found Helion {version}"
            )
        parsed.append(int(digits))
    if tuple(parsed) < _MIN_HELION_VERSION or (
        tuple(parsed) == _MIN_HELION_VERSION
        and any(mark in version for mark in ("rc", "dev", ".a", ".b"))
    ):
        raise RuntimeError(
            f"Lowering Helion calls needs {_HELION_REQUIREMENT}; "
            f"found Helion {version}"
        )
    if tuple(parsed) > _TESTED_HELION_VERSION:
        warnings.warn(
            f"Helion {version} is newer than the newest tested version "
            f"({'.'.join(map(str, _TESTED_HELION_VERSION))}); the pass "
            "reads Helion's private capture state, whose meaning may "
            "have changed",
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
    # missing entry means "none". The traced replacement is checked for
    # writes to its inputs and for outputs aliasing them, with one exception:
    # an output that aliases a mutated input aliases the clone the trace
    # launches on, which neither post-trace check sees, so only
    # direct_aliases rejects that case.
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
    if kernel.settings.backend != "triton":
        raise NotImplementedError(
            "Helion lowering supports only the Triton backend; this kernel uses "
            f"{kernel.settings.backend!r}"
        )
    if not kernel.settings.static_shapes:
        raise NotImplementedError("Helion lowering requires static_shapes=True")
    if len(kernel.configs) != 1:
        raise ValueError(
            "Select one Helion config offline with @helion.kernel(config=...) before CUDA lowering"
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
    _check_static_arguments(call)
    return call


def _check_static_arguments(call: _HelionCall) -> None:
    for name, value in zip(call.argument_names, call.fake_arguments):
        if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
            raise NotImplementedError("Helion lowering requires strided tensor inputs")
        if any(not isinstance(size, int) for size in (*value.shape, *value.stride())):
            raise NotImplementedError(
                "Helion lowering does not yet preserve dynamic specialization guards"
            )
        if name in call.captured.tensors_to_clone and not value.is_contiguous():
            raise NotImplementedError(
                "Helion Triton lowering does not support writes to "
                "non-contiguous tensors"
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
    kernel = call.captured.kernel
    config = kernel.configs[0]
    if config.get("host_tensor_descriptors", False):
        raise NotImplementedError(
            "Helion lowering does not support host tensor descriptors"
        )
    bound = kernel.bind(call.fake_arguments)
    _check_capture_semantics(bound, call.captured)
    # The default output keeps Helion's runtime imports; with
    # allow_helion_deps=False Helion drops the import of its in-kernel helpers
    # without inlining them. AOTInductor compiles the kernels, so inference
    # still needs no Helion.
    source = bound.to_code(config)
    _check_single_launch_site(source, kernel.name)
    return getattr(PyCodeCache.load(_bind_helion_jit_helpers(source)), kernel.name)


def _make_hop_replacement(
    call: _HelionCall, entrypoint: Callable[..., Any]
) -> Callable[..., Any]:
    """Call the Triton entrypoint and return outputs shaped like the Helion HOP's."""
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
        # composed through the view.
        if name not in placeholders or tensor.storage_offset() != 0:
            flat = tensor.reshape(-1)
            index = torch.arange(flat.numel(), device=flat.device)
            return flat.index_select(0, index).reshape(tensor.shape)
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
        outputs = entrypoint(
            *launch_args, **{_LAUNCHER_PARAMETER: _launch_through_wrap_triton}
        )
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


def _trace_helion_call_as_triton(node: Node) -> tuple[GraphModule, tuple[Node, ...]]:
    captured = _read_captured_call(node)
    call = _parse_helion_call(captured)
    run = _make_hop_replacement(call, _render_triton_entrypoint(call))
    with set_wrap_triton_enabled(True):
        traced = make_fx(torch.func.functionalize(run), tracing_mode="fake")(
            *call.fake_arguments
        )
    if not any("triton_kernel_wrapper" in str(n.target) for n in traced.graph.nodes):
        raise RuntimeError("Helion lowering lost the Triton launch during capture")
    _check_no_placeholder_mutation(traced, captured.kernel.name)
    _check_outputs_do_not_alias_inputs(traced)
    return traced, call.argument_nodes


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
    if tuple(expected.shape) != tuple(actual.shape) or expected.dtype != actual.dtype:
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
        if str(node.target) in _HELION_HOP_NAMES:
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
            and tuple(v.shape) == tuple(c.shape)
            and v.dtype == c.dtype
            for v, c in zip(values, currents)
        )
        return matches and any(
            v.stride() != c.stride() or v.storage_offset() != c.storage_offset()
            for v, c in zip(values, currents)
        )
    except Exception:
        # Replaying a data-dependent op mints a fresh unbacked size,
        # and comparing it against the recorded one would guard on
        # data. Such an output has no fixed layout to refresh.
        return False


def _refresh_cond_branches(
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
            n.op == "call_function" and str(n.target) in _HELION_HOP_NAMES
            for n in branch_module.graph.nodes
        ):
            # The branch output's real layout is only known once the
            # branch call is lowered, which happens after parent-graph
            # calls; a parent call reading this cond's output cannot be
            # specialized yet.
            stale.add(node)
            reasons[node] = "cond"
        output = branch_module.graph.output_node().args[0]
        if any(
            isinstance(leaf, Node) and leaf in branch_stale
            for leaf in pytree.tree_leaves(output)
        ):
            stale.add(node)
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
                tuple(a.shape) != tuple(b.shape)
                or a.stride() != b.stride()
                or a.dtype != b.dtype
            )
            for a, b in zip(first, second)
        )
        # Keep the cond fake in this graph's mode: branch output fakes
        # belong to the branch graphs.
        converted = _in_recorded_mode(node.meta["val"], outputs[0])
    except Exception:
        stale.add(node)
        return True, reached
    if disagree:
        stale.add(node)
        return True, reached
    current = node.meta["val"]
    currents = current if isinstance(current, (list, tuple)) else [current]
    converted_values = (
        converted if isinstance(converted, (list, tuple)) else [converted]
    )
    changed = any(
        isinstance(v, torch.Tensor)
        and isinstance(c, torch.Tensor)
        and (v.stride() != c.stride() or v.storage_offset() != c.storage_offset())
        for v, c in zip(converted_values, currents)
    )
    node.meta["val"] = converted
    return changed, reached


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
    node: Node, stale: set[Node], reasons: dict[Node, str] | None = None
) -> None:
    leaves = [
        leaf
        for leaf in pytree.tree_leaves((node.args, node.kwargs))
        if isinstance(leaf, Node) and leaf in stale
    ]
    if not leaves:
        return
    if reasons is not None and any(reasons.get(leaf) == "cond" for leaf in leaves):
        raise NotImplementedError(
            "Helion lowering does not support a Helion call on the "
            "output of a torch.cond whose branches call Helion: the "
            "branch calls are lowered after parent-graph calls, so "
            "the output layout is not known when the parent call is "
            "specialized"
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
            if node.op == "call_function" and str(node.target) in _HELION_HOP_NAMES:
                _reject_if_stale(node, stale, reasons)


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


class LowerHelionToTritonPass:
    """Replace native Helion calls with the Triton launches of their selected config.

    Supported: one explicit config per kernel, static strided tensor arguments,
    multiple tensor outputs and functionalized input mutation. Config selection
    stays offline; the pass neither tunes nor launches kernels, and inference
    needs neither Python nor Helion.
    """

    requires_exported_program = True

    def __call__(self, exported_program: ExportedProgram) -> None:
        root = exported_program.graph_module
        modules = [m for m in root.modules() if isinstance(m, GraphModule)]
        helion_modules = [
            module
            for module in modules
            if any(
                node.op == "call_function" and str(node.target) in _HELION_HOP_NAMES
                for node in module.graph.nodes
            )
        ]
        stale: set[Node] = set()
        reasons: dict[Node, str] = {}
        if helion_modules:
            stale, reached = _refresh_view_fakes(root, reasons=reasons)
            _reject_stale_helion_calls(helion_modules, reached, stale, reasons)
        helion_module_ids = {id(module) for module in helion_modules}
        for module in modules:
            signature = exported_program.graph_signature if module is root else None
            conds = [
                node
                for node in module.graph.nodes
                if _has_helion_branch(module, node, helion_module_ids)
            ]
            modified = False
            for node in list(module.graph.nodes):
                if (
                    node.op != "call_function"
                    or str(node.target) not in _HELION_HOP_NAMES
                ):
                    continue
                try:
                    _reject_if_stale(node, stale, reasons)
                    traced, inputs = _trace_helion_call_as_triton(node)
                    replacement = _splice_traced_graph(
                        module.graph, node, traced, inputs
                    )
                    _reroute_hop_outputs(module.graph, node, replacement, signature)
                    # Nodes computed from the replacement were specialized
                    # on the layout recorded for the call; refresh them
                    # from the replacement before later calls trace.
                    seeds = {
                        leaf
                        for leaf in pytree.tree_leaves(replacement)
                        if isinstance(leaf, Node)
                    }
                    new_stale, _ = _refresh_view_fakes(
                        module, seeds=seeds, replay_views=False
                    )
                    stale |= new_stale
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
                modified = True
            for node in conds:
                modified |= _pin_cond_operands(module.graph, node)
            if modified:
                module.graph.lint()
                module.recompile()
