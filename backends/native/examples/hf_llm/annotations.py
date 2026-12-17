# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""llm names for an exported Hugging Face LLM, each defined by what transformers
records or returns and found in the program a package's method was lowered from,
by the modules its nodes ran in."""

import copy
import logging
import math
import re
from collections.abc import Callable

import torch
import torch.nn as nn
from executorch.backends.native.preprocess import serialize_native_graph
from executorch.backends.native.serialization import deserialize_program
from executorch.backends.native.serialization.schema import (
    Graph,
    Method,
    Node,
    OpKind,
    OptionalTensorListArg,
    OutputKind,
    OutputValueKind,
    ScalarType,
    TensorArg,
    TensorListArg,
)
from executorch.exir.native import Call, NativeProgramManager, Sample
from torch.export import ExportedProgram
from torch.utils._python_dispatch import is_traceable_wrapper_subclass

logger: logging.Logger = logging.getLogger(__name__)

LLM_VERSION = "0.1"
_WEIGHTS = frozenset({"token_embd.weight", "output.weight"})
# Largest error, relative to the norm of transformers' value, a named value may
# have when the values named before it are transformers': lowered graphs fuse
# ops and requantize activations, so they rarely match bit for bit.
_CHECK_TOL = 0.01
# A weight's data key: the weight itself, or a tensor subclass's N-th inner
# tensor, which export stores as parametrizations.weight.originalN.
_WEIGHT_KEY = re.compile(r".+\.(?:weight|parametrizations\.weight\.original(\d+))")
_FLOATS = frozenset(
    {ScalarType.HALF, ScalarType.FLOAT, ScalarType.DOUBLE, ScalarType.BFLOAT16}
)


def _inputs(node: Node) -> list[str]:
    names = []
    for named in node.inputs or []:
        value = named.arg.value
        if isinstance(value, TensorArg):
            names.append(value.name)
        elif isinstance(value, (TensorListArg, OptionalTensorListArg)):
            names.extend(name for name in value.names if name)
    return names


def _outputs(node: Node) -> list[str]:
    names = []
    for output in node.outputs or []:
        if output.kind == OutputValueKind.TENSOR_LIST:
            names.extend(output.names or [])
        else:
            names.append(output.name)
    return names


def _rows_of(graph: Graph, width: int) -> set[str]:
    """Float [batch, rows, width] values, such as hidden states."""
    return {
        value.name
        for value in graph.tensor_values or []
        if value.meta.dtype in _FLOATS
        and len(value.meta.sizes) == 3
        and value.meta.sizes[-1].max == width
    }


def _decoder_layers(model: nn.Module) -> list[nn.Module]:
    """The modules transformers records hidden_states from, in layer order. As
    in transformers, the recorder is a class, an OutputRecorder of one or a
    list of these; a recorder naming no class matches nothing."""
    for module in model.modules():
        records = getattr(module, "_can_record_outputs", None) or {}
        spec = records.get("hidden_states")
        if spec is not None:
            specs = spec if isinstance(spec, (list, tuple)) else [spec]
            classes = tuple(
                target
                for target in (getattr(s, "target_class", s) for s in specs)
                if isinstance(target, type)
            )
            return [m for m in module.modules() if isinstance(m, classes)]
    return []


def module_stacks(program: ExportedProgram) -> dict[str, list[str]]:
    """The modules each call node of `program` ran in, by node name: their
    paths in the exported module, outermost first, from nn_module_stack; empty
    for a node that ran in the top-level module. A node missing here lost its
    nn_module_stack to a pass."""
    return {
        node.name: [path for path, _ in node.meta["nn_module_stack"].values() if path]
        for node in program.graph.nodes
        if node.op == "call_function" and "nn_module_stack" in node.meta
    }


def _module_output(
    graph: Graph, stacks: dict[str, list[str]], path: str | None
) -> str | None:
    """The value a module returns: computed inside it and used outside it.
    None when a call node that lost its module stack reads a value computed
    inside: it may belong to the module, whose output is then a later value."""
    inside = {node.name for node in graph.nodes if path in stacks.get(node.name, [])}
    users: dict[str, set[str]] = {}
    for node in graph.nodes:
        for name in _inputs(node):
            users.setdefault(name, set()).add(node.name)
    values = [
        value for node in graph.nodes if node.name in inside for value in _outputs(node)
    ]
    unattributed = set(unattributed_calls(graph, stacks))
    if any(users.get(value, set()) & unattributed for value in values):
        return None
    returned = [value for value in values if users.get(value, set()) - inside]
    return returned[0] if len(returned) == 1 else None


def _layer_inputs(
    graph: Graph, stacks: dict[str, list[str]], paths: list[str], hidden: set[str]
) -> dict[int, str]:
    """Each layer's input: the hidden state the layer reads that depends on no
    node of that layer or a later one. A lowering pass may drop a node's module
    stack, so dependency, not the stacks alone, decides, and a hidden state that
    a node without a stack computes or reads is never named: that node may be
    the layer's own."""
    index = {path: n for n, path in enumerate(paths)}
    unattributed = set(unattributed_calls(graph, stacks))
    uncertain = {
        name
        for node in graph.nodes
        if node.name in unattributed
        for name in [*_inputs(node), *_outputs(node)]
        if name in hidden
    }
    depth: dict[str, int] = {}
    found: dict[int, set[str]] = {}
    for node in graph.nodes:
        stack = stacks.get(node.name, [])
        layer = max((index[path] for path in stack if path in index), default=-1)
        inputs = _inputs(node)
        reached = max([layer, *(depth.get(name, -1) for name in inputs)])
        depth.update(dict.fromkeys(_outputs(node), reached))
        if layer < 0:
            continue
        for name in inputs:
            if depth.get(name, -1) < layer and name in hidden:
                found.setdefault(layer, set()).add(name)
    return {
        n: next(iter(names))
        for n, names in found.items()
        if len(names) == 1 and not names & uncertain
    }


def unattributed_calls(graph: Graph, stacks: dict[str, list[str]]) -> list[str]:
    """Call nodes with no recorded module stack: a lowering pass dropped their
    nn_module_stack, so matching nodes to modules has a hole there."""
    return [
        node.name
        for node in graph.nodes
        if node.op_kind == OpKind.CALL_FUNCTION and node.name not in stacks
    ]


def _logits(method: Method) -> str | None:
    """The method's one user output: the logits, whatever rows the loaded head
    has, which a vocabulary trimmed to its tokenizer can make fewer than the
    config's vocab_size."""
    outputs = [
        spec.name
        for spec in method.output_specs or []
        if spec.kind == OutputKind.USER_OUTPUT
    ]
    return outputs[0] if len(outputs) == 1 else None


def _weight_key(keys: set[str], method: str, path: str | None) -> str | None:
    for weight in ("weight", "parametrizations.weight.original0"):
        if f"{method}/{path}.{weight}" in keys:
            return f"{method}/{path}.{weight}"
    return None


def llm_annotations(
    wrapper: nn.Module, model: nn.Module, package: NativeProgramManager
) -> dict[str, dict[str, object]]:
    """The llm names of each method of `package`, exported from `wrapper`,
    which runs `model`.

    Names are found in the program each method was lowered from, matching
    nodes to modules by the nn_module_stack each node keeps; `model` only says
    which modules transformers defines them by. A name is left out, with a
    warning, unless the program determines it uniquely, and so is one that a
    node without a module stack could change.
    """
    paths = {id(module): name for name, module in wrapper.named_modules()}
    config = model.config.get_text_config(decoder=True)
    embed, head = model.get_input_embeddings(), model.get_output_embeddings()
    # Export keeps one copy of a tied weight, under either module's name.
    tied = head.weight is embed.weight
    layers = [paths[id(layer)] for layer in _decoder_layers(model)]
    if not layers:
        logger.warning("llm: transformers records no decoder layers; no blk.N.inp")
    methods: dict[str, dict[str, str]] = {}
    for method in package.program.methods:
        graph = method.graph
        stacks = module_stacks(package.lowered_program(method.name))
        unattributed = unattributed_calls(graph, stacks)
        if unattributed:
            logger.warning(
                "llm: %s: no module stack for %s", method.name, ", ".join(unattributed)
            )
        keys = {constant.data_key for constant in method.constants or []}
        embed_key = _weight_key(keys, method.name, paths.get(id(embed)))
        head_key = _weight_key(keys, method.name, paths.get(id(head)))
        if tied:
            embed_key, head_key = embed_key or head_key, head_key or embed_key
        hidden = _rows_of(graph, config.hidden_size)
        inputs = _layer_inputs(graph, stacks, layers, hidden)
        names = {
            "token_embd.weight": embed_key,
            "output.weight": head_key,
            "decoder.in": _module_output(graph, stacks, paths.get(id(embed))),
            **{f"blk.{n}.inp": inputs.get(n) for n in range(len(layers))},
            "result_output": _logits(method),
        }
        absent: tuple[str, ...] = ()
        if method.name == "token_embedding":
            names = {name: names[name] for name in _EMBEDDING_NAMES}
        elif method.name == "text_decoder":
            absent = _DECODER_ABSENT
        # An activation name is a value the method computes, never its input.
        computed = {
            value
            for node in graph.nodes
            if node.op_kind == OpKind.CALL_FUNCTION
            for value in _outputs(node)
        }
        names = {
            name: (
                None
                if name in absent
                or (ref is not None and name not in _WEIGHTS and ref not in computed)
                else ref
            )
            for name, ref in names.items()
        }
        dropped = [
            name for name, ref in names.items() if ref is None and name not in absent
        ]
        if dropped:
            logger.warning("llm: %s has no unique %s", method.name, ", ".join(dropped))
        methods[method.name] = {
            name: ref for name, ref in names.items() if ref is not None
        }
    llm: dict[str, object] = {"version": LLM_VERSION, "methods": methods}
    if tied:
        llm["ties"] = {"output.weight": "token_embd.weight"}
    return {"llm": llm}


# Methods a wrapper runs through its forward; others are its own methods.
_FORWARD_METHODS = ("forward", "prefill")
# The llm names the token_embedding method can have.
_EMBEDDING_NAMES = ("token_embd.weight",)
# The llm names text_decoder never has: it reads rows, not token ids.
_DECODER_ABSENT = ("token_embd.weight", "decoder.in", "blk.0.inp")


def _method(wrapper: nn.Module, method: str) -> Callable[..., torch.Tensor]:
    return wrapper if method in _FORWARD_METHODS else getattr(wrapper, method)


def eager_values(
    wrapper: nn.Module, model: nn.Module, calls: list[Call]
) -> dict[str, torch.Tensor]:
    """What transformers defines each llm activation name as on the last of
    `calls`, run in order from an empty cache: the embedding module's output,
    each decoder layer's input and the logits."""
    values: dict[str, torch.Tensor] = {}

    def record_output(module: nn.Module, args: object, out: torch.Tensor) -> None:
        values["decoder.in"] = out.clone()

    def record_input(name: str) -> Callable[..., None]:
        def record(module: nn.Module, args: tuple, kwargs: dict) -> None:
            values[name] = (args[0] if args else kwargs["hidden_states"]).clone()

        return record

    handles = [
        model.get_input_embeddings().register_forward_hook(record_output),
        *(
            layer.register_forward_pre_hook(
                record_input(f"blk.{n}.inp"), with_kwargs=True
            )
            for n, layer in enumerate(_decoder_layers(model))
        ),
    ]
    try:
        with torch.no_grad(), wrapper.cache_scope():
            wrapper.reset_cache()
            for call in calls:
                values.clear()
                values["result_output"] = _method(wrapper, call.method)(*call.inputs)
            wrapper.reset_cache()
    finally:
        for handle in handles:
            handle.remove()
    return values


def _method_modules(
    package: NativeProgramManager, methods: set[str]
) -> dict[str, nn.Module]:
    """Each of `methods`' lowered graphs as a module whose mutable state starts
    at zero and is shared by name across the methods, as the runtime holds it,
    so running them leaves the exported model's own state as it was."""
    state: dict[str, torch.Tensor] = {}
    modules: dict[str, nn.Module] = {}
    for method in methods:
        program = package.lowered_program(method)
        module = program.module()
        for name in program.graph_signature.buffers_to_mutate.values():
            owner, _, attr = name.rpartition(".")
            shared = state.setdefault(name, torch.zeros_like(module.get_buffer(name)))
            module.get_submodule(owner).register_buffer(attr, shared)
        modules[method] = module
    return modules


def graph_values(
    wrapper: nn.Module,
    package: NativeProgramManager,
    calls: list[Call],
    refs: set[str],
) -> dict[str, torch.Tensor]:
    """The values `refs` name in the lowered graph of the last of `calls`, run
    in order from an empty cache, each in its method's graph."""
    values: dict[str, torch.Tensor] = {}
    modules = _method_modules(package, {call.method for call in calls})

    class Recorder(torch.fx.Interpreter):
        def run_node(self, node: torch.fx.Node) -> object:
            out = super().run_node(node)
            if node.name in refs:
                values[node.name] = out
            return out

    with torch.no_grad(), wrapper.cache_scope():
        wrapper.reset_cache()
        for call in calls:
            values.clear()
            Recorder(modules[call.method]).run(*call.inputs)
        wrapper.reset_cache()
    return values


def _relative(value: torch.Tensor, reference: torch.Tensor) -> float:
    if value.shape != reference.shape:
        return float("inf")
    reference = reference.double()
    error = (value.double() - reference).norm() / reference.norm().clamp_min(1e-30)
    return error.item()


def _value_problems(
    names: dict[str, str], got: dict[str, torch.Tensor], want: dict[str, torch.Tensor]
) -> tuple[dict[str, str], dict[str, float]]:
    """What is wrong with each name's value, and each name's error relative to
    transformers' value. A value is wrong when its error is not finite or over
    _CHECK_TOL, or when it is closer to what transformers computes for another
    name, such as the next layer's input."""
    problems: dict[str, str] = {}
    errors: dict[str, float] = {}
    for name, ref in names.items():
        if ref not in got or name not in want:
            problems[name] = f"'{ref}' has no value to compare"
            continue
        error = errors[name] = _relative(got[ref], want[name])
        closer = sorted(
            other
            for other, value in want.items()
            if not torch.equal(value, want[name]) and _relative(got[ref], value) < error
        )
        if not math.isfinite(error) or error > _CHECK_TOL or closer:
            suffix = f", closer to {', '.join(closer)}" if closer else ""
            problems[name] = f"relative error {error:.1e}{suffix}"
    return problems, errors


def _producers(graph: Graph) -> dict[str, Node]:
    return {name: node for node in graph.nodes for name in _outputs(node)}


def _call(node: Node | None) -> tuple[object, ...] | None:
    if node is None:
        return None
    return (node.op_kind, node.target, node.inputs, node.outputs)


def _structure_problems(
    package: NativeProgramManager, method: Method, names: dict[str, str]
) -> list[str]:
    """Names whose node the lowered graph does not serialize to exactly, with
    the same op, ordered arguments and outputs, as a pass after lowering could
    leave under the same name. A copy of the lowered graph is serialized again
    the way preprocess serialized it."""
    lowered = package.lowered_program(method.name)
    blob, _ = serialize_native_graph(
        copy.deepcopy(lowered.graph_module),
        lowered.graph_signature,
        lowered.state_dict,
        lowered.constants,
        lowered.range_constraints,
    )
    again = _producers(deserialize_program(blob).methods[0].graph)
    saved = _producers(method.graph)
    return [
        name
        for name, ref in names.items()
        if ref not in saved or _call(saved[ref]) != _call(again.get(ref))
    ]


def _plain_tensors(tensor: torch.Tensor) -> list[torch.Tensor]:
    """The plain tensors export stores for `tensor`, in the order torch's
    subclass parametrization stores them as parametrizations.weight.originalN:
    the tensor itself, or a tensor subclass's inner tensors."""
    if not is_traceable_wrapper_subclass(tensor):
        return [tensor]
    plain: list[torch.Tensor] = []
    todo = [tensor]
    while todo:
        obj = todo.pop()
        names, _ = obj.__tensor_flatten__()
        for name in names:
            value = getattr(obj, name)
            (todo if is_traceable_wrapper_subclass(value) else plain).append(value)
    return plain


def _weight_problems(
    model: nn.Module,
    package: NativeProgramManager,
    method: Method,
    names: dict[str, str],
) -> dict[str, str]:
    """What is wrong with each weight name: `method` must bind its key, and
    the tensor its lowered program holds under the key must be the weight of
    the module transformers returns for the name, or the inner tensor of it
    the key's suffix names. Serialization may repack that tensor, as it packs
    int4 values two to a byte, so the package's bytes are not compared."""
    modules = {
        "token_embd.weight": model.get_input_embeddings(),
        "output.weight": model.get_output_embeddings(),
    }
    lowered = package.lowered_program(method.name)
    held = {**lowered.state_dict, **lowered.constants}
    bound = {constant.data_key for constant in method.constants or []}
    prefix = f"{method.name}/"
    problems: dict[str, str] = {}
    for name, module in modules.items():
        key = names.get(name)
        if key is None:
            continue
        match = _WEIGHT_KEY.fullmatch(key)
        found = None
        if key in bound and key.startswith(prefix) and match:
            found = held.get(key.removeprefix(prefix))
        plain = _plain_tensors(module.weight)
        index = int(match[1] or 0) if match else len(plain)
        if (
            found is None
            or index >= len(plain)
            or found.dtype != plain[index].dtype
            or found.shape != plain[index].shape
            or not torch.equal(found, plain[index])
        ):
            problems[name] = f"'{key}' is not the weight of {type(module).__name__}"
    return problems


def _calls_until(samples: list[Sample], method: str) -> list[Call] | None:
    """The calls of the first sample that calls `method`, through its first
    call of it."""
    for sample in samples:
        for n, call in enumerate(sample.calls):
            if call.method == method:
                return sample.calls[: n + 1]
    return None


def _method_problems(
    wrapper: nn.Module,
    model: nn.Module,
    package: NativeProgramManager,
    method: Method,
    names: dict[str, str],
    calls: list[Call],
    quantized_activations: bool,
) -> dict[str, str]:
    """What is wrong with each of `method`'s names, compared at the last of
    `calls`, after the calls before it."""
    problems: dict[str, str] = {}
    activations = {name: ref for name, ref in names.items() if name not in _WEIGHTS}
    if not quantized_activations:
        want = eager_values(wrapper, model, calls)
        got = graph_values(wrapper, package, calls, set(activations.values()))
        problems, errors = _value_problems(activations, got, want)
        worst = max(errors, key=errors.__getitem__, default=None)
        if worst is not None:
            logger.info(
                "llm: %s: %d names checked, largest relative error %.1e (%s)",
                method.name,
                len(errors),
                errors[worst],
                worst,
            )
    for name in _structure_problems(package, method, activations):
        problems.setdefault(name, "the saved node is not the lowered graph's")
    return {**problems, **_weight_problems(model, package, method, names)}


def annotation_problems(
    wrapper: nn.Module,
    model: nn.Module,
    package: NativeProgramManager,
    annotations: dict[str, dict[str, object]],
    samples: list[Sample],
    quantized_activations: bool = False,
) -> dict[str, dict[str, str]]:
    """What is wrong with each llm name of `annotations`, by method and name.

    Each method is checked at its first call in the samples, after the calls
    before it in that sample. Each named activation of its lowered graph must
    be finite, within _CHECK_TOL of what transformers computes for the name,
    and closer to it than to any other name's value, unless the export
    quantizes activations: their rounding differs from eager's and the
    difference grows with depth. Serializing that graph again must give the
    saved node exactly, and each weight must be the tensor of the module
    transformers returns for it. A method no sample calls has none of its
    names confirmed.
    """
    methods = annotations.get("llm", {}).get("methods", {})
    program = {method.name: method for method in package.program.methods}
    problems: dict[str, dict[str, str]] = {}
    for name, names in methods.items():
        calls = _calls_until(samples, name) if name in program else None
        if calls is None:
            problems[name] = dict.fromkeys(names, f"no sample calls {name}")
            continue
        found = _method_problems(
            wrapper,
            model,
            package,
            program[name],
            names,
            calls,
            quantized_activations,
        )
        if found:
            problems[name] = found
    return problems


def checked_annotations(
    wrapper: nn.Module,
    model: nn.Module,
    package: NativeProgramManager,
    annotations: dict[str, dict[str, object]],
    samples: list[Sample],
    quantized_activations: bool = False,
) -> dict[str, dict[str, object]]:
    """`annotations` without the llm names annotation_problems finds wrong,
    each logged with why it was left out. Names are optional, so a name the
    check does not confirm costs only the features that need it."""
    problems = annotation_problems(
        wrapper, model, package, annotations, samples, quantized_activations
    )
    if not problems:
        return annotations
    logger.error(
        "llm: left out after the check against transformers: %s",
        "; ".join(
            f"{method}: {name} ({why})"
            for method, found in problems.items()
            for name, why in found.items()
        ),
    )
    llm = annotations["llm"]
    methods = {}
    for method, names in llm["methods"].items():
        dropped = problems.get(method, {})
        kept = {name: ref for name, ref in names.items() if name not in dropped}
        if kept:
            methods[method] = kept
    rest = {ns: body for ns, body in annotations.items() if ns != "llm"}
    if not methods:
        return rest
    present = {name for names in methods.values() for name in names}
    checked: dict[str, object] = {"version": llm["version"], "methods": methods}
    ties = {
        name: target
        for name, target in llm.get("ties", {}).items()
        if name in present and target in present
    }
    if ties:
        checked["ties"] = ties
    return {**rest, "llm": checked}
