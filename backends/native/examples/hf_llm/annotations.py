# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""llm names for an exported Hugging Face LLM, each defined by what transformers
records or returns and found in the program a package's method was lowered from,
by the modules its nodes ran in."""

import logging

import torch.nn as nn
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
from executorch.exir.native import NativeProgramManager
from torch.export import ExportedProgram

logger: logging.Logger = logging.getLogger(__name__)

LLM_VERSION = "0.1"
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
        dropped = [name for name, ref in names.items() if ref is None]
        if dropped:
            logger.warning("llm: %s has no unique %s", method.name, ", ".join(dropped))
        methods[method.name] = {
            name: ref for name, ref in names.items() if ref is not None
        }
    llm: dict[str, object] = {"version": LLM_VERSION, "methods": methods}
    if tied:
        llm["ties"] = {"output.weight": "token_embd.weight"}
    return {"llm": llm}
