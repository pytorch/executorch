# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
import operator
import traceback
from abc import ABC, abstractmethod
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import (
    Any,
    Callable,
    Dict,
    List,
    MutableMapping,
    Optional,
    Protocol,
    runtime_checkable,
    Set,
    Tuple,
    TypeVar,
    Union,
)

import torch
from executorch.exir import memory
from executorch.exir.delegate import executorch_call_delegate, is_lowered_module
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.dialects.edge._ops import EdgeOpOverload
from executorch.exir.error import ExportError, ExportErrorType
from torch import fx
from torch._dispatch.python import enable_python_dispatcher
from torch._guards import detect_fake_mode
from torch._subclasses import FakeTensorMode, UnsupportedFakeTensorException
from torch._subclasses.fake_tensor import FakeTensor, maybe_get_fake_constant

try:
    from torch._subclasses.fake_tensor import (  # type: ignore[attr-defined]
        get_fake_mode,
    )
except ImportError:  # TODO: delete once executorch requires torch 2.17
    from torch._subclasses.fake_tensor import maybe_get_fake_mode

    def get_fake_mode(t: object) -> FakeTensorMode:
        mode = maybe_get_fake_mode(t)
        if mode is None:
            raise AttributeError(f"{type(t).__name__} is not a fake tensor")
        return mode


from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode
from torch.export import ExportedProgram
from torch.export.graph_signature import ConstantArgument
from torch.fx import traceback as fx_traceback
from torch.fx.experimental.proxy_tensor import PythonKeyTracer
from torch.fx.experimental.symbolic_shapes import compute_unbacked_bindings
from torch.fx.graph import CodeGen
from torch.fx.passes.infra.pass_base import PassBase, PassResult
from torch.fx.passes.shape_prop import _extract_tensor_metadata, TensorMetadata
from torch.utils import _pytree as pytree
from torch.utils._pytree import PyTree

Fn = Callable[..., Any]  # pyre-ignore
Argument = Any  # pyre-ignore
Value = Any  # pyre-ignore
NodeMetadataValue = Any  # pyre-ignore
K = TypeVar("K")
PassType = Callable[[torch.fx.GraphModule], Optional[PassResult]]


_TORCH_SYM_OPS: Set[Any] = {  # pyre-ignore
    torch.sym_int,
    torch.sym_float,
    torch.sym_ite,
    torch.sym_max,
    torch.sym_min,
    torch.sym_not,
    torch.sym_sqrt,
}


PROTECTED_KEYS: Set[str] = {
    "val",
    "stack_trace",
    "nn_module_stack",
    "debug_handle",
    "tensor_meta",
}


def _unstack_pytree(xs) -> List[PyTree]:  # pyre-ignore
    flat_xs, inspec = pytree.tree_flatten(xs)
    if not all(isinstance(xs, torch.Tensor) for xs in flat_xs):
        raise RuntimeError(f"Leaves of xs must be Tensor {flat_xs}")

    if not all(xs.shape[0] == flat_xs[0].shape[0] for xs in flat_xs):
        raise RuntimeError(
            f"Leaves of xs must have same leading dimension size {[xs.shape for xs in flat_xs]}"
        )

    ctx = (
        FunctionalTensorMode
        if any(isinstance(x, FunctionalTensor) for x in flat_xs)
        else nullcontext
    )
    with ctx():
        a = zip(*flat_xs)

    pytrees = []
    for tuple in a:
        pytrees.append(pytree.tree_unflatten(tuple, inspec))
    return pytrees


@dataclass(frozen=True)
class _SymbolicTensorSnapshot:
    shape: Tuple[Optional[str], ...]


def _symbolic_scalar_snapshot(
    value: Argument,
) -> Optional[Tuple[str, str]]:
    if isinstance(value, torch.SymInt):
        return ("SymInt", str(value))
    if isinstance(value, torch.SymFloat):
        return ("SymFloat", str(value))
    if isinstance(value, torch.SymBool):
        return ("SymBool", str(value))
    return None


def _leaf_symbolic_snapshot(value: Argument) -> Any:
    scalar_snapshot = _symbolic_scalar_snapshot(value)
    if scalar_snapshot is not None:
        return scalar_snapshot

    if isinstance(value, FakeTensor):
        if maybe_get_fake_constant(value) is not None:
            return None
        dims = []
        has_symbolic_dim = False
        for dim in value.shape:
            dim_snapshot = _symbolic_scalar_snapshot(dim)
            if dim_snapshot is None:
                dims.append(None)
            else:
                has_symbolic_dim = True
                dims.append(dim_snapshot[1])
        if has_symbolic_dim:
            return _SymbolicTensorSnapshot(tuple(dims))

    return None


def _extract_symbolic_snapshot(value: Argument) -> Any:
    snapshot = pytree.tree_map(_leaf_symbolic_snapshot, value)
    leaves = pytree.tree_leaves(snapshot)
    if any(leaf is not None for leaf in leaves):
        return snapshot
    return None


class NodeMetadata:
    def __init__(self, data: Dict[str, Any]) -> None:
        self.data: Dict[str, Any] = data.copy()

    def __getitem__(self, key: str) -> NodeMetadataValue:
        return self.data[key]

    def __setitem__(self, key: str, value: NodeMetadataValue) -> NodeMetadataValue:
        if key in PROTECTED_KEYS:
            raise RuntimeError(f"Could not override node key: {key}")
        self.data[key] = value

    def __contains__(self, key: str) -> bool:
        return key in self.data

    def copy(self) -> "NodeMetadata":
        return NodeMetadata(self.data.copy())


class ProxyValue:
    # pyre-ignore
    def __init__(self, data, proxy: Union[torch.fx.Proxy, torch.fx.Node]):
        # pyre-ignore
        self.data = data
        self.proxy_or_node = proxy

    @property
    def node(self) -> torch.fx.Node:
        if isinstance(self.proxy_or_node, torch.fx.Node):
            return self.proxy_or_node
        assert isinstance(self.proxy_or_node, torch.fx.Proxy)
        return self.proxy_or_node.node

    @property
    def proxy(self) -> torch.fx.Proxy:
        if not isinstance(self.proxy_or_node, torch.fx.Proxy):
            raise RuntimeError(
                f"ProxyValue doesn't have attached Proxy object. Node: {self.proxy_or_node.format_node()}"
            )
        return self.proxy_or_node

    def to_tensor(self) -> torch.Tensor:
        assert isinstance(self.data, torch.Tensor)
        return self.data

    def is_tensor(self) -> bool:
        return isinstance(self.data, torch.Tensor)

    # pyre-ignore
    def __iter__(self):
        yield from self.data

    def __bool__(self) -> bool:
        if isinstance(self.data, (torch.SymInt, torch.SymFloat, torch.SymBool)):
            raise ExportPassBaseError(
                "ProxyValue with symbolic data cannot be used in boolean context."
            )
        return bool(self.data)

    def __int__(self):
        if isinstance(self.data, torch.SymInt):
            raise ExportPassBaseError(
                "ProxyValue with SymInt data cannot be converted to int."
            )
        return int(self.data)

    def __float__(self):
        if isinstance(self.data, torch.SymFloat):
            raise ExportPassBaseError(
                "ProxyValue with SymFloat data cannot be converted to float."
            )
        return float(self.data)

    def __index__(self):
        if isinstance(self.data, torch.SymInt):
            raise ExportPassBaseError(
                "ProxyValue with SymInt data cannot be used in index context."
            )
        return self.__int__()


class ExportPassBaseError(RuntimeError):
    pass


@dataclass(frozen=True)
class ExportedProgramPassResult:
    exported_program: ExportedProgram
    modified: bool


def _sync_output_specs(exported_program: ExportedProgram) -> bool:
    """Realign ``output_specs`` with the graph's output node.

    A pass that replaces an output node leaves the signature naming the old one,
    which later stages then disagree with. Rewriting the spec to match is always
    safe; changing an output between a node and a literal is not, so that raises
    rather than guessing.

    Returns whether any spec changed.
    """
    output_node = exported_program.graph_module.graph.output_node()
    outputs = output_node.args[0]
    assert isinstance(outputs, (tuple, list))

    output_specs = exported_program.graph_signature.output_specs
    if len(outputs) != len(output_specs):
        raise ExportPassBaseError(
            f"Graph has {len(outputs)} outputs, but its signature has "
            f"{len(output_specs)} output specs"
        )

    modified = False
    for output, output_spec in zip(outputs, output_specs):
        if isinstance(output_spec.arg, ConstantArgument):
            if isinstance(output, torch.fx.Node):
                raise ExportPassBaseError(
                    f"Output {output.name} replaced a literal output; changing output "
                    "representation is not supported"
                )
            if output_spec.arg.value != output:
                output_spec.arg = replace(output_spec.arg, value=output)
                modified = True
            continue
        if not isinstance(output, torch.fx.Node):
            raise ExportPassBaseError(
                f"Output {output_spec.arg.name} became a literal; changing output "
                "representation is not supported"
            )
        if output_spec.arg.name != output.name:
            output_spec.arg = replace(output_spec.arg, name=output.name)
            modified = True
    return modified


def _rename_output_specs(exported_program: ExportedProgram, old: str, new: str) -> None:
    """Rename ``old`` to ``new`` in ``output_specs`` only.

    ``ExportGraphSignature.get_replace_hook`` renames input specs alongside the
    output ones, so replacing a placeholder that is also returned renames its
    input spec out from under callers that still look it up by its old name
    (``delete_constant_placeholder``, for one).
    """
    for output_spec in exported_program.graph_signature.output_specs:
        if isinstance(output_spec.arg, ConstantArgument):
            continue
        if output_spec.arg.name == old:
            output_spec.arg = replace(output_spec.arg, name=new)


class ExportedProgramPassBase(ABC):
    """
    Base interface for implementing passes that operate on ExportedProgram.
    """

    def __call__(self, exported_program: ExportedProgram) -> ExportedProgramPassResult:
        """
        Runs the precondition check, the pass itself, and the postcondition check.

        Prefer the node replacement APIs (``replace_all_uses_with``,
        ``replace_input_with``) in ``call``: a replace hook keeps the signature
        valid as the graph changes. Output specs are realigned with the graph
        afterwards regardless, so ``ensures`` sees a self-consistent program.
        """

        self.requires(exported_program)
        graph_module = exported_program.graph_module
        graph = graph_module.graph
        hook_modified = False

        def tracking_hook(old: torch.fx.Node, new: str, user: torch.fx.Node) -> None:
            # Bound to the graph the hook was installed on: GraphModule.__deepcopy__
            # carries _replace_hooks over to the copy, and rewriting the copy must
            # not touch this program. The signature is read now rather than
            # captured because a pass can swap _graph_signature for a fresh object
            # while it runs.
            if user.graph is not graph or user.op != "output" or old.name == new:
                return
            nonlocal hook_modified
            hook_modified = True
            _rename_output_specs(exported_program, old.name, new)

        with graph_module._set_replace_hook(tracking_hook):
            res = self.call(exported_program)
        result_graph_module = res.exported_program.graph_module
        if tracking_hook in result_graph_module._replace_hooks:
            result_graph_module._unregister_replace_node_hook(tracking_hook)
        signature_modified = _sync_output_specs(res.exported_program)
        self.ensures(res.exported_program)
        return ExportedProgramPassResult(
            res.exported_program,
            res.modified or hook_modified or signature_modified,
        )

    @abstractmethod
    def call(self, exported_program: ExportedProgram) -> ExportedProgramPassResult:
        """
        The pass that is run through the given exported program. To implement a
        pass, it is required to implement this function.

        Args:
            exported_program: The exported program we will run a pass on
        """

    def requires(self, exported_program: ExportedProgram) -> None:  # noqa: B027
        """
        This function will be called before the pass is run and will check that
        the given exported program contains the preconditions needed to run the
        pass. It is not required to implement this function.

        Args:
            exported_program: The exported program we will run checks on
        """

    def ensures(self, exported_program: ExportedProgram) -> None:  # noqa: B027
        """
        This function will be called after the pass is run and will check that
        the given exported program contains the postconditions needed to run the
        pass. It is not required to implement this function.

        Args:
            exported_program: The exported program we will run checks on
        """


class _ExportPassBase(PassBase):
    """
    Interpreter-based pass class to help users maintain the IR spec while writing
    transformations.
    """

    @staticmethod
    def _create_dummy_node_metadata() -> NodeMetadata:
        return NodeMetadata({"stack_trace": "".join(traceback.format_stack(limit=1))})

    class ExportTracer(PythonKeyTracer):
        def __init__(self, callback: "_ExportPassBase", codegen: CodeGen) -> None:
            super().__init__()
            self.callback = callback
            self.root = torch.nn.Module()
            self.graph = torch.fx.Graph()
            self.graph.set_codegen(codegen)
            self.tensor_attrs: Dict[str, torch.Tensor] = {}  # type: ignore[assignment]
            self.fake_tensor_mode: Optional[FakeTensorMode] = None
            self.submodules: Dict[torch.nn.Module, str] = {}

        def trace(self) -> None:  # pyre-fixme[14,15]
            raise ExportPassBaseError("ExportTracer doesn't support trace().")

        def create_arg(self, a: Argument) -> torch.fx.Node:
            if isinstance(a, torch.nn.Module):
                if a not in self.submodules:
                    name_submodule = f"submodule_{len(self.submodules)}"
                    self.root.add_module(name_submodule, a)
                    self.submodules[a] = name_submodule
            elif isinstance(a, FakeTensor):
                constant = maybe_get_fake_constant(a)
                if constant is None:
                    raise ExportPassBaseError(f"Cannot add {a} to graph.")
                a = constant
            elif isinstance(a, torch.SymInt):
                if a.node.constant is not None:
                    return a.node.constant
                else:
                    return a
            node = super().create_arg(a)
            if (
                isinstance(a, torch.Tensor)
                and isinstance(node, torch.fx.Node)
                and node.op == "get_attr"
            ):
                self.set_metadata(node, a)
                self.callback.on_attr(ProxyValue(a, node))
            return node

        def set_metadata(  # noqa: C901
            self,
            node: torch.fx.Node,
            value: Argument,
        ) -> None:
            # propagate the fake tensor or sym nodes
            def make_val(
                x: Argument,
            ) -> Union[
                FakeTensor,
                torch.SymInt,
                torch.SymFloat,
                torch.SymBool,
                int,
                float,
                bool,
                str,
                None,
            ]:
                if isinstance(x, FakeTensor):
                    return x
                elif isinstance(x, torch.Tensor):
                    if x.is_quantized:
                        # TODO (tmanlaibaatar) properly support Quantized FakeTensor
                        x = torch.dequantize(x)

                    try:
                        assert self.fake_tensor_mode is not None
                        # A real tensor here is constant data, so its sizes
                        # are known and must not become new symbols.
                        fake_tensor = self.fake_tensor_mode.from_tensor(
                            x, static_shapes=True
                        )
                    except UnsupportedFakeTensorException:
                        # TODO: This is just a workaround to get over the
                        # x.as_subclass error
                        print(
                            "Fakeifying a Tensor subclass is not supported \
                            right now. Instead a TensorMetadata is used."
                        )
                        fake_tensor = None
                    return fake_tensor
                elif isinstance(
                    x,
                    (
                        torch.SymInt,
                        torch.SymFloat,
                        torch.SymBool,
                        int,
                        float,
                        bool,
                        str,
                    ),
                ):
                    return x
                else:
                    return None

            node.meta["val"] = pytree.tree_map(make_val, value)

            # Set the tensor_metadata for values that do not have a corresponding FakeTensor
            def make_tensor_meta(x: Argument) -> Optional[TensorMetadata]:
                if not isinstance(x, FakeTensor) and isinstance(x, torch.Tensor):
                    if x.is_quantized:
                        # TODO (tmanlaibaatar) properly support Quantized FakeTensor
                        x = torch.dequantize(x)

                    try:
                        assert self.fake_tensor_mode is not None
                        _ = self.fake_tensor_mode.from_tensor(x)
                        tensor_meta = None
                    except UnsupportedFakeTensorException:
                        # TODO: This is just a workaround to get over the
                        # x.as_subclass error
                        tensor_meta = _extract_tensor_metadata(x)
                    return tensor_meta
                else:
                    return None

            node.meta["tensor_meta"] = pytree.tree_map(make_tensor_meta, value)

    class ExportInterpreter(fx.Interpreter):
        def __init__(self, callback: "_ExportPassBase", gm: fx.GraphModule) -> None:
            super().__init__(gm)
            self.callback = callback
            self.node: torch.fx.Node = next(iter(gm.graph.nodes))

        def placeholder(  # pyre-fixme[14]
            self,
            target: str,
            args: Tuple[Argument, ...],
            kwargs: Dict[str, Argument],
        ) -> ProxyValue:
            arg = super().placeholder(target, args, kwargs)
            return self.callback.placeholder(target, arg, NodeMetadata(self.node.meta))

        def output(
            self,
            target: torch.fx.node.Target,
            args: Tuple[Argument, ...],
            kwargs: Dict[str, Argument],
        ) -> ProxyValue:
            return self.callback.output(args[0], NodeMetadata(self.node.meta)).data

        def call_function(
            self,
            target: torch.fx.node.Target,
            args: Tuple[Argument, ...],
            kwargs: Dict[str, Argument],
        ) -> ProxyValue:
            meta = NodeMetadata(self.node.meta)

            if target == operator.getitem:
                value, key = args
                return self.callback.call_getitem(value, key, meta)
            elif getattr(target, "__module__", None) in {
                "_operator",
                "builtins",
                "math",
            }:
                assert callable(target)
                return self.callback.call_sym(target, args, meta)
            elif target in _TORCH_SYM_OPS:
                assert callable(target)
                return self.callback.call_sym(target, args, meta)
            elif isinstance(
                target, (torch._ops.OpOverload, torch._ops.OpOverloadPacket)
            ):
                return self.callback.call_operator(
                    target,
                    args,
                    kwargs,
                    meta,
                )
            elif target == torch.ops.higher_order.cond:
                pred, true_fn, false_fn, inputs = args
                return self.callback.call_cond(pred, true_fn, false_fn, inputs, meta)
            elif target == torch.ops.higher_order.while_loop:
                cond, body, carried_inputs, additional_inputs = args
                return self.callback.call_while(
                    cond, body, carried_inputs, additional_inputs, meta
                )
            elif target == torch.ops.higher_order.map_impl:
                f, mapped_args, operands = args  # type: ignore[assignment]
                return self.callback.call_map(f, mapped_args, operands, meta)
            elif target == torch.ops.higher_order.scan:
                combine_fn, init, xs, additional_inputs = args  # type: ignore[assignment]
                return self.callback.call_scan(
                    combine_fn, init, xs, additional_inputs, meta
                )
            # For other unregistered HigherOrderOps, just interpret them blindly
            elif isinstance(target, torch._ops.HigherOrderOperator):
                return self.callback._fx(
                    "call_function",
                    target,
                    args,
                    kwargs,
                    meta,
                )
            else:
                raise ExportPassBaseError(f"Unsupported target type: {target}")

        def get_attr(  # pyre-fixme[14]
            self, target: str, args: Tuple[Argument, ...], kwargs: Dict[str, Argument]
        ) -> Argument:
            return super().get_attr(target, args, kwargs)

        def call_module(
            self,
            target: torch.fx.node.Target,
            args: Tuple[Argument, ...],
            kwargs: Dict[str, Argument],
        ) -> None:
            raise ExportPassBaseError("call_module is not supported.")

        def call_method(  # pyre-fixme[14]
            self, target: str, args: Tuple[Argument, ...], kwargs: Dict[str, Argument]
        ) -> None:
            raise ExportPassBaseError("call_method is not supported.")

        def run_node(self, n: torch.fx.Node) -> Argument:
            self.node = n
            self.callback.node_debug_str = n.format_node()
            return super().run_node(n)

    def __init__(self) -> None:
        self.interpreter = torch.fx.Interpreter(
            torch.fx.GraphModule(torch.nn.Module(), torch.fx.Graph())
        )
        self.tracer = self.ExportTracer(self, CodeGen())  # pyre-ignore
        self.fake_tensor_mode: Optional[FakeTensorMode] = None
        self._initialized = True
        self.node_debug_str: Optional[str] = None

    def should_preserve_symbolic_input_metadata(self) -> bool:
        """Returns whether replay should validate symbolic input preservation.

        Override to ``False`` for passes that intentionally change symbolic
        input metadata during replay.
        """
        return True

    def _capture_symbolic_input_snapshots(
        self, graph_module: fx.GraphModule
    ) -> List[Any]:
        return [
            _extract_symbolic_snapshot(node.meta.get("val"))
            for node in graph_module.graph.nodes
            if node.op == "placeholder"
        ]

    def _validate_symbolic_input_snapshots(
        self,
        graph_module: fx.GraphModule,
        new_graph_module: fx.GraphModule,
    ) -> None:
        if not self.should_preserve_symbolic_input_metadata():
            return

        symbolic_inputs = self._capture_symbolic_input_snapshots(graph_module)
        if all(snapshot is None for snapshot in symbolic_inputs):
            return

        new_symbolic_inputs = self._capture_symbolic_input_snapshots(new_graph_module)
        for input_index, snapshot in enumerate(symbolic_inputs):
            if snapshot is None:
                continue
            if input_index >= len(new_symbolic_inputs):
                raise ExportPassBaseError(
                    f"Input at position {input_index} did not preserve symbolic metadata across pass replay."
                )

            current_snapshot = new_symbolic_inputs[input_index]
            if current_snapshot != snapshot:
                raise ExportPassBaseError(
                    f"Input at position {input_index} did not preserve symbolic metadata across pass replay."
                )

    def _fx(
        self,
        kind: str,
        target: torch.fx.node.Target,
        args: Tuple[Argument, ...],
        kwargs: Dict[str, Argument],
        meta: NodeMetadata,
    ) -> ProxyValue:
        args_data, kwargs_data = pytree.tree_map_only(
            ProxyValue, lambda x: x.data, (args, kwargs)
        )
        res_data = getattr(self.interpreter, kind)(target, args_data, kwargs_data)
        args_proxy, kwargs_proxy = pytree.tree_map_only(
            ProxyValue, lambda x: x.proxy, (args, kwargs)
        )

        name = None
        if isinstance(target, torch._ops.OpOverload):
            name = self.tracer.graph._target_to_str(target.overloadpacket.__name__)

        res_proxy = self.tracer.create_proxy(
            kind, target, args_proxy, kwargs_proxy, name=name
        )
        res_proxy.node.meta.update(meta.data)
        if self.fake_tensor_mode and (shape_env := self.fake_tensor_mode.shape_env):
            if symbol_to_path := compute_unbacked_bindings(shape_env, res_data):
                res_proxy.node.meta["unbacked_bindings"] = symbol_to_path
        self.tracer.set_metadata(res_proxy.node, res_data)
        return ProxyValue(res_data, res_proxy)

    def inputs(self, graph_module: torch.fx.GraphModule) -> List[Argument]:
        # TODO(angelayi): Update this with what we decide to do for metadata in
        # the exported graph module
        if (args := graph_module.meta.get("args", None)) is not None:
            return list(args)

        def extract_input(node: torch.fx.Node) -> Optional[FakeTensor]:
            if "val" in node.meta:
                fake = node.meta["val"]
                if (constant := maybe_get_fake_constant(fake)) is not None:
                    return constant
                return fake
            elif tensor_meta := node.meta.get("tensor_meta"):
                assert self.fake_tensor_mode is not None
                return FakeTensor(
                    self.fake_tensor_mode,
                    torch.empty(
                        tensor_meta.shape,
                        dtype=tensor_meta.dtype,
                        device="meta",
                        requires_grad=tensor_meta.requires_grad,
                        memory_format=tensor_meta.memory_format,
                    ),
                    torch.device("cpu"),
                )
            elif len(node.users) == 0:
                return None
            raise ExportPassBaseError(
                f"Cannot construct an input for graph module: {graph_module}.",
            )

        return [
            extract_input(node)
            for node in graph_module.graph.nodes
            if node.op == "placeholder"
        ]

    def on_attr(self, attr: ProxyValue) -> None:
        pass

    def placeholder(self, name: str, arg: Argument, meta: NodeMetadata) -> ProxyValue:
        arg_proxy = self.tracer.create_proxy("placeholder", name, (), {})
        arg_proxy.node.meta = meta.data
        arg_proxy.node.meta["val"] = arg
        return ProxyValue(arg, arg_proxy)

    def call_operator(
        self,
        op,  # pyre-ignore
        args: Tuple[Argument, ...],
        kwargs: Dict[str, Argument],
        meta: NodeMetadata,
    ) -> ProxyValue:
        return self._fx("call_function", op, args, kwargs, meta)

    def call_size_operator(
        self,
        tensor_proxy: ProxyValue,
        dim: int,
        meta: NodeMetadata,
        *,
        edge_dialect: bool = False,
    ) -> Union[ProxyValue, int]:
        """Read ``tensor_proxy.size(dim)`` as a value usable in graph args.
        Returns a plain ``int`` for static dims; emits and returns a
        ``sym_size.int`` ``ProxyValue`` for SymInt dims (since
        ``Graph.create_node`` rejects raw SymInts in call_function args).

        When ``edge_dialect`` is True, emits ``exir_ops.edge.aten.sym_size.int``
        so the node fits an edge-lowered graph; otherwise emits the raw
        ``torch.ops.aten.sym_size.int``.
        """
        size = tensor_proxy.data.shape[dim]
        if isinstance(size, torch.SymInt):
            sym_size_op = (
                exir_ops.edge.aten.sym_size.int
                if edge_dialect
                else torch.ops.aten.sym_size.int
            )
            new_proxy = self.call_operator(sym_size_op, (tensor_proxy, dim), {}, meta)
            # Mirror source's "example_value" if present, so the new node
            # matches the surrounding graph's meta-key convention. "val"
            # is already set by call_operator → _fx → set_metadata.
            if "example_value" in tensor_proxy.node.meta:
                new_proxy.node.meta["example_value"] = new_proxy.node.meta["val"]
            return new_proxy
        return int(size)

    def call_size_operator_all(
        self,
        tensor_proxy: ProxyValue,
        meta: NodeMetadata,
        *,
        edge_dialect: bool = False,
    ) -> list[Union[ProxyValue, int]]:
        """Return all dims of ``tensor_proxy.shape`` as a list of values
        usable in graph args. Each entry is an ``int`` (static dim) or a
        ``sym_size.int`` ``ProxyValue`` (dynamic dim) — see
        ``call_size_operator``.

        ``edge_dialect`` selects the edge vs raw ATen ``sym_size.int`` op.
        """
        return [
            self.call_size_operator(tensor_proxy, d, meta, edge_dialect=edge_dialect)
            for d in range(len(tensor_proxy.data.shape))
        ]

    def call_sym(
        self,
        target: Fn,
        args: Tuple[Argument, ...],
        meta: NodeMetadata,
    ) -> ProxyValue:
        return self._fx("call_function", target, args, {}, meta)

    def call_cond(
        self,
        pred: ProxyValue,
        true_fn: torch.fx.GraphModule,
        false_fn: torch.fx.GraphModule,
        inputs: List[Argument],
        meta: NodeMetadata,
    ) -> ProxyValue:
        true_branch = self.call_submodule(true_fn, tuple(inputs))
        false_branch = self.call_submodule(false_fn, tuple(inputs))
        assert true_branch is not None
        assert false_branch is not None
        return self._fx(
            "call_function",
            torch.ops.higher_order.cond,
            (pred, true_branch.graph_module, false_branch.graph_module, list(inputs)),
            {},
            meta,
        )

    def call_while(
        self,
        cond_fn: torch.fx.GraphModule,
        body_fn: torch.fx.GraphModule,
        carried_inputs: List[Argument],
        additional_inputs: List[Argument],
        meta: NodeMetadata,
    ) -> ProxyValue:
        cond_fn = self.call_submodule(cond_fn, (*carried_inputs, *additional_inputs))
        body_fn = self.call_submodule(body_fn, (*carried_inputs, *additional_inputs))
        assert cond_fn is not None
        assert body_fn is not None
        return self._fx(
            "call_function",
            torch.ops.higher_order.while_loop,
            (
                cond_fn.graph_module,
                body_fn.graph_module,
                carried_inputs,
                additional_inputs,
            ),
            {},
            meta,
        )

    def call_map(
        self,
        f: torch.fx.GraphModule,
        mapped_args: List[ProxyValue],
        operands: List[ProxyValue],
        meta: NodeMetadata,
    ) -> ProxyValue:
        xs = _unstack_pytree([arg.data for arg in mapped_args])[0]
        f_branch = self.call_submodule(f, tuple(xs + [arg.data for arg in operands]))
        assert f_branch is not None
        return self._fx(
            "call_function",
            torch.ops.higher_order.map_impl,
            (f_branch.graph_module, mapped_args, operands),
            {},
            meta,
        )

    def call_scan(
        self,
        combine_fn: torch.fx.GraphModule,
        init: List[ProxyValue],
        xs: List[Argument],
        additional_inputs: List[ProxyValue],
        meta: NodeMetadata,
    ) -> ProxyValue:
        # Get the expected x element shapes from the combine_fn's placeholders
        # The combine_fn expects: (carry..., x_element..., additional_inputs...)
        combine_fn_placeholders = [
            n for n in combine_fn.graph.nodes if n.op == "placeholder"
        ]
        num_init = len(init)
        # The x_element placeholders are at indices [num_init : num_init + num_xs]
        xs_element_data = []
        for i in range(0, len(xs)):
            ph = combine_fn_placeholders[num_init + i]
            # Use the placeholder's val which has the correct shape
            xs_element_data.append(ph.meta["val"])

        combine_fn_result = self.call_submodule(
            combine_fn, (*init, *xs_element_data, *additional_inputs)
        )
        assert combine_fn_result is not None

        return self._fx(
            "call_function",
            torch.ops.higher_order.scan,
            (combine_fn_result.graph_module, init, xs, additional_inputs),
            {},
            meta,
        )

    def call_getitem(
        self, value: ProxyValue, key: int, meta: NodeMetadata
    ) -> ProxyValue:
        return self._fx("call_function", operator.getitem, (value, key), {}, meta)

    def output(self, results: List[Argument], meta: NodeMetadata) -> ProxyValue:
        return self._fx("output", "output", (results,), {}, meta)

    def call_submodule(
        self, graph_module: fx.GraphModule, inputs: Tuple[Argument, ...]
    ) -> PassResult:
        prev_tracer, self.tracer = self.tracer, self.ExportTracer(
            self, graph_module.graph._codegen
        )
        self.tracer.fake_tensor_mode = prev_tracer.fake_tensor_mode
        interpreter = self.ExportInterpreter(self, graph_module)
        prev_interpreter, self.interpreter = self.interpreter, torch.fx.Interpreter(
            torch.fx.GraphModule(torch.nn.Module(), torch.fx.Graph())
        )
        inputs_data = pytree.tree_map_only(ProxyValue, lambda x: x.data, inputs)
        with fx_traceback.preserve_node_meta():
            interpreter.run(*inputs_data)

        new_graph_module = torch.fx.GraphModule(self.tracer.root, self.tracer.graph)
        self._validate_symbolic_input_snapshots(graph_module, new_graph_module)

        # Preserve GraphModule-level metadata from the input module.
        new_graph_module.meta = graph_module.meta.copy()

        self.tracer = prev_tracer
        self.interpreter = prev_interpreter
        return PassResult(
            new_graph_module,
            True,
        )

    def call(self, graph_module: fx.GraphModule) -> PassResult:
        if not getattr(self, "_initialized", False):
            raise ExportPassBaseError(
                "ExportPass is not initialized with __init__().",
            )

        inputs = self.inputs(graph_module)

        fake_tensor_mode = None
        for i in inputs:
            if isinstance(i, FakeTensor):
                mode = get_fake_mode(i)
                assert (
                    fake_tensor_mode is None or fake_tensor_mode is mode
                ), "Multiple fake tensor mode detected."
                fake_tensor_mode = mode
        if fake_tensor_mode is None:
            # inputs() unwraps a constant-carrying FakeTensor to its real
            # .constant tensor, so a graph whose placeholders are all lifted
            # constants yields no FakeTensor above even though the graph itself
            # is faked. Opening a fresh mode there leaves the retraced nodes in
            # one mode and the untouched placeholders in another, and the mixed
            # graph is rejected later by detect_fake_mode(). Recover the
            # graph's own mode before falling back to a new one.
            # A graph whose metadata already mixes modes has no single mode to
            # recover; it keeps the fresh mode below, as before.
            try:
                fake_tensor_mode = detect_fake_mode(
                    [
                        node.meta["val"]
                        for node in graph_module.graph.nodes
                        if node.meta.get("val", None) is not None
                    ]
                )
            except AssertionError:
                fake_tensor_mode = None

        if fake_tensor_mode is None:
            fake_tensor_mode = FakeTensorMode(allow_non_fake_inputs=True)
            dispatcher_mode = nullcontext()  # type: ignore[assignment]
        else:
            fake_tensor_mode.allow_non_fake_inputs = True
            dispatcher_mode = enable_python_dispatcher()  # type: ignore[assignment]
        self.tracer.fake_tensor_mode = fake_tensor_mode
        self.fake_tensor_mode = fake_tensor_mode

        shape_env = fake_tensor_mode.shape_env
        outer_pending = None
        outer_ignorable = None
        if shape_env is not None:
            # Replay may be nested inside an operator that owns pending symbols.
            outer_pending = list(shape_env.pending_fresh_unbacked_symbols)
            outer_ignorable = list(shape_env.ignorable_fresh_unbacked_symbols)
            shape_env.pending_fresh_unbacked_symbols.clear()
            shape_env.ignorable_fresh_unbacked_symbols.clear()

        try:
            with fake_tensor_mode, dispatcher_mode:  # type: ignore[assignment, union-attr]
                result = self.call_submodule(graph_module, tuple(inputs))
        finally:
            if shape_env is not None:
                shape_env.pending_fresh_unbacked_symbols.clear()
                shape_env.ignorable_fresh_unbacked_symbols.clear()
                shape_env.pending_fresh_unbacked_symbols.extend(outer_pending)
                shape_env.ignorable_fresh_unbacked_symbols.extend(outer_ignorable)

        return result


class ExportPass(_ExportPassBase):
    class ExportTracer(_ExportPassBase.ExportTracer):
        def create_arg(self, a: Argument) -> torch.fx.Node:
            if isinstance(a, torch.nn.Module):
                if a not in self.submodules:
                    prefix = "lowered_module" if is_lowered_module(a) else "submodule"
                    name_submodule = f"{prefix}_{len(self.submodules)}"
                    self.root.add_module(name_submodule, a)
                    self.submodules[a] = name_submodule
            return super().create_arg(a)

    class ExportInterpreter(_ExportPassBase.ExportInterpreter):
        """
        Interpreter to callback on any ExportPassBase functions
        """

        def __init__(self, callback: "ExportPass", gm: fx.GraphModule) -> None:
            super().__init__(callback, gm)

        def call_function(
            self,
            target: torch.fx.node.Target,
            args: Tuple[Argument, ...],
            kwargs: Dict[str, Argument],
        ) -> ProxyValue:
            meta = NodeMetadata(self.node.meta)
            if target == operator.getitem:
                value, key = args
                return self.callback.call_getitem(value, key, meta)
            elif isinstance(target, EdgeOpOverload):
                return self.callback.call_operator(
                    target,
                    args,
                    kwargs,
                    meta,
                )

            # TODO according to zhengxu ExportPassBase should not be aware of
            # memory.alloc. Check this comment:
            # https://www.internalfb.com/diff/D42758019?dst_version_fbid=5906016402813292&transaction_fbid=1104713900200176
            elif target == memory.alloc:
                return self.callback._fx(
                    "call_function",
                    target,
                    args,
                    kwargs,
                    meta,
                )

            elif target == executorch_call_delegate:
                lowered_module = args[0]
                args = args[1:]
                return self.callback.call_delegate(  # pyre-ignore
                    lowered_module,
                    args,
                    kwargs,
                    NodeMetadata(self.node.meta),
                )

            return super().call_function(target, args, kwargs)

    def call_delegate(
        self,
        # pyre-ignore: Undefined or invalid type [11]: Annotation `LoweredBackendModule` is not defined as a type.
        lowered_module: "LoweredBackendModule",  # noqa
        args: Tuple[ProxyValue, ...],
        kwargs: Dict[str, Argument],
        meta: NodeMetadata,
    ) -> ProxyValue:
        args = (lowered_module,) + args
        return self._fx(
            "call_function",
            executorch_call_delegate,
            args,
            kwargs,
            meta,
        )

    def call_submodule(
        self, graph_module: fx.GraphModule, inputs: Tuple[Argument, ...]
    ) -> PassResult:
        res = super().call_submodule(graph_module, inputs)

        def preserve_original_ph_meta_val(
            gm: torch.fx.GraphModule, new_gm: torch.fx.GraphModule
        ) -> None:
            def get_phs(gm: torch.fx.GraphModule) -> List[torch.fx.Node]:
                return [node for node in gm.graph.nodes if node.op == "placeholder"]

            def migrate_meta_val(
                orig_phs: List[torch.fx.Node], new_phs: List[torch.fx.Node]
            ) -> None:
                if len(orig_phs) != len(new_phs):
                    raise ExportError(
                        ExportErrorType.NOT_SUPPORTED,
                        "ExportPassBase doesn't support changing the placeholders",
                    )
                for ph, new_ph in zip(orig_phs, new_phs):
                    if isinstance(new_ph.meta["val"], torch.Tensor):
                        if (
                            not isinstance(ph.meta["val"], torch.Tensor)
                            or new_ph.meta["val"].size() != ph.meta["val"].size()
                        ):
                            raise ExportError(
                                ExportErrorType.NOT_SUPPORTED,
                                "ExportPassBase doesn't support changing the placeholders",
                            )
                    new_ph.meta["val"] = ph.meta["val"]

            migrate_meta_val(get_phs(gm), get_phs(new_gm))

        # After one pass, new_graph_module's placeholders will always hold fake tensors in
        # meta['val'] but sometimes we want to preserve the original meta['val'] of placeholders
        #
        # For example, custom flows and certain passes assume no fake_tensor_mode is activated
        # and it doesn't quite work with fake_tensor_mode. but we don't bother to fix them.
        # So we'll just reset the meta of placeholders to its original value. It's safe because that
        # 1. For models captured with pt2_mode, the meta['val'] of placeholders are fake_tensors already, so
        # preserving it to the new graph module won't hurt.
        # 2. For models captured with dispatch_trace, the meta['val'] field
        # Note that it's only safe when passes don't modify the inputs.
        preserve_original_ph_meta_val(graph_module, res.graph_module)

        return res


@runtime_checkable
class ArgSchema(Protocol):
    name: str
    kwarg_only: bool
    type: Any  # pyre-ignore


def map_args(
    op: torch._ops.OpOverload,
    fn: Fn,
    args: Argument,
    kwargs: Dict[str, Argument],
) -> Tuple[Argument, Dict[str, Argument]]:
    assert isinstance(args, tuple)
    assert isinstance(kwargs, dict)
    args = list(args)
    kwargs = kwargs.copy()

    def update(key: K, args: MutableMapping[K, PyTree], schema: ArgSchema) -> None:
        args[key] = fn(args[key], schema)

    for i, schema in enumerate(op._schema.arguments):
        if schema.name in kwargs:
            update(schema.name, kwargs, schema)
        elif not schema.kwarg_only and i < len(args):
            update(i, args, schema)  # pyre-ignore

    return tuple(args), kwargs
