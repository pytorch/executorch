# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import hashlib
import os
import re
import threading
import typing
from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, Dict, List, Optional, Set

import torch
from executorch.backends.aoti.passes.replace_view_copy_with_view import (
    ReplaceViewCopyWithViewPass,
)
from executorch.exir._serialize._named_data_store import NamedDataStore
from executorch.exir._warnings import experimental
from executorch.exir.backend.backend_details import ExportedProgram, PreprocessResult
from executorch.exir.backend.compile_spec_schema import CompileSpec
from executorch.exir.graph_module import contains_any_call_fn_target_op
from torch._inductor.codegen.cpp_wrapper_cpu import CppWrapperCpu
from torch._subclasses.fake_tensor import FakeTensor


class COMPILE_SPEC_KEYS(Enum):
    METHOD_NAME = "method_name"
    DATA_NAME = "data_name"


# The name becomes a file name on every platform, so keep it short, to portable
# characters, and clear of Windows device names such as NUL. Without re.ASCII,
# IGNORECASE lets [A-Za-z] match letters like the Kelvin sign. A leading '-'
# reads as an option on a command line. Some writers add .ptd only when it is
# missing, so "encoder" and "encoder.ptd" could both write encoder.ptd.
_DATA_NAME_PATTERN = re.compile(
    r"(?!(?:CON|PRN|AUX|NUL|COM\d|LPT\d)(?:\.|$))(?!.*\.ptd$)"
    r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,199}",
    re.IGNORECASE | re.ASCII,
)


def _checked_data_name(data_name: str) -> str:
    if not _DATA_NAME_PATTERN.fullmatch(data_name):
        raise ValueError(
            f"Invalid data name {data_name!r}: use up to 200 ASCII letters, "
            "digits, '_', '-' and '.', do not start with '.' or '-', do not end "
            "with '.ptd', and avoid Windows device names such as NUL"
        )
    return data_name


def _input_shapes(program: ExportedProgram) -> Dict[Any, Any]:
    """Each symbol of the program's inputs, in their sizes, strides and SymInt
    values: its shape environment, value range, replacement and the
    environment's guard count."""
    shapes = {}
    for node in program.graph.nodes:
        value = node.meta.get("val") if node.op == "placeholder" else None
        if isinstance(value, FakeTensor):
            shape_env = value.fake_mode.shape_env
            exprs = [*value.shape, *value.stride()]
        elif isinstance(value, torch.SymInt):
            shape_env = value.node.shape_env
            exprs = [value]
        else:
            continue
        for expr in exprs:
            if isinstance(expr, torch.SymInt):
                for symbol in expr.node.expr.free_symbols:
                    shapes[symbol] = (
                        shape_env,
                        shape_env.var_to_range[symbol],
                        shape_env.replace(symbol),
                        len(shape_env.guards),
                    )
    return shapes


def _check_input_shapes(
    before: Dict[Any, Any], describe: typing.Callable[[], str]
) -> None:
    """Fail, naming each change, if an input symbol in ``before`` narrowed its
    range or gained a replacement, or its shape environment gained a guard,
    since: the compiled method would keep it."""
    changes = []
    added = {}
    for symbol, (shape_env, expected, replacement, guards) in before.items():
        added[id(shape_env)] = shape_env.guards[guards:]
        actual = shape_env.var_to_range[symbol]
        if actual != expected:
            changes.append(f"{symbol} narrowed from {expected} to {actual}")
        if shape_env.replace(symbol) != replacement:
            changes.append(f"{symbol} replaced by {shape_env.replace(symbol)}")
    for guards in added.values():
        changes += [f"guard {guard.expr}" for guard in guards]
    if changes:
        raise RuntimeError(
            f"{describe()} specialized its dynamic input sizes: {'; '.join(changes)}"
        )


def move_graph_to_device(graph_module: torch.fx.GraphModule, location) -> None:
    """Point the nodes' device arguments and ``meta["val"]`` at ``location``.

    A fake value is rebuilt on ``location`` with its strides rather than
    moved with ``.to``: ``_to_copy``'s meta kernel compares symbolic strides
    and so adds guards to the program's shape environment. A placeholder that
    is not dense at its size hints, such as an example input sliced from a
    wider tensor, becomes dense in its dim order instead, the layout ExecuTorch
    passes for it, as ``.to`` would have made it dense.
    """
    import torch.utils._pytree as pytree
    from executorch.exir.tensor import dim_order_from_stride
    from torch._prims_common import is_non_overlapping_and_dense_or_false
    from torch.fx.experimental.symbolic_shapes import (
        has_guarding_hint,
        optimization_hint,
    )

    def move_value(value, placeholder):
        if not isinstance(value, FakeTensor):
            return value.to(location) if isinstance(value, torch.Tensor) else value
        strides = [optimization_hint(stride, fallback=1) for stride in value.stride()]
        keep_strides = (
            not placeholder
            or 0 in strides
            or not all(map(has_guarding_hint, (*value.shape, *value.stride())))
            or is_non_overlapping_and_dense_or_false(
                torch.empty_strided(
                    [optimization_hint(size, fallback=1) for size in value.shape],
                    strides,
                    device="meta",
                )
            )
        )
        with value.fake_mode:
            if keep_strides:
                return torch.empty_strided(
                    value.size(),
                    value.stride(),
                    dtype=value.dtype,
                    device=location,
                    requires_grad=value.requires_grad,
                )
            return torch.empty_permuted(
                value.size(),
                dim_order_from_stride(tuple(strides)),
                dtype=value.dtype,
                device=location,
                requires_grad=value.requires_grad,
            )

    for module in graph_module.modules():
        if not isinstance(module, torch.fx.GraphModule):
            continue
        for node in module.graph.nodes:
            if "device" in node.kwargs:
                node.kwargs = {**node.kwargs, "device": location}
            if node.op == "call_function" and node.target is torch.ops.aten.to.device:
                args = list(node.args)
                args[1] = location
                node.args = tuple(args)
            node.meta["val"] = pytree.tree_map(
                lambda value: move_value(value, node.op == "placeholder"),
                node.meta.get("val"),
            )


def move_exported_program(
    program: ExportedProgram,
    location: str,
    move_tensor: Optional[typing.Callable[[str, torch.Tensor], torch.Tensor]] = None,
) -> ExportedProgram:
    """Move ``program`` to ``location`` in place, as
    ``torch.export.passes.move_to_device_pass`` does, without guarding its
    dynamic sizes.

    That pass moves each node's fake ``meta["val"]`` with ``.to``, which
    guards the program's dynamic sizes; a guard can narrow a size's range or
    pin it to one value, which the compiled method then keeps. Here the nodes
    move through ``move_graph_to_device``. ``move_tensor(name, tensor)`` moves
    each state-dict and constant tensor; it defaults to ``tensor.to(location)``.
    """
    import torch.utils._pytree as pytree

    move = move_tensor or (lambda name, tensor: tensor.to(location))
    for name, tensor in program.state_dict.items():
        moved = move(name, tensor)
        program._state_dict[name] = (
            torch.nn.Parameter(moved, tensor.requires_grad)
            if isinstance(tensor, torch.nn.Parameter)
            else moved
        )
    for name, value in program.constants.items():
        if isinstance(value, torch.Tensor):
            program._constants[name] = move(name, value)
    if program.example_inputs is not None:
        args, kwargs = program.example_inputs
        program._example_inputs = (
            pytree.tree_map_only(torch.Tensor, lambda t: t.to(location), args),
            pytree.tree_map_only(torch.Tensor, lambda t: t.to(location), kwargs),
        )

    move_graph_to_device(program.graph_module, location)
    try:
        program.graph_module.recompile()
    except SyntaxError:
        # As in move_to_device_pass: some graphs run only through
        # torch.fx.Interpreter.
        pass
    program.validate()
    return program


def _written_buffer_options(program: ExportedProgram) -> Dict[str, Any]:
    """Inductor options for a program that writes a buffer.

    They turn off Inductor's joint-graph constant folding for the whole
    program, not only for the buffers it writes. Before torch 2.15, that
    folding can turn the update of a one-element buffer, such as a counter,
    into its value at export, so every call writes that same value
    (https://github.com/pytorch/pytorch/pull/185077).

    TODO: remove once the pinned torch is 2.15 or newer.
    """
    if program.graph_signature.buffers_to_mutate:
        return {"joint_graph_constant_folding": False}
    return {}


class _CollectorLocal(threading.local):
    def __init__(self) -> None:
        self.collectors: list = []


@experimental(
    "This API and all of aoti-driven backend related functionality are experimental."
)
class AotiBackend(ABC):
    """
    Base mixin class for AOTInductor-based backends.

    This class provides common functionality for compiling models using AOTInductor
    with different device targets (CUDA, Metal, etc.).

    This is a mixin class, not an actual backend object, for aoti-driven backends.
    Concrete backends (e.g., CudaBackend, MetalBackend) should inherit from both
    BackendDetails and AotiBackend to get the full functionality.
    """

    @classmethod
    @abstractmethod
    def get_device_name(cls) -> str:
        """Return the device name for this backend (e.g., 'cuda', 'metal')."""
        pass

    @classmethod
    @abstractmethod
    def get_supported_fallback_kernels(cls) -> Dict[str, Any]:
        """Return the set of supported fallback kernels for this backend."""
        pass

    @classmethod
    @abstractmethod
    def get_decomposition_table(cls) -> Dict[Any, Any]:
        """Return the decomposition table for this backend."""
        pass

    @classmethod
    @abstractmethod
    def get_aoti_compile_options(
        cls, compile_specs: List[CompileSpec]
    ) -> Dict[str, typing.Any]:
        """Return the AOTInductor compilation options for this backend."""
        pass

    @classmethod
    @abstractmethod
    def get_custom_passes(cls, compile_specs: List[CompileSpec]) -> List[typing.Any]:
        """Return the list of custom passes to apply after ReplaceViewCopyWithViewPass and before decomposition."""
        pass

    @classmethod
    def save_data_externally(cls) -> bool:
        """
        Return whether to save the named data map to an external .ptd file.

        If True, the SO blob and weights blob will be saved to a separate .ptd file
        (e.g., aoti_cuda_blob.ptd) that must be provided at runtime.
        If False, the data will be merged into the .pte file.

        Default is False (merge with .pte file). Subclasses can override this.
        """
        return False

    @classmethod
    def get_extra_aoti_compile_context_manager(
        cls, compile_specs: Optional[List[CompileSpec]] = None
    ):
        """Return extra context manager to apply during aoti_compile stage. By default returns an empty context manager.

        Subclasses may inspect ``compile_specs`` to opt into behaviors that
        only apply to specific methods/models (e.g. low-memory export).
        """
        return contextlib.nullcontext()

    @classmethod
    def codesign_so(cls, so_path: str, compile_specs: List[CompileSpec]) -> None:
        """Sign the compiled .so before packing into .pte.

        Called after AOTInductor compilation, before the .so bytes are read
        and packed into the named data store. Override in platform-specific
        backends to apply code signing (e.g., macOS codesign for Hardened
        Runtime compatibility).

        Default: no-op.
        """
        return

    @classmethod
    def load_weights_blob(
        cls, blob_path: str, compile_specs: List[CompileSpec]
    ) -> tuple[Any, str]:
        """Load an AOTI weights blob and return its data and SHA-256 digest."""
        with open(blob_path, "rb") as f:
            blob_data = f.read()
        os.remove(blob_path)
        return blob_data, hashlib.sha256(blob_data).hexdigest()

    @classmethod
    def materialize_weights_blob(
        cls, paths: Any, compile_specs: List[CompileSpec]
    ) -> Any:
        """Materialize backend-specific weight outputs into an AOTI blob."""
        return paths

    @classmethod
    def move_program_to_device(
        cls,
        edge_program: ExportedProgram,
        device: str,
        compile_specs: List[CompileSpec],
    ) -> ExportedProgram:
        """Move the exported program to the target device for compilation.

        Default implementation moves everything (params, buffers, constants) via
        ``move_exported_program``. Concrete backends may override to keep large
        non-parameter tensors off the device during a low-memory export.
        """
        return move_exported_program(edge_program, device)

    @classmethod
    def release_moved_tensors(
        cls,
        device_edge_program: ExportedProgram,
        compile_specs: List[CompileSpec],
    ) -> None:
        """Release device memory held by tensors that ``move_program_to_device``
        placed on the target device.

        Called at the end of ``preprocess`` so that the next ``preprocess``
        call (e.g. for the next method in a multi-method export) can reuse
        the freed memory. Override in concrete backends (e.g. ``CudaBackend``)
        to actually free device memory.

        Default: no-op.
        """
        return

    _collector_lock = threading.Lock()
    _collector_local = _CollectorLocal()
    _collector_refcount: typing.ClassVar[int] = 0
    _collector_originals: typing.ClassVar[typing.Optional[tuple]] = None

    @classmethod
    def _collector_stack(cls) -> list:
        return AotiBackend._collector_local.collectors

    @classmethod
    def _record_missing_kernel(cls, kernel: str) -> None:
        # Each collector belongs to the compiling thread that entered it;
        # hooks installed once dispatch there (and ignore codegen from
        # threads that are not in a collector scope). The snapshot is taken
        # when the collector is entered, after the backend's passes have
        # run, so every kernel this compile may call is already in it.
        stack = AotiBackend._collector_local.collectors
        if not stack:
            return
        supported_kernels, missing = stack[-1]
        if kernel not in supported_kernels:
            missing.add(kernel)

    @classmethod
    def _install_collector_hooks_locked(cls) -> None:
        originals = (
            CppWrapperCpu.generate_c_shim_extern_kernel_call,
            CppWrapperCpu.generate_fallback_kernel_with_runtime_lookup_aot,
            CppWrapperCpu._generate_scatter_fallback,
            CppWrapperCpu._generate_index_put_fallback,
        )
        AotiBackend._collector_originals = originals
        (
            original_extern,
            original_lookup,
            original_scatter,
            original_index_put,
        ) = originals

        def generate_extern(self, kernel: str, *args: Any, **kwargs: Any) -> None:
            AotiBackend._record_missing_kernel(kernel)
            return original_extern(self, kernel, *args, **kwargs)

        def generate_lookup(self, op_overload: Any, *args: Any, **kwargs: Any) -> None:
            AotiBackend._record_missing_kernel(
                getattr(op_overload, "_name", str(op_overload))
            )
            return original_lookup(self, op_overload, *args, **kwargs)

        def collect_writes(original: Any) -> Any:
            # These fallbacks write their shim call directly, so read the
            # kernel names from the lines they write.
            def generate_and_collect(self, *args: Any, **kwargs: Any) -> None:
                lines: List[str] = []
                writeline = self.writeline
                self.writeline = lambda line: (
                    lines.append(str(line)),
                    writeline(line),
                )
                try:
                    return original(self, *args, **kwargs)
                finally:
                    self.writeline = writeline
                    for line in lines:
                        for kernel in re.findall(r"\b(aoti_torch_\w+)\(", line):
                            AotiBackend._record_missing_kernel(kernel)

            return generate_and_collect

        CppWrapperCpu.generate_c_shim_extern_kernel_call = generate_extern
        CppWrapperCpu.generate_fallback_kernel_with_runtime_lookup_aot = generate_lookup
        CppWrapperCpu._generate_scatter_fallback = collect_writes(original_scatter)
        CppWrapperCpu._generate_index_put_fallback = collect_writes(original_index_put)

    @classmethod
    def _remove_collector_hooks_locked(cls) -> None:
        originals = AotiBackend._collector_originals
        assert originals is not None
        (
            CppWrapperCpu.generate_c_shim_extern_kernel_call,
            CppWrapperCpu.generate_fallback_kernel_with_runtime_lookup_aot,
            CppWrapperCpu._generate_scatter_fallback,
            CppWrapperCpu._generate_index_put_fallback,
        ) = originals
        AotiBackend._collector_originals = None

    @classmethod
    @contextlib.contextmanager
    def collect_unsupported_fallback_kernels(cls, missing_fallback_kernels: Set[str]):
        """
        Context manager to collect unsupported fallback kernels during compilation.
        Monitors extern kernel calls, runtime lookup, and the scatter and
        index_put fallbacks, which call their kernels directly.

        The CppWrapperCpu hooks are class-level, so they are installed once
        and reference-counted instead of being wrapped per compile; each
        collector lives on its entering thread's stack, so overlapping
        compiles record only their own kernels and leave no wrapper behind.
        """
        collector = (
            cls.get_supported_fallback_kernels(),
            missing_fallback_kernels,
        )
        with cls._collector_lock:
            if AotiBackend._collector_refcount == 0:
                cls._install_collector_hooks_locked()
            AotiBackend._collector_refcount += 1
        cls._collector_stack().append(collector)
        try:
            yield
        finally:
            stack = cls._collector_stack()
            for index in range(len(stack) - 1, -1, -1):
                if stack[index] is collector:
                    del stack[index]
                    break
            with cls._collector_lock:
                AotiBackend._collector_refcount -= 1
                if AotiBackend._collector_refcount == 0:
                    cls._remove_collector_hooks_locked()

    @classmethod
    def preprocess(
        cls,
        edge_program: ExportedProgram,
        compile_specs: List[CompileSpec],
    ) -> PreprocessResult:
        """
        Preprocess the edge program and compile it using AOTInductor.
        Weights are always separated from the SO file.
        """
        # First, so that a backend keeping its data in the .pte refuses a data
        # name before anything is compiled.
        data_name = cls.data_name_from_compile_specs(compile_specs)
        device_name = cls.get_device_name()
        decomposition_table = cls.get_decomposition_table()
        options = cls.get_aoti_compile_options(compile_specs)
        options.update(_written_buffer_options(edge_program))
        input_shapes = _input_shapes(edge_program)

        # Move the edge_program to the target device. Routed through a hook so
        # backends can keep large non-parameter tensors (e.g. KV-cache buffers)
        # off the device during a low-memory export.
        device_edge_program = cls.move_program_to_device(
            edge_program,
            device_name if device_name != "metal" else "mps",
            compile_specs,
        )

        # Replace view_copy with view
        ReplaceViewCopyWithViewPass()(device_edge_program.graph_module)

        # Apply custom backend-specific passes
        custom_passes = cls.get_custom_passes(compile_specs)
        for custom_pass in custom_passes:
            if getattr(custom_pass, "requires_exported_program", False):
                custom_pass(device_edge_program)
            else:
                custom_pass(device_edge_program.graph_module)

        # ``run_decompositions`` retraces the complete ExportedProgram even
        # when none of the table's operators occur in the graph. Nothing else
        # rebuilds the graph signature, so the in-place passes above must keep
        # it valid when the decomposition table cannot apply.
        if contains_any_call_fn_target_op(
            device_edge_program.graph_module, decomposition_table
        ):
            device_edge_program = device_edge_program.run_decompositions(
                decomposition_table
            )

        _check_input_shapes(
            input_shapes,
            lambda: f"Preparing {cls.method_name_from_compile_specs(compile_specs)} "
            f"for {device_name}",
        )
        edge_program_module = device_edge_program.module()

        # Grab all input placeholders from the graph
        user_input_names = device_edge_program.graph_signature.user_inputs
        user_input_placeholders = []
        for node in device_edge_program.graph.nodes:
            if node.op == "placeholder" and node.name in user_input_names:
                user_input_placeholders.append(node.meta["val"])

        # Track missing fallback kernels
        missing_fallback_kernels: Set[str] = set()

        # Compile with fallback kernel collection
        with cls.collect_unsupported_fallback_kernels(
            missing_fallback_kernels
        ), torch.no_grad(), cls.get_extra_aoti_compile_context_manager(compile_specs):
            paths = torch._inductor.aot_compile(
                edge_program_module, tuple(user_input_placeholders), options=options
            )

            paths = cls.materialize_weights_blob(paths, compile_specs)

            if len(missing_fallback_kernels) > 0:
                formatted_kernels = "\n  - ".join(sorted(missing_fallback_kernels))
                method_name = cls.method_name_from_compile_specs(compile_specs)
                raise RuntimeError(
                    f"Method {method_name} missing fallback kernels ({len(missing_fallback_kernels)} total):\n  - {formatted_kernels}\n"
                    "Please add them to the AOTI backend."
                )

        # Extract paths - weights are always separated
        so_path = None
        blob_path = None

        if isinstance(paths, list):
            for path in paths:
                if path.endswith(".wrapper.so"):
                    so_path = path
                elif path.endswith(".wrapper_weights.blob"):
                    blob_path = path
        else:
            so_path = paths

        if so_path is None or blob_path is None:
            raise RuntimeError(
                f"Could not find required files in compiled paths, got {paths}"
            )

        # Sign the .so for platform-specific requirements (e.g., macOS Hardened Runtime)
        cls.codesign_so(so_path, compile_specs)

        # Read SO file
        with open(so_path, "rb") as f:
            so_data = f.read()

        blob_data, weights_blob_hash = cls.load_weights_blob(blob_path, compile_specs)

        # Create named data store
        named_data_store = NamedDataStore()

        # Key each blob by a content hash so partitions in one method get distinct
        # keys (a method-name-only key collides). Runtime recovers them from
        # processed_bytes below.
        so_blob_key = hashlib.sha256(so_data).hexdigest() + "_so_blob"
        weights_blob_key = weights_blob_hash + "_weights_blob"

        named_data_store.add_named_data(so_blob_key, so_data, 1, None)
        # Determine whether to save named data externally based on backend setting
        # External: save to separate .ptd file, otherwise merge with .pte file
        external_tag = data_name if cls.save_data_externally() else None

        named_data_store.add_named_data(weights_blob_key, blob_data, 1, external_tag)

        # Clean up the generated files
        os.remove(so_path)

        # Release device memory held by tensors that ``move_program_to_device``
        # placed on the target device. Default impl is a no-op; concrete
        # backends (e.g. CudaBackend) override this to free GPU memory before
        # the next preprocess call (e.g. for the next method).
        cls.release_moved_tensors(device_edge_program, compile_specs)

        # The runtime cannot recompute these hash keys, so carry them (one per line).
        processed_bytes = (so_blob_key + "\n" + weights_blob_key).encode("utf-8")

        return PreprocessResult(
            processed_bytes=processed_bytes,
            debug_handle_map={},
            data_store_output=named_data_store.get_named_data_store_output(),
        )

    @classmethod
    def generate_method_name_compile_spec(
        cls,
        method_name: str,
    ) -> CompileSpec:
        """
        Generate a CompileSpec for the given method name.
        """
        return CompileSpec(
            COMPILE_SPEC_KEYS.METHOD_NAME.value,
            method_name.encode("utf-8"),
        )

    @classmethod
    def generate_data_name_compile_spec(cls, data_name: str) -> CompileSpec:
        """
        Generate a CompileSpec that names the external data file, written as
        ``<data_name>.ptd``, so several programs can share a folder.
        """
        cls._check_saves_data_externally()
        return CompileSpec(
            COMPILE_SPEC_KEYS.DATA_NAME.value,
            _checked_data_name(data_name).encode("utf-8"),
        )

    @classmethod
    def data_name_from_compile_specs(cls, compile_specs: List[CompileSpec]) -> str:
        """
        The external data file name, without ``.ptd``, set by
        generate_data_name_compile_spec, or ``aoti_<device>_blob`` by default.
        """
        for spec in compile_specs:
            if spec.key == COMPILE_SPEC_KEYS.DATA_NAME.value:
                cls._check_saves_data_externally()
                return _checked_data_name(spec.value.decode("utf-8"))
        return f"aoti_{cls.get_device_name()}_blob"

    @classmethod
    def _check_saves_data_externally(cls) -> None:
        if not cls.save_data_externally():
            raise ValueError(
                f"{cls.__name__} keeps its data in the .pte file, so it takes no "
                "data name"
            )

    @classmethod
    def method_name_from_compile_specs(
        cls,
        compile_specs: List[CompileSpec],
    ) -> str:
        """
        Extract the method name from the compile specs.
        """
        for spec in compile_specs:
            if spec.key == COMPILE_SPEC_KEYS.METHOD_NAME.value:
                return spec.value.decode("utf-8")
        raise RuntimeError(
            f"Could not find method name in compile specs: {compile_specs}"
        )
