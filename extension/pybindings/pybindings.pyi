# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
from __future__ import annotations

from enum import Enum
from typing import (
    Any,
    Callable,
    ClassVar,
    Dict,
    List,
    Optional,
    overload,
    Tuple,
    TypeVar,
    Union,
)

import torch

_T = TypeVar("_T")

def experimental(message: str) -> Callable[[_T], _T]: ...
@experimental("This API is experimental and subject to change without notice.")
class Verification(Enum):
    """Verification maps C++ Program::Verification to Python.

    .. warning::

        This API is experimental and subject to change without notice.
    """

    Minimal = 0
    InternalConsistency = 1

@experimental("This API is experimental and subject to change without notice.")
class ExecuTorchResult:
    """A tensor result of an ExecuTorch method, returned when PyTorch is not used.

    Read a CPU result through the buffer protocol, NumPy, or DLPack, and a CUDA
    result through DLPack or ``to_host()``.

    .. warning::

        This API is experimental and subject to change without notice.
    """

    @property
    def shape(self) -> Tuple[int, ...]: ...
    @property
    def strides(self) -> Tuple[int, ...]: ...
    @property
    def dtype(self) -> str:
        """Name of the dtype, such as ``"float32"`` or ``"bfloat16"``, as torch spells it."""
        ...

    @property
    def nbytes(self) -> int: ...
    @property
    def device(self) -> str:
        """Where the data lives: ``"cpu"`` or ``"cuda:N"``."""
        ...

    def __array__(self, dtype: Any = None, copy: Any = None) -> Any: ...
    def __dlpack__(
        self,
        stream: Optional[int] = None,
        *,
        max_version: Optional[Tuple[int, int]] = None,
        dl_device: Optional[Tuple[int, int]] = None,
        copy: Optional[bool] = None,
    ) -> Any: ...
    def __dlpack_device__(self) -> Tuple[int, int]: ...
    def to_host(self) -> ExecuTorchResult:
        """Return a copy of this result in CPU memory."""
        ...

    @staticmethod
    def from_host(
        source: Any, device_index: int = 0, *, dtype: Optional[str] = None
    ) -> ExecuTorchResult:
        """Copy a dense CPU buffer, or a CPU ExecuTorchResult, to a CUDA device,
        for use as a method input.

        ``dtype``, such as ``"bfloat16"``, is the dtype of the copy, for data
        that comes the way results of that dtype export it: for dtypes the
        buffer protocol cannot describe, as unsigned integers of the same width.

        Requires bindings built with CUDA support.
        """
        ...

    def __repr__(self) -> str: ...

@experimental("This API is experimental and subject to change without notice.")
class KernelLibrary:
    """Kernels for ``ExecuTorchProgram.load_method``, from the shared library
    at ``path``, which exports them, built against this ExecuTorch runtime, as
    ``symbol``. The library stays loaded while this object, or a method or
    module it is passed to, exists::

        // C++
        extern "C" const executorch::runtime::Kernel* my_kernels(size_t* n) {
          static const executorch::runtime::Kernel kernels[] = {
              executorch::runtime::Kernel("aten::add.out", my_add_out),
          };
          *n = std::size(kernels);
          return kernels;
        }

        # Python
        kernels = KernelLibrary("libmy_kernels.so", "my_kernels")
        method = program.load_method("forward", kernels)

    Raises ``OSError`` if the library can't be loaded, and ``AttributeError``
    if it exports no ``symbol``.

    .. warning::

        This API is experimental and subject to change without notice.
    """

    def __init__(self, path: str, symbol: str) -> None: ...

@experimental("This API is experimental and subject to change without notice.")
class ExecuTorchModule:
    """ExecuTorchModule is a Python wrapper around a C++ ExecuTorch program.

    .. warning::

        This API is experimental and subject to change without notice.
    """

    # pyre-ignore[2, 3]: "Any" in parameter and return type annotations.
    def __call__(self, inputs: Any = ..., clone_outputs: bool = True) -> List[Any]: ...
    # pyre-ignore[2, 3]: "Any" in parameter and return type annotations.
    def run_method(
        self,
        method_name: str,
        inputs: Any = ...,
        clone_outputs: bool = True,
    ) -> List[Any]: ...
    # pyre-ignore[2, 3]: "Any" in parameter and return type annotations.
    def forward(
        self,
        inputs: Any = ...,
        clone_outputs: bool = True,
    ) -> List[Any]: ...
    # pyre-ignore[2, 3]: "Any" in parameter and return type annotations.
    def plan_execute(
        self, method_name: str, clone_outputs: bool = True
    ) -> List[Any]: ...
    def has_etdump(self) -> bool: ...
    def write_etdump_result_to_file(
        self, path: str, debug_buffer_path: Optional[str] = None
    ) -> None: ...
    def method_meta(self, method_name: str) -> MethodMeta: ...
    def method_names(self) -> List[str]: ...
    @overload
    def load_method(self, method_name: str, kernels: KernelLibrary) -> None:
        """Loads ``method_name`` now instead of when it first runs, with
        ``kernels`` as in ``ExecuTorchProgram.load_method``. The module keeps
        a ``KernelLibrary`` loaded. Raises if kernels are given for a method
        that is already loaded."""
        ...

    @overload
    def load_method(
        self, method_name: str, kernels: int = 0, num_kernels: int = 0
    ) -> None: ...

@experimental("This API is experimental and subject to change without notice.")
class ExecuTorchProgram:
    """ExecuTorchProgram is a Python wrapper around a loaded C++ ExecuTorch program.

    .. warning::

        This API is experimental and subject to change without notice.
    """

    def num_methods(self) -> int: ...
    def get_method_name(self, method_index: int) -> str: ...
    @overload
    def load_method(self, method_name: str, kernels: KernelLibrary) -> ExecuTorchMethod:
        """Loads ``method_name``. Each of its ops uses a kernel from
        ``kernels`` that implements it, if there is one, before the registered
        ones. ``kernels`` is a ``KernelLibrary``, which the method keeps
        loaded, or the address of an array of ``num_kernels``
        ``executorch::runtime::Kernel`` built against this ExecuTorch runtime,
        which must outlive the method."""
        ...

    @overload
    def load_method(
        self, method_name: str, kernels: int = 0, num_kernels: int = 0
    ) -> ExecuTorchMethod: ...
    def method_meta(self, method_name: str) -> MethodMeta: ...
    def has_etdump(self) -> bool: ...
    def write_etdump_result_to_file(
        self, path: str, debug_buffer_path: Optional[str] = None
    ) -> None: ...

@experimental("This API is experimental and subject to change without notice.")
class ExecuTorchMethod:
    """ExecuTorchMethod is a Python wrapper around a loaded C++ method.

    Outputs are cloned when ``clone_outputs`` is True, except for an output
    bound with ``set_output``, which is returned as the bound tensor and
    overwritten by later calls.

    An input that is not memory planned (e.g. exported with
    ``alloc_graph_input=False``) is used in place, so a mutation of it is
    written into the tensor passed in for it. When such an input is also an
    output (e.g. the write-back of a mutated input, or an input returned
    unchanged), that output is a clone like any other by default, and shares
    the storage of the tensor passed in with ``clone_outputs=False``. A memory
    planned input is copied into the method, so the tensor passed in for it is
    not updated.

    .. warning::

        This API is experimental and subject to change without notice.
    """

    # pyre-ignore[2]: "Any" in parameter type annotations.
    def set_inputs(self, inputs: Any) -> None: ...
    def execute(self) -> None: ...
    def set_output(self, tensor: torch.Tensor, index: int) -> None: ...
    # pyre-ignore[3]: "Any" in return type annotations.
    def get_outputs(self, clone_outputs: bool = True) -> List[Any]: ...
    # pyre-ignore[2, 3]: "Any" in parameter and return type annotations.
    def call(
        self,
        inputs: Any = ...,
        clone_outputs: bool = True,
    ) -> List[Any]: ...
    # pyre-ignore[2, 3]: "Any" in parameter and return type annotations.
    def __call__(
        self,
        inputs: Any = ...,
        clone_outputs: bool = True,
    ) -> List[Any]: ...
    def method_meta(self) -> MethodMeta: ...
    # pyre-ignore[2, 3]: "Any" in parameter and return type annotations.
    def get_attribute(self, name: str) -> Any: ...

@experimental("This API is experimental and subject to change without notice.")
class BundledModule:
    """
    .. warning::

        This API is experimental and subject to change without notice.
    """

    @overload
    def load_method(self, method_name: str, kernels: KernelLibrary) -> None:
        """As ``ExecuTorchModule.load_method``."""
        ...

    @overload
    def load_method(
        self, method_name: str, kernels: int = 0, num_kernels: int = 0
    ) -> None: ...
    # pyre-ignore[3]: "Any" in return type annotations.
    def verify_result_with_bundled_expected_output(
        self,
        method_name: str,
        testset_idx: int,
        rtol: float = 1e-5,
        atol: float = 1e-8,
    ) -> List[Any]: ...

@experimental("This API is experimental and subject to change without notice.")
class TensorInfo:
    """Metadata about a tensor such as the shape and dtype.

    .. warning::

        This API is experimental and subject to change without notice.
    """

    def sizes(self) -> Tuple[int, ...]:
        """Shape of the tensor as a tuple"""
        ...

    def dtype(self) -> int:
        """The data type of the elements inside the tensor.
        See documentation for ScalarType in executorch/runtime/core/portable_type/scalar_type.h
        for the values these integers can take."""
        ...

    def dtype_name(self) -> str:
        """Name of the data type, such as ``"float32"`` or ``"bfloat16"``, the
        same name ``ExecuTorchResult.dtype`` gives."""
        ...

    def is_memory_planned(self) -> bool:
        """True if the tensor is already memory planned, meaning no allocation
        needs to be provided. False otherwise"""
        ...

    def device(self) -> str:
        """Where the program places the tensor: ``"cpu"`` or ``"cuda:N"``."""
        ...

    def nbytes(self) -> int:
        """Number of bytes in the tensor. Not the same as numel if the dtype is
        larger than 1 byte wide"""
        ...

    def __repr__(self) -> str: ...

@experimental("This API is experimental and subject to change without notice.")
class MethodMeta:
    """Metadata about a method such as the number of inputs and outputs.

    .. warning::

        This API is experimental and subject to change without notice.
    """

    def name(self) -> str:
        """The name of the method, such as 'forward'"""
        ...

    def num_inputs(self) -> int:
        """The number of user inputs to the method. This does not include any
        internal buffers or weights, which don't need to be provided by the user"""
        ...

    def num_outputs(self) -> int:
        """The number of outputs from the method. This does not include any mutated
        internal buffers"""
        ...

    def num_attributes(self) -> int:
        """The number of attribute tensors from the method"""
        ...

    def input_tensor_meta(self, index: int) -> TensorInfo:
        """The tensor info for the 'index'th input. Index must be in the interval
        [0, num_inputs()). Raises an IndexError if the index is out of bounds"""
        ...

    def output_tensor_meta(self, index: int) -> TensorInfo:
        """The tensor info for the 'index'th output. Index must be in the interval
        [0, num_outputs()). Raises an IndexError if the index is out of bounds"""
        ...

    def attribute_tensor_meta(self, index: int) -> TensorInfo:
        """The tensor info for the 'index'th attribute. Index must be in the interval
        [0, num_attributes()). Raises an IndexError if the index is out of bounds"""
        ...

    def __repr__(self) -> str: ...

# Re-export PyDataLoader from the shared module for backward compatibility.
from executorch.extension.pybindings.data_loader import PyDataLoader as PyDataLoader

@experimental("This API is experimental and subject to change without notice.")
def _load_for_executorch(
    program_path: str,
    data_path: Optional[str] = None,
    enable_etdump: bool = False,
    debug_buffer_size: int = 0,
    program_verification: Verification = Verification.InternalConsistency,
) -> ExecuTorchModule:
    """Load an ExecuTorch Program from a file.

    .. warning::

        This API is experimental and subject to change without notice.

    Args:
        program_path: File path to the ExecuTorch program as a string.
        data_path: File path to a .ptd file containing data used by the program.
        enable_etdump: If true, enables an ETDump which can store profiling information.
            See documentation at https://pytorch.org/executorch/main/etdump
            for how to use it.
        debug_buffer_size: If non-zero, enables a debug buffer which can store
            intermediate results of each instruction in the ExecuTorch program.
            This is the fixed size of the buffer, if you have more intermediate
            result bytes than this allows, the execution will abort with a failed
            runtime check.
    """
    ...

@experimental("This API is experimental and subject to change without notice.")
def _load_for_executorch_from_buffer(
    buffer: bytes,
    data_map_buffer: Optional[bytes] = None,
    enable_etdump: bool = False,
    debug_buffer_size: int = 0,
    program_verification: Verification = Verification.InternalConsistency,
) -> ExecuTorchModule:
    """Same as _load_for_executorch, but takes a byte buffer instead of a file path.

    .. warning::

        This API is experimental and subject to change without notice.
    """
    ...

@experimental("This API is experimental and subject to change without notice.")
def _load_for_executorch_from_bundled_program(
    module: BundledModule,
    data_map_buffer: Optional[bytes] = None,
    enable_etdump: bool = False,
    debug_buffer_size: int = 0,
) -> ExecuTorchModule:
    """Same as _load_for_executorch, but takes a bundled program instead of a file path.

    See https://pytorch.org/executorch/main/bundled-io for documentation.

    .. warning::

        This API is experimental and subject to change without notice.
    """
    ...

@experimental("This API is experimental and subject to change without notice.")
def _load_for_executorch_from_data_loader(
    loader: PyDataLoader,
    data_path: Optional[str] = None,
    enable_etdump: bool = False,
    debug_buffer_size: int = 0,
) -> ExecuTorchModule:
    """Load an ExecuTorch Program from a PyDataLoader.

    This function allows external libraries to provide custom data loaders
    (e.g., for compressed files) and load programs using them.

    .. warning::

        This API is experimental and subject to change without notice.

    Args:
        loader: A PyDataLoader wrapping a custom DataLoader implementation.
        data_path: Optional path to a data file (e.g., for external weights).
        enable_etdump: If true, enables an ETDump which can store profiling information.
        debug_buffer_size: If non-zero, enables a debug buffer for intermediate results.

    Returns:
        An ExecuTorchModule ready for execution.
    """
    ...

@experimental("This API is experimental and subject to change without notice.")
def _load_bundled_program_from_buffer(
    buffer: bytes, non_const_pool_size: int = ...
) -> BundledModule:
    """
    .. warning::

        This API is experimental and subject to change without notice.
    """
    ...

@experimental("This API is experimental and subject to change without notice.")
def _load_program(
    path: str,
    enable_etdump: bool = False,
    debug_buffer_size: int = 0,
    program_verification: Verification = Verification.Minimal,
    data_path: Optional[str] = None,
    backend_options: Dict[str, Dict[str, Union[bool, int, str]]] = ...,
) -> ExecuTorchProgram: ...
@experimental("This API is experimental and subject to change without notice.")
def _load_program_from_buffer(
    buffer: bytes,
    enable_etdump: bool = False,
    debug_buffer_size: int = 0,
    program_verification: Verification = Verification.Minimal,
    data_path: Optional[str] = None,
    backend_options: Dict[str, Dict[str, Union[bool, int, str]]] = ...,
) -> ExecuTorchProgram: ...
@experimental("This API is experimental and subject to change without notice.")
def _is_available(backend_name: str) -> bool:
    """
    .. warning::

        This API is experimental and subject to change without notice.
    """
    ...

@experimental("This API is experimental and subject to change without notice.")
def _set_option(
    backend_name: str, options: Dict[str, Union[bool, int, str]]
) -> None: ...
@experimental("This API is experimental and subject to change without notice.")
def _get_option(
    backend_name: str, options: Dict[str, Union[bool, int, str]]
) -> Dict[str, Union[bool, int, str]]: ...
@experimental("This API is experimental and subject to change without notice.")
def _get_operator_names() -> List[str]:
    """
    .. warning::

        This API is experimental and subject to change without notice.
    """
    ...

@experimental("This API is experimental and subject to change without notice.")
def _get_registered_backend_names() -> List[str]:
    """
    .. warning::

        This API is experimental and subject to change without notice.
    """
    ...

@experimental("This API is experimental and subject to change without notice.")
def _create_profile_block(name: str) -> None:
    """
    .. warning::

        This API is experimental and subject to change without notice.
    """
    ...

@experimental("This API is experimental and subject to change without notice.")
def _dump_profile_results() -> bytes:
    """
    .. warning::

        This API is experimental and subject to change without notice.
    """
    ...

@experimental("This API is experimental and subject to change without notice.")
def _reset_profile_results() -> None:
    """
    .. warning::

        This API is experimental and subject to change without notice.
    """
    ...

@experimental("This API is experimental and subject to change without notice.")
def _unsafe_reset_threadpool(num_threads: int) -> None:
    """Sets the number of threads in the CPU thread pool.

    Call it before loading methods. A method loaded earlier keeps its XNNPACK
    parts on the old thread pool until the method is destroyed, while its other
    kernels use the new count and its ``CpuBackend`` parts fail to run. A
    ``Program`` from ``executorch.runtime`` and an ``ExecuTorchModule`` keep the
    methods they loaded, so load the method from a new one to use the new count.
    Calling it while a ``CpuBackend`` part is loading or running is not safe.
    A count of 0, or the current count, changes nothing.

    .. warning::

        This API is experimental and subject to change without notice.
    """
    ...

@experimental("This API is experimental and subject to change without notice.")
def _threadpool_get_thread_count() -> int:
    """
    .. warning::

        This API is experimental and subject to change without notice.
    """
    ...

class _CudaStream:
    """A non-blocking CUDA stream on ``device`` (-1: current device). Only with
    CUDA; use executorch.runtime.cuda.Stream.
    """

    def __init__(self, device: int) -> None: ...
    @property
    def handle(self) -> int: ...
    @property
    def device(self) -> int: ...
    def close(self) -> None: ...

class _CallerStreamScope:
    """Selects a CUDA stream for this thread's delegates. Only with CUDA.

    Use executorch.runtime.cuda.stream.
    """

    def __init__(self, stream: Union[_CudaStream, int]) -> None: ...
    can_check_device: ClassVar[bool]
    def __enter__(self) -> None: ...
    def __exit__(self, *args: Any) -> None: ...

def _empty_cache() -> None:
    """Gives memory the CUDA allocator's pools hold unused back to the GPU. Only
    with CUDA; use executorch.runtime.cuda.empty_cache.
    """
    ...
