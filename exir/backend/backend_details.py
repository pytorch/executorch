# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
from abc import ABC, abstractmethod
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from typing import Any, Dict, List, Optional, Tuple, Union

from executorch.exir._serialize._named_data_store import NamedDataStoreOutput
from executorch.exir._warnings import experimental

from executorch.exir.backend.compile_spec_schema import CompileSpec
from torch.export.exported_program import ExportedProgram


@dataclass(frozen=True)
class PartitionInfo:
    """Method name, index within that method, and total partitions in this lowering batch."""

    method_name: str = "forward"
    index: int = 0
    count: int = 1


_current_partition = ContextVar(
    "executorch_preprocess_partition", default=PartitionInfo()
)


def get_partition_info() -> PartitionInfo:
    return _current_partition.get()


@contextmanager
def _partition_scope(method_name: str, index: int, count: int):
    token = _current_partition.set(PartitionInfo(method_name, index, count))
    try:
        yield
    finally:
        _current_partition.reset(token)


def enforcedmethod(func):
    func.__enforcedmethod__ = True
    return func


@experimental("This API is experimental and subject to change without notice.")
@dataclass
class DelegateScratchSpec:
    """A scratch buffer the delegate needs for the duration of one execute() call.

    The memory planner places these in the arena and may reuse the bytes for
    anything whose lifetime does not overlap the delegate call. They arrive at
    ``execute()`` through ``BackendExecutionContext::scratch_buffers()``, which
    documents the contract the backend must honor, including the fact that no
    absolute alignment is guaranteed.

    Which memory pool a buffer lands in is a property of the target rather than
    of the backend, so it is not expressed here. An integrator who needs
    scratch in a particular pool sets ``mem_id`` on the spec from their own
    memory planning pass, and ``label`` is how they tell the buffers apart:
    the backend says what a buffer is for, the integrator decides where that
    belongs. Labels are descriptive rather than identifying, so two buffers
    may share one and land in the same pool without being the same buffer.
    """

    nbytes: int
    label: str = ""

    def __post_init__(self) -> None:
        if self.nbytes <= 0:
            raise ValueError(
                f"Scratch buffer size must be positive, got {self.nbytes} bytes."
            )


@dataclass
class PreprocessResult:
    processed_bytes: bytes = bytes()
    debug_handle_map: Optional[Union[Dict[int, Tuple[int]], Dict[str, Tuple[int]]]] = (
        None
    )
    # Data Store output created from NamedDataStore.

    # Named Data store contains all the named data that is stored in the PTE file,
    # but retrieveable by delegates via the NamedDataMap at runtime.
    data_store_output: Optional[NamedDataStoreOutput] = None

    # Optional delegate-specific information that will be added to the
    # lowered_module.meta field in the graph, but not directly serialized
    # into the PTE file.
    _delegate_info_meta: Optional[Any] = None

    # Scratch buffers the delegate needs at execute() time, memory planned into
    # the arena and delivered through BackendExecutionContext::scratch_buffers()
    # in this order. They are not arguments of the delegate call.
    scratch_specs: Optional[List[DelegateScratchSpec]] = None

    # Whether every call of this lowered module in a method may run on one
    # delegate handle, so the runtime initializes the backend once instead of
    # once per call. Set it only if execute(), in every runtime version of the
    # backend, reads its arguments again on every call, keeps nothing on the
    # handle that is tied to one call or that changes later results, and writes
    # outputs only into the output tensors it is given. Ignored when
    # scratch_specs is not empty, because the runtime keeps scratch on the
    # delegate and each call has its own.
    share_handle_across_calls: bool = False


"""
How to create a backend (for example, BackendWithCompilerDemo):
1. Create a python file, like backend_with_compiler_demo.py, with
a custom class BackendWithCompilerDemo, derived from BackendDetails.

How to use the backend (for example, BackendWithCompilerDemo):
2. Import this class, like
from executorch.exir.backend.backend_with_compiler_demo import BackendWithCompilerDemo
"""


class BackendDetails(ABC):
    """
    A base interface to lower the implementation to the according backend. With
    the decorators, this interface will be static, abstract and all inheritances are
    enforced to implement this method.

    """

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)

        # Allow direct subclasses of BackendDetails
        if cls.__bases__ == (BackendDetails,):
            return

        # Forbid subclasses whose ANY parent is already a child of BackendDetails
        for base in cls.__bases__:
            if issubclass(base, BackendDetails) and base is not BackendDetails:
                raise TypeError(
                    f"ExecuTorch delegate doesn't support nested backend, '{base.__name__}' "
                    " should be a final backend implementation and should not be subclassed "
                    f"(attempted by '{cls.__name__}')."
                )

    @classmethod
    def copy_exported_program_for_preprocess(
        cls,
        edge_program: ExportedProgram,
        compile_specs: List[CompileSpec],
    ) -> ExportedProgram:
        """Return an isolated program for backend preprocessing."""
        return copy.deepcopy(edge_program)

    @staticmethod
    # all backends need to implement this method
    @enforcedmethod
    # it's a virtual method and inheritant class needs to implement the actual function
    @abstractmethod
    def preprocess(
        edge_program: ExportedProgram,
        compile_specs: List[CompileSpec],
    ) -> PreprocessResult:
        """
        Preprocesses an edge program and returns the preprocess result fo the given backend

        Args:
            edge_program: The original exported program. It will not be modified in place.
            compile_specs: List of values needed for compilation

        Returns:
            PreprocessResult: It wraps the following information:
                processed_bytes -> bytes: A compiled blob - a binary that can run the desired
                program in the backend.
                debug_handle_map (Optional[Dict[int, Tuple[int]]]): For profiling purposes, a
                map from the node_id  in the final graph (either EXIR or the user's self-defined
                IR) to debug handle id attached in the original exported program.
        """
        # Users should return a compiled blob - a binary that can run the desired
        # program in the backend.
        pass

    @classmethod
    def preprocess_multimethod(
        cls,
        edge_programs: Dict[str, List[ExportedProgram]],
        compile_specs: Dict[str, List[List[CompileSpec]]],
    ) -> Dict[str, list[PreprocessResult]]:
        """
        Runs preprocess on all partitioned Edge Programs across multiple methods. This allows
        backends to share information across partitioned graphs. Backend can serialize shared
        data by putting the shared data into the data_store_output of the preprocess results.
        This will record the shared data used by that specific partition.

        Default implementation is running the existing preprocess implementation on all

        Args:
            edge_programs: Dictionary mapping the method name to a list of all the partitioned
                           edge_programs from that method to be lowered.
            compile_specs: Dictionary mapping the method name to a list of compile_specs. The
                           list of compile specs maps directly to the list of edge_programs for the
                           same given method name i.e. edge_program[method_name][i] --> compile_specs[method_name][i]

        Returns:
            Dictionary mapping the method name to a list of PreprocessResults. The list of
            PreprocessResults maps directly to the list of edge_programs for the same given
            method name. i.e. edge_program[method_name][i] --> result[method_name][i]


        """
        partition_count = sum(len(programs) for programs in edge_programs.values())
        preprocess_results = {}
        for method_name, programs in edge_programs.items():
            assert (
                method_name in compile_specs
            ), f"Error: missing compile specs for {method_name}"
            compile_specs_for_method = compile_specs[method_name]
            assert len(compile_specs_for_method) == len(
                programs
            ), f"Error: method {method_name} has {len(programs)} partitions but only {len(compile_specs_for_method)}"
            results_for_method = []
            for index, (program, compile_spec_for_program) in enumerate(
                zip(programs, compile_specs_for_method)
            ):
                with _partition_scope(method_name, index, partition_count):
                    preprocess_result = cls.preprocess(
                        program, compile_spec_for_program
                    )
                results_for_method.append(preprocess_result)

            preprocess_results[method_name] = results_for_method

        return preprocess_results
