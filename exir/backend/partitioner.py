# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from abc import ABC, abstractmethod
from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Dict, List, Mapping, NamedTuple, Optional, Tuple, Union

import torch

from executorch.exir.backend.backend_details import enforcedmethod
from executorch.exir.backend.compile_spec_schema import CompileSpec
from executorch.exir.pass_manager import PassType
from torch.export import ExportedProgram


class DelegationSpec(NamedTuple):
    backend_id: str
    compile_specs: List[CompileSpec]


@dataclass
class PartitionResult:
    """
    tagged_exported_program: the graph with nodes that intend to be delegated containing a "DelegationSpec" metadata
    partition_tags: A dictionary that will be used to keep track of the tags and it's corresponding DelegationSpec. The tag is defined by users and used
    in the node.meta.
    """

    tagged_exported_program: ExportedProgram
    partition_tags: Dict[str, DelegationSpec]


class Partitioner(ABC):
    """
    Defines a callable interface for partitioning an exported program for
    backend delegation.
    A partitioner implementation would receive an exported program, determine what portions of
    the it can be delegated to certain backend (though a partitioner can target multiple
    backends as well), and return the PartitionResult including:
    - the same input module with specific nodes in the input graph tagged for delegation
    - the "partition_tags" to indicate how the tag is mapped to Delegation Spec.

    The nodes that intend to be delegated must be tagged (by setting
    node.meta["delegation_tag"]) and this tag must be provided in the
    `partition_tags` dictionary mapping to an instance of
    DelegationSpec(backend_id, method_compilation_spec). Each tag must represent
    a distinct submodule that we intend on lowering and should be fully contained.

    For details on method_compilation_spec see the to_backend API, as these objects follow
    the same format.

    Args:
        exported_program: An ExportedProgram in Edge dialect to be partitioned for backend delegation.
    """

    def __init__(
        self,
        spec: Mapping[Union[str, int, float, bool], object] = MappingProxyType({}),
    ):
        self._spec = spec

    def __call__(self, exported_program: ExportedProgram) -> PartitionResult:
        return self.partition(exported_program)

    @property
    def spec(self) -> Mapping[Union[str, int, float, bool], object]:
        return self._spec

    @enforcedmethod
    @abstractmethod
    def partition(self, exported_program: ExportedProgram) -> PartitionResult:
        """
        Returns the input exported program with newly created sub-Modules encapsulating
        specific portions of the input "tagged" for delegation.

        The specific implementation is free to decide how existing computation in the
        input exported program should be delegated to one or even more than one specific
        backends.

        The contract is stringent in that:
        * Each node that is intended to be delegated must be tagged
        * No change in the original input exported program (ExportedProgram) representation can take
        place other than adding sub-Modules for encapsulating existing portions of the
        input exported program and the associated metadata for tagging.

        Args:
            exported_program: An ExportedProgram in Edge dialect to be partitioned for backend delegation.

        Returns:
            PartitionResult: includes the tagged graph and the delegation spec to indicate what backend_id and compile_spec is used for each node and the tag created by the backend developers.
        """
        pass

    def ops_to_not_decompose(
        self,
        ep: ExportedProgram,
    ) -> Tuple[List[torch._ops.OpOverload], Optional[Callable[[torch.fx.Node], bool]]]:
        """
        Returns a list of operator names that should not be decomposed. When these ops are
        registered and the `to_backend` is invoked through to_edge_transform_and_lower it will be
        guaranteed that the program that the backend receives will not have any of these ops
        decomposed.

        to_edge_transform_and_lower calls this method at two stages, possibly more than once
        in each, and `ep.dialect` tells them apart. Each returned filter is only applied to
        the nodes of the `ep` passed to that same call, including those of the submodules of
        its top-level cond, map and scan ops.

        * During decomposition, on the ATen program (`ep.dialect == "ATEN"`). The list and
          the filter decide which nodes are kept whole. The filter is called on the top-level
          nodes in graph order first, then on the nodes of each cond, map and scan submodule in
          turn. Right after it accepts a node whose op is in the list, that node's
          target is replaced by an op of the same name in the `EDGE_DO_NOT_DECOMP` namespace,
          unless exir does not preserve that op (mutable and aliasing ops, and a few others
          such as `aten.add.Tensor`). The original target comes back when this partitioner's
          decomposition ends. So a filter that reads the targets of other nodes sees the
          `EDGE_DO_NOT_DECOMP` op, not the original one, for each node already replaced
          before it.
        * After lowering, on the EDGE program (`ep.dialect == "EDGE"`). A node still in the
          graph whose op is in this list, or in the list of an earlier partitioner for the
          same method, and that the filter accepts was neither decomposed nor delegated,
          and raises an error, except for some quantization ops and, when this call
          returns a filter, ops that exir does not preserve.

        Returns:
            List[torch._ops.OpOverload]: a list of operator names that should not be decomposed.
            Optional[Callable[[torch.fx.Node], bool]]]: an optional callable, acting as a filter, that users can provide
            which will be called for each node in the graph that users can use as a filter for certain
            nodes that should be continued to be decomposed even though the op they correspond to is
            in the list returned by ops_to_not_decompose.
        """
        return ([], None)

    def transform_passes(self, exported_program: ExportedProgram) -> List[PassType]:
        """Return passes to run on the edge program before partitioning.

        EXIR invokes this hook automatically from
        ``to_edge_transform_and_lower`` and runs the returned passes in the
        same slot as its ``transform_passes`` argument, after any passes the
        caller supplied there. Backend partitioners may override it to carry
        edge-dialect rewrites that must run before ``partition`` sees the
        graph, so callers do not have to thread backend-specific pass lists
        through every lowering call.

        When multiple partitioners are used for a method, their passes are
        concatenated in the order supplied to ``to_edge_transform_and_lower``.

        Args:
            exported_program (ExportedProgram): The ATen-dialect program being
                lowered, after ``transform_for_pre_decomposition`` has run and
                before default decompositions. Supplied because pass
                construction may depend on the graph.

        Returns:
            List[PassType]: Passes to run, in order. Empty by default.
        """
        return []

    def transform_for_pre_decomposition(
        self, exported_program: ExportedProgram
    ) -> ExportedProgram:
        """Transform an ATen program before default decompositions run.

        EXIR invokes this hook automatically from
        ``to_edge_transform_and_lower``. Backend partitioners may override it
        to apply transformations that must run before decomposition. Callers
        should use ``to_edge_transform_and_lower`` instead of invoking this
        method directly.

        When multiple partitioners are used for a method, their transforms run
        sequentially in the order supplied to ``to_edge_transform_and_lower``.

        Args:
            exported_program (ExportedProgram): The ATen-dialect program to
                transform.

        Returns:
            ExportedProgram: The transformed ATen-dialect program.

        """
        return exported_program
