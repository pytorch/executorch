# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-unsafe
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Union

import torch

from executorch.exir.dynamic_shape import DynamicMemoryPlanningMode
from executorch.exir.pass_manager import PassType
from executorch.exir.passes import MemoryPlanningPass, ToOutVarPass
from executorch.exir.passes.propagate_device_config import PropagateDeviceConfig
from executorch.exir.passes.sym_shape_eval_pass import ConstraintBasedSymShapeEvalPass
from executorch.exir.tracer import ExirDynamoConfig
from torch.fx._compatibility import compatibility


@compatibility(is_backward_compatible=False)
@dataclass
class CaptureConfig:
    pt2_mode: bool = True
    enable_functionalization: bool = True
    enable_dynamic_shape: bool = False  # This flag does nothing if enable_aot is True
    enable_aot: bool = (
        False  # When it's true it implies automatic dynamic shapes via default dynamo config
    )
    _dynamo_config: "ExirDynamoConfig" = field(default_factory=ExirDynamoConfig)
    _unlift: bool = False  # This flag does nothing if enable_aot is False.
    _use_old_decomp_table: bool = False


@compatibility(is_backward_compatible=False)
@dataclass
class EdgeCompileConfig:
    # TODO(qihan): remove ability to opt out
    _check_ir_validity: bool = True
    # TODO(gasoonjia): remove this
    _skip_dim_order: bool = False
    # Allow core ATen ops check to be skipped for certain ops, but continue with the rest of the checks.
    # Note: only use this for core ATen ops that are missing decompositions. This is temporary,
    # enabling verification on the rest of the program until decomposition coverage is improved.
    _core_aten_ops_exception_list: List[torch._ops.OpOverload] = field(
        default_factory=list
    )
    # Allow ops to be preserved in the graph, i.e., prevent them from being decomposed.
    # These may be core or non-core ATen ops; custom ops should not be here.
    preserve_ops: List[torch.torch._ops.OpOverload] = field(default_factory=list)


@compatibility(is_backward_compatible=False)
@dataclass
class ExecutorchBackendConfig:
    passes: List[PassType] = field(default_factory=list)

    # A single memory planning pass can be defined for all the programs in the
    # EdgeProgramManager or can be defined per program.
    memory_planning_pass: Union[PassType, Dict[str, PassType]] = MemoryPlanningPass()

    # A single propagate device config can be defined for all the programs in the
    # EdgeProgramManager or can be defined per program.
    propagate_device_config: Union[
        PropagateDeviceConfig, Dict[str, PropagateDeviceConfig]
    ] = field(default_factory=PropagateDeviceConfig)

    to_out_var_pass: PassType = ToOutVarPass(ignore_to_out_var_failure=False)
    dynamic_memory_planning_mode: DynamicMemoryPlanningMode = (
        DynamicMemoryPlanningMode.UPPER_BOUND
    )
    emit_stacktrace: bool = False

    # Whether to move delegate data blobs from the Program into separate
    # segments, rather than encoding those blobs in the flatbuffer data.
    # This makes it possible to free those blobs at runtime.
    extract_delegate_segments: bool = True

    # When extracting segments, the starting offset of each segment will be
    # aligned to this value (in bytes). Must be a power of two.
    segment_alignment: int = 128

    # If provided, the minimum alignment of tensor buffers in the program. Must
    # be a power of 2. If not provided, uses the value in the schema file.
    constant_tensor_alignment: Optional[int] = None

    # If provided, the minimum alignment of delegate data in the program. Must
    # be a power of 2. If not provided, uses the value in the schema file.
    delegate_alignment: Optional[int] = None

    # A single sym shape eval pass can be defined for all the programs in the
    # EdgeProgramManager or can be defined per program.
    sym_shape_eval_pass: Union[PassType, Dict[str, PassType]] = (
        ConstraintBasedSymShapeEvalPass()
    )

    # If provided, the upper bound to use for data-dependent sizes (e.g. from
    # .item() or nonzero) that have no upper bound, so that they can still be
    # memory planned. If not provided, such sizes raise an error during
    # to_executorch(). At runtime, a size larger than this bound fails with an
    # error when the output tensor is resized.
    unbacked_symint_upper_bound: Optional[int] = None

    # If set to true, view_copy operations will be converted to lightweight
    # view operations in the ET runtime
    # Moreover, static views will be elided from the ExecuTorch graph
    remove_view_copy: bool = True

    # Bool: if True, all constant tensors will be stored in a separate file. If False,
    #       all constant tensors will be stored in the PTE file.
    # Callable: a function from torch.fx.Node to Optional[str]. This will be called for each
    #       placeholder (constant tensor) node, and if it returns a string, that node will be
    #       tagged with the string. If None, the constant tensor is stored in the PTE file.
    #       Otherwise, it is stored in a file named by the string. E.g., a function
    #       lambda x: "model_weights" will save all constants into a file "model_weights.ptd".
    external_constants: Union[bool, Callable[[torch.fx.Node], Optional[str]]] = False

    # If set to true, all trainable weights will be stored in a separate file,
    # external to the PTE file.
    external_mutable_weights: bool = False

    # If set to true, all mutable buffers will have their fully qualified names
    # serialized in the PTE file. Its value is ignored if mutable buffers are not
    # memory planned as the names must be serialized in that case.
    emit_mutable_buffer_names: bool = False

    # If set to true, we run quant fusion and constant propagation passes
    do_quant_fusion_and_const_prop: bool = False

    # If set to true, a transpose of a weight, such as the one each Linear layer
    # adds, is computed once at export time instead of at every inference. A
    # transpose is not folded when another constant input, or a tensor that a
    # constant method returns, holds the same bytes, since the program would
    # then store a second copy. Nothing is folded when external_constants is
    # set. The fold runs first, so every pass in to_executorch, including
    # `passes`, and the lowered program see a folded weight as a new constant,
    # with no transpose. During export each folded weight is held twice, so
    # peak memory grows by about the size of the folded weights. Once a
    # to_executorch call has folded a transpose, calling to_executorch again on
    # the same EdgeProgramManager with this set to false, or with
    # external_constants, raises a RuntimeError. Copy the manager first.
    fold_constant_transposes: bool = False

    # Experimental: If set to true, we run a pass to reinplace ops in the graph.
    run_reinplace_pass: bool = False

    # When True, memory planning partitions specs by device and runs the
    # algorithm independently per device, producing separate buffers for CPU
    # vs. accelerator memory.  This is the default: device (e.g. CUDA) delegate
    # inputs/outputs are planned into real accelerator memory, and
    # PropagateDevicePass inserts explicit h2d/d2h copies at delegate
    # boundaries.  Set to False to fall back to the legacy behavior where all
    # tensors are planned into CPU memory regardless of device.
    enable_non_cpu_memory_planning: bool = True

    # Add ops to the set of re-inplace ops to be used by the reinplace pass.
    # Re-inplace pass checks the eligibility of an op to be re-inplaced and
    # memory planning pass allcoates the output buffer of the op to be the same
    # as the input buffer.
    reinplace_extra_ops: Optional[FrozenSet[Any]] = None
