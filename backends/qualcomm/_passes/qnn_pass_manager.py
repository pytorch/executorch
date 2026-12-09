# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import functools
import inspect
from collections import OrderedDict
from typing import Callable, Dict, List, Optional, Set

from executorch.backends.qualcomm._passes import (
    AnnotateAvgPool1D,
    AnnotateGetAttr,
    AnnotateQuantAttrs,
    AnnotateStack,
    AnnotateUnbind,
    CanonicalizeConv,
    ConstantFolding,
    ConvertBmmToMatmul,
    ConvertComplexStft,
    ConvertFullLikeToFull,
    ConvertLinearToConv2d,
    ConvertMhaToSha,
    ConvertSquareToPow,
    DecomposeAcos,
    DecomposeAddmm,
    DecomposeAny,
    DecomposeAsStrided,
    DecomposeAtan2,
    DecomposeBinaryAlpha,
    DecomposeCDist,
    DecomposeColIm,
    DecomposeDiagonal,
    DecomposeDivMode,
    DecomposeEinsum,
    DecomposeEmpty,
    DecomposeExpM1,
    DecomposeFill,
    DecomposeGlu,
    DecomposeHyperbolicVariants,
    DecomposeLinalgVectorNorm,
    DecomposeLogVariants,
    DecomposeMaxPool3d,
    DecomposeMinMaxDim,
    DecomposePad,
    DecomposePDist,
    DecomposeRemainder,
    DecomposeRoll,
    DecomposeSelectScatter,
    DecomposeSilu,
    DecomposeTan,
    DecomposeThreshold,
    DecomposeTriu,
    DecomposeTrunc,
    DecomposeVar,
    DecomposeWrapWithAutocast,
    ExpandBroadcastTensorShape,
    FixedLinearKeepDim,
    FoldParameterSplits,
    FoldQDQ,
    FuseBatchNormWithConv,
    FuseConsecutiveCast,
    FuseConsecutiveReshape,
    FuseConsecutiveTranspose,
    I64toI32,
    InsertCastForFpActQuantizedWeight,
    InsertIOQDQ,
    InsertRequantize,
    InsertReshapeForReduceOps,
    LayoutTransform,
    LiftConstantScalarOperands,
    RecomposePadMaxPool2d,
    RecomposePixelUnshuffle,
    RecomposeRmsNorm,
    Remove0DTensor,
    RemoveRedundancy,
    ReplaceArangeArgs,
    ResolveDebugHandle,
    TagQuantIO,
)
from executorch.backends.qualcomm.serialization.qc_schema import (
    QnnExecuTorchBackendType,
)
from executorch.backends.qualcomm.utils.constants import (
    QCOM_PASS_ACTIVATE_KEY,
    QCOM_PASS_ARGS_KWARGS_DEFAULTS_KEY,
)
from executorch.backends.transforms.decompose_sdpa import (
    DecomposeScaledDotProductAttention,
)
from executorch.backends.transforms.replace_inplace_ops import ReplaceInplaceOpsPass
from executorch.backends.transforms.utils import reserve_node_names
from executorch.exir import ExportedProgram
from executorch.exir.pass_manager import PassManager
from executorch.exir.program._program import (
    _get_updated_graph_signature,
    lift_constant_tensor_pass,
)
from torch.fx import GraphModule


class QnnPassManager(PassManager):

    def _transform(self, graph_module: GraphModule):
        reserve_node_names(graph_module)
        return self(graph_module).graph_module

    def _reset(self):
        """Reset to avoid accumulation when the same pass manager instance is reused."""
        self.passes = []
        self.constraints = []

    @classmethod
    def get_default_pass_activations(cls):
        """Return default pass classes and their activation status.

        This is a classmethod that can be invoked without instantiating the
        pass manager, e.g. ``QnnHtpPassManager.get_default_pass_activations()``.

        Returns:
            list[tuple[type[ExportPass], bool]]: Each tuple is
                ``(PassClass, is_active)``. Active passes run by default in
                :meth:`get_capture_program_passes`; inactive ones (e.g.
                ``ConvertBmmToMatmul``, ``TagQuantIO``) are registered but
                skipped unless explicitly enabled via a *passes_job* override.

        Note:
            Subclasses should override this method to add backend-specific
            passes via ``super().get_default_pass_activations()`` + extend.
        """
        return [
            (AnnotateAvgPool1D, True),
            (AnnotateGetAttr, True),
            (AnnotateQuantAttrs, True),
            (AnnotateStack, True),
            (AnnotateUnbind, True),
            (CanonicalizeConv, True),
            (ConstantFolding, True),
            (ConvertBmmToMatmul, False),
            (ConvertFullLikeToFull, True),
            (ConvertLinearToConv2d, False),
            (DecomposeAcos, True),
            (DecomposeAddmm, True),
            (DecomposeAny, True),
            (DecomposeAtan2, True),
            (DecomposeColIm, True),
            (DecomposePDist, True),
            (DecomposeDiagonal, True),
            (DecomposeDivMode, True),
            (DecomposeHyperbolicVariants, True),
            (DecomposeLogVariants, True),
            (DecomposeMaxPool3d, True),
            (DecomposeMinMaxDim, True),
            (DecomposePad, True),
            (DecomposeRemainder, True),
            (DecomposeTan, True),
            (DecomposeTrunc, True),
            (ExpandBroadcastTensorShape, True),
            (FixedLinearKeepDim, True),
            (FoldQDQ, True),
            (FuseBatchNormWithConv, True),
            (FuseConsecutiveReshape, True),
            (I64toI32, True),
            (InsertCastForFpActQuantizedWeight, True),
            (LayoutTransform, True),
            (RecomposePadMaxPool2d, True),
            (RecomposePixelUnshuffle, True),
            (RecomposeRmsNorm, True),
            (Remove0DTensor, True),
            (RemoveRedundancy, True),
            (TagQuantIO, False),
            (ResolveDebugHandle, True),
        ]

    @classmethod
    def get_annotation_passes(cls, convert_linear_to_conv2d: bool = False):
        """Return annotation pipeline pass classes. Override in subclasses to add backend-specific passes."""
        passes = [
            RemoveRedundancy,
            FoldParameterSplits,
            # Retraced autocast regions may emit ops that the passes below decompose.
            DecomposeWrapWithAutocast,
            # Must run before DecomposeDiagonal and DecomposeSelectScatter.
            ReplaceInplaceOpsPass,
            RecomposePixelUnshuffle,
            RecomposeRmsNorm,
            ReplaceArangeArgs,
            DecomposeAcos,
            DecomposeAddmm,
            DecomposeAsStrided,
            DecomposeAtan2,
            DecomposeBinaryAlpha,
            DecomposeCDist,
            DecomposePDist,
            DecomposeDiagonal,
            DecomposeDivMode,
            DecomposeMaxPool3d,
            DecomposePad,
            DecomposeScaledDotProductAttention,
            DecomposeRoll,
            DecomposeSilu,
            DecomposeTan,
            DecomposeThreshold,
            DecomposeTriu,
            DecomposeTrunc,
            DecomposeVar,
            DecomposeEinsum,
            DecomposeEmpty,
            DecomposeExpM1,
            DecomposeFill,
            DecomposeGlu,
            DecomposeHyperbolicVariants,
            DecomposeRemainder,
            DecomposeSelectScatter,
            DecomposeLinalgVectorNorm,
            DecomposeLogVariants,
            LiftConstantScalarOperands,
            InsertReshapeForReduceOps,
        ]

        if convert_linear_to_conv2d:
            passes.append(ConvertLinearToConv2d)

        return passes

    @classmethod
    def get_export_passes(cls):
        """Return export pipeline pass classes. Override in subclasses to add backend-specific passes."""
        passes = [
            DecomposeWrapWithAutocast,
            ConvertComplexStft,
            DecomposeAsStrided,
            DecomposeBinaryAlpha,
            DecomposeCDist,
            DecomposePDist,
            DecomposePad,
            DecomposeScaledDotProductAttention,
            DecomposeRoll,
            DecomposeSelectScatter,
            DecomposeThreshold,
            DecomposeTriu,
            DecomposeLinalgVectorNorm,
            DecomposeEmpty,
            DecomposeExpM1,
            DecomposeFill,
            DecomposeVar,
            ConvertSquareToPow,
            LiftConstantScalarOperands,
            InsertReshapeForReduceOps,
        ]
        return passes

    @classmethod
    def get_preprocess_passes(
        cls,
        use_mha2sha: bool = False,
    ):
        """Return preprocess pipeline pass classes. Override in subclasses to add backend-specific passes."""
        passes = [
            FoldQDQ,
            ConvertMhaToSha,
            InsertRequantize,
            InsertIOQDQ,
            LayoutTransform,
            FuseConsecutiveCast,
            FuseConsecutiveTranspose,
        ]
        if not use_mha2sha:
            passes.remove(ConvertMhaToSha)
        return passes

    @classmethod
    def get_passes_dependency_for_capture_program(cls):
        """Return ordering constraints between edge-program passes.

        This is a classmethod that can be invoked without instantiating the
        pass manager, e.g. ``QnnHtpPassManager.get_passes_dependency_for_capture_program()``.

        Each entry maps a pass class to the list of passes that must run
        **before** it. These constraints are resolved by
        :meth:`get_to_edge_transform_passes` via
        ``PassManager.solve_constraints()``.

        Returns:
            dict[type[ExportPass], list[type[ExportPass]]]: Mapping from a
                pass to its prerequisite passes.

        Note:
            Subclasses should override this method to add backend-specific
            dependencies via
            ``super().get_passes_dependency_for_capture_program()`` + update.
        """
        return {
            AnnotateAvgPool1D: [RemoveRedundancy],
            AnnotateGetAttr: [
                CanonicalizeConv,
                ConvertLinearToConv2d,
                I64toI32,
                LayoutTransform,
            ],
            AnnotateQuantAttrs: [
                ConvertBmmToMatmul,
                RecomposePixelUnshuffle,
                RemoveRedundancy,
            ],
            AnnotateStack: [RemoveRedundancy],
            AnnotateUnbind: [RemoveRedundancy],
            CanonicalizeConv: [FoldQDQ, FuseBatchNormWithConv],
            ConstantFolding: [LayoutTransform],
            ConvertBmmToMatmul: [RecomposePixelUnshuffle],
            ConvertLinearToConv2d: [FoldQDQ],
            DecomposeAcos: [RemoveRedundancy],
            DecomposeAddmm: [RemoveRedundancy],
            DecomposeAny: [RemoveRedundancy],
            DecomposeAtan2: [RemoveRedundancy],
            DecomposeColIm: [FoldQDQ],
            FuseBatchNormWithConv: [FoldQDQ],
            FuseConsecutiveReshape: [FoldQDQ],
            DecomposePDist: [RemoveRedundancy],
            DecomposeDiagonal: [RemoveRedundancy],
            DecomposeDivMode: [RemoveRedundancy],
            DecomposeFill: [RemoveRedundancy],
            DecomposeHyperbolicVariants: [RemoveRedundancy],
            DecomposeLogVariants: [RemoveRedundancy],
            DecomposeMaxPool3d: [RemoveRedundancy],
            DecomposePad: [RemoveRedundancy],
            DecomposeRemainder: [RemoveRedundancy],
            DecomposeTan: [RemoveRedundancy],
            DecomposeTrunc: [RemoveRedundancy],
            ExpandBroadcastTensorShape: [FoldQDQ],
            FixedLinearKeepDim: [FoldQDQ],
            FoldQDQ: [AnnotateQuantAttrs, AnnotateStack, AnnotateUnbind],
            I64toI32: [
                LiftConstantScalarOperands,
                RemoveRedundancy,
            ],
            InsertCastForFpActQuantizedWeight: [FoldQDQ, LayoutTransform],
            LayoutTransform: [
                AnnotateQuantAttrs,
                # conv1d is rewritten into conv2d, so it has to be canonicalized
                # before the layout annotation the rewritten node inherits
                CanonicalizeConv,
                ExpandBroadcastTensorShape,
                FixedLinearKeepDim,
            ],
            RecomposePadMaxPool2d: [DecomposeMaxPool3d, FoldQDQ],
            RecomposePixelUnshuffle: [RemoveRedundancy],
            RecomposeRmsNorm: [RemoveRedundancy],
            TagQuantIO: [LayoutTransform],
            ResolveDebugHandle: [TagQuantIO],
        }

    @classmethod
    def _get_terminal_passes(cls):
        return [ResolveDebugHandle]

    @staticmethod
    def _pass_class(p):
        return p.func if isinstance(p, functools.partial) else p

    @classmethod
    def _before(cls, this, that):
        # torch's this_before_that_pass_constraint compares passes with !=,
        # which a functools.partial key never matches.
        this, that = cls._pass_class(this), cls._pass_class(that)
        return lambda a, b: (
            cls._pass_class(a) is not that or cls._pass_class(b) is not this
        )

    @classmethod
    def _move_to_end(cls, passes, classes):
        last = [p for c in classes for p in passes if cls._pass_class(p) is c]
        return [p for p in passes if p not in last] + last

    @classmethod
    def _move_terminal_passes_to_end(cls, passes):
        return cls._move_to_end(passes, cls._get_terminal_passes())

    def _check_dep_table(self, dep_table: Dict, passes_job: OrderedDict) -> None:
        """Lets a subclass reject a dep_table that orders an active pass of
        passes_job in a way the manager overrides."""

    @classmethod
    def get_capture_program_passes(cls):
        """Build an ordered mapping of passes with activation flags and init defaults.

        This is a classmethod that can be invoked without instantiating the
        pass manager, e.g. ``QnnHtpPassManager.get_capture_program_passes()``.

        Introspects each pass's ``__init__`` signature to extract default
        keyword arguments, which are later used by
        :meth:`get_to_edge_transform_passes` to instantiate active passes.

        Returns:
            OrderedDict[type[ExportPass], dict]: Keys are pass classes; values
                contain ``QCOM_PASS_ACTIVATE_KEY`` (bool) and
                ``QCOM_PASS_ARGS_KWARGS_DEFAULTS_KEY`` (dict of param defaults).
        """
        passes = OrderedDict()
        for p, act in cls.get_default_pass_activations():
            init_signature = inspect.signature(p.__init__)

            args_kwargs_defaults = {
                k: v.default if v.default is not inspect.Parameter.empty else None
                for k, v in init_signature.parameters.items()
                if k != "self"
            }

            passes[p] = {
                QCOM_PASS_ACTIVATE_KEY: act,
                QCOM_PASS_ARGS_KWARGS_DEFAULTS_KEY: args_kwargs_defaults,
            }

        return passes

    # TODO: Move these passes into qnn_partitioner and qnn_preprocess to
    # prevent users from needing to call custom APIs like capture_program
    def get_to_edge_transform_passes(
        self,
        exported_program: ExportedProgram,
        passes_job: OrderedDict = None,
        dep_table: Dict = None,
        compiler_specs=None,
        skip_node_id_set: set = None,
        skip_node_op_set: set = None,
        convert_linear_to_conv2d: bool = False,
    ):
        self._reset()
        passes_job = (
            passes_job if passes_job is not None else self.get_capture_program_passes()
        )
        if convert_linear_to_conv2d and isinstance(
            passes_job.get(ConvertLinearToConv2d), dict
        ):
            passes_job[ConvertLinearToConv2d][QCOM_PASS_ACTIVATE_KEY] = True
        dep_table = (
            dep_table
            if dep_table is not None
            else self.get_passes_dependency_for_capture_program()
        )
        self._check_dep_table(dep_table, passes_job)
        for that, these in dep_table.items():
            for this in these:
                self.add_constraint(self._before(this, that))
        for p in passes_job:
            self.add_pass(p)
        self.solve_constraints()

        active_passes = self._get_active_edge_passes(passes_job)
        self._reset()
        for p in active_passes:
            kwargs = passes_job[p][QCOM_PASS_ARGS_KWARGS_DEFAULTS_KEY]
            if "edge_program" in kwargs:
                kwargs["edge_program"] = exported_program
            # the shared backends/transforms passes name it `exported_program`
            if "exported_program" in kwargs:
                kwargs["exported_program"] = exported_program
            if "compiler_specs" in kwargs:
                kwargs["compiler_specs"] = compiler_specs
            if "skip_node_id_set" in kwargs:
                kwargs["skip_node_id_set"] = skip_node_id_set
            if "skip_node_op_set" in kwargs:
                kwargs["skip_node_op_set"] = skip_node_op_set
            self.add_pass(p(**kwargs))
        return self.passes

    def _invalid_passes_job(self, problem: str) -> ValueError:
        # Only the active passes listed in passes_job run, so this is most
        # often a job that lists only the passes to change.
        return ValueError(
            f"{problem} Start passes_job from "
            f"{type(self).__name__}.get_capture_program_passes() and edit it "
            "in place."
        )

    def _get_active_edge_passes(self, passes_job: OrderedDict) -> List[Callable]:
        # Check the job before building any pass, since building reads the
        # rest of each active entry.
        for p in self.passes:
            if not isinstance(self._pass_class(p), type):
                raise self._invalid_passes_job(
                    "passes_job is keyed by pass class, or a functools.partial of "
                    f"one, not by {p!r}."
                )
            if (
                not isinstance(passes_job[p], dict)
                or QCOM_PASS_ACTIVATE_KEY not in passes_job[p]
            ):
                raise self._invalid_passes_job(
                    f"The entry of {getattr(p, '__name__', p)} is not a dict with the "
                    f"{QCOM_PASS_ACTIVATE_KEY} key."
                )
        passes = [p for p in self.passes if passes_job[p][QCOM_PASS_ACTIVATE_KEY]]
        active = {self._pass_class(p) for p in passes}
        missing = [p.__name__ for p in self._get_terminal_passes() if p not in active]
        if missing:
            raise self._invalid_passes_job(
                f"passes_job must turn on {' and '.join(missing)}."
            )
        for p in passes:
            if not isinstance(
                passes_job[p].get(QCOM_PASS_ARGS_KWARGS_DEFAULTS_KEY), dict
            ):
                raise self._invalid_passes_job(
                    f"The entry of {getattr(p, '__name__', p)} has no "
                    f"{QCOM_PASS_ARGS_KWARGS_DEFAULTS_KEY} to build it from."
                )
        return self._move_terminal_passes_to_end(passes)

    def _instantiate_passes(self, pass_classes, **available_kwargs):
        """Instantiate pass classes, injecting only kwargs each __init__ accepts."""
        self._reset()
        for p_cls in pass_classes:
            init_params = inspect.signature(p_cls.__init__).parameters
            kwargs = {k: v for k, v in available_kwargs.items() if k in init_params}
            self.add_pass(p_cls(**kwargs))

    def transform_for_annotation_pipeline(
        self,
        graph_module: GraphModule,
        convert_linear_to_conv2d: bool = False,
        linear_node_names: Optional[Set[str]] = None,
    ):
        # convert_linear_to_conv2d converts every linear; otherwise only the
        # linears in linear_node_names are converted.
        selected_linears = None if convert_linear_to_conv2d else linear_node_names
        self._instantiate_passes(
            self.get_annotation_passes(
                convert_linear_to_conv2d=convert_linear_to_conv2d
                or bool(selected_linears),
            ),
            quantization_capture=True,
            linear_node_names=selected_linears,
        )
        return self._transform(graph_module)

    def transform_for_export_pipeline(
        self,
        exported_program: ExportedProgram,
    ):
        self._instantiate_passes(
            self.get_export_passes(),
            edge_program=exported_program,
            quantization_capture=True,
        )
        self._transform(exported_program.graph_module)
        ep = lift_constant_tensor_pass(exported_program)
        return ep

    def transform_for_to_edge_pipeline(
        self,
        exported_program: ExportedProgram,
        passes_job: OrderedDict = None,
        dep_table: Dict = None,
        convert_linear_to_conv2d: bool = False,
        compiler_specs=None,
        skip_node_id_set: set = None,
        skip_node_op_set: set = None,
    ):
        transform_passes = self.get_to_edge_transform_passes(
            exported_program,
            passes_job=passes_job,
            dep_table=dep_table,
            compiler_specs=compiler_specs,
            skip_node_id_set=skip_node_id_set,
            skip_node_op_set=skip_node_op_set,
            convert_linear_to_conv2d=convert_linear_to_conv2d,
        )
        for p in transform_passes:
            p(exported_program.graph_module)
        lift_constant_tensor_pass(exported_program)
        exported_program._graph_signature = _get_updated_graph_signature(
            exported_program.graph_signature,
            exported_program.graph_module,
        )
        exported_program._validate()

        return exported_program

    def transform_for_preprocess_pipeline(
        self,
        exported_program: ExportedProgram,
        use_mha2sha=False,
    ):
        self._instantiate_passes(
            self.get_preprocess_passes(use_mha2sha),
            edge_program=exported_program,
            force_fold=True,
            insert_permute=True,
        )
        self._transform(exported_program.graph_module)
        exported_program._graph_signature = _get_updated_graph_signature(
            exported_program.graph_signature,
            exported_program.graph_module,
        )
        return exported_program.graph_module


@functools.lru_cache(maxsize=1)
def _get_backend_pass_manager_map():
    """Lazy import to avoid circular dependencies with backend subclasses."""
    from executorch.backends.qualcomm._passes.backends.gpu.qnn_gpu_pass_manager import (
        QnnGpuPassManager,
    )
    from executorch.backends.qualcomm._passes.backends.htp.qnn_htp_pass_manager import (
        QnnHtpPassManager,
    )
    from executorch.backends.qualcomm._passes.backends.lpai.qnn_lpai_pass_manager import (
        QnnLpaiPassManager,
    )

    return {
        QnnExecuTorchBackendType.kGpuBackend: QnnGpuPassManager,
        QnnExecuTorchBackendType.kHtpBackend: QnnHtpPassManager,
        QnnExecuTorchBackendType.kLpaiBackend: QnnLpaiPassManager,
    }


def get_qnn_pass_manager_cls(
    backend_type: QnnExecuTorchBackendType = QnnExecuTorchBackendType.kHtpBackend,
) -> type[QnnPassManager]:
    """Return the QnnPassManager subclass for the given backend type.

    Use this to call classmethods (e.g. ``get_capture_program_passes``,
    ``get_passes_dependency_for_capture_program``) without instantiation.

    Args:
        backend_type: The QNN backend to target. Defaults to kHtpBackend.

    Returns:
        The QnnPassManager subclass (not an instance) for the requested
        backend. Unrecognized backend types fall back to the base
        QnnPassManager.
    """
    return _get_backend_pass_manager_map().get(backend_type, QnnPassManager)
