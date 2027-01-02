# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2024-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import difflib
import json
import logging
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

from executorch.backends.arm._passes import (  # type: ignore[attr-defined]
    AccumulateIndexPutPass,
    BroadcastArgsPass,
    CanonicalizeGatherPass,
    CanonicalizeViewCopyPermutePass,
    CastInt64BuffersToInt32Pass,
    CastIntComparisonInputsPass,
    CastToInt32Pass,
    CastZeroDimInt64OperandsPass,
    ComputeConstantOpsAOTPass,
    ConstantFoldingPass,
    ControlFlowConstInlinePass,
    ConvertBoolSumPass,
    ConvertEluFamilyToEluPass,
    ConvertELUParamsPass,
    ConvertExpandCopyToRepeatPass,
    ConvertFullLikeToFullPass,
    ConvertInt64ConstOpsToInt32Pass,
    ConvertInt64OutputOpsToInt32Pass,
    ConvertMinMaxPass,
    ConvertMmToBmmPass,
    ConvertSplitToSlicePass,
    ConvertSqueezesToViewPass,
    ConvertToClampPass,
    DecomposeAcoshPass,
    DecomposeAdaptiveAvgPool2dPass,
    DecomposeAdaptiveMaxPool2dPass,
    DecomposeAddmmPass,
    DecomposeAddSubAlphaPass,
    DecomposeAnyPass,
    DecomposeAsinAndAcosPass,
    DecomposeAsinhPass,
    DecomposeAsStridedCopyPass,
    DecomposeAtanhPass,
    DecomposeAtanPass,
    DecomposeAvgPool2dPass,
    DecomposeBatchNormNoStatsPass,
    DecomposeBoolEqualityPass,
    DecomposeChooseQParamsSymmetricPass,
    DecomposeCoshPass,
    DecomposeCosineSimilarityPass,
    DecomposeCumsumPass,
    DecomposeDivPass,
    DecomposeDivTensorModePass,
    DecomposeDynamicAdaptiveAvgPool2dPass,
    DecomposeDynamicFullPass,
    DecomposeEinsumPass,
    DecomposeEluPass,
    DecomposeEmbeddingPass,
    DecomposeErfinvPass,
    DecomposeExpm1Pass,
    DecomposeFlipPass,
    DecomposeFloorDividePass,
    DecomposeGatedDeltaRulePass,
    DecomposeGeluPass,
    DecomposeGluPass,
    DecomposeGroupedConvPass,
    DecomposeGroupNormPass,
    DecomposeGruPass,
    DecomposeIndexCopyPass,
    DecomposeIndexSelectToGatherPass,
    DecomposeIndexTensorToGatherPass,
    DecomposeIntPowPass,
    DecomposeIsInfAndIsNanPass,
    DecomposeLargeStrideMaxPool2dForU55Pass,
    DecomposeLayerNormPass,
    DecomposeLeakyReLUPass,
    DecomposeLinalgVectorNormPass,
    DecomposeLinearPass,
    DecomposeLog1pPass,
    DecomposeLogitPass,
    DecomposeLstmPass,
    DecomposeMaskedFillPass,
    DecomposeMatmulPass,
    DecomposeMaxPool1dPass,
    DecomposeMaxPool2dPass,
    DecomposeMeanDimPass,
    DecomposeMvDotPass,
    DecomposeNotEqualPass,
    DecomposePermuteForU55Pass,
    DecomposePowTensorTensorPass,
    DecomposePReLUPass,
    DecomposeProdPass,
    DecomposeQuantNodesPass,
    DecomposeRemainderPass,
    DecomposeRnnPass,
    DecomposeRollPass,
    DecomposeRoundPass,
    DecomposeScaledDotProductAttentionPass,
    DecomposeSDPAWithRegularSoftmaxPass,
    DecomposeSelectPass,
    DecomposeSelectScatterPass,
    DecomposeSignPass,
    DecomposeSinhPass,
    DecomposeSliceScatterPass,
    DecomposeSoftmaxPass,
    DecomposeSqrtPass,
    DecomposeStridedSliceCopyPass,
    DecomposeSumPass,
    DecomposeTanPass,
    DecomposeTopKPass,
    DecomposeTOSAUnsupportedClampPass,
    DecomposeTrilPass,
    DecomposeUnfoldToGatherPass,
    DecomposeUnsupportedBilinearResizePass,
    DecomposeVarPass,
    DecomposeWhereScalarOtherPass,
    DecorateFp32toInt32CastingPass,
    DeduplicateConstShapesPass,
    DeduplicateGetAttrPass,
    DetectDynamicW8A8LinearPass,
    EnsureUniqueOutputNodesPass,
    ExirToTosaPass,
    FoldAndAnnotateQParamsPass,
    FoldScalarMulIntoConvPass,
    FuseBatchNorm2dPass,
    FuseConsecutiveClampsPass,
    FuseConsecutiveConcatShapesPass,
    FuseConsecutiveConcatsPass,
    FuseConsecutiveRescalesPass,
    FuseConsecutiveSlicesPass,
    FuseConstantArgsPass,
    FuseConvPaddingPass,
    FuseDuplicateUsersPass,
    FuseEqualPlaceholdersPass,
    FuseIdenticalInputTransformsPass,
    FuseQuantizedActivationPass,
    FuseViewCopyTransformPass,
    InsertConstShapesPass,
    InsertControlFlowRescalesPass,
    InsertDataLayoutCastsPass,
    InsertExplicitPaddingPass,
    InsertInt32CastsAfterInt64PlaceholdersPass,
    InsertRescaleInt32Pass,
    InsertRescalePass,
    InsertSymSizeIntForInputDimsPass,
    InsertTableOpsPass,
    LowerDynamicW8A8LinearPass,
    LowerInt16ReciprocalPass,
    LowerInt16RsqrtPass,
    MatchArgDtypePass,
    MatchArgRanksPass,
    MoveDataMovementOpsToSmallerDtypePass,
    NarrowIntegerElementwisePass,
    NormalizeDelegateIOLayoutPass,
    NormalizeIndexPutBoolIndexTensorPass,
    NormalizeIndexPutNoneIndicesPass,
    NormalizeMaxPool2dInputRankPass,
    NormalizeTransformInputPlaceholdersPass,
    NormalizeWhileInitialArgsPass,
    PrepareGatherIndicesPass,
    PrepareIntegerClampPass,
    PromoteBoolOperandsPass,
    PropagateMXFPCastsPass,
    PropagateViewCopyPermuteDownPass,
    PropagateViewCopyPermuteUpPass,
    QuantizeClampArgumentsPass,
    RemoveGetItemPass,
    RemoveGraphAssertsPass,
    RemoveNoopPass,
    RemoveRedundantTypeAsPass,
    RemoveSafeSoftmaxGuardPass,
    ReplaceInfAndLimitValuesPass,
    ReplaceScalarWithTensorByProfilePass,
    ResolveViewCopyInferredDimPass,
    RewriteAdaptiveAvgPool2dPass,
    RewriteArgmaxPass,
    RewriteAvgPool2dPass,
    RewriteBoolBitwiseToLogicalPass,
    RewriteBoolToFp32CastViaInt8Pass,
    RewriteCatSlicePass,
    RewriteConvPass,
    RewriteHighRankSingletonPermutePass,
    RewriteIndexPutPass,
    RewriteInplaceArithmeticPass,
    RewriteInt64CastViaInt32Pass,
    RewriteLeLtToGeGtPass,
    RewriteMatmulPass,
    RewriteMaxPool2dPass,
    RewriteMXFPConv2dPass,
    RewriteMXFPLinearPass,
    RewritePadPass,
    RewriteSlicePass,
    RewriteUpsamplePass,
    ScalarsToAttributePass,
    SizeAdjustInputPass,
    SplitQuantizedComparisonsPass,
    SymbolicToTosaShapesPass,
    UnsqueezeBeforeRepeatPass,
    UnsqueezeScalarPlaceholdersPass,
)
from executorch.backends.arm._passes._debug_passes import (
    DebugInterceptPass,
    PassDebugEvents,
)

from executorch.backends.arm._passes.arm_pass import ArmPass
from executorch.backends.arm.common.arm_compile_spec import ArmCompileSpec
from executorch.backends.arm.common.pipeline_config import (  # type: ignore[attr-defined]
    LeakyReLULoweringConfig,
    SDPASafeSoftmaxGuardPolicy,
    SoftmaxDecompositionConfig,
)
from executorch.backends.arm.tosa.specification import (
    tosa_spec_in_set,
    TosaLoweringContext,
    TosaSpecification,
)
from executorch.backends.transforms.exported_program_graph_pass import (
    ExportedProgramGraphPassAdapter,
)
from executorch.exir import ExportedProgram
from executorch.exir.pass_base import (
    ExportedProgramPassBase,
    ExportedProgramPassResult,
    ExportPass,
)
from executorch.exir.pass_manager import ExportedProgramPassManager

from torch._export.utils import _get_shape_env_from_gm
from torch.fx import GraphModule
from torch.fx.passes.infra.pass_base import PassResult
from torch.fx.passes.infra.pass_manager import PassManager as GraphModulePassManager

logger = logging.getLogger(__name__)


@dataclass
class PassInsertions:
    """Holds lists of passes to be inserted before and after a target pass."""

    before_passes: list = field(default_factory=list)
    after_passes: list = field(default_factory=list)


_registered_pass_insertions: dict[type, PassInsertions] = {}


def register_pass_insertions_before(
    target_pass_type: type, passes: list[ExportPass]
) -> None:
    """Register passes to be inserted before a target pass for all pipelines."""
    if target_pass_type not in _registered_pass_insertions:
        _registered_pass_insertions[target_pass_type] = PassInsertions()
    _registered_pass_insertions[target_pass_type].before_passes.extend(passes)


def register_pass_insertions_after(
    target_pass_type: type, passes: list[ExportPass]
) -> None:
    """Register passes to be inserted after a target pass for all pipelines."""
    if target_pass_type not in _registered_pass_insertions:
        _registered_pass_insertions[target_pass_type] = PassInsertions()
    _registered_pass_insertions[target_pass_type].after_passes.extend(passes)


def clear_registered_pass_insertions() -> None:
    """Clear all globally registered pass insertions."""
    _registered_pass_insertions.clear()


class ArmPassManager(ExportedProgramPassManager):
    def __init__(
        self,
        compile_spec: ArmCompileSpec,
    ) -> None:
        self.compile_spec = compile_spec
        self.tosa_spec = compile_spec.tosa_spec
        self._skip_pass_types: tuple[type, ...] = ()
        self._pass_insertions: dict[type, PassInsertions] = {}
        self._insertions_applied = False
        self._debug_info: list[PassDebugEvents] = []
        super().__init__()
        self.configure_skip_passes()

    def configure_skip_passes(self) -> tuple[type, ...]:
        """Configure pass manager skip rules.

        Uses the ArmPassPipelineConfig class found in the compile spec.

        """
        skip_set: set[type] = set()

        config = self.compile_spec._get_pass_pipeline_config()

        match config.softmax:
            case SoftmaxDecompositionConfig.MASKED:
                pass
            case SoftmaxDecompositionConfig.STABLE:
                skip_set.add(DecomposeMaskedFillPass)

        if config.leaky_relu == LeakyReLULoweringConfig.TABLE:
            skip_set.add(DecomposeLeakyReLUPass)

        match config.sdpa_safe_softmax_guard:  # type: ignore[attr-defined]
            case SDPASafeSoftmaxGuardPolicy.PRESERVE | SDPASafeSoftmaxGuardPolicy.AUTO:
                skip_set.add(RemoveSafeSoftmaxGuardPass)
            case SDPASafeSoftmaxGuardPolicy.REMOVE:
                pass

        self._skip_pass_types = tuple(skip_set)
        return self._skip_pass_types

    def _log_pipeline_config(self, pipeline: str) -> None:
        if not logger.isEnabledFor(logging.DEBUG):
            return
        config = self.compile_spec._get_pass_pipeline_config()
        skip_names = sorted(
            skipped_pass.__name__ for skipped_pass in self._skip_pass_types
        )
        logger.debug(
            "Arm %s pipeline (%s) configuration:\n%s\n"
            "Passes excluded by this configuration, if present in this pipeline: %s",
            pipeline,
            self.tosa_spec,
            json.dumps(config.to_dict(), indent=2),
            ", ".join(skip_names) or "none",
        )

    def validate_constraints_mandatory(self):
        """Validate that required passes run before backend transforms.

        Note that this differs from the original validate_constraints function,
        which only checks the order of passes.

        """
        passes_to_run = defaultdict(list)

        for current_pass in self.passes:
            current_pass_name = ArmPass.get_name(current_pass)
            for required_pass_name in ArmPass.get_required_passes(current_pass):
                passes_to_run[required_pass_name].append(current_pass_name)

            passes_to_run.pop(current_pass_name, None)

        if len(passes_to_run) > 0:
            error_msg = "The following constraints for passes are not met:\n"
            for required_pass, requiring_passes in passes_to_run.items():
                for requiring_pass in requiring_passes:
                    error_msg += (
                        f"  - {required_pass} must run after {requiring_pass}\n"
                    )

            raise RuntimeError(error_msg)

    def insert_passes_before(
        self, target_pass_type: type, passes: list[ExportPass]
    ) -> None:
        """Register passes to be inserted before instances of target_pass_type.

        Insertions are deferred and applied via _apply_pass_insertions().

        Args:
            target_pass_type: The pass class to insert before (e.g., InsertTableOpsPass)
            passes: List of pass instances to insert

        """
        self._pass_insertions.setdefault(
            target_pass_type, PassInsertions()
        ).before_passes.extend(passes)

    def insert_passes_after(
        self, target_pass_type: type, passes: list[ExportPass]
    ) -> None:
        """Register passes to be inserted after instances of target_pass_type.

        Insertions are deferred and applied via _apply_pass_insertions().

        Args:
            target_pass_type: The pass class to insert after
            passes: List of pass instances to insert

        """
        self._pass_insertions.setdefault(
            target_pass_type, PassInsertions()
        ).after_passes.extend(passes)

    def _apply_pass_insertions(self) -> None:
        """Apply all registered pass insertions to the collected passes.

        Called ONCE after all add_passes() calls are complete, before execution.

        Raises:
            ValueError: If any registered target pass type is not found in the pipeline.

        """
        if self._insertions_applied or not self._pass_insertions:
            return

        # Fail fast if any target pass type is missing from the pipeline
        existing_pass_types = {type(p) for p in self.passes}
        for target_type in self._pass_insertions:
            if target_type not in existing_pass_types:
                available = [type(p).__name__ for p in self.passes]
                raise ValueError(
                    f"Target pass {target_type.__name__} not found in the pass "
                    f"pipeline. Available passes: {available}"
                )

        # Build new pass list with insertions applied
        new_passes = []
        for pass_obj in self.passes:
            pass_type = type(pass_obj)

            # Insert passes BEFORE this pass
            if pass_type in self._pass_insertions:
                insertions = self._pass_insertions[pass_type]
                for before_pass in insertions.before_passes:
                    # Check if we should skip this inserted pass
                    if type(before_pass) not in self._skip_pass_types:
                        new_passes.append(before_pass)

            # Add the original pass
            new_passes.append(pass_obj)

            # Insert passes AFTER this pass
            if pass_type in self._pass_insertions:
                insertions = self._pass_insertions[pass_type]
                for after_pass in insertions.after_passes:
                    # Check if we should skip this inserted pass
                    if type(after_pass) not in self._skip_pass_types:
                        new_passes.append(after_pass)

        # Replace the passes list
        self.passes = new_passes
        self._insertions_applied = True

    def _configure_pass_insertions(self, exported_program: ExportedProgram) -> None:
        """Configure pass insertions before pipeline construction.

        Subclasses can override this to call insert_passes_before/after.

        Args:
            exported_program: The exported program being transformed

        """
        for pass_type, insertions in _registered_pass_insertions.items():
            if insertions.before_passes:
                self.insert_passes_before(pass_type, list(insertions.before_passes))
            if insertions.after_passes:
                self.insert_passes_after(pass_type, list(insertions.after_passes))

    def add_passes(self, passes: Sequence[ExportPass | None]):
        for p in passes:
            if p is not None:
                self.add_pass(p)

    def _tosa_context(self, graph_module: GraphModule) -> TosaLoweringContext:
        shape_env = _get_shape_env_from_gm(graph_module)
        return TosaLoweringContext(self.tosa_spec, shape_env)

    def transform_for_pre_decomposition_pipeline(
        self, exported_program: ExportedProgram
    ) -> ExportedProgram:
        """Apply Arm passes before default ATen decompositions."""
        self._log_pipeline_config("pre-decomposition")
        config = self.compile_spec._get_pass_pipeline_config()
        # Resolve shape-only dependencies before delegate inputs are chosen.
        # Late conversion can leave an unused input, breaking the agreement
        # between ExecuTorch's argument list and the compiled NPU program.
        passes: list[ExportPass] = [
            PrepareIntegerClampPass(exported_program),
            ConvertFullLikeToFullPass(tfa_pass=True),
        ]

        if config.sdpa_safe_softmax_guard is SDPASafeSoftmaxGuardPolicy.AUTO:
            passes.append(DecomposeSDPAWithRegularSoftmaxPass())

        convert_pass = ConvertInt64OutputOpsToInt32Pass(
            convert_cast_ops=False, tosa_spec=self.tosa_spec
        )
        if convert_pass.should_run(exported_program.graph_module):
            passes.append(convert_pass)

        if passes:
            self.add_passes(passes)
            self._transform(exported_program, exported_program.graph_module)
        return exported_program

    def _transform_graph_module(self, graph_module: GraphModule):
        # TFA and control-flow submodule paths operate on bare GraphModules
        # without a standalone ExportedProgram to keep in sync.
        return GraphModulePassManager(self.passes)(graph_module).graph_module

    def __call__(  # type: ignore[override]
        self,
        module: ExportedProgram | GraphModule,
        override_verifiers: Any | None = None,
    ) -> ExportedProgramPassResult | PassResult:
        if isinstance(module, GraphModule):
            if override_verifiers is not None:
                raise ValueError("override_verifiers is only valid for ExportedProgram")
            return GraphModulePassManager(self.passes)(module)
        return super().__call__(module, override_verifiers)

    def _dump_pass_debug_info(self) -> None:
        if not self.compile_spec.debug_modes & {
            ArmCompileSpec.DebugMode.PASS_HTML,
            ArmCompileSpec.DebugMode.PASS_TEXT,
        }:
            return

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        # It's not possible for path_for_intermediates to be None
        output_path = (
            Path(cast(str, self.compile_spec.path_for_intermediates))
            / "pass_debug"
            / timestamp
        )
        output_path.mkdir(parents=True, exist_ok=True)

        modes = self.compile_spec.debug_modes
        file_maker = difflib.HtmlDiff(wrapcolumn=75)

        if ArmCompileSpec.DebugMode.PASS_TEXT in modes:
            (output_path / "initial_graph.txt").write_text(
                self._debug_info[0].transformed_graph + "\n", encoding="utf-8"
            )

        for i in range(0, len(self._debug_info) - 1):
            before = self._debug_info[i].transformed_graph
            after = self._debug_info[i + 1].transformed_graph
            pass_name = self._debug_info[i + 1].pass_name
            if ArmCompileSpec.DebugMode.PASS_HTML in modes:
                html = file_maker.make_file(
                    before.splitlines(),
                    after.splitlines(),
                    "Before",
                    pass_name,
                    context=True,
                    numlines=3,
                )
                (output_path / f"{i}_{pass_name}.html").write_text(
                    html, encoding="utf-8"
                )
            if ArmCompileSpec.DebugMode.PASS_TEXT in modes:
                diff = "".join(
                    difflib.unified_diff(
                        (before + "\n").splitlines(keepends=True),
                        (after + "\n").splitlines(keepends=True),
                        fromfile=f"{i}_before_{pass_name}",
                        tofile=f"{i}_after_{pass_name}",
                    )
                )
                (output_path / f"{i}_{pass_name}.txt").write_text(
                    diff or f"# {pass_name}: no graph changes\n",
                    encoding="utf-8",
                )

    def _transform(
        self,
        exported_program: ExportedProgram,
        graph_module: GraphModule,
    ) -> GraphModule:
        if self.compile_spec.debug_modes & {
            ArmCompileSpec.DebugMode.PASS_HTML,
            ArmCompileSpec.DebugMode.PASS_TEXT,
        }:
            new_passes: list[Callable[..., PassResult | None]] = [
                DebugInterceptPass(self._debug_info, "Base")
            ]
            for p in self.passes:
                if isinstance(p, DebugInterceptPass):
                    raise ValueError(
                        "Found DebugInterceptPass in pass list, has _transform been called twice?"
                    )

                new_passes.append(p)
                new_passes.append(
                    DebugInterceptPass(self._debug_info, type(p).__name__)
                )
            self.passes = new_passes

        if graph_module is exported_program.graph_module:
            passes: list[
                ExportedProgramPassBase | Callable[[GraphModule], PassResult | None]
            ] = [ExportedProgramGraphPassAdapter(p) for p in self.passes]
            transformed_program = ExportedProgramPassManager(passes)(
                exported_program
            ).exported_program
            exported_program._graph_module = transformed_program.graph_module
            exported_program._graph_signature = transformed_program.graph_signature
            exported_program._range_constraints = transformed_program.range_constraints
            return exported_program.graph_module

        return self._transform_graph_module(graph_module)

    def add_pass(self, pipeline_pass):
        if type(pipeline_pass) in self._skip_pass_types:
            return
        super().add_pass(pipeline_pass)

    def _tosa_pipeline(
        self, exported_program: ExportedProgram, graph_module: GraphModule
    ) -> GraphModule:
        # Allow subclasses to configure pass insertions before building pipeline
        self._configure_pass_insertions(exported_program)

        split_comparison_passes = (
            [SplitQuantizedComparisonsPass()]
            if self.tosa_spec.support_integer()
            and self.compile_spec._get_output_format() != "vgf"
            else []
        )

        # Node transformation passes (pre q/dq folding)
        self.add_passes(
            [
                NormalizeDelegateIOLayoutPass(exported_program),
                InsertSymSizeIntForInputDimsPass(),
                FuseQuantizedActivationPass(),
                RewriteBoolToFp32CastViaInt8Pass(),
                DecomposeTopKPass(self.tosa_spec),
                PrepareGatherIndicesPass(self.tosa_spec),
                CanonicalizeGatherPass(),
                ConvertToClampPass(),
                *split_comparison_passes,
                DecomposeTOSAUnsupportedClampPass(),
                DecomposeGroupNormPass(),
                DecomposeLayerNormPass(),
                DecomposeVarPass(),
                DecomposeMeanDimPass(exported_program.graph_module, self.tosa_spec),
                ConvertEluFamilyToEluPass(),
                ConvertELUParamsPass(),
                ControlFlowConstInlinePass(),
                NormalizeWhileInitialArgsPass(use_exir_clone=True),
                RemoveSafeSoftmaxGuardPass(),
            ]
        )

        # Fold Q/DQ nodes, insert INT8/INT32 rescales, decompose quantization nodes.
        self.add_passes(
            [
                # Dynamic activation qparams must be expressed as ordinary edge ops
                # before Q/DQ folding and backend lowering.
                DecomposeChooseQParamsSymmetricPass(exported_program),
                # Runtime tensor qparams cannot be represented by the static Q/DQ fold.
                # Lower dynamic W8A8 Linear while its DQ(Q(...)) pattern is intact.
                DetectDynamicW8A8LinearPass(exported_program),
                LowerDynamicW8A8LinearPass(),
                FoldAndAnnotateQParamsPass(
                    exported_program,
                    preserve_partial_binary_tensor_qdq=(
                        self.tosa_spec.support_float()
                        or self.compile_spec._get_output_format() == "vgf"
                    ),
                ),
                # Both hardtanh and relu are normalized to clamp by
                # ConvertToClampPass; after q/dq folding above, adjacent clamps
                # (e.g. from HardTanh+ReLU) are directly connected and can be
                # fused into a single clamp. Runs before QuantizeClampArgumentsPass
                # so the min/max args are still float scalars.
                FuseConsecutiveClampsPass(),
                FuseDuplicateUsersPass(),
                # TODO: DecomposeLinearPass should run after InsertRescaleInt32Pass or
                # before FoldAndAnnotateQParamsPass but is unable to at the moment.
                # Ticket: MLETORCH-1539
                FuseIdenticalInputTransformsPass(exported_program),
                DecomposeLinearPass(),
                InsertRescaleInt32Pass(),
                FuseConsecutiveRescalesPass(),
                InsertControlFlowRescalesPass(),
                DecomposeQuantNodesPass(),
            ]
        )

        # Node transformation passes (post q/dq folding)
        self.add_passes(
            [
                ConvertSplitToSlicePass(),
                QuantizeClampArgumentsPass(),
                RemoveGetItemPass(),
                FuseBatchNorm2dPass(exported_program),
                DecomposeBatchNormNoStatsPass(),
                DecomposeIsInfAndIsNanPass(),
                DecomposeLogitPass(),
                DecomposeMaskedFillPass(),
                DecomposeRoundPass(),
                DecomposeAcoshPass(),
                DecomposeAsinhPass(),
                DecomposeCoshPass(),
                DecomposeAsinAndAcosPass(),
                DecomposeErfinvPass(),
                DecomposeSqrtPass(),
                DecomposeAtanPass(),
                DecomposeAtanhPass(),
                DecomposeTanPass(),
                DecomposeAddmmPass(),
                DecomposeEluPass(),
                DecomposeExpm1Pass(),
                DecomposeIntPowPass(),
                DecomposeLog1pPass(),
                ConvertBoolSumPass(),
                PromoteBoolOperandsPass(),
                DecomposeSinhPass(),
                DecomposeSignPass(),
                DecomposeFlipPass(),
                DecomposeRollPass(),
                DecomposeFloorDividePass(),
                DecomposeGeluPass(),
                DecomposeAddSubAlphaPass(),
                DecomposeGroupedConvPass(),
                DecomposeUnfoldToGatherPass(use_slice=self.tosa_spec.is_U55_subset),
                DecomposeEmbeddingPass(),
                CastInt64BuffersToInt32Pass(exported_program),
                DecomposeIndexSelectToGatherPass(exported_program),
                DecomposeStridedSliceCopyPass(),
                DecomposeSliceScatterPass(),
                NormalizeIndexPutNoneIndicesPass(),
                AccumulateIndexPutPass(),
                DecomposeIndexTensorToGatherPass(
                    exported_program,
                    decompose_constant_indices=self.tosa_spec.is_U55_subset,
                ),
                DecomposeAdaptiveAvgPool2dPass(),
                DecomposeDynamicAdaptiveAvgPool2dPass(),
                DecomposeAvgPool2dPass(),
            ]
        )

        # Scalars -> tensors, match comparison dtypes and tensor ranks.
        self.add_passes(
            [
                ReplaceScalarWithTensorByProfilePass(),
                CastIntComparisonInputsPass(),
                CastZeroDimInt64OperandsPass(),
                RewriteLeLtToGeGtPass(),
                DecomposeLeakyReLUPass(),  # Emits full_like so before ConvertFullLikeToFullPass
                DecomposePReLUPass(),
                ConvertFullLikeToFullPass(),
                UnsqueezeScalarPlaceholdersPass(exported_program),
                MatchArgRanksPass(exported_program),
            ]
        )

        # Node transformation passes (post scalar-removal)
        self.add_passes(
            [
                DecomposeNotEqualPass(),
                DecomposeBoolEqualityPass(),
                NormalizeIndexPutBoolIndexTensorPass(),
                RewriteIndexPutPass(),
                RewriteBoolBitwiseToLogicalPass(),
                DecomposeRemainderPass(),
                DecomposeDivTensorModePass(exported_program=exported_program),
                ConvertMmToBmmPass(),
                DecomposeGluPass(),
                DecomposeDivPass(),
                DecomposeSoftmaxPass(),
                ConvertMinMaxPass(),
                DecomposeAnyPass(),
                DecorateFp32toInt32CastingPass(),
                DecomposeDynamicFullPass(),
                ConvertExpandCopyToRepeatPass(),
                UnsqueezeBeforeRepeatPass(),
                DecomposeCumsumPass(exported_program),
                DecomposeAsStridedCopyPass(),
                DecomposeMaxPool1dPass(),
                NormalizeMaxPool2dInputRankPass(),
                DecomposeMaxPool2dPass(),
                DecomposeLargeStrideMaxPool2dForU55Pass(),
                SizeAdjustInputPass(),
                DecomposeUnsupportedBilinearResizePass(self.tosa_spec),
                RewriteAdaptiveAvgPool2dPass(),
                RewriteAvgPool2dPass(),
                ComputeConstantOpsAOTPass(exported_program),
                FuseConstantArgsPass(exported_program),
                MatchArgDtypePass(),
                CastInt64BuffersToInt32Pass(exported_program),
                DecomposeSelectPass(),
                ConvertSqueezesToViewPass(),
                CastToInt32Pass(),
                BroadcastArgsPass(),
                DecomposeProdPass(),
                DecomposeSumPass(),
                InsertTableOpsPass(exported_program),
                RemoveNoopPass(),
                InsertDataLayoutCastsPass(),
            ]
        )

        if self.tosa_spec.support_extension("int16"):
            self.insert_passes_before(
                InsertTableOpsPass,
                [
                    LowerInt16ReciprocalPass(exported_program),
                    LowerInt16RsqrtPass(exported_program),
                ],
            )

        # Aten -> TOSA transformation passes
        self.add_passes(
            [
                RewriteUpsamplePass(),
                RewriteMaxPool2dPass(),
                DecomposeAdaptiveMaxPool2dPass(),
                FoldScalarMulIntoConvPass(exported_program),
                RewriteConvPass(exported_program),
                RewriteMXFPConv2dPass(exported_program),
                RewriteMXFPLinearPass(exported_program),
                RewriteArgmaxPass(),
                RewriteMatmulPass(),
                FuseViewCopyTransformPass(),
                PropagateViewCopyPermuteDownPass(self.compile_spec, exported_program),
                PropagateViewCopyPermuteUpPass(self.compile_spec, exported_program),
                RewritePadPass(),
                # Propagation can leave a binary op with mismatched operand ranks,
                # which TOSA rejects; re-match ranks before lowering.
                MoveDataMovementOpsToSmallerDtypePass(),
                MatchArgRanksPass(exported_program),
                RewriteHighRankSingletonPermutePass(),
                RewriteCatSlicePass(),
                FuseConsecutiveConcatsPass(),
                DecomposePermuteForU55Pass(),
                RewriteSlicePass(),
                FuseConsecutiveSlicesPass(),
                # Remove rewritten PAD/SLICE no-ops before cleaning up any
                # permute pairs they expose.
                RemoveNoopPass(),
                CanonicalizeViewCopyPermutePass(),
                # Fuse views again after permutes may have been replaced by views.
                FuseViewCopyTransformPass(),
                ResolveViewCopyInferredDimPass(),
                InsertConstShapesPass(),
                InsertDataLayoutCastsPass(),
            ]
        )

        # U85 has native INT32 comparisons; only U55 needs legalization.
        narrow_elementwise_passes = (
            [NarrowIntegerElementwisePass(exported_program)]
            if self.tosa_spec.is_U55_subset
            else []
        )

        # Postprocessing/cleanup passes
        self.add_passes(
            [
                CastInt64BuffersToInt32Pass(exported_program),
                RewriteInt64CastViaInt32Pass(),
                FuseEqualPlaceholdersPass(exported_program),
                NormalizeTransformInputPlaceholdersPass(exported_program),
                ExirToTosaPass(exported_program),
                InsertExplicitPaddingPass(
                    large_stride_pool_padding=(
                        self.compile_spec._get_pass_pipeline_config().large_stride_pool_padding
                    )
                ),
                ResolveViewCopyInferredDimPass(),
                SymbolicToTosaShapesPass(),
                FuseConsecutiveConcatShapesPass(),
                RemoveNoopPass(),
                # Fuse duplicates exposed by late rewrites before inserting rescales;
                # fusing generated RESCALE users can corrupt distinct quantized paths.
                FuseDuplicateUsersPass(),
                InsertRescalePass(),
                # Run after decompositions and rescale fusion so newly introduced
                # INT32 elementwise operations receive the same legalization.
                *narrow_elementwise_passes,
                FuseConvPaddingPass(),
                DeduplicateConstShapesPass(),
                EnsureUniqueOutputNodesPass(),
                PropagateMXFPCastsPass(),
            ]
        )

        # Apply all pass insertions once after all passes are collected
        self._apply_pass_insertions()

        self.validate_constraints_mandatory()
        transformed_graph = self._transform(exported_program, graph_module)

        self._dump_pass_debug_info()
        return transformed_graph

    def transform_to_backend_pipeline(
        self, exported_program: ExportedProgram, graph_module: GraphModule
    ):
        """Apply passes before transforming program to backend."""
        self._log_pipeline_config("backend")
        if not tosa_spec_in_set(
            self.tosa_spec,
            set(TosaSpecification.all_versions_and_profiles()),
        ):
            raise RuntimeError(
                f"No pass pipeline found for TOSA specification: {self.tosa_spec}"
            )

        with self._tosa_context(graph_module):
            return self._tosa_pipeline(exported_program, graph_module)

    def transform_for_annotation_pipeline(self, graph_module: GraphModule):
        self._log_pipeline_config("quantization (before annotation)")
        with self._tosa_context(graph_module):
            # Preprocessing passes
            self.add_pass(RemoveGraphAssertsPass(tfa_pass=True))
            self.add_pass(RemoveRedundantTypeAsPass())
            self.add_pass(ConstantFoldingPass())

            # Transformation passes (pre scalar -> tensor)
            self.add_passes(
                [
                    DecomposeGatedDeltaRulePass(tfa_pass=True),
                    DecomposeIndexCopyPass(tfa_pass=True),
                    DecomposeSelectScatterPass(tfa_pass=True),
                    DecomposeSliceScatterPass(tfa_pass=True),
                    DecomposeDynamicFullPass(tfa_pass=True),
                    ConvertInt64ConstOpsToInt32Pass(tfa_pass=True),
                    ConvertInt64OutputOpsToInt32Pass(tfa_pass=True),
                    ConvertBoolSumPass(tfa_pass=True),
                    InsertInt32CastsAfterInt64PlaceholdersPass(tfa_pass=True),
                    FoldScalarMulIntoConvPass(tfa_pass=True),
                    DecomposeEmbeddingPass(tfa_pass=True),
                    DecomposeScaledDotProductAttentionPass(tfa_pass=True),
                    DecomposeLogitPass(tfa_pass=True),
                    PromoteBoolOperandsPass(tfa_pass=True),
                    DecomposeSignPass(tfa_pass=True),
                    DecomposeTrilPass(tfa_pass=True),
                    DecomposeAddmmPass(tfa_pass=True),
                    DecomposeRemainderPass(tfa_pass=True),
                    DecomposeFloorDividePass(tfa_pass=True),
                    DecomposeDivTensorModePass(tfa_pass=True),
                    DecomposeWhereScalarOtherPass(tfa_pass=True),
                    DecomposeEinsumPass(tfa_pass=True),
                    RewriteInplaceArithmeticPass(tfa_pass=True),
                    DecomposeAddSubAlphaPass(tfa_pass=True),
                    ConvertEluFamilyToEluPass(tfa_pass=True),
                    DecomposeGroupNormPass(tfa_pass=True),
                    DecomposeLayerNormPass(tfa_pass=True),
                    DecomposeBatchNormNoStatsPass(tfa_pass=True),
                    DecomposeVarPass(tfa_pass=True),
                    DecomposeMeanDimPass(graph_module, self.tosa_spec, tfa_pass=True),
                    DecomposeAdaptiveAvgPool2dPass(tfa_pass=True),
                    DecomposeAvgPool2dPass(tfa_pass=True),
                    DecomposePReLUPass(tfa_pass=True),
                ]
            )

            if (
                self.compile_spec._get_pass_pipeline_config().leaky_relu
                is LeakyReLULoweringConfig.DECOMPOSE
            ):
                self.add_pass(DecomposeLeakyReLUPass(tfa_pass=True))

            # Scalars -> tensors
            self.add_passes(
                [
                    ReplaceScalarWithTensorByProfilePass(tfa_pass=True),
                    ScalarsToAttributePass(tfa_pass=True),
                    ControlFlowConstInlinePass(tfa_pass=True),
                ]
            )

            # Transformation passes (post scalar removal)
            self.add_passes(
                [
                    NormalizeWhileInitialArgsPass(use_exir_clone=False, tfa_pass=True),
                    DecomposeGruPass(tfa_pass=True),
                    DecomposeLstmPass(tfa_pass=True),
                    DecomposeRnnPass(tfa_pass=True),
                    DecomposeNotEqualPass(tfa_pass=True),
                    DecomposeCosineSimilarityPass(tfa_pass=True),
                    DecomposeGluPass(tfa_pass=True),
                    DecomposeDivPass(tfa_pass=True),
                    DecomposePowTensorTensorPass(self.tosa_spec, tfa_pass=True),
                    DecomposeLinalgVectorNormPass(tfa_pass=True),
                    DecomposeSqrtPass(tfa_pass=True),
                    DecomposeMaxPool1dPass(tfa_pass=True),
                    DecomposeSoftmaxPass(
                        tfa_pass=True,
                    ),
                    ConvertMinMaxPass(tfa_pass=True),
                    NormalizeIndexPutNoneIndicesPass(tfa_pass=True),
                    AccumulateIndexPutPass(tfa_pass=True),
                    DecomposeMatmulPass(tfa_pass=True),
                    DecomposeMvDotPass(tfa_pass=True),
                ]
            )

            # Postprocessing passes
            quant_inf_cfg = self.compile_spec._get_pass_pipeline_config().quantize_inf
            self.add_passes(
                [
                    ReplaceInfAndLimitValuesPass(
                        quant_inf_cfg.neg_inf,
                        quant_inf_cfg.pos_inf,
                        tfa_pass=True,
                    ),
                    DecomposeMaskedFillPass(tfa_pass=True),
                    DeduplicateGetAttrPass(tfa_pass=True),
                ]
            )

            return GraphModulePassManager(self.passes)(graph_module).graph_module
