# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


# Register the source operators before the MXFP passes resolve their targets.
import executorch.backends.arm.ao_ext  # noqa: F401

from . import arm_pass_utils  # noqa
from .arm_pass import ArmOpTargetedPass, ArmPass  # noqa  # usort: skip
from executorch.backends.transforms.fuse_identical_input_transforms_pass import (  # noqa
    NormalizeTransformInputPlaceholdersPass,
)

from .accumulate_index_put_pass import AccumulateIndexPutPass  # noqa
from .broadcast_args_pass import BroadcastArgsPass  # noqa
from .canonicalize_gather_pass import CanonicalizeGatherPass  # noqa
from .canonicalize_view_copy_permute_pass import CanonicalizeViewCopyPermutePass  # noqa
from .cast_int64_pass import CastInt64BuffersToInt32Pass  # noqa
from .cast_int_comparison_inputs_pass import CastIntComparisonInputsPass  # noqa
from .cast_to_int32_pass import CastToInt32Pass  # noqa
from .cast_zero_dim_int64_operands_pass import CastZeroDimInt64OperandsPass  # noqa
from .constant_folding_pass import ConstantFoldingPass  # noqa
from .convert_bool_sum_pass import ConvertBoolSumPass  # noqa
from .convert_elu_params import ConvertELUParamsPass  # noqa
from .convert_expand_copy_to_repeat import ConvertExpandCopyToRepeatPass  # noqa
from .convert_full_like_to_full_pass import ConvertFullLikeToFullPass  # noqa
from .convert_int64_const_ops_to_int32 import ConvertInt64ConstOpsToInt32Pass  # noqa
from .convert_int64_output_ops_to_int32 import ConvertInt64OutputOpsToInt32Pass  # noqa
from .convert_minmax_pass import ConvertMinMaxPass  # noqa
from .convert_split_to_slice import ConvertSplitToSlicePass  # noqa
from .convert_squeezes_to_view import ConvertSqueezesToViewPass  # noqa
from .convert_to_clamp_pass import ConvertToClampPass  # noqa
from .decompose_acosh_pass import DecomposeAcoshPass  # noqa
from .decompose_adaptive_avg_pool2d_pass import DecomposeAdaptiveAvgPool2dPass  # noqa
from .decompose_adaptive_max_pool2d_pass import DecomposeAdaptiveMaxPool2dPass  # noqa
from .decompose_add_sub_alpha_pass import DecomposeAddSubAlphaPass  # noqa
from .decompose_addmm_pass import DecomposeAddmmPass  # noqa
from .decompose_any_pass import DecomposeAnyPass  # noqa
from .decompose_as_strided_copy_pass import DecomposeAsStridedCopyPass  # noqa
from .decompose_asin_and_acos_pass import DecomposeAsinAndAcosPass  # noqa
from .decompose_asinh_pass import DecomposeAsinhPass  # noqa
from .decompose_atan_pass import DecomposeAtanPass  # noqa
from .decompose_atanh_pass import DecomposeAtanhPass  # noqa
from .decompose_avg_pool2d_pass import DecomposeAvgPool2dPass  # noqa
from .decompose_batch_norm_no_stats import DecomposeBatchNormNoStatsPass  # noqa
from .decompose_bool_equality_pass import DecomposeBoolEqualityPass  # noqa
from .decompose_choose_qparams_symmetric_pass import (  # noqa
    DecomposeChooseQParamsSymmetricPass,
)
from .decompose_cosh_pass import DecomposeCoshPass  # noqa
from .decompose_cosine_similarity_pass import DecomposeCosineSimilarityPass  # noqa
from .decompose_cumsum_pass import DecomposeCumsumPass  # noqa
from .decompose_div_pass import DecomposeDivPass  # noqa
from .decompose_div_tensor_mode import DecomposeDivTensorModePass  # noqa
from .decompose_dynamic_adaptive_avg_pool2d_pass import (  # noqa
    DecomposeDynamicAdaptiveAvgPool2dPass,
)
from .decompose_dynamic_full_pass import DecomposeDynamicFullPass  # noqa
from .decompose_einsum_pass import DecomposeEinsumPass  # noqa
from .decompose_elu_pass import ConvertEluFamilyToEluPass, DecomposeEluPass  # noqa
from .decompose_embedding_pass import DecomposeEmbeddingPass  # noqa  # noqa
from .decompose_erfinv_pass import DecomposeErfinvPass  # noqa
from .decompose_expm1_pass import DecomposeExpm1Pass  # noqa
from .decompose_flip_pass import DecomposeFlipPass  # noqa
from .decompose_floor_divide_pass import DecomposeFloorDividePass  # noqa
from .decompose_gated_delta_rule_pass import DecomposeGatedDeltaRulePass  # noqa
from .decompose_gelu_pass import DecomposeGeluPass  # noqa
from .decompose_glu_pass import DecomposeGluPass  # noqa
from .decompose_grouped_conv_pass import DecomposeGroupedConvPass  # noqa
from .decompose_groupnorm_pass import DecomposeGroupNormPass  # noqa
from .decompose_gru_pass import DecomposeGruPass  # noqa
from .decompose_index_copy_pass import DecomposeIndexCopyPass  # noqa
from .decompose_index_select_to_gather_pass import (  # noqa
    DecomposeIndexSelectToGatherPass,
)
from .decompose_index_tensor_to_gather_pass import (  # noqa
    DecomposeIndexTensorToGatherPass,
)
from .decompose_int_pow_pass import DecomposeIntPowPass  # noqa
from .decompose_isinf_isnan_pass import DecomposeIsInfAndIsNanPass  # noqa
from .decompose_large_stride_maxpool2d_pass import (  # noqa
    DecomposeLargeStrideMaxPool2dForU55Pass,
)
from .decompose_layernorm_pass import DecomposeLayerNormPass  # noqa
from .decompose_leaky_relu_pass import DecomposeLeakyReLUPass  # noqa
from .decompose_linalg_vector_norm_pass import DecomposeLinalgVectorNormPass  # noqa
from .decompose_linear_pass import DecomposeLinearPass  # noqa
from .decompose_log1p_pass import DecomposeLog1pPass  # noqa
from .decompose_logit_pass import DecomposeLogitPass  # noqa
from .decompose_lstm_pass import DecomposeLstmPass  # noqa
from .decompose_masked_fill_pass import DecomposeMaskedFillPass  # noqa
from .decompose_matmul import DecomposeMatmulPass  # noqa
from .decompose_max_pool1d_pass import DecomposeMaxPool1dPass  # noqa
from .decompose_maxpool2d_with_dilation_pass import DecomposeMaxPool2dPass  # noqa
from .decompose_meandim_pass import DecomposeMeanDimPass  # noqa
from .decompose_mv_dot_pass import DecomposeMvDotPass  # noqa
from .decompose_ne_pass import DecomposeNotEqualPass  # noqa
from .decompose_permute_for_u55_pass import DecomposePermuteForU55Pass  # noqa
from .decompose_pow_tensor_tensor_pass import DecomposePowTensorTensorPass  # noqa
from .decompose_prelu_pass import DecomposePReLUPass  # noqa
from .decompose_prod_pass import DecomposeProdPass  # noqa
from .decompose_quant_nodes import DecomposeQuantNodesPass  # noqa
from .decompose_remainder_pass import DecomposeRemainderPass  # noqa
from .decompose_rnn_pass import DecomposeRnnPass  # noqa
from .decompose_roll_pass import DecomposeRollPass  # noqa
from .decompose_round_pass import DecomposeRoundPass  # noqa
from .decompose_sdpa_pass import DecomposeScaledDotProductAttentionPass  # noqa
from .decompose_sdpa_with_regular_softmax_pass import (  # noqa
    DecomposeSDPAWithRegularSoftmaxPass,
)
from .decompose_select import DecomposeSelectPass  # noqa
from .decompose_select_scatter_pass import DecomposeSelectScatterPass  # noqa
from .decompose_sign_pass import DecomposeSignPass  # noqa
from .decompose_sinh_pass import DecomposeSinhPass  # noqa
from .decompose_slice_scatter_pass import DecomposeSliceScatterPass  # noqa
from .decompose_softmax_pass import DecomposeSoftmaxPass  # noqa
from .decompose_sqrt_pass import DecomposeSqrtPass  # noqa
from .decompose_strided_slice_copy_pass import DecomposeStridedSliceCopyPass  # noqa
from .decompose_sum_pass import DecomposeSumPass  # noqa
from .decompose_tan_pass import DecomposeTanPass  # noqa
from .decompose_topk_pass import DecomposeTopKPass  # noqa
from .decompose_tosa_unsupported_clamp_pass import (  # noqa
    DecomposeTOSAUnsupportedClampPass,
)
from .decompose_tril_pass import DecomposeTrilPass  # noqa
from .decompose_unfold_to_gather_pass import DecomposeUnfoldToGatherPass  # noqa
from .decompose_unsupported_bilinear_resize_pass import (  # noqa
    DecomposeUnsupportedBilinearResizePass,
)
from .decompose_var_pass import DecomposeVarPass  # noqa
from .decompose_where_scalar_other_pass import DecomposeWhereScalarOtherPass  # noqa
from .decorate_fp32_to_int32_casting_pass import DecorateFp32toInt32CastingPass  # noqa
from .deduplicate_const_shapes_pass import DeduplicateConstShapesPass  # noqa
from .deduplicate_get_attr_pass import DeduplicateGetAttrPass  # noqa
from .detect_dynamic_w8a8_linear_pass import DetectDynamicW8A8LinearPass  # noqa
from .ensure_unique_output_nodes_pass import EnsureUniqueOutputNodesPass  # noqa
from .ethosu_direct_io_pass import EthosUMemoryPlanning  # noqa
from .exir_to_tosa_pass import ExirToTosaPass  # noqa
from .fold_dyt_affine_into_conv_pass import FoldDyTAffineIntoConvPass  # noqa
from .fold_dyt_alpha_into_lut_pass import FoldDyTAlphaIntoLUTPass  # noqa
from .fold_qdq_with_annotated_qparams_pass import (  # noqa
    FoldAndAnnotateQParamsPass,
    QuantizeClampArgumentsPass,
)
from .fold_scalar_mul_into_conv_pass import FoldScalarMulIntoConvPass  # noqa
from .fuse_batch_norm2d_pass import FuseBatchNorm2dPass  # noqa
from .fuse_consecutive_clamps_pass import FuseConsecutiveClampsPass  # noqa
from .fuse_consecutive_concat_shapes import FuseConsecutiveConcatShapesPass  # noqa
from .fuse_consecutive_concats_pass import FuseConsecutiveConcatsPass  # noqa
from .fuse_consecutive_rescales_pass import FuseConsecutiveRescalesPass  # noqa
from .fuse_consecutive_slices_pass import FuseConsecutiveSlicesPass  # noqa
from .fuse_constant_ops_pass import (  # noqa
    ComputeConstantOpsAOTPass,
    FuseConstantArgsPass,
)
from .fuse_conv_padding_pass import FuseConvPaddingPass  # noqa
from .fuse_duplicate_users_pass import FuseDuplicateUsersPass  # noqa
from .fuse_equal_placeholders_pass import FuseEqualPlaceholdersPass  # noqa
from .fuse_identical_input_transforms_pass import (  # noqa
    FuseIdenticalInputTransformsPass,
)
from .fuse_quantized_activation_pass import FuseQuantizedActivationPass  # noqa
from .fuse_view_copy_transform_pass import FuseViewCopyTransformPass  # noqa
from .insert_const_shapes import InsertConstShapesPass  # noqa
from .insert_data_layout_casts_pass import InsertDataLayoutCastsPass  # noqa
from .insert_explicit_padding import InsertExplicitPaddingPass  # noqa
from .insert_int32_casts_after_int64_placeholders import (  # noqa
    InsertInt32CastsAfterInt64PlaceholdersPass,
)
from .insert_rescales_pass import (  # noqa
    InsertControlFlowRescalesPass,
    InsertRescaleInt32Pass,
    InsertRescalePass,
)
from .insert_sym_size_int_for_input_dims_pass import (  # noqa
    InsertSymSizeIntForInputDimsPass,
)
from .insert_table_ops import InsertTableOpsPass  # noqa
from .lower_dynamic_w8a8_linear_pass import LowerDynamicW8A8LinearPass  # noqa
from .lower_int16_reciprocal_pass import LowerInt16ReciprocalPass  # noqa
from .lower_int16_rsqrt_pass import LowerInt16RsqrtPass  # noqa
from .match_arg_dtype_pass import MatchArgDtypePass  # noqa
from .match_arg_ranks_pass import MatchArgRanksPass  # noqa
from .mm_to_bmm_pass import ConvertMmToBmmPass  # noqa
from .move_data_movement_ops_to_smaller_dtype_pass import (  # noqa
    MoveDataMovementOpsToSmallerDtypePass,
)
from .narrow_integer_elementwise_pass import (  # noqa
    NarrowIntegerElementwisePass,
    SplitQuantizedComparisonsPass,
)
from .normalize_delegate_io_layout_pass import NormalizeDelegateIOLayoutPass  # noqa
from .normalize_index_put_bool_index_tensor_pass import (  # noqa
    NormalizeIndexPutBoolIndexTensorPass,
)
from .normalize_index_put_none_indices_pass import (  # noqa
    NormalizeIndexPutNoneIndicesPass,
)
from .normalize_max_pool2d_input_rank_pass import (  # noqa
    NormalizeMaxPool2dInputRankPass,
)
from .normalize_while_initial_args_pass import NormalizeWhileInitialArgsPass  # noqa
from .prepare_gather_indices_pass import PrepareGatherIndicesPass  # noqa
from .prepare_integer_clamp_pass import PrepareIntegerClampPass  # noqa
from .promote_bool_operands_pass import PromoteBoolOperandsPass  # noqa
from .propagate_mxfp_casts_pass import PropagateMXFPCastsPass  # noqa
from .propagate_view_copy_permute_pass import (  # noqa
    PropagateViewCopyPermuteDownPass,
    PropagateViewCopyPermuteUpPass,
)
from .remove_getitem_pass import RemoveGetItemPass  # noqa
from .remove_graph_asserts_pass import RemoveGraphAssertsPass  # noqa
from .remove_noop_pass import RemoveNoopPass  # noqa
from .remove_permutes_around_elementwise_tosa_ops import (  # noqa
    RemovePermutesAroundElementwiseTosaOps,
)
from .remove_redundant_type_as_pass import RemoveRedundantTypeAsPass  # noqa
from .remove_safe_softmax_guard_pass import RemoveSafeSoftmaxGuardPass  # noqa
from .replace_scalar_with_tensor_pass import (  # noqa
    ReplaceScalarWithTensorByProfilePass,
)
from .resolve_view_copy_inferred_dim_pass import ResolveViewCopyInferredDimPass  # noqa
from .rewrite_adaptive_avg_pool2d import RewriteAdaptiveAvgPool2dPass  # noqa
from .rewrite_argmax_pass import RewriteArgmaxPass  # noqa
from .rewrite_avg_pool2d_pass import RewriteAvgPool2dPass  # noqa
from .rewrite_bool_bitwise_to_logical_pass import (  # noqa
    RewriteBoolBitwiseToLogicalPass,
)
from .rewrite_bool_to_fp32_cast_via_int8_pass import (  # noqa
    RewriteBoolToFp32CastViaInt8Pass,
)
from .rewrite_cat_slice_pass import RewriteCatSlicePass  # noqa
from .rewrite_conv_pass import RewriteConvPass  # noqa
from .rewrite_high_rank_singleton_permute_pass import (  # noqa
    RewriteHighRankSingletonPermutePass,
)
from .rewrite_index_put_pass import RewriteIndexPutPass  # noqa
from .rewrite_inplace_arithmetic_pass import RewriteInplaceArithmeticPass  # noqa
from .rewrite_int64_cast_via_int32_pass import RewriteInt64CastViaInt32Pass  # noqa
from .rewrite_le_lt_to_ge_gt_pass import RewriteLeLtToGeGtPass  # noqa
from .rewrite_matmul import RewriteMatmulPass  # noqa
from .rewrite_max_pool2d_pass import RewriteMaxPool2dPass  # noqa
from .rewrite_mxfp_conv2d import RewriteMXFPConv2dPass  # noqa
from .rewrite_mxfp_linear import RewriteMXFPLinearPass  # noqa
from .rewrite_pad import RewritePadPass  # noqa
from .rewrite_slice import RewriteSlicePass  # noqa
from .rewrite_upsample import RewriteUpsamplePass  # noqa
from .scalars_to_attribute_pass import ScalarsToAttributePass  # noqa
from .size_adjust_input_pass import SizeAdjustInputPass  # noqa
from .symbolic_to_tosa_shape_pass import SymbolicToTosaShapesPass  # noqa
from .unsqueeze_before_repeat_pass import UnsqueezeBeforeRepeatPass  # noqa
from .unsqueeze_scalar_placeholders_pass import UnsqueezeScalarPlaceholdersPass  # noqa
from .replace_inf_and_limit_values_pass import (  # noqa  # usort: skip
    ReplaceInfAndLimitValuesPass,
)
from .control_flow_const_inline import (  # noqa  # usort: skip
    ControlFlowConstInlinePass,
)

# Import all subpackages to allow extensions to patch classes
import importlib  # noqa: E402
import pkgutil  # noqa: E402

for _, _modname, _ispkg in pkgutil.iter_modules(__path__, __name__ + "."):
    if _ispkg:
        importlib.import_module(_modname)

from .arm_pass_manager import ArmPassManager  # noqa
