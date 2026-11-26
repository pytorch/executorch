# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from executorch.backends.transforms.fuse_batch_norm_with_conv import (
    FuseBatchNormWithConvPass as FuseBatchNormWithConv,
)

from .annotate_avg_pool1d import AnnotateAvgPool1D
from .annotate_get_attr import AnnotateGetAttr
from .annotate_quant_attrs import AnnotateQuantAttrs
from .annotate_stack import AnnotateStack
from .annotate_unbind import AnnotateUnbind
from .build_quant_io import BuildQuantIo
from .canonicalize_conv import CanonicalizeConv
from .constant_folding import ConstantFolding
from .convert_bmm_to_matmul import ConvertBmmToMatmul
from .convert_complex_stft import ConvertComplexStft
from .convert_full_like_to_full import ConvertFullLikeToFull
from .convert_linear_to_conv2d import ConvertLinearToConv2d
from .convert_mha_to_sha import ConvertMhaToSha
from .convert_square_to_pow import ConvertSquareToPow
from .decompose_acos import DecomposeAcos
from .decompose_addmm import DecomposeAddmm
from .decompose_any import DecomposeAny
from .decompose_as_strided import DecomposeAsStrided
from .decompose_atan2 import DecomposeAtan2
from .decompose_binary_alpha import DecomposeBinaryAlpha
from .decompose_cdist import DecomposeCDist
from .decompose_col_im import DecomposeColIm
from .decompose_diagonal import DecomposeDiagonal
from .decompose_div_mode import DecomposeDivMode
from .decompose_einsum import DecomposeEinsum
from .decompose_empty import DecomposeEmpty
from .decompose_expm1 import DecomposeExpM1
from .decompose_fill import DecomposeFill
from .decompose_glu import DecomposeGlu
from .decompose_hardsigmoid import DecomposeHardsigmoid
from .decompose_hyperbolic_variants import DecomposeHyperbolicVariants
from .decompose_linalg_vector_norm import DecomposeLinalgVectorNorm
from .decompose_log_variants import DecomposeLogVariants
from .decompose_maxpool3d import DecomposeMaxPool3d
from .decompose_minmaxdim import DecomposeMinMaxDim
from .decompose_pad import DecomposePad
from .decompose_pdist import DecomposePDist
from .decompose_reciprocal import DecomposeReciprocal
from .decompose_remainder import DecomposeRemainder
from .decompose_roll import DecomposeRoll
from .decompose_select_scatter import DecomposeSelectScatter
from .decompose_silu import DecomposeSilu
from .decompose_tan import DecomposeTan
from .decompose_threshold import DecomposeThreshold
from .decompose_triu import DecomposeTriu
from .decompose_trunc import DecomposeTrunc
from .decompose_var import DecomposeVar
from .decompose_wrap_with_autocast import DecomposeWrapWithAutocast
from .expand_broadcast_tensor_shape import ExpandBroadcastTensorShape
from .fixed_linear_keep_dim import FixedLinearKeepDim
from .fold_parameter_splits import FoldParameterSplits
from .fold_qdq import FoldQDQ
from .fold_zero_pad_into_linear import FoldZeroPadIntoLinear
from .fuse_consecutive_cast import FuseConsecutiveCast
from .fuse_consecutive_reshape import FuseConsecutiveReshape
from .fuse_consecutive_transpose import FuseConsecutiveTranspose
from .i64_to_i32 import I64toI32
from .insert_cast_for_fp_act_quantized_weight import InsertCastForFpActQuantizedWeight
from .insert_io_qdq import InsertIOQDQ
from .insert_requantize import InsertRequantize
from .insert_reshape_for_reduce_ops import InsertReshapeForReduceOps
from .layout_transform import LayoutTransform
from .lift_constant_scalar_operands import LiftConstantScalarOperands
from .lift_constant_tensors import LiftConstantTensors
from .lpai_partition_fallback_support import LpaiPartitionFallbackSupport
from .recompose_hadamard import RecomposeHadamard
from .recompose_pad_maxpool2d import RecomposePadMaxPool2d
from .recompose_pixel_unshuffle import RecomposePixelUnshuffle
from .recompose_rms_norm import RecomposeRmsNorm
from .remove_0d_tensor import Remove0DTensor
from .remove_redundancy import RemoveRedundancy
from .replace_arange_args import ReplaceArangeArgs
from .resolve_debug_handle import ResolveDebugHandle
from .seq_mse import SeqMSE
from .tag_positional_sin_cos import TagPositionalSinCos
from .tag_quant_io import TagQuantIO

__all__ = [
    AnnotateAvgPool1D,
    AnnotateGetAttr,
    AnnotateQuantAttrs,
    AnnotateStack,
    AnnotateUnbind,
    BuildQuantIo,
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
    DecomposeHardsigmoid,
    DecomposeLinalgVectorNorm,
    DecomposeLogVariants,
    DecomposeMaxPool3d,
    DecomposeMinMaxDim,
    DecomposePad,
    DecomposePDist,
    DecomposeReciprocal,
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
    FoldZeroPadIntoLinear,
    FuseBatchNormWithConv,
    FuseConsecutiveCast,
    FuseConsecutiveReshape,
    FuseConsecutiveTranspose,
    I64toI32,
    InsertCastForFpActQuantizedWeight,
    InsertIOQDQ,
    InsertReshapeForReduceOps,
    InsertRequantize,
    LayoutTransform,
    LiftConstantScalarOperands,
    LiftConstantTensors,
    LpaiPartitionFallbackSupport,
    RecomposeHadamard,
    RecomposePadMaxPool2d,
    RecomposePixelUnshuffle,
    RecomposeRmsNorm,
    Remove0DTensor,
    RemoveRedundancy,
    ReplaceArangeArgs,
    ResolveDebugHandle,
    SeqMSE,
    TagPositionalSinCos,
    TagQuantIO,
]
