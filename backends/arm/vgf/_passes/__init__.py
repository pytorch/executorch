# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from .decompose_depthwise_conv1d_pass import DecomposeVgfDepthwiseConv1dPass  # noqa
from .fuse_grid_sampler_flow_offset import FuseGridSamplerFlowOffsetPass  # noqa
from .group_independent_custom_shaders import GroupIndependentCustomShadersPass  # noqa
from .insert_grid_sampler_grid_dequant_pass import (  # noqa
    InsertGridSamplerGridDequantPass,
)
from .rewrite_custom_sdpa_to_tosa_custom import (  # noqa
    RewriteCustomSDPAToTosaCustomPass,
)
from .rewrite_grid_sampler_to_tosa_custom import (  # noqa
    RewriteGridSamplerToTosaCustomPass,
)
