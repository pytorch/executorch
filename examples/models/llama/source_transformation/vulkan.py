# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
from executorch.examples.models.llama.attention import AttentionMHA
from executorch.examples.models.llama.source_transformation.sdpa import SDPACustom


def prepare_vulkan_attention(module: torch.nn.Module) -> torch.nn.Module:
    for attention in module.modules():
        if not isinstance(attention, AttentionMHA) or not attention.use_kv_cache:
            continue
        sdpa = attention.SDPA
        if not isinstance(sdpa, SDPACustom):
            continue
        if attention.is_sliding:
            sdpa.use_attention_mask = True
        if sdpa.use_attention_mask and attention.mask.dtype == torch.bool:
            attention.mask = torch.where(attention.mask, 0.0, -torch.inf).float()
    return module
