# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Off-graph KV cache checks and layer formats that do not require Triton."""

import torch.nn as nn
from executorch.examples.models.muse_glimmer.model.model import RMSNormNoWeight


def q4_gs32_zpf16_kv_layer_dtypes(model: nn.Module) -> list[str]:
    """Each layer's off-graph KV storage for a q4_gs32_zpf16 KV cache:
    q4_gs32_zpf16 on the full-attention layers, which store the K/V they attend
    with (NoPE), BF16 on the sliding-window ones. The lowering checks the
    head_dim the format packs."""
    for layer in model.layers:
        attn = layer.self_attn
        if not attn.is_sliding and attn.use_rope:
            raise ValueError(
                "The q4_gs32_zpf16 KV cache requires NoPE full-attention layers"
            )
    return [
        "bf16" if layer.self_attn.is_sliding else "q4_gs32_zpf16"
        for layer in model.layers
    ]


def nvfp4_kv_layer_dtypes(model: nn.Module) -> list[str]:
    """Each layer's off-graph KV storage for an NVFP4 KV cache: NVFP4 on the
    full-attention layers, BF16 on the sliding-window ones."""
    return ["bf16" if layer.self_attn.is_sliding else "nvfp4" for layer in model.layers]


def check_nvfp4_kv_cache_supported(model: nn.Module) -> None:
    """The unit global scale relies on the gainless K norm bounding the K of
    the full-attention layers, which store NVFP4."""
    for layer in model.layers:
        attn = layer.self_attn
        if not attn.is_sliding and not isinstance(attn.k_norm, RMSNormNoWeight):
            raise ValueError("The NVFP4 KV cache requires the gainless QK norm")
