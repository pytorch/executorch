# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Export-time NVFP4 prefill policy (output dtype, kernel or dequant + matmul);
decode keeps its input dtype."""

import os

import torch
from torch.fx.experimental.symbolic_shapes import statically_known_true

NVFP4_DECODE_MAX_ROWS = 4
# Under ET_CUDA_NVFP4_PREFILL_IMPL=auto (see nvfp4_dispatch._dequant_prefill),
# without native FP4 and with input-dtype output, a static prefill M <= the
# first, or a dynamic M bounded by the second (both inclusive), keeps the fused
# kernels; any other M takes whole-weight dequant + matmul. Both compute with
# the weight's activation dtype.
NVFP4_FUSED_PREFILL_MAX_ROWS = 128
NVFP4_FUSED_PREFILL_MAX_DYNAMIC_ROWS = 64


@torch._dynamo.assume_constant_result
def nvfp4_prefill_fp32_enabled():
    value = os.environ.get("ET_CUDA_NVFP4_PREFILL_OUTPUT", "input")
    if value not in ("input", "fp32"):
        raise ValueError("ET_CUDA_NVFP4_PREFILL_OUTPUT must be input or fp32")
    return value == "fp32"


@torch._dynamo.assume_constant_result
def nvfp4_prefill_impl():
    impl = os.environ.get("ET_CUDA_NVFP4_PREFILL_IMPL", "auto")
    if impl not in ("auto", "kernel", "dequant"):
        raise ValueError("ET_CUDA_NVFP4_PREFILL_IMPL must be auto, kernel or dequant")
    return impl


@torch._dynamo.assume_constant_result
def nvfp4_small_m_enabled():
    small_m = os.environ.get("ET_CUDA_NVFP4_SMALL_M", "1")
    if small_m not in ("0", "1"):
        raise ValueError("ET_CUDA_NVFP4_SMALL_M must be 0 or 1")
    return small_m == "1"


def nvfp4_prefill_output_dtype(x, fp32_prefill_output):
    if fp32_prefill_output and not statically_known_true(
        x.shape[0] <= NVFP4_DECODE_MAX_ROWS
    ):
        return torch.float32
    return None
