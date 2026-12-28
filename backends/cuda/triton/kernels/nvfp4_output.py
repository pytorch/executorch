# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Export-time NVFP4 prefill output policy; decode keeps its input dtype."""

import os

import torch
from torch.fx.experimental.symbolic_shapes import statically_known_true

NVFP4_DECODE_MAX_ROWS = 4


@torch._dynamo.assume_constant_result
def nvfp4_prefill_fp32_enabled():
    value = os.environ.get("ET_CUDA_NVFP4_PREFILL_OUTPUT", "input")
    if value not in ("input", "fp32"):
        raise ValueError("ET_CUDA_NVFP4_PREFILL_OUTPUT must be input or fp32")
    return value == "fp32"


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
