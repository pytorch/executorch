# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Shared limits for the CUDA path that materializes GGUF linear weights."""

GGUF_BLOCK_BYTES = {"q4_1": 20, "q8_0": 34}
GGUF_BLOCK_VALUES = 32

# Dequantization allocates a full dense BF16 weight at runtime. Bound each
# such temporary, including for output heads that are often much larger.
MAX_GGUF_LINEAR_BF16_BYTES = 64 * 1024 * 1024


def gguf_linear_fits(n: int, k: int) -> bool:
    return n * k * 2 <= MAX_GGUF_LINEAR_BF16_BYTES
