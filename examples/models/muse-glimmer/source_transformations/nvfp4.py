# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""CUDA NVFP4 gate/up epilogues for fused Muse Glimmer MLP weights."""

# Registers triton::nvfp4_gated_linear.
import executorch.backends.cuda.quantize_op_dispatch  # noqa: F401
import torch
import torch.nn as nn
from executorch.backends.cuda.nvfp4_tensor import CudaNVFP4Tensor
from executorch.backends.cuda.quantize_op_dispatch.nvfp4_dispatch import nvfp4_policy


class CudaNVFP4MLP(nn.Module):
    """``MuseGlimmerMLP`` with the fused gate/up projection as one
    ``triton::nvfp4_gated_linear``, which picks the fused NVFP4 kernel or
    the linear dispatch plus SiLU-gating per shape. The environment's NVFP4
    policy is read here, at trace time, and passed to the op."""

    def __init__(self, mlp):
        super().__init__()
        self.norm = mlp.norm
        self.gate_up_proj = mlp.gate_up_proj
        self.down_proj = mlp.down_proj
        self.train(mlp.training)

    def forward(self, x):
        return self.down_proj(
            torch.ops.triton.nvfp4_gated_linear.default(
                self.norm(x), self.gate_up_proj.weight, *nvfp4_policy()
            )
        )


def install_nvfp4_gate_up_epilogues(model):
    """Swap every fused BF16 or FP16 NVFP4 gate/up MLP for ``CudaNVFP4MLP``;
    returns the number swapped. Idempotent.

    The SiLU-gating rounds once only on the fused weight: an MLP that keeps
    NVFP4 gate and up projections separate (the loader fuses them unless they
    differ in something one weight cannot hold, e.g. their static activation
    scales) raises instead of rounding gate and up to the activation dtype
    before ``silu(gate) * up``."""
    count = 0
    for index, layer in enumerate(model.layers):
        mlp = layer.mlp
        if isinstance(mlp, CudaNVFP4MLP):
            continue
        if not mlp.fuse_gate_up:
            if any(
                isinstance(
                    getattr(getattr(mlp, name, None), "weight", None), CudaNVFP4Tensor
                )
                for name in ("gate_proj", "up_proj")
            ):
                raise ValueError(
                    f"layer {index}: NVFP4 gate and up projections are not fused, "
                    "so the gated MLP would round each before SiLU-gating; fuse "
                    "them (equal activation scales and dtype) to export"
                )
            continue
        weight = mlp.gate_up_proj.weight
        if not isinstance(weight, CudaNVFP4Tensor):
            continue
        if weight.orig_dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(
                f"layer {index}: NVFP4 gate/up epilogues support BF16 and FP16 "
                f"weights, got {weight.orig_dtype}"
            )
        layer.mlp = CudaNVFP4MLP(mlp)
        count += 1
    return count
