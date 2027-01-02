# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""CUDA fusion of portable NVFP4 checkpoint shards."""

import torch
from executorch.backends.cuda.nvfp4_tensor import CudaNVFP4Tensor
from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import (
    _fuse_state_dict,
)
from executorch.extension.llm.export.nvfp4 import ExportableNVFP4Tensor


def exportable(w):
    return ExportableNVFP4Tensor(
        w.qdata.view(torch.uint32), w.scale, w.per_tensor_scale, 16, w.orig_dtype
    )


def shards(k):
    generator = torch.Generator().manual_seed(2026)
    result = []
    for n, global_scale in zip((31, 19, 47), (0.25, 0.37, 0.083)):
        q = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=generator)
        s = (
            (0.03 + torch.rand(n, k // 16, generator=generator) * 0.12)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
        result.append(CudaNVFP4Tensor(q, s, torch.tensor([global_scale])))
    return result


def atomic_state_dict():
    sd = {}
    for layer in range(2):
        for name, w in zip(("q", "k", "og"), shards(192)):
            sd[f"layers.{layer}.self_attn.{name}_proj.weight"] = exportable(w)
        for name in ("gate", "up"):
            sd[f"layers.{layer}.mlp.{name}_proj.weight"] = exportable(shards(192)[0])
    return sd


def test_cuda_fuses_nvfp4_with_per_row_scales():
    sd = atomic_state_dict()
    fused, groups = _fuse_state_dict(sd, "cuda", 2)
    assert groups == {
        "layers.{}.self_attn.qko_proj.weight",
        "layers.{}.mlp.gate_up_proj.weight",
    }
    qko = fused["layers.0.self_attn.qko_proj.weight"]
    assert isinstance(qko, CudaNVFP4Tensor)
    assert qko.per_tensor_scale.numel() == 97
    assert fused["layers.0.mlp.gate_up_proj.weight"].per_tensor_scale.numel() == 1
    assert torch.equal(
        qko.dequantize(),
        torch.cat(
            [
                sd[f"layers.0.self_attn.{name}_proj.weight"].dequantize()
                for name in ("q", "k", "og")
            ]
        ),
    )
    mlx, mlx_groups = _fuse_state_dict(sd, "mlx", 2)
    assert mlx_groups == {"layers.{}.mlp.gate_up_proj.weight"}
    assert isinstance(mlx["layers.0.mlp.gate_up_proj.weight"], ExportableNVFP4Tensor)


def test_cuda_nvfp4_group_stays_separate_when_unfusable():
    sd = atomic_state_dict()
    sd["layers.1.self_attn.k_proj.weight"].act_per_tensor_scale = 0.001
    fused, groups = _fuse_state_dict(sd, "cuda", 2)
    assert groups == {"layers.{}.mlp.gate_up_proj.weight"}
    assert all(f"layers.{layer}.self_attn.q_proj.weight" in fused for layer in (0, 1))

    sd = atomic_state_dict()
    sd["layers.0.mlp.up_proj.weight"] = sd["layers.0.mlp.up_proj.weight"].dequantize()
    fused, groups = _fuse_state_dict(sd, "cuda", 2)
    assert groups == {"layers.{}.self_attn.qko_proj.weight"}
    assert fused["layers.0.mlp.up_proj.weight"] is sd["layers.0.mlp.up_proj.weight"]
