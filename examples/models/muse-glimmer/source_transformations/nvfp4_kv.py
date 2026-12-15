# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""NVFP4 KV cache for the CUDA Muse Glimmer export.

Replaces the full-attention (global) layers' BF16 ``FlatKVCache`` with an
NVFP4 cache (see ``backends/cuda/triton/kernels/nvfp4_kv.py`` for the layout)
and swaps their attention forward so that

  * K-norm + RoPE + NVFP4 quantization + cache store run as ONE fused kernel
    (``triton::nvfp4_kv_write``) straight from the K/V projection outputs
    (works for NVFP4 and BF16 projections alike: it only sees their outputs);
  * attention reads the NVFP4 cache directly (``triton::nvfp4_sdpa``): split-K
    decode, small-query split-K, chunked prefill; global (causal, kv_len
    bounded) and sliding-window layers. K and V are decoded exactly to BF16
    in registers; both products run on BF16 MMAs with FP32 accumulation, the
    probabilities rounded to BF16, as BF16 SDPA over the dequantized cache.

The sliding-window layers keep their BF16 ring caches and attention. The
kernels also serve ring caches (slot ``pos % capacity``, the dense ring mask's
visibility derived from the absolute positions), which this transformation
does not install.

Enabled by ``export_solo.py --kv-cache-dtype nvfp4``
(``cuda_source_transformations(use_nvfp4_kv_cache=True)``).
"""

from __future__ import annotations

import types

import executorch.backends.cuda.triton.kernels.nvfp4_kv  # noqa: F401  (registers ops)

import torch
import torch.nn as nn
from executorch.examples.models.muse_glimmer.model.model import (
    RMSNormNoWeight,
    rotate_interleaved,
)
from executorch.examples.models.muse_glimmer.source_transformations.cuda import (
    _project_qkvo,
)


class NVFP4KVCache(nn.Module):
    """K/V cache stored as NVFP4 (E2M1 codes, E4M3 K16 scales, unit global scale)."""

    def __init__(
        self,
        batch: int,
        n_kv_heads: int,
        length: int,
        head_dim: int,
        ring: bool,
        device,
    ):
        super().__init__()
        assert head_dim % 32 == 0 and head_dim & (head_dim - 1) == 0
        self.ring = ring
        codes = (batch, n_kv_heads, length, head_dim // 2)
        scales = (batch, n_kv_heads, length, head_dim // 16)
        self.register_buffer(
            "k_q",
            torch.zeros(codes, dtype=torch.uint8, device=device),
            persistent=False,
        )
        self.register_buffer(
            "k_s",
            torch.zeros(scales, dtype=torch.uint8, device=device),
            persistent=False,
        )
        self.register_buffer(
            "v_q",
            torch.zeros(codes, dtype=torch.uint8, device=device),
            persistent=False,
        )
        self.register_buffer(
            "v_s",
            torch.zeros(scales, dtype=torch.uint8, device=device),
            persistent=False,
        )


def _nvfp4_kv_attention_forward(
    self, x: torch.Tensor, input_pos: torch.Tensor, attn_mask: torch.Tensor
) -> torch.Tensor:
    B, T, _ = x.shape
    h = self.qkv_proj_norm(x)
    xq, xk, xv, og = _project_qkvo(self, h)
    xq = xq.view(B, T, self.n_heads, self.head_dim)
    xk = xk.view(B, T, self.n_kv_heads, self.head_dim)
    xv = xv.view(B, T, self.n_kv_heads, self.head_dim)

    if self.q_norm is not None:
        xq = self.q_norm(xq)
    xq = xq.transpose(1, 2)
    if self.use_rope:
        freqs = torch.outer(input_pos.float(), self.inv_freq)
        cos = torch.cos(freqs).unsqueeze(0).unsqueeze(0)
        sin = torch.sin(freqs).unsqueeze(0).unsqueeze(0)
        xq = rotate_interleaved(xq, cos, sin)
    xq = xq.to(torch.bfloat16)

    c = self.kv_cache
    # Fused: K RMS-norm (scaleless QK-norm) + RoPE + NVFP4 quantize + store.
    torch.ops.triton.nvfp4_kv_write(
        xk,
        xv,
        input_pos,
        c.k_q,
        c.k_s,
        c.v_q,
        c.v_s,
        self.inv_freq if self.use_rope else None,
        c.ring,
        self.k_norm.eps if self.k_norm is not None else None,
    )
    # Absolute number of tokens written after this step (CUDA-graph safe).
    kv_len = input_pos[0] + input_pos.shape[0]
    if self.is_sliding:
        # Same visibility as the model's dense ring mask, computed in-kernel.
        y = torch.ops.triton.nvfp4_sdpa(
            xq,
            c.k_q,
            c.k_s,
            c.v_q,
            c.v_s,
            None,
            False,
            self.attn_scale,
            kv_len,
            self.window_size,
        )
    else:
        y = torch.ops.triton.nvfp4_sdpa(
            xq,
            c.k_q,
            c.k_s,
            c.v_q,
            c.v_s,
            None,
            True,
            self.attn_scale,
            kv_len,
        )
    y = y.transpose(1, 2).contiguous()
    if self.use_o_gate and og is not None:
        og = og.view(B, T, self.n_heads, self.head_dim)
        y = torch.sigmoid(og) * y
    return self.o_proj(y.reshape(B, T, -1))


def check_nvfp4_kv_cache_supported(model: nn.Module) -> None:
    """The unit global scale relies on the gainless K norm bounding the K of
    the full-attention layers, which store NVFP4."""
    for layer in model.layers:
        attn = layer.self_attn
        if not attn.is_sliding and not isinstance(attn.k_norm, RMSNormNoWeight):
            raise ValueError("The NVFP4 KV cache requires the gainless QK norm")


def install_nvfp4_kv_cache(model: nn.Module) -> None:
    """Swap the full-attention layers to the NVFP4 KV cache (same lengths as
    their BF16 caches); the sliding-window layers keep BF16."""
    check_nvfp4_kv_cache_supported(model)
    n_swapped = 0
    for layer in model.layers:
        attn = layer.self_attn
        if attn.is_sliding:
            continue
        old = attn.kv_cache
        device = old.k_cache.device if old.k_cache.device.type != "meta" else "cpu"
        attn.kv_cache = NVFP4KVCache(
            old.k_cache.shape[0],
            attn.n_kv_heads,
            old.k_cache.shape[2],
            attn.head_dim,
            attn.is_sliding,
            device,
        )
        attn.forward = types.MethodType(_nvfp4_kv_attention_forward, attn)
        n_swapped += 1
    print(
        f"[muse_glimmer cuda] NVFP4 KV cache: {n_swapped} full-attention layers "
        f"(of {len(model.layers)})"
    )
