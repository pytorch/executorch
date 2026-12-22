# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Modules for the LFM-style decoder-layer custom ops (gated short conv,
rms_norm_add, sigmoid_gate, swa_mask) in the WebGPU op tests."""

import executorch.backends.vulkan.custom_ops_lib  # noqa: F401
import torch
from executorch.backends.webgpu.test.ops import lfm3_ops
from executorch.examples.models.llama.rope import hf_apply_rotary_emb

lfm3_ops.register_webgpu_features()


class ShortConvModule(torch.nn.Module):
    """variant: "conv", "conv2" (with keep), "state", "state2" (keep) or
    "state3" (step flags)."""

    def __init__(self, variant: str, channels: int = 64, kernel: int = 3) -> None:
        super().__init__()
        self.variant = variant
        g = torch.Generator().manual_seed(0)
        self.weight = torch.nn.Parameter(torch.randn(channels, 1, kernel, generator=g))

    def forward(self, bcx, state, *flags):
        ops = torch.ops.lfm3
        if self.variant == "conv":
            return ops.short_conv(bcx, state, self.weight)
        if self.variant == "conv2":
            return ops.short_conv2(bcx, state, flags[0], self.weight)
        if self.variant == "state":
            return ops.short_conv_state(bcx, state)
        if self.variant == "state2":
            return ops.short_conv_state2(bcx, state, flags[0])
        return ops.short_conv_state3(bcx, state, flags[0])


class RmsNormAddModule(torch.nn.Module):
    def __init__(self, width: int = 64, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.linspace(0.5, 1.5, width))
        self.eps = eps

    def forward(self, x, residual):
        return torch.ops.lfm3.rms_norm_add(x, residual, self.weight, self.eps)


class SigmoidGateModule(torch.nn.Module):
    def forward(self, x, g):
        return torch.ops.lfm3.sigmoid_gate(x, g)


class SwaMaskModule(torch.nn.Module):
    def __init__(self, window: int, max_len: int) -> None:
        super().__init__()
        self.window = window
        self.max_len = max_len

    def forward(self, cache_position):
        return torch.ops.lfm3.swa_mask(cache_position, self.window, self.max_len)


class RmsNormAddNormModule(torch.nn.Module):
    """lfm3.rms_norm_add followed by an rms_norm of its output (fused at build
    time into one rms_norm_add_norm dispatch); returns both."""

    def __init__(self, width: int = 64, eps: float = 1e-5) -> None:
        super().__init__()
        self.w_post = torch.nn.Parameter(torch.linspace(0.5, 1.5, width))
        self.w_next = torch.nn.Parameter(torch.linspace(1.5, 0.5, width))
        self.eps = eps

    def forward(self, x, residual):
        h = torch.ops.lfm3.rms_norm_add(x, residual, self.w_post, self.eps)
        hf = h * torch.rsqrt(torch.mean(h * h, dim=-1, keepdim=True) + self.eps)
        return hf * self.w_next + h


PREP_HEAD_DIM = 128


class AttentionPrepModule(torch.nn.Module):
    """Merged q|k|v|gate projection output -> split, per-head rms_norm of q and
    k, HF rotary embedding: the attention-prep sequence fused at build time into
    one dispatch. Returns the four results concatenated."""

    def __init__(self, n_q: int = 4, n_kv: int = 2, eps: float = 1e-5) -> None:
        super().__init__()
        d = PREP_HEAD_DIM
        self.sizes = [n_q * d, n_kv * d, n_kv * d, n_q]
        self.n_q, self.n_kv, self.eps = n_q, n_kv, eps
        self.q_w = torch.nn.Parameter(torch.linspace(0.5, 1.5, d))
        self.k_w = torch.nn.Parameter(torch.linspace(1.5, 0.5, d))

    def _norm(self, x, w):
        return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps) * w

    def forward(self, qkvg, freqs_cos, freqs_sin):
        b, t, _ = qkvg.shape
        d = PREP_HEAD_DIM
        q, k, v, g = torch.split(qkvg, self.sizes, dim=-1)
        q = self._norm(q.view(b, t, self.n_q, d), self.q_w)
        k = self._norm(k.view(b, t, self.n_kv, d), self.k_w)
        v = v.view(b, t, self.n_kv, d)
        q, k = hf_apply_rotary_emb(q, k, freqs_cos, freqs_sin, unsqueeze_dim=1)
        # v goes out head-major, as attention consumes it: flattened straight
        # from [b, t, n_kv, d] its view would fold into one [b, t * n_kv * d]
        # reshape and no longer be the per-head view the fusion writes.
        return torch.cat(
            [q.flatten(), k.flatten(), v.transpose(1, 2).flatten(), g.flatten()]
        )


class AddNormLinearModule(torch.nn.Module):
    """lfm3.rms_norm_add, rms_norm of its output, then a 4-bit weight-only
    linear (and optionally a gate/up pair + SwiGLU): at one token the add-norm
    runs as the prologue of the following decode GEMV."""

    def __init__(self, width: int = 256, out: int = 512, swiglu: bool = False) -> None:
        super().__init__()
        from executorch.backends.webgpu.test.ops.test_quantized_linear import (
            _make_quantized_model,
        )

        self.w_post = torch.nn.Parameter(torch.linspace(0.5, 1.5, width))
        self.w_next = torch.nn.Parameter(torch.linspace(1.5, 0.5, width))
        self.swiglu = swiglu
        self.proj = _make_quantized_model(width, out, 32, seed=1)
        if swiglu:
            self.up = _make_quantized_model(width, out, 32, seed=2)

    def forward(self, x, residual):
        h = torch.ops.lfm3.rms_norm_add(x, residual, self.w_post, 1e-5)
        y = h * torch.rsqrt(torch.mean(h * h, dim=-1, keepdim=True) + 1e-5)
        y = y * self.w_next
        out = self.proj(y)
        if self.swiglu:
            out = torch.nn.functional.silu(out) * self.up(y)
        return torch.cat([out.flatten(), h.flatten()])
