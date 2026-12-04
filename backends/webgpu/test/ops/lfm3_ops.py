# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Test-only AOT definitions of the `lfm3::*` custom ops that the WebGPU runtime
implements (CPU reference + fake impls), so the op tests can export them: the
in-graph sampler (sample, step_flags, hist_push, eos_done) and the LFM-style
decoder-layer ops (short_conv*, rms_norm_add, sigmoid_gate, swa_mask).

register_webgpu_features() marks them delegate-supported (with resize).
"""

import math

import torch
import torch.nn.functional as F

lib = torch.library.Library("lfm3", "DEF")
lib.define("step_flags(Tensor cache_position, Tensor done, Tensor samp) -> Tensor")
lib.define("hist_push(Tensor hist, Tensor tokens, Tensor flags) -> Tensor")
lib.define("sample(Tensor logits, Tensor hist, Tensor samp) -> Tensor")
lib.define("eos_done(Tensor token, Tensor flags, Tensor eos) -> Tensor")
lib.define("short_conv(Tensor bcx, Tensor state, Tensor weight) -> Tensor")
lib.define("short_conv_state(Tensor bcx, Tensor state) -> Tensor")
lib.define(
    "short_conv2(Tensor bcx, Tensor state, Tensor keep, Tensor weight) -> Tensor"
)
lib.define("short_conv_state2(Tensor bcx, Tensor state, Tensor keep) -> Tensor")
lib.define("short_conv_state3(Tensor bcx, Tensor state, Tensor flags) -> Tensor")
lib.define(
    "rms_norm_add(Tensor x, Tensor residual, Tensor weight, float eps) -> Tensor"
)
lib.define("sigmoid_gate(Tensor x, Tensor g) -> Tensor")
lib.define("swa_mask(Tensor cache_position, int window, int max_len) -> Tensor")

_OPS = [
    "step_flags",
    "hist_push",
    "sample",
    "eos_done",
    "short_conv",
    "short_conv_state",
    "short_conv2",
    "short_conv_state2",
    "short_conv_state3",
    "rms_norm_add",
    "sigmoid_gate",
    "swa_mask",
]


def step_flags_impl(cache_position, done, samp):
    """[keep, freeze, 0, 0]: keep = cache_position[0] > 0; freeze = done[0]
    unless samp[6] (reset) is set."""
    keep = (cache_position[0] > 0).to(torch.float32)
    freeze = torch.where(samp[6] > 0.5, torch.zeros_like(done[0]), done[0])
    z = torch.zeros((), dtype=torch.float32)
    return torch.stack([keep, freeze, z, z])


def hist_push_impl(hist, tokens, flags):
    """The last W ids of [hist (or -1s unless keep), tokens]; hist if frozen."""
    w = hist.shape[1]
    base = torch.where(flags[0] > 0.5, hist, torch.full_like(hist, -1.0))
    new = torch.cat([base, tokens.to(torch.float32)], dim=1)[:, -w:]
    return torch.where(flags[1] > 0.5, hist, new)


def sample_ref(logits, hist, samp) -> int:
    """samp = [temperature, top_k, top_p, repetition_penalty, u, ...]."""
    v = logits.reshape(-1).to(torch.float64).clone()
    temperature, top_k, top_p, penalty, u = (float(x) for x in samp[:5])
    if penalty != 1.0:
        for t in sorted({int(x) for x in hist.reshape(-1).tolist() if x >= 0}):
            if t < v.numel():
                v[t] = v[t] / penalty if v[t] > 0 else v[t] * penalty
    finite = torch.isfinite(v)
    if not bool(finite.any()):
        return -1
    w = torch.where(finite, v, torch.full_like(v, -math.inf))
    if temperature <= 0:
        return int(torch.argmax(w))
    vals, idx = torch.topk(w, min(int(top_k), int(finite.sum())))
    probs = [math.exp((float(x) - float(vals[0])) / temperature) for x in vals]
    total = sum(probs)
    cut, acc = 0, 0.0
    while cut < len(probs):
        acc += probs[cut] / total
        cut += 1
        if acc >= top_p:
            break
    r = u * acc * total
    for i in range(cut):
        r -= probs[i]
        if r <= 0:
            return int(idx[i])
    return int(idx[cut - 1])


def sample_impl(logits, hist, samp):
    return torch.tensor([[sample_ref(logits, hist, samp)]], dtype=torch.int64)


def eos_done_impl(token, flags, eos):
    hit = (eos == token.reshape(-1)[0].to(torch.float32)).any().to(torch.float32)
    return torch.maximum(flags[1], hit).reshape(1)


def _xc(bcx, state):
    h = state.shape[1]
    b, _, x = bcx.split(h, dim=-1)
    return torch.cat([state, (b * x).transpose(1, 2)], dim=-1)


def short_conv_impl(bcx, state, weight):
    """Gated depthwise causal conv: B, C, x = bcx.split(H);
    y = C * conv1d(cat(state, (B * x)^T), weight)^T."""
    h = state.shape[1]
    c = bcx[..., h : 2 * h]
    y = F.conv1d(_xc(bcx, state), weight, None, groups=h)
    return c * y.transpose(1, 2)


def short_conv_state_impl(bcx, state):
    """The last K-1 columns of cat(state, (B * x)^T): the next call's state."""
    k1 = state.shape[-1]
    return _xc(bcx, state)[:, :, -k1:].contiguous()


def short_conv2_impl(bcx, state, keep, weight):
    return short_conv_impl(bcx, state * keep.reshape(-1)[0], weight)


def short_conv_state2_impl(bcx, state, keep):
    return short_conv_state_impl(bcx, state * keep.reshape(-1)[0])


def short_conv_state3_impl(bcx, state, flags):
    new = short_conv_state_impl(bcx, state * flags[0])
    return torch.where(flags[1] > 0.5, state, new)


def rms_norm_add_impl(x, residual, weight, eps):
    xf = x.to(torch.float32)
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return weight * xf.to(x.dtype) + residual


def sigmoid_gate_impl(x, g):
    return x * torch.sigmoid(g).unsqueeze(-1)


def swa_mask_impl(cache_position, window, max_len):
    q = cache_position[:, None]
    kv = torch.arange(max_len, dtype=cache_position.dtype)[None, :]
    inside = (kv <= q) & (kv > q - window)
    return torch.where(inside, 0.0, float("-inf")).to(torch.float32)


for _name, _fn in [
    ("step_flags", step_flags_impl),
    ("hist_push", hist_push_impl),
    ("sample", sample_impl),
    ("eos_done", eos_done_impl),
    ("short_conv", short_conv_impl),
    ("short_conv_state", short_conv_state_impl),
    ("short_conv2", short_conv2_impl),
    ("short_conv_state2", short_conv_state2_impl),
    ("short_conv_state3", short_conv_state3_impl),
    ("rms_norm_add", rms_norm_add_impl),
    ("sigmoid_gate", sigmoid_gate_impl),
    ("swa_mask", swa_mask_impl),
]:
    lib.impl(_name, _fn, "CompositeExplicitAutograd")


@torch.library.register_fake("lfm3::step_flags")
def _step_flags_fake(cache_position, done, samp):
    return samp.new_empty((4,))


@torch.library.register_fake("lfm3::hist_push")
def _hist_push_fake(hist, tokens, flags):
    return hist.new_empty(hist.shape)


@torch.library.register_fake("lfm3::sample")
def _sample_fake(logits, hist, samp):
    return logits.new_empty((1, 1), dtype=torch.int64)


@torch.library.register_fake("lfm3::eos_done")
def _eos_done_fake(token, flags, eos):
    return flags.new_empty((1,))


@torch.library.register_fake("lfm3::short_conv")
def _short_conv_fake(bcx, state, weight):
    return bcx.new_empty((bcx.shape[0], bcx.shape[1], state.shape[1]))


@torch.library.register_fake("lfm3::short_conv2")
def _short_conv2_fake(bcx, state, keep, weight):
    return bcx.new_empty((bcx.shape[0], bcx.shape[1], state.shape[1]))


@torch.library.register_fake("lfm3::short_conv_state")
def _short_conv_state_fake(bcx, state):
    return state.new_empty(state.shape)


@torch.library.register_fake("lfm3::short_conv_state2")
def _short_conv_state2_fake(bcx, state, keep):
    return state.new_empty(state.shape)


@torch.library.register_fake("lfm3::short_conv_state3")
def _short_conv_state3_fake(bcx, state, flags):
    return state.new_empty(state.shape)


@torch.library.register_fake("lfm3::rms_norm_add")
def _rms_norm_add_fake(x, residual, weight, eps):
    return x.new_empty(x.shape)


@torch.library.register_fake("lfm3::sigmoid_gate")
def _sigmoid_gate_fake(x, g):
    return x.new_empty(x.shape)


@torch.library.register_fake("lfm3::swa_mask")
def _swa_mask_fake(cache_position, window, max_len):
    return torch.empty(
        (cache_position.shape[0], max_len),
        dtype=torch.float32,
        device=cache_position.device,
    )


def register_webgpu_features() -> None:
    from executorch.backends.vulkan import utils
    from executorch.backends.vulkan.op_registry import (
        OpFeatures,
        update_features,
        vulkan_supported_ops,
    )
    from executorch.exir.dialects._ops import ops as exir_ops

    ops = [getattr(exir_ops.edge.lfm3, name).default for name in _OPS]
    ops = [op for op in ops if op not in vulkan_supported_ops]
    if not ops:
        return

    @update_features(ops)
    def _register():
        return OpFeatures(
            inputs_storage=utils.ANY_STORAGE,
            inputs_dtypes=utils.FP_INT_T,
            supports_resize=True,
            supports_highdim=True,
        )
