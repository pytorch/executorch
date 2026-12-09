# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Modules and inputs for the in-graph sampler ops (lfm3.sample and the
step_flags / hist_push / eos_done helpers) in the WebGPU op tests."""

import torch
from executorch.backends.webgpu.test.ops import lfm3_ops

lfm3_ops.register_webgpu_features()

HIST_W = 64


class SampleModule(torch.nn.Module):
    def forward(self, logits, hist, samp):
        return torch.ops.lfm3.sample(logits, hist, samp)


class StepFlagsModule(torch.nn.Module):
    def forward(self, cache_position, done, samp):
        return torch.ops.lfm3.step_flags(cache_position, done, samp)


class HistPushModule(torch.nn.Module):
    def forward(self, hist, tokens, flags):
        return torch.ops.lfm3.hist_push(hist, tokens, flags)


class EosDoneModule(torch.nn.Module):
    def forward(self, token, flags, eos):
        return torch.ops.lfm3.eos_done(token, flags, eos)


def logits_gen(peak_id: int = 5, peak=10.0, seed: int = 0):
    """randn logits, optionally with one raised id (so a repetition penalty on
    it moves the argmax)."""

    def gen(shape):
        g = torch.Generator().manual_seed(seed)
        t = torch.randn(shape, generator=g)
        if peak is not None:
            t.view(-1)[peak_id] = peak
        return t

    return gen


def hist_gen(ids):
    def gen(shape):
        t = torch.full(shape, -1.0)
        if ids:
            t.view(-1)[-len(ids) :] = torch.tensor(ids, dtype=torch.float32)
        return t

    return gen


def const_gen(values):
    def gen(shape):
        return torch.tensor(values, dtype=torch.float32).reshape(shape)

    return gen


def int_gen(values):
    def gen(shape):
        return torch.tensor(values, dtype=torch.int32).reshape(shape)

    return gen


def samp(temperature, top_k=40, top_p=0.9, penalty=1.0, u=0.5, reset=0.0):
    return [temperature, top_k, top_p, penalty, u, 0.0, reset, 0.0]
