# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from dataclasses import replace
from typing import Any, TYPE_CHECKING

import torch

from ..adapter import PreparedMethod
from ..spec import tensor_spec
from .mimi_step import (
    mimi_state_spec,
    mimi_zero_state,
    MimiDecodeStep,
    StatefulMimiDecode,
)
from .step import FlowLMStep, KvInputFlowLMStep

if TYPE_CHECKING:
    from .model import FlowLMModel


def program_metadata(
    model: FlowLMModel,
    flow_lm: FlowLMStep,
    mimi: MimiDecodeStep | StatefulMimiDecode,
) -> dict[str, Any]:
    cfg = model.cfg
    stateful = isinstance(mimi, StatefulMimiDecode)
    num_states = (
        len(list(mimi.state.buffers())) if stateful else len(mimi_state_spec(cfg))
    )
    metadata = {
        "sample_rate": cfg.sample_rate,
        "frame_samples": cfg.frame_samples,
        "frame_rate": cfg.frame_rate,
        "dim": cfg.dim,
        "latent_dim": cfg.latent_dim,
        "max_context": cfg.max_context,
        "max_prefill": cfg.max_prefill,
        "eos_threshold": cfg.eos_threshold,
        "temperature": cfg.temperature,
        "num_mimi_state": num_states,
        "mimi_state_in_program": int(stateful),
    }
    if isinstance(flow_lm, KvInputFlowLMStep):
        metadata |= {
            "flow_lm_layers": cfg.num_layers,
            "flow_lm_heads": cfg.num_heads,
            "flow_lm_max_period": cfg.max_period,
        }
    return metadata


def _with_kv_inputs(method: PreparedMethod, cfg) -> PreparedMethod:
    embeds, positions, noise = method.example_inputs
    rows, count = 2 * cfg.num_layers, positions.numel()
    generator = torch.Generator().manual_seed(0)
    kv = torch.randn(rows, count, cfg.dim, generator=generator)
    no_kv = torch.zeros_like(kv)
    return replace(
        method,
        example_inputs=(embeds, positions, noise, kv, torch.zeros(1)),
        dynamic_shapes=(*method.dynamic_shapes, method.dynamic_shapes[0], None),
        io_contract={
            **method.io_contract,
            "inputs": [
                *method.io_contract["inputs"],
                tensor_spec("kv", [rows, "S", cfg.dim]),
                tensor_spec("compute_kv", [1]),
            ],
        },
        follow_up_calls=(
            (embeds, positions + count, noise, no_kv, torch.ones(1)),
            (
                embeds[:, -1:],
                positions[:1] + 2 * count,
                noise,
                no_kv[:, :1],
                torch.ones(1),
            ),
        ),
    )


def prepare_methods(model, *, text_embed, flow_lm, mimi_decode, voice_embed=None):
    stateful = isinstance(mimi_decode, StatefulMimiDecode)
    cfg = model.cfg
    d, ld = cfg.dim, cfg.latent_dim
    g = torch.Generator().manual_seed(0)
    seq = torch.export.Dim("seq", min=1, max=cfg.max_prefill)
    length = 5
    voice_dim = voice_embed.input_dim if voice_embed is not None else d
    voice_inputs = torch.randn(1, length, voice_dim, generator=g)
    embeds = torch.randn(1, length, d, generator=g)
    noise = torch.zeros(1, ld)
    positions = torch.arange(length)
    latent = torch.randn(1, 1, ld, generator=g)
    state = [tensor_spec(name, list(shape)) for name, shape in mimi_state_spec(cfg)]
    methods = {
        "text_embed": PreparedMethod(
            text_embed,
            (torch.zeros(1, length, dtype=torch.long),),
            ({1: seq},),
            {
                "inputs": [tensor_spec("tokens", [1, "S"], "int64")],
                "outputs": [tensor_spec("embeds", [1, "S", d])],
            },
        )
    }
    if voice_embed is not None:
        methods["voice_embed"] = PreparedMethod(
            voice_embed,
            (voice_inputs,),
            ({1: seq},),
            {
                "inputs": [tensor_spec("voice", [1, "S", voice_dim])],
                "outputs": [tensor_spec("embeds", [1, "S", d])],
            },
        )
    methods["flow_lm"] = PreparedMethod(
        flow_lm,
        (embeds, positions, noise),
        ({1: seq}, {0: seq}, None),
        {
            "inputs": [
                tensor_spec("embeds", [1, "S", d]),
                tensor_spec("cache_position", ["S"], "int64"),
                tensor_spec("noise", [1, ld]),
            ],
            "outputs": [
                tensor_spec("latent", [1, ld]),
                tensor_spec("eos_logit", [1, 1]),
                tensor_spec("next_embeds", [1, 1, d]),
            ],
        },
        follow_up_calls=((embeds[:, -1:], positions[:1] + length, noise),),
    )
    if isinstance(flow_lm, KvInputFlowLMStep):
        methods["flow_lm"] = _with_kv_inputs(methods["flow_lm"], cfg)
    methods["mimi_decode"] = PreparedMethod(
        mimi_decode,
        (latent, *((torch.ones(1),) if stateful else mimi_zero_state(cfg))),
        None,
        {
            "inputs": [tensor_spec("latent", [1, 1, ld])]
            + ([tensor_spec("reset", [1])] if stateful else state),
            "outputs": [tensor_spec("pcm", [1, 1, cfg.frame_samples])]
            + ([] if stateful else state),
        },
        follow_up_calls=(
            (
                (latent, torch.zeros(1))
                if stateful
                else lambda inputs, outputs: (inputs[0], *outputs[1:])
            ),
        ),
    )
    return methods
