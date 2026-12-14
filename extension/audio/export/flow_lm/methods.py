# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from ..adapter import PreparedMethod
from ..spec import tensor_spec
from ..mimi import mimi_state_spec, mimi_zero_state

if TYPE_CHECKING:
    from .model import FlowLMModel


def program_metadata(
    model: FlowLMModel, mimi_state_in_program: bool = False
) -> dict[str, Any]:
    """Runtime constants shared by the streaming methods."""
    cfg = model.cfg
    with torch.no_grad():
        bos = model.flow_lm.bos_embeds().contiguous()
    return {
        "format_version": 2,
        "sample_rate": cfg.sample_rate,
        "frame_samples": cfg.frame_samples,
        "frame_rate": cfg.frame_rate,
        "dim": cfg.dim,
        "latent_dim": cfg.latent_dim,
        "max_context": cfg.max_context,
        "max_prefill": cfg.max_prefill,
        "eos_threshold": cfg.eos_threshold,
        "temperature": cfg.temperature,
        "num_mimi_state": len(mimi_state_spec(cfg)),
        "mimi_state_in_program": int(mimi_state_in_program),
        "bos_embeds": bos,
    }


def prepare_methods(model, target, *, text_embed, flow_lm, mimi_decode, stateful):
    cfg = model.cfg
    d, ld = cfg.dim, cfg.latent_dim
    g = torch.Generator().manual_seed(0)
    seq = torch.export.Dim("seq", min=1, max=cfg.max_prefill)
    length = 5
    voice_inputs = torch.randn(1, length, d, generator=g)
    embeds = torch.randn(1, length, d, generator=g)
    noise = torch.zeros(1, ld)
    native = target.runtime == "ptn"
    positions = torch.arange(length) if native else torch.tensor([0])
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
            portable=target.backend == "webgpu",
        )
    }
    if (voice := model.voice_embedding()) is not None:
        methods["voice_embed"] = PreparedMethod(
            voice,
            (voice_inputs,),
            ({1: seq},),
            {
                "inputs": [tensor_spec("voice", [1, "S", d])],
                "outputs": [tensor_spec("embeds", [1, "S", d])],
            },
        )
    methods["flow_lm"] = PreparedMethod(
        flow_lm,
        (embeds, positions, noise),
        ({1: seq}, {0: seq} if native else None, None),
        {
            "inputs": [
                tensor_spec("embeds", [1, "S", d]),
                tensor_spec("input_pos", ["S"] if native else [1], "int64"),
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
