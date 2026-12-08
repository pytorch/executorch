# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native export of the FlowLM and streaming Mimi used by Phonon and Pocket TTS."""

import copy

import torch
from executorch.backends.native.examples.audio.audio_package import audio_package
from executorch.examples.models.llama.rope import hf_rope
from executorch.examples.models.phonon.model import (
    dynamic_shapes,
    example_inputs,
    FlowLMStep,
    MimiDecodeStep,
    mimi_state_spec,
    Phonon,
    program_metadata,
    StatefulMimiDecode,
    VoiceEmbedding,
)
from executorch.examples.models.phonon.source_transformations import (
    conv_transpose1d_as_conv1d,
    ConvTranspose1dAsConv1d,
    depthwise_conv_transpose_as_mul,
)
from executorch.examples.models.pocket_tts.model import PocketMimiDecodeStep, PocketTTS
from executorch.exir.native import NativeProgramManager
from executorch.extension.llm.export.quantize import (
    _default_group_size,
    quantize_model_,
)
from torch import nn
from torch.nn import functional as F


class _FlowLMStep(FlowLMStep):
    def _positions_and_mask(self, input_pos, seq):
        # Native cache writes take row indices directly from a graph input.
        keys = torch.arange(
            self.cfg.max_context, dtype=torch.long, device=input_pos.device
        )
        future = (input_pos[:, None] < keys[None, :]).float()
        return input_pos, future * torch.finfo(torch.float32).min


class _MimiDecodeStep(MimiDecodeStep):
    def __init__(self, model: Phonon):
        super().__init__(model)
        width = model.cfg.mimi_context + model.cfg.upsample_stride
        self.register_buffer("window_positions", torch.arange(width)[None])

    def _rope_window(self, q, k, k_state, positions):
        # Cache unrotated keys. RoPE needs only the relative positions within
        # this window, so both sets of positions are constant during decoding.
        _, t, h, hd = q.shape
        keys = torch.cat(
            [k_state.reshape(h, -1, hd), k.reshape(t, h, hd).permute(1, 0, 2)], 1
        )
        q = hf_rope(q.transpose(1, 2), self.window_positions[:, -t:], self.inv_freq)[0]
        rotated = hf_rope(keys[None], self.window_positions, self.inv_freq)[0]
        return q, rotated, keys


class _StatefulMimiDecode(StatefulMimiDecode):
    """Window-relative RoPE does not read the offset, so it is not kept as state."""

    def __init__(self, step: MimiDecodeStep):
        super().__init__(step)
        names = [name for name, _ in mimi_state_spec(step.cfg)]
        self._offset_index = names.index("rope_offset")
        delattr(self.state, "rope_offset")

    def forward(self, latent: torch.Tensor, reset: torch.Tensor) -> torch.Tensor:
        keep = 1.0 - reset
        state = [s * keep for s in self.state.buffers()]
        state.insert(self._offset_index, torch.zeros(1))
        pcm, *new_state = self.step(latent, *state)
        del new_state[self._offset_index]
        for buf, value in zip(self.state.buffers(), new_state):
            buf.copy_(value)
        return pcm


class _PocketMimiDecodeStep(PocketMimiDecodeStep, _MimiDecodeStep):
    """Pocket's attention band with window-relative RoPE."""


class _Conv1dAs2d(nn.Module):
    """The Native CPU convolution takes a constant 4-D weight."""

    def __init__(self, conv: nn.Conv1d):
        super().__init__()
        self.weight = nn.Parameter(
            conv.weight.detach().unsqueeze(2), requires_grad=False
        )
        self.bias = conv.bias
        self.stride = (1, conv.stride[0])
        self.padding = (0, conv.padding[0])
        self.dilation = (1, conv.dilation[0])
        self.groups = conv.groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, n = x.shape
        y = F.conv2d(
            x.reshape(b, c, 1, n),
            self.weight,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
        return y.reshape(b, y.shape[1], y.shape[3])


class _UpsampleConv2d(nn.Module):
    def __init__(self, conv: ConvTranspose1dAsConv1d):
        super().__init__()
        self.weight = nn.Parameter(
            conv.weight.detach().unsqueeze(2), requires_grad=False
        )
        self.bias = conv.bias
        self.out_channels = conv.out_channels
        self.stride = conv.stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, n = x.shape
        y = F.conv2d(x.reshape(b, c, 1, n), self.weight, padding=(0, 1))
        y = y.reshape(b, self.out_channels, self.stride, n + 1).transpose(2, 3)
        y = y.reshape(b, self.out_channels, (n + 1) * self.stride)
        return y if self.bias is None else y + self.bias.view(1, -1, 1)


def build_programs(model: Phonon):
    model = copy.deepcopy(model)
    metadata = program_metadata(model, mimi_state_in_program=True)
    metadata["num_mimi_state"] -= 1
    pocket = isinstance(model, PocketTTS)
    lm = model.flow_lm
    embed = (
        lm.conditioner.embed if pocket else lm.conditioners.transcript_in_segment.embed
    )
    bos = metadata.pop("bos_embeds").reshape(1, embed.embedding_dim)
    metadata["audio_bos_id"] = embed.num_embeddings
    metadata["model"] = "pocket_tts" if pocket else "phonon"
    mimi = _PocketMimiDecodeStep(model) if pocket else _MimiDecodeStep(model)
    programs = {
        "text_embed": nn.Embedding.from_pretrained(
            torch.cat((embed.weight.detach(), bos))
        ),
        "flow_lm": _FlowLMStep(model, attention="sdpa").eval(),
        "mimi_decode": _StatefulMimiDecode(mimi).eval(),
    }
    metadata["dtype"] = "fp32"
    if not pocket:
        programs["voice_embed"] = VoiceEmbedding(model).eval()
    depthwise_conv_transpose_as_mul(programs)
    conv_transpose1d_as_conv1d(programs)
    for name, module in list(mimi.named_modules()):
        if isinstance(module, nn.Conv1d):
            mimi.set_submodule(name, _Conv1dAs2d(module))
        elif isinstance(module, ConvTranspose1dAsConv1d):
            mimi.set_submodule(name, _UpsampleConv2d(module))
    return programs, metadata


def build_package(
    model: Phonon,
    *,
    quantize: str | None = None,
    quantize_group_size: int | None = None,
) -> NativeProgramManager:
    if quantize not in (None, "4bit"):
        raise ValueError(f"Unsupported Native FlowLM quantization: {quantize}")
    programs, metadata = build_programs(model)
    if quantize:
        if quantize_group_size is None:
            quantize_group_size = _default_group_size("8da4w")
        flow = programs["flow_lm"]
        for module in (flow.layers, flow.flow_net):
            quantize_model_(
                module,
                qlinear_config="8da4w",
                qlinear_group_size=quantize_group_size,
                skip_incompatible_shapes=True,
            )
        metadata.update(
            quantize=quantize,
            qlinear="8da4w",
            quantize_group_size=quantize_group_size,
        )
    inputs = example_inputs(model.cfg, mimi_state_in_program=True)
    embeds, _, noise = inputs["flow_lm"]
    inputs["flow_lm"] = (embeds, torch.arange(embeds.shape[1]), noise)
    shapes = dynamic_shapes(model.cfg)
    seq = shapes["flow_lm"][0][1]
    shapes["flow_lm"] = ({1: seq}, {0: seq}, None)
    with torch.no_grad():
        exported = {
            name: torch.export.export(
                module, inputs[name], dynamic_shapes=shapes[name], strict=False
            )
            for name, module in programs.items()
        }
    return audio_package(exported, **metadata)
