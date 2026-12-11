# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native export of the FlowLM and streaming Mimi used by Phonon and Pocket TTS."""


import torch
from executorch.extension.llm.modules.rope import hf_rope
from torch import nn
from torch.nn import functional as F
from torchao.utils import TorchAOBaseTensor

from ..components.mimi import MimiDecoder
from ..mimi import MimiDecodeStep, mimi_state_spec, StatefulMimiDecode
from ..transforms import ConvTranspose1dAsConv1d
from .rewrites import conv_transpose1d_as_conv1d, depthwise_conv_transpose_as_mul
from .step import FlowLMStep


class NativeFlowLMStep(FlowLMStep):
    def _output_heads(self, h, noise):
        # Native delegate outputs follow computation order.
        return noise + self.flow_net(h, noise, self.t_cond), self.out_eos(h)

    def _positions_and_mask(self, input_pos, seq):
        # Native cache writes take row indices directly from a graph input.
        keys = torch.arange(
            self.cfg.max_context, dtype=torch.long, device=input_pos.device
        )
        future = (input_pos[:, None] < keys[None, :]).float()
        return input_pos, future * torch.finfo(torch.float32).min


class NativeMimiDecodeStep(MimiDecodeStep):
    def __init__(
        self, mimi: MimiDecoder, *, emb_mean: torch.Tensor, emb_std: torch.Tensor
    ):
        super().__init__(mimi, emb_mean=emb_mean, emb_std=emb_std)
        width = self.cfg.mimi_context + self.cfg.upsample_stride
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
        return q.transpose(0, 1), rotated, keys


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


class _EmbeddingWithBos(nn.Module):
    def __init__(self, embedding, bos):
        super().__init__()
        self.embedding = embedding
        self.register_buffer("bos", bos)

    def forward(self, tokens):
        is_bos = tokens == self.embedding.num_embeddings
        embedded = self.embedding(torch.where(is_bos, 0, tokens))
        return torch.where(is_bos.unsqueeze(-1), self.bos, embedded)


def text_embedding(model, bos):
    embed = model.text_embedding
    bos = bos.reshape(1, embed.embedding_dim)
    if isinstance(embed.weight, TorchAOBaseTensor):
        return _EmbeddingWithBos(embed, bos)
    return nn.Embedding.from_pretrained(torch.cat((embed.weight.detach(), bos)))


def mimi_decoder(mimi: NativeMimiDecodeStep):
    depthwise_conv_transpose_as_mul((mimi,))
    conv_transpose1d_as_conv1d((mimi,))
    for name, module in list(mimi.named_modules()):
        if isinstance(module, nn.Conv1d):
            mimi.set_submodule(name, _Conv1dAs2d(module))
        elif isinstance(module, ConvTranspose1dAsConv1d):
            mimi.set_submodule(name, _UpsampleConv2d(module))
    return _StatefulMimiDecode(mimi).eval()
