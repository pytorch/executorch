# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import nn, Tensor

from ..adapter import TargetProfile
from ..qwen3_decoder import CachedQwen3Decoder
from ..transforms import Conv1dAs2d, ConvTranspose1dAsConv1d, UpsampleConv2d
from .codec_model import _EuclideanCodebook, _Positions, CodecDecoder, SnakeBeta
from .talker import CodePredictor, Talker


class TalkerStep(nn.Module):
    def __init__(self, talker: Talker, context: int):
        super().__init__()
        self.talker_step = CachedQwen3Decoder(talker.model, context)
        self.head = talker.codec_head

    def forward(self, embeds: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
        hidden = self.talker_step(embeds, positions)
        return hidden, self.head(hidden)


class PredictorStep(nn.Module):
    def __init__(self, predictor: CodePredictor):
        super().__init__()
        self.predictor_step = CachedQwen3Decoder(
            predictor.model, len(predictor.lm_head) + 1
        )
        self.projection = predictor.small_to_mtp_projection
        self.register_buffer(
            "heads", torch.stack([head.weight.detach() for head in predictor.lm_head])
        )

    def forward(self, embeds: Tensor, positions: Tensor, head: Tensor) -> Tensor:
        hidden = self.predictor_step(self.projection(embeds), positions)
        selected = F.embedding(head, self.heads.flatten(1)).reshape(
            self.heads.shape[1:]
        )
        return F.linear(hidden, selected)


class TextEmbedding(nn.Module):
    def __init__(self, talker: Talker):
        super().__init__()
        self.embedding = talker.model.text_embedding
        self.projection = talker.text_projection

    def forward(self, ids: Tensor) -> Tensor:
        return self.projection(self.embedding(ids))


def prepare_talker(
    talker: Talker, target: TargetProfile, context: int
) -> dict[str, nn.Module]:
    talker = deepcopy(talker, {id(p): p for p in talker.parameters()}).eval()
    attn = "eager" if target.backend == "xnnpack" else "sdpa"
    talker.model.set_attn_implementation(attn)
    talker.code_predictor.model.set_attn_implementation(attn)
    return {
        "text_embed": TextEmbedding(talker),
        "talker": TalkerStep(talker, context),
        "predictor": PredictorStep(talker.code_predictor),
    }


class _FrozenSnakeBeta(nn.Module):
    def __init__(self, source: SnakeBeta):
        super().__init__()
        self.register_buffer("alpha", source.alpha.detach().exp()[None, :, None])
        self.register_buffer(
            "beta_inv", (source.beta.detach().exp() + 1e-9).reciprocal()[None, :, None]
        )

    def forward(self, x):
        wave = torch.sin(x * self.alpha)
        return x + self.beta_inv * (wave * wave)


class _PhaseProjection(nn.Module):
    def __init__(self, conv: nn.ConvTranspose1d):
        super().__init__()
        self.stride = conv.stride[0]
        self.out_channels = conv.out_channels
        self.weight = nn.Parameter(
            conv.weight.detach().permute(1, 2, 0).flatten(0, 1).contiguous(),
            requires_grad=False,
        )
        self.bias = nn.Parameter(
            conv.bias.detach().repeat_interleave(self.stride), requires_grad=False
        )

    def forward(self, x):
        b, _, t = x.shape
        y = F.linear(x.transpose(1, 2), self.weight, self.bias)
        return (
            y.reshape(b, t, self.out_channels, self.stride)
            .transpose(1, 2)
            .reshape(b, self.out_channels, t * self.stride)
        )


class _PositionTables(nn.Module):
    def __init__(self, source: _Positions, max_frames: int):
        super().__init__()
        # A strictly larger table keeps slicing symbolic at max_frames.
        cosine, sine, mask = source(source.inv_freq.new_empty((1, max_frames + 1, 1)))
        self.register_buffer("cosine", cosine)
        self.register_buffer("sine", sine)
        self.register_buffer("mask", mask)

    def forward(self, x):
        t = x.shape[1]
        return self.cosine[:t], self.sine[:t], self.mask[:t, :t]


@torch.no_grad()
def prepare_codec_module(
    model: CodecDecoder, target: TargetProfile, max_frames: int
) -> CodecDecoder:
    result = deepcopy(model)
    for path, module in list(result.named_modules()):
        if isinstance(module, _EuclideanCodebook):
            weight = module.embedding_sum / module.cluster_usage[:, None].clamp_min(
                1e-5
            )
            result.set_submodule(path, nn.Embedding.from_pretrained(weight))
        elif isinstance(module, _Positions):
            result.set_submodule(path, _PositionTables(module, max_frames))
        elif isinstance(module, SnakeBeta):
            result.set_submodule(path, _FrozenSnakeBeta(module))
        elif target.backend == "native":
            if isinstance(module, nn.Conv1d):
                result.set_submodule(path, Conv1dAs2d(module))
            elif isinstance(module, nn.ConvTranspose1d):
                stride = module.stride[0]
                if module.kernel_size[0] == stride:
                    result.set_submodule(path, _PhaseProjection(module))
                else:
                    result.set_submodule(
                        path, UpsampleConv2d(ConvTranspose1dAsConv1d(module))
                    )
    return result.eval()
