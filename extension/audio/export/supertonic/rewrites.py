# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from copy import deepcopy

import torch
import torch.nn.functional as F
from executorch.examples.models.supertonic.model.text_encoder import (
    RelativeMultiHeadAttention,
)
from executorch.examples.models.supertonic.source_transformations.mlx import (
    exportable_vector_estimator,
    replace_relative_attention,
    replace_same_padding,
    replace_vocoder_causal_padding,
)
from torch import nn, Tensor

from ..adapter import TargetProfile


class _PReluFromWhere(nn.Module):
    def __init__(self, prelu: nn.PReLU):
        super().__init__()
        self.weight = prelu.weight

    def forward(self, x: Tensor) -> Tensor:
        return torch.where(x <= 0, x * self.weight, x)


class _RelativeAttentionWithPaddedTable(RelativeMultiHeadAttention):
    @classmethod
    def from_attention(cls, attention, max_text_length):
        result = cls.__new__(cls)
        nn.Module.__init__(result)
        result.channels = attention.channels
        result.num_heads = attention.num_heads
        result.head_channels = attention.head_channels
        result.radius = max(max_text_length, attention.window_size)
        pad = result.radius - attention.window_size
        result.register_buffer(
            "emb_rel_k", F.pad(attention.emb_rel_k.detach(), (0, 0, pad, pad))
        )
        result.register_buffer(
            "emb_rel_v", F.pad(attention.emb_rel_v.detach(), (0, 0, pad, pad))
        )
        result.conv_q = attention.conv_q
        result.conv_k = attention.conv_k
        result.conv_v = attention.conv_v
        result.conv_o = attention.conv_o
        return result

    def _relative_embeddings(self, embeddings: Tensor, length: int) -> Tensor:
        return embeddings[:, self.radius + 1 - length : self.radius + length]


def _prepare_text(module, name: str, native: bool, max_text_length: int):
    if not native:
        return replace_relative_attention(module)
    if name == "duration_predictor":
        encoder = module.sentence_encoder.attn_encoder
        module.predictor.activation = _PReluFromWhere(module.predictor.activation)
    else:
        encoder = module.text_encoder.attn_encoder
    encoder.attn_layers = nn.ModuleList(
        _RelativeAttentionWithPaddedTable.from_attention(layer, max_text_length)
        for layer in encoder.attn_layers
    )
    return module


def prepare_models(
    models, target: TargetProfile, max_text_length: int
) -> dict[str, nn.Module]:
    native = target.backend == "native"
    prepared = {}
    for name, module in models.items():
        module = replace_same_padding(deepcopy(module).eval())
        if name in ("duration_predictor", "text_encoder"):
            module = _prepare_text(module, name, native, max_text_length)
        elif name == "vector_estimator":
            module = exportable_vector_estimator(module)
        elif name == "vocoder":
            module = replace_vocoder_causal_padding(module)
        prepared[name] = module
    return prepared
