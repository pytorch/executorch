# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Self

import torch
from executorch.extension.llm.export.load import iter_checkpoint
from executorch.extension.llm.export.quant.convert import to_exportable
from torch import nn

from ..components.config import FlowLMConfig, MimiConfig
from ..components.mimi import MimiDecoder


@dataclass(frozen=True)
class FlowLMTTSConfig(MimiConfig, FlowLMConfig):
    # Export limits
    max_context: int = 512
    max_prefill: int = 128
    # Generation defaults of the official runtime
    temperature: float = 0.3


class FlowLMModel(nn.Module):
    family: str

    @property
    def text_embedding(self) -> nn.Embedding:
        raise NotImplementedError

    def voice_embedding(self) -> nn.Module | None:
        return None

    def __init__(self, cfg, flow_lm: nn.Module):
        super().__init__()
        self.cfg = cfg
        self.flow_lm = flow_lm
        self.mimi = MimiDecoder(cfg)
        self.rope_layout = "interleaved"

    def load_weights(
        self,
        path: Path,
        ignored_prefixes: tuple[str, ...],
        ignored_keys: tuple[str, ...] = (),
    ) -> Self:
        state = {
            name: tensor
            for name, tensor in iter_checkpoint(
                str(path), convert=to_exportable, dtype=torch.float32
            )
            if not name.startswith(ignored_prefixes) and name not in ignored_keys
        }
        self.requires_grad_(False).load_state_dict(state, strict=True, assign=True)
        return self.eval().to_half_split_rope()

    def to_half_split_rope(self) -> Self:
        """Permute every in_proj once for rotate-half RoPE (exact, in place)."""
        if self.rope_layout != "half_split":
            self.flow_lm.transformer.to_half_split_rope(self.cfg.num_heads)
            self.rope_layout = "half_split"
        self.mimi.to_half_split_rope()
        return self
