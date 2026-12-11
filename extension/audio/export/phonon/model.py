# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""PyTorch definition of Gradium's Phonon text-to-speech model.

Phonon (https://huggingface.co/gradium/phonon-31m-en) builds on Kyutai's
Pocket TTS and the Mimi codec. The modules below follow the official runtime
(xn-ptts, see NOTICE) and their parameter names match the keys of the official
`model.safetensors`, so the checkpoint loads with `strict=True`.

Generation runs four programs that the audio exporter captures as methods of one
`.pte` file (see the Phonon example for the I/O contract):

  text_embed(tokens)        text conditioner lookup, [1, S] -> [1, S, D]
  voice_embed(voice)        voice prompt projection, [1, T, D] -> [1, T, D]
  flow_lm(embeds, input_pos, noise)
                            causal transformer with its KV cache inside the
                            program, then the EOS logit and the one-step
                            flow-matching head for the last position
  mimi_decode(latent, *state)
                            one 80 ms frame of the streaming Mimi decoder; all
                            streaming state is explicit input and output
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple

import torch
from torch import nn

from ..components.flow_lm import FlowNet
from ..components.transformer import Transformer
from ..flow_lm.model import FlowLMModel, FlowLMTTSConfig

# Checkpoint tensors the official runtime drops: a training-only loss weighting
# network.
TRAINING_ONLY_PREFIXES = ("flow_lm.flow.w_s_t.",)


@dataclass(frozen=True)
class PhononConfig(FlowLMTTSConfig):
    # Conditioners summed into every generated step
    num_speakers_bins: int = 31
    num_speakers_dim: int = 16
    num_speakers_values: Tuple[str, ...] = ("0", "1", "2")
    duration_dim: int = 128
    duration_scale: float = 1000.0
    duration_max_period: float = 10000.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PhononConfig":
        """Parse the official `config.json`, rejecting variants this example
        does not implement."""
        lm, mimi = data["flow_lm"], data["mimi"]
        checks = {
            "lsd_decode_steps": (data.get("lsd_decode_steps"), 1),
            "flow_lm.time_rms_norm": (lm.get("time_rms_norm"), "rms"),
            "flow_lm.gelu": (lm.get("gelu"), "erf"),
            "mimi.gelu": (mimi.get("gelu"), "erf"),
            "mimi.channels": (mimi.get("channels"), 1),
            "mimi.n_residual_layers": (mimi.get("n_residual_layers"), 1),
            "flow_lm.lut_dim": (lm.get("lut_dim"), lm["d_model"]),
            "flow_lm.flow_dim": (lm.get("flow_dim"), lm["d_model"]),
            "fuser.sum": (
                data["fuser"]["sum"],
                ["num_speakers", "duration_delta"],
            ),
        }
        for name, (got, want) in checks.items():
            if got != want:
                raise ValueError(f"Unsupported Phonon config: {name}={got!r}")
        conds = {c["name"]: c for c in data["conditioners"]}
        ns, dd = conds["num_speakers"]["lut"], conds["duration_delta"]["continuous"]
        return cls(
            dim=lm["d_model"],
            num_heads=lm["num_heads"],
            num_layers=lm["num_layers"],
            ffn_dim=lm["dim_feedforward"],
            max_period=lm["max_period"],
            text_bins=lm["n_bins"],
            latent_dim=lm["ldim"],
            flow_depth=lm["flow_depth"],
            eos_threshold=data["eos_threshold"],
            num_speakers_bins=ns["n_bins"],
            num_speakers_dim=ns["dim"],
            num_speakers_values=tuple(ns["possible_values"]),
            duration_dim=dd["dim"],
            duration_scale=dd["scale_factor"],
            duration_max_period=dd["max_period"],
            sample_rate=mimi["sample_rate"],
            frame_rate=mimi["frame_rate"],
            mimi_dim=mimi["dimension"],
            n_filters=mimi["n_filters"],
            ratios=tuple(mimi["ratios"]),
            kernel_size=mimi["kernel_size"],
            last_kernel_size=mimi["last_kernel_size"],
            residual_kernel_size=mimi["residual_kernel_size"],
            compress=mimi["compress"],
            mimi_heads=mimi["transformer_num_heads"],
            mimi_layers=mimi["transformer_num_layers"],
            mimi_ffn_dim=mimi["transformer_dim_feedforward"],
            mimi_context=mimi["transformer_context"],
            mimi_max_period=mimi["transformer_max_period"],
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "PhononConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))


class Conditioner(nn.Module):
    def __init__(
        self,
        dim: int,
        embed: Optional[Tuple[int, int]] = None,
        proj_in: Optional[int] = None,
    ):
        super().__init__()
        # Unused at inference; kept so the checkpoint loads strictly.
        self.learnt_padding = nn.Parameter(torch.zeros(1, 1, dim))
        if embed is not None:
            self.embed = nn.Embedding(*embed)
        if proj_in is not None:
            self.output_proj = nn.Linear(proj_in, dim, bias=False)


class Conditioners(nn.Module):
    def __init__(self, cfg: PhononConfig):
        super().__init__()
        d = cfg.dim
        self.duration_delta = Conditioner(d, proj_in=cfg.duration_dim)
        self.num_speakers = Conditioner(
            d,
            embed=(cfg.num_speakers_bins + 1, cfg.num_speakers_dim),
            proj_in=cfg.num_speakers_dim,
        )
        self.speaker_wavs = Conditioner(d, proj_in=d)
        self.transcript_in_segment = Conditioner(d, embed=(cfg.text_bins + 1, d))


class ConditionProvider(nn.Module):
    def __init__(self, cfg: PhononConfig):
        super().__init__()
        self.conditioners = Conditioners(cfg)


def sinusoidal_embedding(position: float, dim: int, max_period: float) -> torch.Tensor:
    half = dim // 2
    i = torch.arange(half, dtype=torch.float32)
    phase = position / torch.pow(
        torch.tensor(max_period, dtype=torch.float32), i / (half - 1)
    )
    return torch.cat([torch.cos(phase), torch.sin(phase)])


class FlowLM(nn.Module):
    def __init__(self, cfg: PhononConfig):
        super().__init__()
        self.cfg = cfg
        d, ld = cfg.dim, cfg.latent_dim
        self.bos_emb = nn.Parameter(torch.zeros(ld))
        self.emb_mean = nn.Parameter(torch.zeros(ld))
        self.emb_std = nn.Parameter(torch.ones(ld))
        self.condition_provider = ConditionProvider(cfg)
        self.flow_net = FlowNet(d, ld, cfg.flow_depth)
        self.input_linear = nn.Linear(ld, d, bias=False)
        self.out_eos = nn.Linear(d, 1)
        self.out_norm = nn.LayerNorm(d, eps=1e-5)
        self.transformer = Transformer(cfg.num_layers, d, cfg.ffn_dim, False)

    @property
    def conditioners(self) -> Conditioners:
        return self.condition_provider.conditioners

    def summed_conditions(
        self, num_speakers: str = "1", duration_delta: float = 0.0
    ) -> torch.Tensor:
        """The conditions added to every generated step's input, [1, 1, D].
        Defaults are the official runtime's."""
        c, cfg = self.conditioners, self.cfg
        idx = cfg.num_speakers_values.index(num_speakers)
        ns = c.num_speakers.output_proj(c.num_speakers.embed.weight[idx : idx + 1])
        dd = c.duration_delta.output_proj(
            sinusoidal_embedding(
                cfg.duration_scale * duration_delta,
                cfg.duration_dim,
                cfg.duration_max_period,
            )[None]
        )
        return (ns + dd).view(1, 1, cfg.dim)

    def bos_embeds(self) -> torch.Tensor:
        """Input embedding of the first generated step, [1, 1, D]."""
        bos = self.input_linear(self.bos_emb.view(1, 1, -1))
        return bos + self.summed_conditions()


class Phonon(FlowLMModel):
    family = "phonon"

    @property
    def text_embedding(self):
        return self.flow_lm.conditioners.transcript_in_segment.embed

    def voice_embedding(self):
        return VoiceEmbedding(self).eval()

    def __init__(self, cfg: Optional[PhononConfig] = None):
        cfg = cfg if cfg is not None else PhononConfig()
        super().__init__(cfg, FlowLM(cfg))

    @classmethod
    def from_checkpoint(
        cls, checkpoint: str | Path, cfg: Optional[PhononConfig] = None
    ) -> "Phonon":
        path = Path(checkpoint)
        if cfg is None:
            cfg = PhononConfig.from_json(path.parent / "config.json")
        return cls(cfg).load_weights(path, TRAINING_ONLY_PREFIXES)


def load_voice(path: str | Path) -> torch.Tensor:
    """Speaker latents [1, T, D] from a Phonon voice `.safetensors` file
    (stored as speaker_wavs [1, D, T])."""
    from safetensors.torch import load_file

    tensors = load_file(str(path))
    if list(tensors) != ["speaker_wavs"]:
        raise ValueError(f"{path}: expected one tensor named speaker_wavs")
    return tensors["speaker_wavs"].float().transpose(1, 2).contiguous()


# ---------------------------------------------------------------------------
# Export programs
# ---------------------------------------------------------------------------


class TextEmbedding(nn.Module):
    """tokens i64[1, S] -> embeds f32[1, S, D] (text conditioner lookup)."""

    def __init__(self, model: Phonon):
        super().__init__()
        self.embed = model.flow_lm.conditioners.transcript_in_segment.embed

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.embed(tokens)


class VoiceEmbedding(nn.Module):
    """voice f32[1, T, D] -> embeds f32[1, T, D] (voice prompt projection).

    Taking the speaker latents time-major keeps the dynamic length out of any
    transpose, which not every delegate resizes."""

    def __init__(self, model: Phonon):
        super().__init__()
        self.proj = model.flow_lm.conditioners.speaker_wavs.output_proj

    def forward(self, voice: torch.Tensor) -> torch.Tensor:
        d = voice.shape[2]
        return self.proj(voice.reshape(-1, d)).reshape(1, -1, d)
