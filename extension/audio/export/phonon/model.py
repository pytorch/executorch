# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple

import torch
from torch import nn
from transformers.models.gradium_phonon_tts.modeling_gradium_phonon_tts import (
    GradiumPhononTTSConfig,
    GradiumPhononTTSDecoderLayer,
)

from ..flow_lm.flow_net import FlowNet
from ..flow_lm.model import FlowLMModel, FlowLMTTSConfig
from ..flow_lm.transformer import Transformer

TRAINING_ONLY_PREFIXES = ("flow_lm.flow.w_s_t.",)


@dataclass(frozen=True)
class PhononConfig(FlowLMTTSConfig):
    num_speakers_bins: int = 31
    num_speakers_dim: int = 16
    num_speakers_values: Tuple[str, ...] = ("0", "1", "2")
    duration_dim: int = 128
    duration_scale: float = 1000.0
    duration_max_period: float = 10000.0
    flow_dim: int | None = None
    drifting: bool = False
    audio_prompt_dim: int | None = None
    languages: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PhononConfig":
        lm, mimi = data["flow_lm"], data["mimi"]
        flow_type = lm.get("flow_type", "lsd")
        if flow_type not in ("lsd", "drifting") or (
            flow_type == "drifting" and lm.get("flow_decode") != "direct"
        ):
            raise ValueError(
                f"Unsupported Phonon flow: {flow_type!r}, decode={lm.get('flow_decode')!r}"
            )
        checks = {
            "flow_lm.gelu": (lm.get("gelu"), "erf"),
            "mimi.gelu": (mimi.get("gelu"), "erf"),
            "mimi.channels": (mimi.get("channels"), 1),
            "mimi.n_residual_layers": (mimi.get("n_residual_layers"), 1),
            "flow_lm.lut_dim": (lm.get("lut_dim"), lm["d_model"]),
            "fuser.sum": (
                data["fuser"]["sum"],
                ["num_speakers", "duration_delta"],
            ),
        }
        if flow_type == "lsd":
            if lm.get("flow_decode") == "direct":
                raise ValueError("Phonon LSD flow cannot use direct decoding")
            checks.update(
                {
                    "lsd_decode_steps": (data.get("lsd_decode_steps"), 1),
                    "flow_lm.time_rms_norm": (lm.get("time_rms_norm"), "rms"),
                }
            )
        for name, (got, want) in checks.items():
            if got != want:
                raise ValueError(f"Unsupported Phonon config: {name}={got!r}")
        conds = {c["name"]: c for c in data["conditioners"]}
        ns, dd = conds["num_speakers"]["lut"], conds["duration_delta"]["continuous"]
        mimi_hidden = mimi.get("transformer_d_model", mimi["dimension"])
        if mimi.get("decoder_dimension", mimi_hidden) != mimi_hidden:
            raise ValueError(
                "Phonon Mimi decoder width must match its transformer width"
            )
        return cls(
            dim=lm["d_model"],
            num_heads=lm["num_heads"],
            num_layers=lm["num_layers"],
            ffn_dim=lm["dim_feedforward"],
            max_period=lm["max_period"],
            text_bins=lm["n_bins"],
            latent_dim=lm["ldim"],
            flow_depth=lm["flow_depth"],
            flow_dim=lm["flow_dim"],
            drifting=flow_type == "drifting",
            audio_prompt_dim=data.get("audio_prompt_dim", 512),
            languages=tuple(data.get("languages", ())),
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
            mimi_transformer_dim=mimi_hidden,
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
        self.speaker_wavs = Conditioner(d, proj_in=cfg.audio_prompt_dim or d)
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
        self.flow_net = FlowNet(
            cfg.flow_dim or d,
            ld,
            cfg.flow_depth,
            condition_dim=d,
            drifting=cfg.drifting,
        )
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
        """Return the [1, 1, D] conditioning bias added at each generated step."""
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
    decoder_config = GradiumPhononTTSConfig
    decoder_layer = GradiumPhononTTSDecoderLayer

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


class VoiceEmbedding(nn.Module):
    def __init__(self, model: Phonon):
        super().__init__()
        self.proj = model.flow_lm.conditioners.speaker_wavs.output_proj
        self.input_dim = self.proj.in_features

    def forward(self, voice: torch.Tensor) -> torch.Tensor:
        return self.proj(voice.reshape(-1, self.input_dim)).reshape(
            1, -1, self.proj.out_features
        )
