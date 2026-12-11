# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Tiny packages with Phonon's text_embed, flow_lm and mimi_decode methods,
whose PCM shows what the host did. Each PCM frame is [Mimi frames since the
last reset, cache position of the latent, first value of the embedding that
produced it plus noise]."""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch
from executorch.exir.native import to_native

DIM, LATENT_DIM, FRAME_SAMPLES = 4, 2, 3
MAX_PREFILL, MAX_CONTEXT = 16, 512
AUDIO_BOS_ID = 65536
BOS = 0.5
TOKENIZER = Path(os.environ["TOKENIZER_RESOURCES"]) / "test_sentencepiece.model"


class FlowLm(torch.nn.Module):
    """The end-of-speech logit is positive past eos_position."""

    def __init__(self, eos_position):
        super().__init__()
        self.eos_position = float(eos_position)

    def forward(self, embeds, positions, noise):
        last = embeds[:, -1, :]
        position = positions[-1:].float().view(1, 1)
        latent = torch.cat([position, last[:, :1] + noise[:, :1]], dim=1)
        return latent, position - self.eos_position, (last + 1).unsqueeze(1)


class Mimi(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("frames", torch.zeros(1))

    def forward(self, latent, reset):
        frames = self.frames * (1 - reset) + 1
        self.frames.copy_(frames)
        return torch.cat([frames.view(1, 1, 1), latent], dim=2)


def export_programs(eos_position, extra=None):
    """text_embed, flow_lm and mimi_decode, plus `extra` {name: (module,
    example inputs, dynamic shapes)}."""
    seq = torch.export.Dim("seq", min=1, max=MAX_PREFILL)
    weights = torch.zeros(AUDIO_BOS_ID + 1, DIM)
    weights[:, 0] = torch.arange(AUDIO_BOS_ID + 1)
    weights[AUDIO_BOS_ID] = BOS
    methods = {
        "text_embed": (
            torch.nn.Embedding.from_pretrained(weights),
            (torch.zeros(1, 2, dtype=torch.long),),
            ({1: seq},),
        ),
        "flow_lm": (
            FlowLm(eos_position),
            (torch.zeros(1, 2, DIM), torch.arange(2), torch.zeros(1, LATENT_DIM)),
            ({1: seq}, {0: seq}, None),
        ),
        "mimi_decode": (
            Mimi(),
            (torch.zeros(1, 1, LATENT_DIM), torch.ones(1)),
            None,
        ),
    } | (extra or {})
    return {
        name: torch.export.export(module, inputs, dynamic_shapes=shapes)
        for name, (module, inputs, shapes) in methods.items()
    }


def save_package(directory, model, programs, frame_rate, temperature=0.5, **metadata):
    """Writes model.ptn and tokenizer.model to directory. `metadata` overrides
    the package metadata."""
    directory = Path(directory)
    to_native(
        programs,
        metadata={
            "model": model,
            "sample_rate": 24000,
            "format_version": 2,
            "mimi_state_in_program": 1,
            "dim": DIM,
            "latent_dim": LATENT_DIM,
            "frame_samples": FRAME_SAMPLES,
            "frame_rate": float(frame_rate),
            "max_context": MAX_CONTEXT,
            "max_prefill": MAX_PREFILL,
            "eos_threshold": 0.0,
            "temperature": float(temperature),
            "audio_bos_id": AUDIO_BOS_ID,
        }
        | metadata,
    ).save(str(directory / "model.ptn"))
    shutil.copyfile(TOKENIZER, directory / "tokenizer.model")


def synthesize(directory, text=None, phonemes=None, temperature=None):
    """Runs tts_runner. Returns its PCM frames and the status it reports, or
    raises CalledProcessError."""
    output = Path(directory) / "output.f32"
    command = [
        os.environ["TTS_RUNNER"],
        f"--model_dir={directory}",
        f"--output={output}",
    ]
    command += ["--phonemes_stdin"] if phonemes is not None else [f"--text={text}"]
    if temperature is not None:
        command.append(f"--temperature={temperature}")
    result = subprocess.run(
        command, input=phonemes, text=True, capture_output=True, check=True
    )
    status = "truncated" if "truncated" in result.stderr else "complete"
    return np.fromfile(output, dtype=np.float32).reshape(-1, FRAME_SAMPLES), status


def frames(count_start, position_start, n):
    """Expected PCM frames for n latents generated from BOS at position_start,
    with Mimi's frame count continuing from count_start."""
    return np.array(
        [[count_start + k + 1, position_start + k, BOS + k] for k in range(n)],
        dtype=np.float32,
    )
