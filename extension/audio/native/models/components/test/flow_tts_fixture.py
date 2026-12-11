# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Tiny packages with Phonon's text_embed, flow_lm and mimi_decode methods,
whose PCM shows what the host did, as ExecuTorch Native packages or as .pte
programs. Each PCM frame is [Mimi frames since the last reset, cache position
of the latent, first value of the embedding that produced it plus noise]."""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch
from executorch.exir import EdgeCompileConfig, to_edge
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


class FlowLmFromPosition(FlowLm):
    """flow_lm as the .pte export writes it: the position of the first row."""

    def forward(self, embeds, input_pos, noise):
        positions = input_pos + torch.arange(embeds.shape[1])
        return super().forward(embeds, positions, noise)


class Mimi(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("frames", torch.zeros(1))

    def forward(self, latent, reset):
        frames = self.frames * (1 - reset) + 1
        self.frames.copy_(frames)
        return torch.cat([frames.view(1, 1, 1), latent], dim=2)


class MimiWithState(torch.nn.Module):
    """mimi_decode as the .pte export writes it for most backends: the frames
    since the reset are an input and an output."""

    def forward(self, latent, frames):
        frames = frames + 1
        return torch.cat([frames.view(1, 1, 1), latent], dim=2), frames


def flow_lm_program(eos_position, seq, pte):
    noise = torch.zeros(1, LATENT_DIM)
    if pte:
        return (
            FlowLmFromPosition(eos_position),
            (torch.zeros(1, 2, DIM), torch.zeros(1, dtype=torch.long), noise),
            ({1: seq}, None, None),
        )
    return (
        FlowLm(eos_position),
        (torch.zeros(1, 2, DIM), torch.arange(2), noise),
        ({1: seq}, {0: seq}, None),
    )


def mimi_program(pte):
    latent = torch.zeros(1, 1, LATENT_DIM)
    if pte:
        return MimiWithState(), (latent, torch.zeros(1)), None
    return Mimi(), (latent, torch.ones(1)), None


def export_programs(eos_position, extra=None, pte=False):
    """text_embed, flow_lm and mimi_decode, plus `extra` {name: (module,
    example inputs, dynamic shapes)}. `pte` writes flow_lm and mimi_decode as
    the .pte export does."""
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
        "flow_lm": flow_lm_program(eos_position, seq, pte),
        "mimi_decode": mimi_program(pte),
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


def save_pte_package(
    directory, model, programs, frame_rate, temperature=0.5, **metadata
):
    """Writes the .pte and tokenizer.model. `metadata` overrides the constant methods."""
    directory = Path(directory)
    program = to_edge(
        programs,
        constant_methods={
            "format_version": 2,
            "sample_rate": 24000,
            "mimi_state_in_program": 0,
            "dim": DIM,
            "latent_dim": LATENT_DIM,
            "frame_samples": FRAME_SAMPLES,
            "frame_rate": float(frame_rate),
            "max_context": MAX_CONTEXT,
            "max_prefill": MAX_PREFILL,
            "eos_threshold": 0.0,
            "temperature": float(temperature),
            "bos_embeds": torch.full((1, 1, DIM), BOS),
        }
        | metadata,
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    ).to_executorch()
    with (directory / f"{model}.pte").open("wb") as file:
        program.write_to_file(file)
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
