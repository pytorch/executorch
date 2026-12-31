# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import math
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from executorch.exir import EdgeCompileConfig, to_edge
from executorch.exir.native import to_native
from safetensors.torch import save_file

TEXT = "Hi there."
SEED = 7
FLOW_STEPS = 2
DEFAULT_SPEED = 1.05
HOP = 3072
VOICES = {
    "F1": (torch.full((1, 8, 16), 0.3), torch.zeros(1, 50, 256)),
    "M1": (torch.full((1, 8, 16), 0.2), torch.full((1, 50, 256), 0.5)),
}


class Duration(torch.nn.Module):
    def forward(self, ids, style, text_mask):
        return ids[:, 0].float() * 0.000001 + style[:, 0, 0] * text_mask[:, 0, 0]


class Encoder(torch.nn.Module):
    def forward(self, ids, style, text_mask):
        return (
            ids.unsqueeze(1).float() * 0.000001
            + style[:, 0, :].unsqueeze(-1)
            + text_mask
        )


class Vector(torch.nn.Module):
    def forward(self, latent, embedding, style, latent_mask, text_mask, step, total):
        conditioned = latent + embedding[:, :1, :1] * 0.001 + style[:, :1, :1]
        return conditioned * latent_mask + text_mask[:, :, :1] * 0.001 + step / total


class Vocoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("ramp", torch.arange(HOP, dtype=torch.float32) / 4096)

    def forward(self, latent):
        return (latent[:, 0, :].unsqueeze(-1) * 0.01 + self.ramp).flatten(1)


def noise(seed, count):
    mask = 2**64 - 1
    values = []

    def uniform():
        nonlocal seed
        seed = (seed + 0x9E3779B97F4A7C15) & mask
        z = ((seed ^ (seed >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        return ((z ^ (z >> 31)) >> 11) * 2.0**-53

    while len(values) < count:
        radius = math.sqrt(-2 * math.log(1 - uniform()))
        angle = 2 * math.pi * uniform()
        values += [radius * math.cos(angle), radius * math.sin(angle)]
    return values[:count]


def export_package(directory, pte, sample_rate):
    text = torch.export.Dim("text", min=2, max=32)
    vector_text = torch.export.Dim("vector_text", min=1, max=32)
    lat = torch.export.Dim("latent", min=1, max=4)
    ids, text_mask = torch.zeros(1, 8, dtype=torch.long), torch.ones(1, 1, 8)
    style_dp, style_ttl = VOICES["F1"]
    latent = torch.zeros(1, 144, 2)
    inputs = (
        latent,
        torch.zeros(1, 256, 8),
        style_ttl,
        torch.ones(1, 1, 2),
        text_mask,
        torch.zeros(1),
        torch.ones(1),
    )
    shapes = ({2: lat}, {2: vector_text}, None, {2: lat}, {2: vector_text}, None, None)
    text_shapes = ({1: text}, None, {2: text})
    methods = {
        "duration_predictor": (Duration(), (ids, style_dp, text_mask), text_shapes),
        "text_encoder": (Encoder(), (ids, style_ttl, text_mask), text_shapes),
        "vector_estimator": (Vector(), inputs, shapes),
        "vocoder": (Vocoder(), (latent,), ({2: lat},)),
    }
    programs = {
        name: torch.export.export(module, args, dynamic_shapes=dynamic)
        for name, (module, args, dynamic) in methods.items()
    }
    metadata = {
        "model": "supertonic",
        "sample_rate": sample_rate,
        "base_chunk_size": 512,
        "chunk_compress_factor": 6,
        "flow_steps": FLOW_STEPS,
        "text_vocabulary_size": 128,
        "latent_dim": 24,
        "latent_channels": 144,
        "max_text_length": 32,
        "max_latent_length": 4,
    }
    if pte:
        program = to_edge(
            programs,
            constant_methods=metadata,
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        ).to_executorch()
        with (directory / "supertonic.pte").open("wb") as file:
            program.write_to_file(file)
    else:
        to_native(programs, metadata=metadata).save(str(directory / "supertonic.ptn"))
    (directory / "voices.json").write_text(
        json.dumps(
            {
                "languages": ["en"],
                "voices": [
                    {"name": name, "file": f"voice-{name}.safetensors"}
                    for name in VOICES
                ],
            }
        )
    )
    for name, (dp, ttl) in VOICES.items():
        save_file(
            {"style_dp": dp, "style_ttl": ttl},
            str(directory / f"voice-{name}.safetensors"),
        )
    records = b"".join(
        struct.pack("<IiBBH", i, i, chr(i).isspace() | chr(i).isalnum() << 1, 0, 0)
        for i in range(128)
    )
    (directory / "unicode_tokens.bin").write_bytes(
        b"STUTF001" + struct.pack("<I", 128) + records
    )
    return {name: module for name, (module, _, _) in methods.items()}


def synthesize_eager(modules, sample_rate, voice, speed):
    ids = torch.tensor([[ord(c) for c in f"<en>{TEXT}</en>"]])
    text_length = ids.shape[1]
    text_mask = torch.ones(1, 1, text_length)
    style_dp, style_ttl = VOICES[voice]
    predicted = modules["duration_predictor"](ids, style_dp, text_mask).item()
    samples = int(np.float32(predicted / np.float32(speed).item()).item() * sample_rate)
    latent_length = math.ceil(samples / HOP)
    latent = torch.tensor(noise(SEED, 144 * latent_length)).reshape(1, 144, -1)
    inputs = (
        modules["text_encoder"](ids, style_ttl, text_mask),
        style_ttl,
        torch.ones(1, 1, latent_length),
        text_mask,
    )
    total = torch.tensor([float(FLOW_STEPS)])
    for step in range(FLOW_STEPS):
        latent = modules["vector_estimator"](
            latent, *inputs, torch.tensor([float(step)]), total
        )
    return modules["vocoder"](latent)[0, :samples].numpy()


class SupertonicSessionTest(unittest.TestCase):
    def test_matches_eager(self):
        for pte, sample_rate in ((False, 24000), (True, 16000)):
            with tempfile.TemporaryDirectory() as temp:
                directory = Path(temp)
                modules = export_package(directory, pte, sample_rate)
                for flags, voice, speed in (
                    ([], "F1", DEFAULT_SPEED),
                    (["--voice=M1", "--language=en", "--speed=0.8"], "M1", 0.8),
                ):
                    with self.subTest(pte=pte, flags=flags):
                        output = directory / "output.f32"
                        subprocess.run(
                            [
                                os.environ["ET_AUDIO"],
                                f"--model_dir={directory}",
                                f"--output={output}",
                                f"--text={TEXT}",
                                f"--seed={SEED}",
                                *flags,
                            ],
                            check=True,
                        )
                        np.testing.assert_allclose(
                            np.fromfile(output, dtype=np.float32),
                            synthesize_eager(modules, sample_rate, voice, speed),
                            rtol=0,
                            atol=1e-5,
                        )
