# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import os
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
PROMPT_LENGTH = 11
CODEC_EOS = 2150
REPETITION_PENALTY = 1.05


class TextEmbed(torch.nn.Module):
    def forward(self, ids):
        text = ids.float().unsqueeze(-1) * 0.000001
        return torch.cat((text, text), dim=-1)


class Talker(torch.nn.Module):
    def __init__(self):
        super().__init__()
        slopes = torch.zeros(1, 1, 3072)
        biases = torch.full((1, 1, 3072), -100.0)
        slopes[..., 2], slopes[..., 2150] = 1, 3
        biases[..., 1], biases[..., 2], biases[..., 2150] = 0, -0.5, -4
        self.register_buffer("slopes", slopes)
        self.register_buffer("biases", biases)

    def forward(self, embeds, positions):
        step = positions[-1:].float().view(1, 1, 1) - 10
        return embeds[:, :1, :], self.slopes * step + self.biases


class Predictor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer(
            "logits", -torch.arange(2048, dtype=torch.float32).view(1, 1, -1)
        )

    def forward(self, embeds, positions, head):
        step = (positions[:1] + head).float().view(1, 1, 1) * 0.000001
        return self.logits + embeds[:, :1, :1] + step


class Decode(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("ramp", torch.arange(1920, dtype=torch.float32) / 16384)

    def forward(self, codes):
        waveform = codes[:, 0, :].float().unsqueeze(-1) * 0.125 + self.ramp
        return waveform.flatten(1).unsqueeze(1)


def save_assets(directory):
    tokenizer = {
        "added_tokens": [
            {"id": index, "content": value}
            for index, value in enumerate(
                ("<|im_start|>", "<|im_end|>", "assistant", "\n", TEXT), start=1
            )
        ],
        "pre_tokenizer": {
            "type": "Split",
            "pattern": {"Regex": r"\s+(?!\S)|."},
            "behavior": "Isolated",
            "invert": False,
        },
        "model": {"type": "BPE", "vocab": {"x": 6}, "merges": [], "unk_token": None},
    }
    (directory / "tokenizer.json").write_text(json.dumps(tokenizer))
    (directory / "voices.json").write_text(
        json.dumps(
            {
                "languages": ["und"],
                "voices": [{"name": "ryan", "file": "voice-ryan.safetensors"}],
            }
        )
    )
    (directory / "custom_voice.json").write_text(
        json.dumps(
            {
                "languages": {"und": None},
                "dialects": {},
                "tokens": {
                    "tts_pad_token_id": 151671,
                    "tts_bos_token_id": 151672,
                    "tts_eos_token_id": 151673,
                    "codec_pad_id": 2148,
                    "codec_bos_id": 2149,
                    "codec_eos_token_id": 2150,
                    "codec_think_id": 2154,
                    "codec_nothink_id": 2155,
                    "codec_think_bos_id": 2156,
                    "codec_think_eos_id": 2157,
                },
                "generation": {
                    "temperature": 0.9,
                    "top_k": 50,
                    "top_p": 1,
                    "subtalker_temperature": 0.9,
                    "subtalker_top_k": 50,
                    "subtalker_top_p": 1,
                    "repetition_penalty": 1.05,
                },
            }
        )
    )
    save_file(
        {"speaker_embedding": torch.zeros(2)}, str(directory / "voice-ryan.safetensors")
    )
    save_file(
        {"primary": torch.zeros(3072, 2), "additional": torch.zeros(15, 2048, 2)},
        str(directory / "codec_embeddings.safetensors"),
    )


def export_package(directory, pte):
    text = torch.export.Dim("text", min=1, max=24)
    inner = torch.export.Dim("inner", min=1, max=2)
    frames = torch.export.Dim("frames", min=1, max=325)
    programs = {
        name: torch.export.export(module, inputs, dynamic_shapes=shapes)
        for name, module, inputs, shapes in (
            (
                "text_embed",
                TextEmbed(),
                (torch.zeros(1, 8, dtype=torch.long),),
                ({1: text},),
            ),
            (
                "talker",
                Talker(),
                (torch.zeros(1, 8, 2), torch.arange(8)),
                ({1: text}, {0: text}),
            ),
            (
                "predictor",
                Predictor(),
                (
                    torch.zeros(1, 2, 2),
                    torch.arange(2),
                    torch.zeros(1, dtype=torch.long),
                ),
                ({1: inner}, {0: inner}, None),
            ),
            (
                "decode",
                Decode(),
                (torch.zeros(1, 16, 3, dtype=torch.long),),
                ({2: frames},),
            ),
        )
    }
    metadata = {
        "model": "qwen3_tts",
        "sample_rate": 24000,
        "frame_samples": 1920,
        "talker_width": 2,
        "max_context": 64,
        "max_text_length": 24,
        "max_codec_frames": 325,
        "max_new_tokens": 8,
        "codec_group_count": 16,
        "codec_vocab_size": 2048,
        "talker_vocab_size": 3072,
        "text_vocab_size": 151936,
    }
    if pte:
        program = to_edge(
            programs,
            constant_methods=metadata,
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        ).to_executorch()
        with (directory / "qwen3_tts.pte").open("wb") as file:
            program.write_to_file(file)
    else:
        to_native(programs, metadata=metadata).save(str(directory / "qwen3_tts.ptn"))
    save_assets(directory)


def synthesize_eager():
    talker, codes, position = Talker(), [], PROMPT_LENGTH - 1
    while True:
        _, logits = talker(torch.zeros(1, 1, 2), torch.tensor([position]))
        logits = logits.flatten().clone()
        for code in set(codes):
            logits[code] *= (
                REPETITION_PENALTY if logits[code] < 0 else 1 / REPETITION_PENALTY
            )
        if len(codes) < 2:
            logits[CODEC_EOS] = -torch.inf
        code = logits.argmax().item()
        if code == CODEC_EOS:
            break
        codes.append(code)
        position += 1
    frames = torch.zeros(1, 16, len(codes), dtype=torch.long)
    frames[0, 0] = torch.tensor(codes)
    return Decode()(frames).flatten().numpy()


class Qwen3TtsSessionTest(unittest.TestCase):
    def test_matches_eager(self):
        for pte in (False, True):
            with self.subTest(pte=pte), tempfile.TemporaryDirectory() as temp:
                directory = Path(temp)
                export_package(directory, pte)
                output = directory / "output.f32"
                subprocess.run(
                    [
                        os.environ["ET_AUDIO"],
                        f"--model_dir={directory}",
                        f"--output={output}",
                        f"--text={TEXT}",
                        "--temperature=0",
                    ],
                    check=True,
                )
                pcm = np.fromfile(output, dtype=np.float32)
                self.assertGreater(len(set(pcm[::1920])), 1)
                np.testing.assert_array_equal(pcm, synthesize_eager())
