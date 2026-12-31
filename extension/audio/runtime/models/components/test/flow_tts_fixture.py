# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch
from executorch.exir import EdgeCompileConfig, ExecutorchBackendConfig, to_edge
from executorch.exir.native import to_native
from safetensors.torch import save_file

DIM, LATENT_DIM, FRAME_SAMPLES = 4, 2, 3
SAMPLE_RATE = 24000
MAX_PREFILL, MAX_CONTEXT = 16, 512
MAX_PERIOD = 10000.0
VOICE_FRAMES = 3
AUDIO_BOS_ID = 65536
BOS = 0.5
TOKENIZER = Path(os.environ["TOKENIZER_RESOURCES"]) / "test_sentencepiece.model"


class FlowLm(torch.nn.Module):
    def __init__(self, eos_position):
        super().__init__()
        self.eos_position = float(eos_position)

    def forward(self, embeds, positions, noise):
        last = embeds[:, -1, :]
        position = positions[-1:].float().view(1, 1)
        latent = torch.cat([position, last[:, :1] + noise[:, :1]], dim=1)
        return latent, position - self.eos_position, (last + 1).unsqueeze(1)


class KvInputFlowLm(FlowLm):
    def forward(self, embeds, positions, noise, kv, compute_kv):
        return super().forward(embeds * compute_kv + kv[:1], positions, noise)


class Mimi(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("frames", torch.zeros(1))

    def forward(self, latent, reset):
        frames = self.frames * (1 - reset) + 1
        self.frames.copy_(frames)
        return torch.cat([frames.view(1, 1, 1), latent], dim=2)


class MimiWithState(torch.nn.Module):
    def forward(self, latent, frames):
        frames = frames + 1
        return torch.cat([frames.view(1, 1, 1), latent], dim=2), frames


def mimi_program(pte):
    latent = torch.zeros(1, 1, LATENT_DIM)
    if pte:
        return MimiWithState(), (latent, torch.zeros(1)), None
    return Mimi(), (latent, torch.ones(1)), None


def export_programs(eos_position, extra=None, pte=False, flow_lm=FlowLm):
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
            flow_lm(eos_position),
            (torch.zeros(1, 2, DIM), torch.arange(2), torch.zeros(1, LATENT_DIM)),
            ({1: seq}, {0: seq}, None),
        ),
        "mimi_decode": mimi_program(pte),
    } | (extra or {})
    return {
        name: torch.export.export(module, inputs, dynamic_shapes=shapes)
        for name, (module, inputs, shapes) in methods.items()
    }


def save_package(directory, model, programs, frame_rate, temperature=0.5, **metadata):
    directory = Path(directory)
    to_native(
        programs,
        metadata={
            "model": model,
            "sample_rate": SAMPLE_RATE,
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
    directory,
    family,
    programs,
    frame_rate,
    temperature=0.5,
    *,
    external_constants=False,
    include_model=True,
    **metadata,
):
    directory = Path(directory)
    if include_model:
        metadata.setdefault("model", family)
    program = to_edge(
        programs,
        constant_methods={
            "sample_rate": SAMPLE_RATE,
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
    ).to_executorch(ExecutorchBackendConfig(external_constants=external_constants))
    with (directory / f"{family}.pte").open("wb") as file:
        program.write_to_file(file)
    if external_constants:
        program.write_tensor_data_to_file(directory)
    shutil.copyfile(TOKENIZER, directory / "tokenizer.model")


def write_voice_catalog(directory, voices, language):
    entries = [{"name": name, "file": f"voice-{name}.safetensors"} for name in voices]
    (directory / "voices.json").write_text(
        json.dumps({"languages": [language], "voices": entries})
    )


def save_voice(directory, name, frames, caches):
    """Each layer's cache is [2, 1, T, heads, head_dim], keys then values."""
    tensors = {}
    for layer, cache in enumerate(caches):
        prefix = f"transformer.layers.{layer}.self_attn/"
        tensors |= {
            prefix + "offset": torch.tensor([frames]),
            prefix + "pad": torch.tensor([0]),
            prefix + "cache": cache,
        }
    save_file(tensors, str(directory / f"voice-{name}.safetensors"))


def save_pocket_package(
    directory,
    eos_position,
    frame_rate,
    *,
    pte=False,
    flow_lm=KvInputFlowLm,
    layers=1,
    extra=None,
    **metadata,
):
    seq = torch.export.Dim("seq", min=1, max=MAX_PREFILL)
    inputs = (
        torch.zeros(1, 2, DIM),
        torch.arange(2),
        torch.zeros(1, LATENT_DIM),
        torch.zeros(2 * layers, 2, DIM),
        torch.zeros(1),
    )
    shapes = ({1: seq}, {0: seq}, None, {1: seq}, None)
    methods = {"flow_lm": (flow_lm(eos_position), inputs, shapes)} | (extra or {})
    save = save_pte_package if pte else save_package
    save(
        directory,
        "pocket_tts",
        export_programs(eos_position, methods, pte=pte),
        frame_rate,
        flow_lm_layers=layers,
        flow_lm_heads=1,
        flow_lm_max_period=MAX_PERIOD,
        **metadata,
    )
    write_voice_catalog(directory, ["alba"], "en")
    save_voice(
        directory, "alba", VOICE_FRAMES, torch.zeros(layers, 2, 1, VOICE_FRAMES, 1, DIM)
    )


def _run(directory, text, phonemes=None, temperature=None, *, profile=True, flags=()):
    output = Path(directory) / "output.f32"
    command = [
        os.environ["ET_AUDIO"],
        "tts",
        f"--model_dir={directory}",
        f"--output={output}",
        *flags,
    ]
    command += ["--phonemes_stdin"] if phonemes is not None else [f"--text={text}"]
    if temperature is not None:
        command.append(f"--temperature={temperature}")
    if not profile:
        command.append("--profile=false")
    result = subprocess.run(
        command, input=phonemes, text=True, capture_output=True, check=True
    )
    return (
        np.fromfile(output, dtype=np.float32).reshape(-1, FRAME_SAMPLES),
        result.stderr,
    )


def synthesize(directory, text=None, phonemes=None, temperature=None, flags=()):
    pcm, report = _run(directory, text, phonemes, temperature, flags=flags)
    return pcm, "truncated" if "truncated" in report else "complete"


UNSUPPORTED_OPTIONS = {
    "--voice=alba": 'no voice choice, got "alba"',
    "--language=en": 'no language choice, got "en"',
    "--speed=1.5": "no speed control",
    "--speed=nan": "no speed control",
}


def assert_rejects_unsupported_options(
    test, directory, text, options=UNSUPPORTED_OPTIONS
):
    output = Path(directory) / "output.f32"
    output.write_bytes(b"existing audio")
    for flag, message in options.items():
        with test.subTest(package=Path(directory).name, flag=flag):
            with test.assertRaises(subprocess.CalledProcessError) as error:
                synthesize(directory, text, flags=[flag])
            test.assertIn(message, error.exception.stderr)
            test.assertEqual(output.read_bytes(), b"existing audio")


def assert_mimi_profile(test, directory, text, expected):
    pcm, report = _run(directory, text, temperature=0)
    unprofiled, stderr = _run(directory, text, temperature=0, profile=False)
    np.testing.assert_array_equal(pcm, expected)
    np.testing.assert_array_equal(pcm, unprofiled)
    test.assertNotIn("Profile", stderr)

    def fields(prefix):
        lines = [
            line.removeprefix(prefix)
            for line in report.splitlines()
            if line.startswith(prefix)
        ]
        test.assertEqual(len(lines), 1, report)
        return dict(field.split("=") for field in lines[0].split())

    metrics = fields("Profile: ")
    test.assertEqual(int(metrics["audio_samples"]), pcm.size)
    test.assertEqual(int(metrics["audio_chunks"]), len(pcm))
    duration = 1000 * pcm.size / SAMPLE_RATE
    test.assertAlmostEqual(float(metrics["audio_duration_ms"]), duration, places=3)
    total = float(metrics["total_latency_ms"])
    for key in ("ttfa_ms", "callback_latency_ms"):
        test.assertGreaterEqual(float(metrics[key]), 0)
        test.assertLessEqual(float(metrics[key]), total)
    test.assertGreaterEqual(float(metrics["model_load_ms"]), 0)
    test.assertGreaterEqual(float(metrics["session_create_ms"]), 0)
    test.assertAlmostEqual(float(metrics["rtf"]) * duration, total, delta=0.002)

    stage = fields("Profile stage mimi.decode: ")
    test.assertEqual(int(stage["calls"]), len(pcm))
    decode = float(stage["total_ms"])
    mean = float(stage["mean_ms"])
    maximum = float(stage["max_ms"])
    test.assertGreaterEqual(mean, 0)
    test.assertAlmostEqual(mean, decode / len(pcm), delta=0.001)
    test.assertLessEqual(mean, maximum)
    test.assertLessEqual(maximum, decode)
    test.assertLessEqual(decode, total)


def frames(count_start, position_start, n):
    return np.array(
        [[count_start + k + 1, position_start + k, BOS + k] for k in range(n)],
        dtype=np.float32,
    )
