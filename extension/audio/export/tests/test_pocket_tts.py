# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import executorch.extension.llm.custom_ops.custom_ops  # noqa: F401

import torch
from executorch.backends.xnnpack.test.tester.tester import xnnpack_node_types
from executorch.extension.audio.export.adapter import TargetProfile
from executorch.extension.audio.export.flow_lm.mimi_step import mimi_zero_state
from executorch.extension.audio.export.lowering import lower
from executorch.extension.audio.export.pocket_tts.adapter import Adapter
from executorch.extension.audio.export.pocket_tts.model import (
    PocketTTS,
    TimeVarianceNorm,
)
from executorch.extension.audio.export.pocket_tts.voice import load_voice
from executorch.extension.audio.export.quantization import quantize, QuantPlan
from executorch.extension.audio.export.tests.flow_lm_fixtures import (
    random_model,
    tiny_config,
)
from executorch.extension.audio.export.tests.flow_lm_reference import (
    FlowLMReference,
    MimiReference,
)
from executorch.extension.pybindings.portable_lib import _load_for_executorch
from safetensors.torch import save_file
from torch.nn import functional as F
from torchao.quantization import IntxUnpackedToInt8Tensor


TINY = tiny_config("pocket_tts")


class PocketTTSTest(unittest.TestCase):
    def test_time_condition_uses_sample_variance(self):
        model = random_model(TINY)
        flow = model.flow_lm.flow_net
        expected = []
        for embed, time in zip(flow.time_embed, (0.0, 1.0)):
            angle = time * embed.freqs
            x = embed.mlp[2](
                F.silu(embed.mlp[0](torch.cat([angle.cos(), angle.sin()])))
            )
            variance = ((x - x.mean()) ** 2).sum() / (x.numel() - 1)
            expected.append(x * embed.mlp[3].alpha / torch.sqrt(variance + 1e-5))
        torch.testing.assert_close(flow.lsd_time_condition()[0], sum(expected) / 2)
        norm = TimeVarianceNorm(4)
        x = torch.tensor([[1.0, 2.0, 3.0, 8.0]])
        self.assertFalse(
            torch.allclose(
                norm(x), x / (x.square().mean(-1, keepdim=True) + 1e-5).sqrt()
            )
        )

    def test_checkpoint_is_strict_except_voice_encoder(self):
        model = random_model(TINY)
        state = model.state_dict()
        state["mimi.encoder.unused"] = torch.zeros(1)
        state["flow_lm.speaker_proj_weight"] = torch.zeros(1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            save_file(state, str(path))
            loaded = PocketTTS.from_checkpoint(path, model.cfg)
            self.assertEqual(loaded.rope_layout, "half_split")
            torch.testing.assert_close(
                loaded.flow_lm.conditioner.embed.weight,
                model.flow_lm.conditioner.embed.weight,
            )
            state["unexpected_decoder_weight"] = torch.zeros(1)
            save_file(state, str(path))
            with self.assertRaisesRegex(RuntimeError, "Unexpected key"):
                PocketTTS.from_checkpoint(path, model.cfg)
            del state["unexpected_decoder_weight"]
            del state["flow_lm.out_eos.weight"]
            save_file(state, str(path))
            with self.assertRaisesRegex(RuntimeError, "Missing key"):
                PocketTTS.from_checkpoint(path, model.cfg)

    def test_streaming_programs_match_interleaved_reference(self):
        model = random_model(TINY)
        reference = FlowLMReference(model)
        mimi_model = copy.deepcopy(model)
        mimi_model.cfg = replace(model.cfg, mimi_context=model.cfg.mimi_context - 1)
        mimi = MimiReference(mimi_model)
        programs = (
            Adapter().prepare(model, TargetProfile.for_backend("portable")).modules
        )
        pos, previous, state = 0, None, mimi_zero_state(model.cfg)
        prompt = torch.randn(1, 7, model.cfg.dim)
        reference.prompt(prompt)
        programs["flow_lm"](
            prompt, torch.arange(prompt.shape[1]), torch.zeros(1, model.cfg.latent_dim)
        )
        pos += prompt.shape[1]
        embeds = model.flow_lm.bos_embeds()
        for _ in range(5):
            noise = torch.randn(1, model.cfg.latent_dim)
            latent, eos, embeds = programs["flow_lm"](
                embeds, torch.tensor([pos]), noise
            )
            previous, expected_eos = reference.step(previous, noise)
            torch.testing.assert_close(latent, previous[:, 0], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(eos, expected_eos, atol=1e-5, rtol=1e-5)
            pcm, *state = programs["mimi_decode"](latent[:, None], *state)
            torch.testing.assert_close(pcm, mimi.decode(previous), atol=1e-5, rtol=1e-5)
            pos += 1

    def test_xnnpack_program_runs_from_file(self):
        model = random_model(TINY).to_half_split_rope()
        bundle = Adapter().prepare(model, TargetProfile.for_backend("xnnpack"))
        self.assertCountEqual(
            [
                m.stride[0]
                for m in bundle.modules["mimi_decode"].modules()
                if isinstance(m, torch.nn.ConvTranspose1d)
            ],
            model.cfg.ratios,
        )
        reference = (
            Adapter().prepare(model, TargetProfile.for_backend("portable")).modules
        )
        result = lower(bundle)
        program = result.program.get_executorch_program_manager()
        node_types = xnnpack_node_types(
            program.exported_program("mimi_decode").graph_module
        )
        self.assertEqual(node_types["XNNConvTranspose2d"], 0, node_types)
        delegation = result.description["delegation"]
        self.assertGreater(delegation["flow_lm"]["delegated_nodes"], 0)
        self.assertGreater(delegation["mimi_decode"]["delegated_nodes"], 0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pocket_tts.pte"
            with path.open("wb") as output:
                program.write_to_file(output)
            runtime = _load_for_executorch(str(path))
            self.assertEqual(runtime.run_method("eos_threshold", [])[0], -4.0)
            torch.testing.assert_close(
                runtime.run_method("bos_embeds", [])[0],
                bundle.constant_tensors["bos_embeds"],
            )
            actual_state, expected_state = mimi_zero_state(model.cfg), mimi_zero_state(
                model.cfg
            )
            pos = 0
            # A second utterance starts at zero after filling the cache.
            for seq in (1, model.cfg.max_prefill, 3, 1, 1, 1):
                if seq == 3:
                    pos = 0
                tokens = torch.arange(seq).reshape(1, seq)
                embeds = runtime.run_method("text_embed", (tokens,))[0]
                torch.testing.assert_close(embeds, reference["text_embed"](tokens))
                inputs = (
                    embeds,
                    torch.arange(pos, pos + seq),
                    torch.randn(1, model.cfg.latent_dim),
                )
                actual = runtime.run_method("flow_lm", inputs)
                expected = reference["flow_lm"](*inputs)
                for got, want in zip(actual, expected):
                    torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)
                inputs = (expected[0][:, None],)
                decoded = runtime.run_method("mimi_decode", (*inputs, *actual_state))
                eager = reference["mimi_decode"](*inputs, *expected_state)
                for got, want in zip(decoded, eager):
                    torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)
                actual_state = [value.clone() for value in decoded[1:]]
                expected_state = eager[1:]
                pos += seq

    def test_quantized_xnnpack_prefill_decode_and_reset(self):
        for scheme in ("8da4w", "8da8w"):
            with self.subTest(
                scheme=scheme
            ), tempfile.TemporaryDirectory() as directory:
                model = random_model(TINY).to_half_split_rope()
                bundle = Adapter().prepare(model, TargetProfile.for_backend("xnnpack"))
                quantized = quantize(bundle, QuantPlan(linear=scheme))
                reference = copy.deepcopy(quantized.bundle.modules["flow_lm"])
                result = lower(quantized)
                program = result.program.get_executorch_program_manager()
                delegation = result.description["delegation"]
                self.assertFalse(
                    any(
                        "quant" in op
                        for op in delegation["flow_lm"]["non_delegated_ops"]
                    )
                )
                path = Path(directory) / "pocket_tts.pte"
                with path.open("wb") as output:
                    program.write_to_file(output)
                runtime = _load_for_executorch(str(path))
                if scheme == "8da4w":
                    # XNNPACK stores INT4 group scales in BF16.
                    for parameter in reference.parameters():
                        if isinstance(parameter, IntxUnpackedToInt8Tensor):
                            parameter.scale = parameter.scale.bfloat16().float()
                pos = 0
                for seq in (model.cfg.max_prefill, 1, 1, 3, 1):
                    if seq == 3:
                        pos = 0
                    args = (
                        torch.randn(1, seq, model.cfg.dim),
                        torch.arange(pos, pos + seq),
                        torch.randn(1, model.cfg.latent_dim),
                    )
                    for actual, expected in zip(
                        runtime.run_method("flow_lm", args), reference(*args)
                    ):
                        torch.testing.assert_close(
                            actual, expected, atol=1e-4, rtol=1e-4
                        )
                    pos += seq

    def test_voice_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "voice.safetensors"
            voice = torch.randn(1, 5, 64)
            save_file({"audio_prompt": voice}, str(path))
            torch.testing.assert_close(load_voice(path, 64), voice)
            with self.assertRaisesRegex(ValueError, "shape"):
                load_voice(path, 32)
            save_file({"speaker_wavs": voice}, str(path))
            with self.assertRaisesRegex(ValueError, "audio_prompt"):
                load_voice(path, 64)
