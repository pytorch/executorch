# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import executorch.extension.llm.custom_ops.custom_ops  # noqa: F401

import torch
from executorch.backends.xnnpack.test.tester.tester import xnnpack_node_types
from executorch.extension.audio.export.adapter import TargetProfile
from executorch.extension.audio.export.flow_lm.mimi_step import mimi_zero_state
from executorch.extension.audio.export.flow_lm.options import FLOW_BACKENDS
from executorch.extension.audio.export.lowering import lower
from executorch.extension.audio.export.pocket_tts.adapter import Adapter
from executorch.extension.audio.export.pocket_tts.model import (
    PocketTTS,
    TimeVarianceNorm,
)
from executorch.extension.audio.export.pocket_tts.spec import (
    catalog_assets,
    CATALOG_REVISION,
    PocketOptions,
    SPEC,
)
from executorch.extension.audio.export.quantization import quantize, QuantPlan
from executorch.extension.audio.export.spec import HubFile
from executorch.extension.audio.export.tests.flow_lm_fixtures import (
    no_kv,
    random_model,
    tiny_config,
)
from executorch.extension.audio.export.tests.flow_lm_reference import (
    FlowLMReference,
    kv_input,
    MimiReference,
)
from executorch.extension.pybindings.portable_lib import (
    _load_for_executorch,
    _load_for_executorch_from_buffer,
)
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
        state["flow_lm.bos_before_voice"] = torch.zeros(1)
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
            prompt,
            torch.arange(prompt.shape[1]),
            torch.zeros(1, model.cfg.latent_dim),
            *no_kv(model, prompt.shape[1]),
        )
        pos += prompt.shape[1]
        embeds = model.flow_lm.bos_embeds()
        for _ in range(5):
            noise = torch.randn(1, model.cfg.latent_dim)
            latent, eos, embeds = programs["flow_lm"](
                embeds, torch.tensor([pos]), noise, *no_kv(model, 1)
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
                    *no_kv(model, seq),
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
                        *no_kv(model, seq),
                    )
                    for actual, expected in zip(
                        runtime.run_method("flow_lm", args), reference(*args)
                    ):
                        torch.testing.assert_close(
                            actual, expected, atol=1e-4, rtol=1e-4
                        )
                    pos += seq

    def test_downloads_one_language(self):
        files = frozenset(
            {
                "languages/english/model.safetensors",
                "languages/spanish/model.safetensors",
            }
        )
        variant = SPEC.for_options(PocketOptions(language="es"))
        self.assertEqual(variant.revision, CATALOG_REVISION)
        self.assertEqual(
            variant.download_patterns(files, "pte", weights=True),
            {
                "languages/spanish/model.safetensors",
                "languages/spanish/tokenizer.model",
                "languages/spanish/embeddings/lola.safetensors",
            },
        )

    def test_catalog_lists_voices_without_packaging_them(self):
        embeddings = "languages/spanish/embeddings"
        files = {
            path: HubFile(SPEC.repo_id, CATALOG_REVISION, path, size, digit * 64)
            for path, size, digit in (
                (f"{embeddings}/anna.safetensors", 1, "a"),
                (f"{embeddings}/lola.safetensors", 2, "b"),
                ("languages/french/embeddings/estelle.safetensors", 3, "c"),
                ("languages/spanish/model.safetensors", 4, "d"),
            )
        }
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / embeddings).mkdir(parents=True)
            (directory / embeddings / "lola.safetensors").write_bytes(b"lola")
            lola = {"name": "lola", "file": "voice-lola.safetensors"}
            for hub_files, expected in (
                (
                    files,
                    [
                        lola
                        | {
                            "size": 2,
                            "sha256": "b" * 64,
                            "source": {
                                "repo": SPEC.repo_id,
                                "revision": CATALOG_REVISION,
                                "path": f"{embeddings}/lola.safetensors",
                            },
                        },
                        {
                            "name": "anna",
                            "file": "voice-anna.safetensors",
                            "size": 1,
                            "sha256": "a" * 64,
                            "source": {
                                "repo": SPEC.repo_id,
                                "revision": CATALOG_REVISION,
                                "path": f"{embeddings}/anna.safetensors",
                            },
                        },
                    ],
                ),
                (
                    None,
                    [
                        lola
                        | {
                            "size": 4,
                            "sha256": hashlib.sha256(b"lola").hexdigest(),
                        }
                    ],
                ),
            ):
                with self.subTest(online=hub_files is not None):
                    assets = {a.filename: a for a in catalog_assets("es", hub_files)}
                    self.assertEqual(
                        set(assets),
                        {"tokenizer.model", "voices.json", "voice-lola.safetensors"},
                    )
                    self.assertEqual(
                        json.loads(assets["voices.json"].resolve(directory)),
                        {"languages": ["es"], "voices": expected},
                    )

    def _check_voices(self, model, run):
        cfg = model.cfg
        generator = torch.Generator().manual_seed(42)

        def rand(*size):
            return torch.randn(*size, generator=generator)

        voices = [
            rand(2 * cfg.num_layers, frames, cfg.num_heads, cfg.head_dim)
            for frames in (5, 2 * cfg.max_prefill + 3)
        ]
        silence = torch.zeros(1, cfg.latent_dim)
        for voice in (*voices, *voices):
            reference = FlowLMReference(model)
            reference.load_kv(voice)
            pos = 0

            def step(embeds, noise, kv=None):
                nonlocal pos
                seq = embeds.shape[1]
                kv = no_kv(model, seq) if kv is None else (kv, torch.zeros(1))
                positions = torch.arange(pos, pos + seq)
                pos += seq
                return run(embeds, positions, noise, *kv)

            for chunk in kv_input(voice, cfg.max_period).split(cfg.max_prefill, 1):
                step(torch.zeros(1, chunk.shape[1], cfg.dim), silence, chunk.clone())
            text = rand(1, 4, cfg.dim)
            reference.prompt(text)
            step(text, silence)
            previous, embeds = None, model.flow_lm.bos_embeds()
            for _ in range(3):
                noise = rand(1, cfg.latent_dim)
                latent, eos, embeds = step(embeds, noise)
                previous, expected_eos = reference.step(previous, noise)
                torch.testing.assert_close(latent, previous[:, 0], atol=1e-4, rtol=1e-4)
                torch.testing.assert_close(eos, expected_eos, atol=1e-4, rtol=1e-4)

    def test_voices_match_reference_after_switching(self):
        model = random_model(TINY)
        for backend in FLOW_BACKENDS:
            with self.subTest(backend=backend), torch.no_grad():
                bundle = Adapter().prepare(model, TargetProfile.for_backend(backend))
                self._check_voices(model, bundle.modules["flow_lm"])
        for backend in ("portable", "xnnpack"):
            with self.subTest(program=backend):
                bundle = Adapter().prepare(model, TargetProfile.for_backend(backend))
                buffer = lower(bundle).program.get_pte_buffer()
                runtime = _load_for_executorch_from_buffer(buffer)
                self._check_voices(
                    model,
                    lambda *args, run=runtime.run_method: run("flow_lm", args),
                )

    def test_flow_lm_lowers_to_one_delegate(self):
        model = random_model(TINY)
        for backend in ("vulkan", "webgpu"):
            with self.subTest(backend=backend):
                bundle = Adapter().prepare(model, TargetProfile.for_backend(backend))
                delegation = lower(bundle).description["delegation"]["flow_lm"]
                self.assertEqual(delegation["delegates"], 1)
                self.assertEqual(delegation["non_delegated_ops"], [])

    def test_language_option_selects_the_packaged_files(self):
        bundle = Adapter().prepare(
            random_model(TINY),
            TargetProfile.for_backend("portable"),
            PocketOptions(language="fr"),
        )
        self.assertEqual(
            [asset.source_path.as_posix() for asset in bundle.assets],
            [
                "languages/french/tokenizer.model",
                "voices.json",
                "languages/french/embeddings/estelle.safetensors",
            ],
        )
        self.assertEqual(bundle.manifest_extra["model"], "pocket-tts-fr")
