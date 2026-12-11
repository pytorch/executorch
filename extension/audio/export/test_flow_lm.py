# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import tempfile
import unittest
from pathlib import Path

import torch
from executorch.backends.native.serialization import deserialize_program
from executorch.backends.native.serialization.schema import (
    AffineGroup,
    OutputKind,
    ScalarType,
)
from executorch.exir._serialize._ptn import read_ptn
from executorch.exir.native import read_metadata
from executorch.extension.audio.export.adapter import TargetProfile
from executorch.extension.audio.export.flow_lm.step import FlowLMStep
from executorch.extension.audio.export.mimi import (
    MimiDecodeStep,
    mimi_state_spec,
    mimi_zero_state,
)
from executorch.extension.audio.export.flow_lm.options import FlowLMOptions
from executorch.extension.audio.export.lowering import lower
from executorch.extension.audio.export.quantization import (
    QuantPlan,
    QuantScheme4w,
    quantize,
)
from executorch.extension.audio.export.phonon import model as phonon
from executorch.extension.audio.export.pocket_tts import model as pocket
from executorch.extension.audio.export.registry import specs
from torchao.quantization.granularity import PerGroup


def _random_model(family):
    model_cls, config_cls = (
        (pocket.PocketTTS, pocket.PocketConfig)
        if family == "pocket_tts"
        else (phonon.Phonon, phonon.PhononConfig)
    )
    cfg = config_cls(
        dim=64,
        num_heads=2,
        num_layers=2,
        ffn_dim=128,
        flow_depth=2,
        **({"duration_dim": 16} if family == "phonon" else {}),
        latent_dim=8,
        text_bins=50,
        sample_rate=1600,
        frame_rate=50.0,
        mimi_dim=32,
        n_filters=8,
        ratios=(2, 2),
        mimi_heads=2,
        mimi_layers=2,
        mimi_ffn_dim=64,
        mimi_context=12,
        max_context=64,
        max_prefill=16,
        **({"flow_dim": 32} if family == "pocket_tts" else {}),
    )
    torch.manual_seed(7)
    model = model_cls(cfg).eval().requires_grad_(False)
    for parameter in model.parameters():
        parameter.copy_(torch.randn_like(parameter) * 0.2)
    return model


def _native_package(model, **options):
    bundle = (
        next(s for s in specs() if s.name == model.family)
        .adapter()
        .prepare(model, TargetProfile.for_backend("native"), FlowLMOptions())
    )
    return lower(quantize(bundle, QuantPlan(**options))).program


class FlowLMExportTest(unittest.TestCase):
    def test_streaming_test_vectors(self):
        from executorch.extension.audio.export.verification import record_test_vectors

        for family in ("phonon", "pocket_tts"):
            adapter = next(s for s in specs() if s.name == family).adapter()
            model = _random_model(family)
            for backend in ("native", "portable"):
                with self.subTest(family=family, backend=backend):
                    bundle = adapter.prepare(model, TargetProfile.for_backend(backend))
                    calls = {
                        s.calls[0].method: s.calls
                        for s in record_test_vectors(bundle).samples
                    }
                    prefill, decode = calls["flow_lm"]
                    self.assertEqual(
                        decode.inputs[1].item(), prefill.inputs[0].shape[1]
                    )
                    first, second = calls["mimi_decode"]
                    if backend == "native":
                        self.assertEqual(
                            [first.inputs[1].item(), second.inputs[1].item()], [1, 0]
                        )
                    else:
                        torch.testing.assert_close(second.inputs[1:], first.outputs[1:])

    def test_load_quantized_safetensors_and_reorder_rope(self):
        from safetensors.torch import save_file
        from torchao.prototype.safetensors.safetensors_support import (
            flatten_tensor_state_dict,
        )
        from torchao.quantization import quantize_, IntxWeightOnlyConfig
        from executorch.extension.audio.export.components.transformer import (
            interleaved_to_half_split,
        )

        model = _random_model("phonon")
        projection = model.flow_lm.transformer.layers[0].self_attn.in_proj
        quantize_(
            projection,
            IntxWeightOnlyConfig(weight_dtype=torch.int4, granularity=PerGroup(32)),
        )
        weight = projection.weight
        state, metadata = flatten_tensor_state_dict(model.state_dict())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            save_file(state, path, metadata=metadata)
            loaded = phonon.Phonon(model.cfg).load_weights(path, ())
        actual = loaded.flow_lm.transformer.layers[0].self_attn.in_proj.weight
        self.assertIs(type(actual), type(weight))
        torch.testing.assert_close(
            actual.dequantize(),
            interleaved_to_half_split(weight.dequantize(), model.cfg.num_heads),
        )

    def test_prefill_decode_and_reset_match_original_models(self):
        for family in ("phonon", "pocket_tts"):
            with self.subTest(family=family):
                adapter = next(s for s in specs() if s.name == family).adapter()
                model = _random_model(family)
                cfg = model.cfg
                methods = adapter.prepare(
                    model, TargetProfile.for_backend("native")
                ).modules
                self.assertEqual(model.rope_layout, "interleaved")
                self.assertEqual(model.mimi.rope_layout, "interleaved")
                model.to_half_split_rope()
                reference_flow = FlowLMStep(model, attention="sdpa").eval()
                reference_mimi = MimiDecodeStep(
                    model.mimi,
                    emb_mean=model.flow_lm.emb_mean,
                    emb_std=model.flow_lm.emb_std,
                ).eval()
                position = 0
                for length in (1, cfg.max_prefill, 3, 1, 1):
                    if length == 3:
                        position = 0
                    embeds = torch.randn(1, length, cfg.dim)
                    noise = torch.randn(1, cfg.latent_dim)
                    expected = reference_flow(embeds, torch.tensor([position]), noise)
                    actual = methods["flow_lm"](
                        embeds, torch.arange(position, position + length), noise
                    )
                    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
                    position += length
                for frames in (40, 8):
                    state = mimi_zero_state(cfg)
                    for index in range(frames):
                        latent = torch.randn(1, 1, cfg.latent_dim)
                        expected, *state = reference_mimi(latent, *state)
                        actual = methods["mimi_decode"](
                            latent, torch.tensor([float(index == 0)])
                        )
                        torch.testing.assert_close(
                            actual, expected, atol=1e-4, rtol=1e-5
                        )

    def test_package_methods_state_and_constants(self):
        for family in ("phonon", "pocket_tts"):
            with self.subTest(family=family), tempfile.TemporaryDirectory() as tmp:
                model = _random_model(family)
                cfg = model.cfg
                path = str(Path(tmp) / f"{family}.ptn")
                _native_package(model).save(path)
                metadata = read_metadata(path)
                ptg, weights = read_ptn(path)
                methods = {m.name: m for m in deserialize_program(ptg).methods}
                expected = {"text_embed", "flow_lm", "mimi_decode"}
                if family == "phonon":
                    expected.add("voice_embed")
                self.assertEqual(set(methods), expected)
                self.assertEqual(metadata["dtype"], "fp32")
                self.assertEqual(metadata["model"], family)
                self.assertEqual(metadata["mimi_state_in_program"], 1)
                self.assertEqual(metadata["sample_rate"], cfg.sample_rate)
                table = weights[methods["text_embed"].constants[0].data_key]
                bos_id = metadata["audio_bos_id"]
                lm = model.flow_lm
                text_embed = (
                    lm.conditioner.embed
                    if family == "pocket_tts"
                    else lm.conditioners.transcript_in_segment.embed
                )
                self.assertEqual(bos_id, text_embed.num_embeddings)
                torch.testing.assert_close(
                    table[:bos_id], text_embed.weight, atol=0, rtol=0
                )
                torch.testing.assert_close(
                    table[bos_id], lm.bos_embeds().flatten(), atol=0, rtol=0
                )
                flow, mimi = methods["flow_lm"], methods["mimi_decode"]
                positions = next(
                    v.meta for v in flow.graph.tensor_values if v.name == "input_pos"
                )
                self.assertEqual(
                    [(d.min, d.max) for d in positions.sizes], [(1, cfg.max_prefill)]
                )
                self.assertEqual(mimi.graph.inputs, ["latent", "reset"])
                self.assertEqual(
                    [s.kind for s in mimi.output_specs].count(OutputKind.USER_OUTPUT), 1
                )
                self.assertEqual(len(flow.mutable_buffers), 2 * cfg.num_layers)
                self.assertEqual(
                    len(mimi.mutable_buffers), len(mimi_state_spec(cfg)) - 1
                )
                self.assertEqual(metadata["num_mimi_state"], len(mimi.mutable_buffers))
                for method, layers in ((flow, cfg.num_layers), (mimi, cfg.mimi_layers)):
                    targets = [node.target for node in method.graph.nodes]
                    self.assertEqual(
                        targets.count("torch.ops.native.rope.default"), 2 * layers
                    )
                    self.assertNotIn("torch.ops.aten.sin.default", targets)
                    self.assertNotIn("torch.ops.aten.cos.default", targets)

    def test_int4_scope_and_group_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "pocket_tts.ptn")
            model = _random_model("pocket_tts")
            with self.assertRaisesRegex(ValueError, "scheme"):
                _native_package(model, linear="invalid")
            _native_package(
                model,
                methods={"flow_lm"},
                linear=QuantScheme4w(weight_granularity=PerGroup(64)),
            ).save(path)
            metadata = read_metadata(path)
            graph = deserialize_program(read_ptn(path)[0])
            _native_package(model, methods={"flow_lm"}, linear=QuantScheme4w()).save(
                path
            )
            default_group_size = read_metadata(path)["quantize_group_size"]
        self.assertEqual(default_group_size, 32)
        self.assertEqual(metadata["quantize"], "4w")
        self.assertEqual(metadata["qlinear"], "4w")
        self.assertEqual(metadata["quantize_group_size"], 64)
        for method in graph.methods:
            quantized = [c for c in method.constants if c.meta.quant is not None]
            self.assertEqual(bool(quantized), method.name == "flow_lm")
            if method.name == "flow_lm":
                self.assertTrue(
                    any(c.data_key.startswith("flow_lm/out_eos.") for c in quantized)
                )
            for constant in quantized:
                scheme = constant.meta.quant.scheme
                self.assertIsInstance(scheme, AffineGroup)
                self.assertEqual(constant.meta.dtype, ScalarType.BYTE)
                self.assertEqual(
                    (scheme.quant_min, scheme.quant_max, scheme.group_size), (-8, 7, 64)
                )
