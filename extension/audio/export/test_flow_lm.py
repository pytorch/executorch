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
from executorch.extension.audio.export.flow_lm.mimi_step import (
    mimi_state_spec,
    mimi_zero_state,
    MimiDecodeStep,
)
from executorch.extension.audio.export.flow_lm.options import (
    FLOW_BACKENDS,
    FlowLMOptions,
)
from executorch.extension.audio.export.flow_lm.rewrites import fuse_sdpa_with_kv_cache
from executorch.extension.audio.export.lowering import lower
from executorch.extension.audio.export.quantization import (
    quantize,
    QuantPlan,
    QuantScheme4w,
    QuantScope,
)
from executorch.extension.audio.export.registry import specs
from executorch.extension.audio.export.tests.flow_lm_fixtures import (
    AVAILABLE_FAMILIES,
    random_model,
    tiny_config,
)
from executorch.extension.audio.export.tests.flow_lm_reference import FlowLMReference
from torchao.quantization.granularity import PerGroup


def _native_package(model, **options):
    bundle = (
        next(s for s in specs() if s.name == model.family)
        .adapter()
        .prepare(model, TargetProfile.for_backend("native"), FlowLMOptions())
    )
    return lower(quantize(bundle, QuantPlan(**options))).program


@unittest.skipUnless(AVAILABLE_FAMILIES, "requires Transformers with Pocket TTS")
class FlowLMExportTest(unittest.TestCase):
    def test_mimi_normalization_moves_with_codec(self):
        for family in AVAILABLE_FAMILIES:
            with self.subTest(family=family):
                adapter = next(s for s in specs() if s.name == family).adapter()
                model = random_model(tiny_config(family))
                bundle = adapter.prepare(model, TargetProfile.for_backend("cuda"))
                mimi = bundle.modules["mimi_decode"].to("meta")
                self.assertEqual(mimi.step.emb_mean.device.type, "meta")
                self.assertEqual(mimi.step.emb_std.device.type, "meta")

    def test_streaming_test_vectors(self):
        from executorch.extension.audio.export.verification import record_test_vectors

        for family in AVAILABLE_FAMILIES:
            adapter = next(s for s in specs() if s.name == family).adapter()
            model = random_model(tiny_config(family))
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
                    torch.testing.assert_close(
                        prefill.inputs[1], torch.arange(prefill.inputs[0].shape[1])
                    )
                    first, second = calls["mimi_decode"]
                    if backend == "native":
                        self.assertEqual(
                            [first.inputs[1].item(), second.inputs[1].item()], [1, 0]
                        )
                    else:
                        torch.testing.assert_close(second.inputs[1:], first.outputs[1:])

    def test_bos_and_mimi_state_after_rewrites(self):
        for family in AVAILABLE_FAMILIES:
            model = random_model(tiny_config(family))
            adapter = next(s for s in specs() if s.name == family).adapter()
            for backend in ("native", "cuda", "xnnpack"):
                with self.subTest(family=family, backend=backend):
                    bundle = adapter.prepare(model, TargetProfile.for_backend(backend))
                    text = bundle.modules["text_embed"]
                    tokens = torch.tensor([[1, 0]])
                    torch.testing.assert_close(
                        text(tokens), model.text_embedding(tokens)
                    )
                    if backend == "native":
                        bos = text(torch.tensor([[bundle.metadata["audio_bos_id"]]]))
                        self.assertNotIn("bos_embeds", bundle.constant_tensors)
                    else:
                        bos = bundle.constant_tensors["bos_embeds"]
                        self.assertNotIn("audio_bos_id", bundle.metadata)
                    torch.testing.assert_close(bos, model.flow_lm.bos_embeds())

                    mimi = bundle.modules["mimi_decode"]
                    names = [name for name, _ in mimi_state_spec(model.cfg)]
                    if backend == "native":
                        names.remove("rope_offset")
                    self.assertEqual(bundle.metadata["num_mimi_state"], len(names))
                    if backend in ("native", "cuda"):
                        self.assertEqual(
                            [n for n, _ in mimi.state.named_buffers()], names
                        )
                    else:
                        self.assertEqual(
                            [n for n, _ in bundle.manifest_extra["mimi_state"]], names
                        )

    def test_attention_rewrite(self):
        for family in AVAILABLE_FAMILIES:
            adapter = next(s for s in specs() if s.name == family).adapter()
            model = random_model(tiny_config(family))
            for backend in FLOW_BACKENDS:
                with self.subTest(family=family, backend=backend):
                    bundle = adapter.prepare(
                        model,
                        TargetProfile.for_backend(backend),
                        FlowLMOptions(webgpu_compat_ops=backend == "webgpu"),
                    )
                    method = bundle.methods["flow_lm"]
                    self.assertEqual(
                        bundle.methods["text_embed"].portable, backend == "webgpu"
                    )
                    self.assertEqual(bundle.skip_dim_order, backend != "native")
                    if family == "phonon" and backend != "native":
                        self.assertEqual(
                            bundle.manifest_extra["webgpu_compat_ops"],
                            backend == "webgpu",
                        )
                    self._check_attention_ops(method, model.cfg.num_layers, backend)

    def _check_attention_ops(self, method, layers, backend):
        graph = torch.export.export(
            method.module,
            method.example_inputs,
            dynamic_shapes=method.dynamic_shapes,
            strict=False,
        ).graph
        ops = [node.target for node in graph.nodes]
        if backend in ("native", "cuda", "mlx"):
            self.assertEqual(ops.count(torch.ops.aten.index_copy_.default), 2 * layers)
            self.assertEqual(
                ops.count(torch.ops.aten.scaled_dot_product_attention.default), layers
            )
        else:
            self.assertEqual(
                ops.count(torch.ops.llama.sdpa_with_kv_cache.default), layers
            )
            self.assertNotIn(torch.ops.aten.index_copy_.default, ops)
            self.assertEqual(fuse_sdpa_with_kv_cache((method.module,)), 0)

    @unittest.skipUnless(
        "phonon" in AVAILABLE_FAMILIES, "requires Transformers with Gradium Phonon TTS"
    )
    def test_load_quantized_safetensors_and_reorder_rope(self):
        from executorch.extension.audio.export.flow_lm.transformer import (
            interleaved_to_half_split,
        )
        from safetensors.torch import save_file
        from torchao.prototype.safetensors.safetensors_support import (
            flatten_tensor_state_dict,
        )
        from torchao.quantization import IntxWeightOnlyConfig, quantize_

        model = random_model(tiny_config("phonon"))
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
            loaded = type(model)(model.cfg).load_weights(path, ())
        actual = loaded.flow_lm.transformer.layers[0].self_attn.in_proj.weight
        self.assertIs(type(actual), type(weight))
        torch.testing.assert_close(
            actual.dequantize(),
            interleaved_to_half_split(weight.dequantize(), model.cfg.num_heads),
        )

        attn = loaded.decoder_layers()[0].self_attn
        for proj, rows in zip(
            (attn.q_proj, attn.k_proj, attn.v_proj), actual.dequantize().chunk(3)
        ):
            self.assertIs(type(proj.weight), type(weight))
            torch.testing.assert_close(proj.weight.dequantize(), rows)

    def test_prefill_decode_and_reset_match_original_models(self):
        for family in AVAILABLE_FAMILIES:
            with self.subTest(family=family):
                adapter = next(s for s in specs() if s.name == family).adapter()
                model = random_model(tiny_config(family))
                cfg = model.cfg
                methods = adapter.prepare(
                    model, TargetProfile.for_backend("native")
                ).modules
                self.assertEqual(model.rope_layout, "interleaved")
                self.assertEqual(model.mimi.rope_layout, "interleaved")
                model.mimi.to_half_split_rope()
                reference_flow = FlowLMReference(model)
                lm = model.flow_lm
                reference_mimi = MimiDecodeStep(
                    model.mimi,
                    emb_mean=model.flow_lm.emb_mean,
                    emb_std=model.flow_lm.emb_std,
                ).eval()
                for length in (1, cfg.max_prefill, 3, 1, 1):
                    if length == 3:
                        reference_flow = FlowLMReference(model)
                    embeds = torch.randn(1, length, cfg.dim)
                    noise = torch.randn(1, cfg.latent_dim)
                    pos = torch.arange(reference_flow.pos, reference_flow.pos + length)
                    h = lm.out_norm(reference_flow.backbone(embeds)[:, -1])
                    latent = noise + lm.flow_net(h, noise, reference_flow.t_cond)
                    expected = (
                        latent,
                        lm.out_eos(h),
                        lm.input_linear(latent)[:, None] + reference_flow.cond,
                    )
                    actual = methods["flow_lm"](embeds, pos, noise)
                    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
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
        for family in AVAILABLE_FAMILIES:
            with self.subTest(family=family), tempfile.TemporaryDirectory() as tmp:
                model = random_model(tiny_config(family))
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
                    v.meta
                    for v in flow.graph.tensor_values
                    if v.name == "cache_position"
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
            model = random_model(tiny_config("pocket_tts"))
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

    def test_xnnpack_linear_scope(self):
        target = TargetProfile.for_backend("xnnpack")
        for family in AVAILABLE_FAMILIES:
            with self.subTest(family=family):
                adapter = next(s for s in specs() if s.name == family).adapter()
                model = random_model(tiny_config(family))
                self._check_linear_scope(adapter.prepare(model, target))

    def _check_linear_scope(self, bundle):
        flow = bundle.modules["flow_lm"]
        for scheme, multiple in (("8da4w", 32), ("8da8w", 1)):
            with self.subTest(scheme=scheme):
                default = quantize(bundle, QuantPlan(linear=scheme)).method_quant
                expected = {
                    path
                    for path, layer in flow.named_modules()
                    if isinstance(layer, torch.nn.Linear)
                    and path not in {"input_linear", "out_eos"}
                    and layer.in_features % multiple == 0
                }
                self.assertEqual(set(default), {"flow_lm"})
                self.assertEqual(set(default["flow_lm"]), expected)

        explicit = quantize(
            bundle, QuantPlan(linear="8da8w", methods={"flow_lm"})
        ).method_quant
        self.assertEqual(set(explicit), {"flow_lm"})
        self.assertIn("input_linear", explicit["flow_lm"])
        self.assertIn("out_eos", explicit["flow_lm"])
        full = quantize(bundle, QuantPlan(linear="8da8w", scope=QuantScope.all))
        self.assertIn("mimi_decode", full.method_quant)
        self.assertEqual(full.method_quant["flow_lm"], explicit["flow_lm"])
