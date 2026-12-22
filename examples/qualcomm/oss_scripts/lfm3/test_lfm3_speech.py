# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for the LFM3-Omni speech pieces of the QNN static flow."""

import math
import re
import unittest
from argparse import Namespace
from unittest import mock

import torch
from executorch.examples.models.llama.model_args import ModelArgs
from executorch.examples.qualcomm.oss_scripts.lfm3.audio import StaticAudioEncoder
from executorch.examples.qualcomm.oss_scripts.lfm3.depth import (
    StaticDepthDecoder,
    StaticFrameEmbedding,
)
from executorch.examples.qualcomm.oss_scripts.lfm3.preprocess import audio_features
from executorch.examples.qualcomm.oss_scripts.llama import (
    LLM_VARIANT_ARCHS,
    SUPPORTED_LLM_MODELS,
)
from executorch.examples.qualcomm.oss_scripts.llama.dataset.builders import (
    DatasetBuilder,
    EncoderDatasetBuilder,
)
from executorch.examples.qualcomm.oss_scripts.llama.dataset.collators import (
    ModalityEncoderCollator,
)
from executorch.examples.qualcomm.oss_scripts.llama.dataset.config import DataConfig
from executorch.examples.qualcomm.oss_scripts.llama.dataset.schema import MessageSample
from executorch.examples.qualcomm.oss_scripts.llama.decoder_constants import (
    AUDIO_ENCODER,
    TEXT_DECODER,
    VISION_ENCODER,
)
from executorch.examples.qualcomm.oss_scripts.llama.inference import (
    DecoderInference,
    EncoderInference,
    ModelInference,
)
from executorch.examples.qualcomm.oss_scripts.llama.masking_utils import (
    AttentionMask,
    CausalAttentionMask,
)
from executorch.examples.qualcomm.oss_scripts.llama.model.static_llama import (
    ShortConvHybridLlamaModel,
)
from executorch.examples.qualcomm.oss_scripts.llama.quantize.ptq import PTQStrategy
from executorch.examples.qualcomm.oss_scripts.llama.tokenizer import TokenizerWrapper
from executorch.examples.qualcomm.oss_scripts.llama.wrappers.llm_wrappers import (
    Modality,
    TextDecoder,
)
from executorch.exir import EdgeCompileConfig, to_edge
from executorch.exir.dialects._ops import ops as exir_ops

try:
    from executorch.backends.qualcomm._passes import RecomposeRmsNorm
    from executorch.backends.qualcomm._passes.qnn_pass_manager import (
        get_qnn_pass_manager_cls,
    )
    from executorch.backends.qualcomm.serialization.qc_schema import QcomChipset
    from executorch.backends.qualcomm.utils.utils import (
        generate_htp_compiler_spec,
        generate_qnn_executorch_compiler_spec,
    )
except ModuleNotFoundError as error:
    if error.name != "executorch.backends.qualcomm.python.PyQnnManagerAdaptor":
        raise
    HAS_QNN_PASSES: bool = False
else:
    HAS_QNN_PASSES = True

CTX = 16


def tiny_decoder(
    ar_len: int, output_hidden: bool, **kwargs
) -> ShortConvHybridLlamaModel:
    cfg = ModelArgs(
        dim=32,
        n_layers=3,
        hidden_dim=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        vocab_size=50,
        norm_eps=1e-5,
        use_hf_rope=True,
        use_qk_norm=True,
        qk_norm_before_rope=True,
        headwise_attn_output_gate=True,
        post_attention_norm=True,
        post_ffn_norm=True,
        conv_L_cache=3,
        sliding_window=4,
        layer_types=["conv", "full_attention", "sliding_attention"],
        rope_parameters={
            "full_attention": {"rope_theta": 1000.0, "partial_rotary_factor": 0.5},
            "sliding_attention": {"rope_theta": 1e4},
        },
        max_context_len=CTX,
        max_seq_len=CTX,
        use_kv_cache=True,
    )
    return ShortConvHybridLlamaModel(
        cfg, ar_len=ar_len, output_hidden=output_hidden, **kwargs
    ).eval()


def decoder_inputs(model: ShortConvHybridLlamaModel):
    ar, cache_len = model.ar_len, CTX - model.ar_len
    mask = torch.zeros(1, 1, ar, CTX)
    return (
        torch.randint(3, 50, (1, ar), dtype=torch.int32),
        mask,
        mask,
        torch.arange(ar, dtype=torch.int32)[None],
        *[torch.zeros(1, 2, 8, cache_len) for _ in model.attention_layers],
        *[torch.zeros(1, 2, cache_len, 8) for _ in model.attention_layers],
        *[torch.zeros(1, model.conv_state_len, 32) for _ in model.conv_layers],
    )


class Lfm3SpeechTest(unittest.TestCase):
    def test_registered_variants_share_decoder_format_and_expand_modality_tokens(self):
        for name, token, count in (
            ("lfm3-2b_vl", "<|image|>", 196),
            ("lfm3-2b_omni", "<|image|>", 196),
            ("lfm3-2b_omni", "<|audio|>", 128),
        ):
            with self.subTest(model=name):
                config = SUPPORTED_LLM_MODELS[name]
                self.assertEqual(
                    config.params_path, SUPPORTED_LLM_MODELS["lfm3-1_7b"].params_path
                )
                self.assertIs(
                    config.convert_weights.__func__,
                    SUPPORTED_LLM_MODELS["lfm3-1_7b"].convert_weights.__func__,
                )
                self.assertIs(LLM_VARIANT_ARCHS[name], ShortConvHybridLlamaModel)
                wrapper = TokenizerWrapper.__new__(TokenizerWrapper)
                wrapper.decoder_model = name
                wrapper.config = config
                wrapper.verbose = False
                expanded = wrapper.prepare_multimodal_prompt(
                    f"<|vision_start|>{token}<|vision_end|>Describe this."
                )
                self.assertEqual(expanded.count(token), count)
                self.assertEqual(expanded.count("<|vision_start|>"), 1)
                self.assertEqual(expanded.count("<|vision_end|>"), 1)

    def test_omni_exports_both_token_ids(self):
        config = SUPPORTED_LLM_MODELS["lfm3-2b_omni"]
        self.assertEqual(set(config.modality_encoders), {AUDIO_ENCODER, VISION_ENCODER})
        self.assertTrue(config.output_hidden)
        model = tiny_decoder(
            ar_len=1,
            embedding_input=True,
            audio_token_id=config.audio_token_id,
            image_token_id=config.image_token_id,
            output_hidden=config.output_hidden,
        )
        metadata = model.get_metadata()
        self.assertEqual(metadata["audio_token_id"], 125031)
        self.assertEqual(metadata["image_token_id"], 125030)

    def test_omni_placeholder_scatter(self):
        image, audio = 2, 3
        inference = DecoderInference(
            get_example_inputs=lambda: (None, (), None, [], []),
            modality_token_ids={AUDIO_ENCODER: audio, VISION_ENCODER: image},
        )
        tok_embedding = torch.nn.Embedding.from_pretrained(torch.arange(5.0)[:, None])
        for ids, expected in (
            ([1, image, image, 4], [1, 10, 11, 4]),
            ([1, audio, 4], [1, 20, 4]),
            ([1, image, image, audio, 4], [1, 10, 11, 20, 4]),
            ([1, audio, image, audio, image, 4], [1, 20, 10, 21, 11, 4]),
            ([1, 4], [1, 4]),
        ):
            with self.subTest(ids=ids):
                inputs = inference.get_inputs(
                    torch.tensor([ids]),
                    hidden_states={
                        VISION_ENCODER: tuple(
                            torch.tensor([[[10.0 + i]]])
                            for i in range(ids.count(image))
                        ),
                        AUDIO_ENCODER: tuple(
                            torch.tensor([[[20.0 + i]]])
                            for i in range(ids.count(audio))
                        ),
                    },
                    tok_embedding=tok_embedding,
                )
                torch.testing.assert_close(
                    inputs.inputs_embeds,
                    torch.tensor(expected, dtype=torch.float32)[None, :, None],
                )
        with self.assertRaisesRegex(ValueError, "placeholders but 0 encoder"):
            inference.get_inputs(torch.tensor([[image]]), tok_embedding=tok_embedding)

    def test_omni_calibration_keeps_media_grouped_by_sample(self):
        config = SUPPORTED_LLM_MODELS["lfm3-2b_omni"]
        wrapper = TokenizerWrapper.__new__(TokenizerWrapper)
        wrapper.decoder_model = "lfm3-2b_omni"
        wrapper.config = config
        wrapper.verbose = False
        wrapper.chat_template = None
        wrapper.tokenizer = mock.Mock()
        wrapper.tokenizer.encode.side_effect = lambda prompt, **_: [
            config.image_token_id if marker == "image" else config.audio_token_id
            for marker in re.findall(r"<\|(image|audio)\|>", prompt)
        ] or [1]
        builder = DatasetBuilder(
            DataConfig(max_context_len=256, token_dtype=torch.int32, batch_size=2),
            config,
            wrapper,
            AttentionMask(CausalAttentionMask(2, 256, 256)),
        )
        samples = [
            MessageSample(
                files={"image": ["image.png"]},
                messages=[{"role": "user", "content": "<|image|>"}],
            ),
            MessageSample(
                files={"audio": ["short.wav"]},
                messages=[{"role": "user", "content": "<|audio|>"}],
            ),
            MessageSample(
                files={"image": ["image.png"], "audio": ["short.wav", "long.wav"]},
                messages=[{"role": "user", "content": "<|audio|><|image|><|audio|>"}],
            ),
            MessageSample(messages=[{"role": "user", "content": "text only"}]),
        ]
        image = torch.zeros(1, 1, 2, 3)
        short, long = torch.zeros(1, 129, 16), torch.zeros(1, 129, 16)
        short[0, -1, :8] = 1
        long[0, -1, :9] = 1
        media = {"image.png": image, "short.wav": short, "long.wav": long}
        with (
            mock.patch(
                "executorch.examples.qualcomm.oss_scripts.llama.dataset.builders.load_conversation_samples",
                return_value=samples,
            ),
            mock.patch.object(
                builder._modality_encoder_dataset_builder,
                "load_multimodal_inputs",
                side_effect=lambda config, prompt, paths: [
                    (media[path],) for path in paths
                ],
            ),
        ):
            loaders = builder.build_calib_dataloaders()
        inference = DecoderInference(
            get_example_inputs=lambda: (None, (), None, [], []),
            modality_token_ids={
                AUDIO_ENCODER: config.audio_token_id,
                VISION_ENCODER: config.image_token_id,
            },
        )
        result = []
        lfm3_modality = Modality.__new__(Modality)
        lfm3_modality._encoder_inference = EncoderInference()
        strategy_loaders = {TEXT_DECODER: loaders[TEXT_DECODER]}
        for key, module in (
            (AUDIO_ENCODER, lambda data: torch.full((1, 2, 1), 2.0)),
            (VISION_ENCODER, lambda data: torch.full((1, 196, 1), 1.0)),
        ):
            lfm3_modality.config = config.modality_encoders[key]
            strategy_loaders[key] = lfm3_modality._calibrate(module, loaders[key])
        tok_embedding = torch.nn.Embedding(125032, 1)
        with torch.no_grad():
            tok_embedding.weight.zero_()

        def record_embeddings(embeds, *_):
            result.extend(
                [value for value in row if value] for row in embeds.squeeze(-1).tolist()
            )
            return (embeds,)

        PTQStrategy(
            ModelInference(inference),
            module=record_embeddings,
            tok_embedding=tok_embedding,
        ).quantize(calib_loader=strategy_loaders)
        self.assertEqual(
            result, [[1.0] * 196, [2.0], [2.0] + [1.0] * 196 + [2.0] * 2, []]
        )

    def test_legacy_encoder_dataset_remains_flat_for_genai_collator(self):
        config = SUPPORTED_LLM_MODELS["lfm3-2b_vl"]
        wrapper = mock.Mock()
        builder = EncoderDatasetBuilder(config, wrapper)
        features = torch.ones(1, 1, 2, 3)
        with mock.patch.object(
            builder, "load_multimodal_inputs", return_value=[(features,)]
        ):
            dataset = builder.from_message_samples(
                [MessageSample(files=["image.png"])], VISION_ENCODER
            )
        batch = ModalityEncoderCollator()([dataset[0]])
        torch.testing.assert_close(batch["inputs"], features.unsqueeze(0))

    def test_decoder_returns_hidden_state_after_logits(self):
        torch.manual_seed(0)
        plain = tiny_decoder(ar_len=4, output_hidden=False)
        speech = tiny_decoder(ar_len=4, output_hidden=True)
        speech.load_state_dict(plain.state_dict())
        inputs = decoder_inputs(plain)
        with torch.no_grad():
            ref = plain(*inputs)
            logits, hidden, *caches = speech(*inputs)
        self.assertEqual(len(caches), len(ref) - 1)
        self.assertTrue(torch.equal(logits, ref[0]))
        self.assertTrue(torch.allclose(speech.output(hidden), logits))
        self.assertEqual(speech.get_metadata()["get_output_hidden"], 1)

    def test_hidden_output_tag_does_not_depend_on_conv_state_shape(self):
        graph = torch.fx.Graph()
        logits = graph.placeholder("logits")
        hidden = graph.call_function(torch.ops.aten.neg.default, (logits,))
        hidden.meta["val"] = torch.zeros(1, 1, 32)
        graph.output((logits, hidden))
        decoder = TextDecoder.__new__(TextDecoder)
        decoder.control_args = Namespace(decoder_model="no_conv_layers")
        decoder.meta = {
            "get_output_hidden": 1,
            "get_max_batch_size": 1,
            "get_ar_len": 1,
            "get_max_context_len": CTX,
            "get_head_dim": 8,
        }
        decoder.io_shape = {(1, 1, 50)}
        decoder.kv_cache_shape = {(8, CTX), (CTX, 8), (8, 1), (1, 8)}
        types = {"io_type": torch.uint16, "kv_type": torch.uint8}
        self.assertEqual(decoder._tag_ios(hidden, types), torch.uint16)
        self.assertIsNone(decoder._tag_ios(hidden, types, is_tok_embedding=True))
        decoder.meta["get_output_hidden"] = 0
        self.assertIsNone(decoder._tag_ios(hidden, types))

    def test_hidden_output_quant_attrs_require_dequantization(self):
        graph = torch.fx.Graph()
        source = graph.placeholder("hidden")
        hidden = graph.call_function(
            torch.ops.quantized_decomposed.dequantize_per_tensor.default,
            (source, 0.5, 13, 0, 65535, torch.uint16),
        )
        output = graph.output((source, hidden))
        decoder = TextDecoder.__new__(TextDecoder)
        decoder.meta = {"get_output_hidden": 1}
        decoder.decoder = torch.fx.GraphModule(torch.nn.Module(), graph)
        decoder._save_hidden_quant_attrs()
        self.assertEqual(decoder.meta["get_hidden_scale"], 0.5)
        self.assertEqual(decoder.meta["get_hidden_zero_point"], 13)
        output.args = ((source, source),)
        with self.assertRaisesRegex(RuntimeError, "Hidden-state output 1"):
            decoder._save_hidden_quant_attrs()

    def test_depth_head_normalization_stays_unfused_for_qnn(self):
        num_codebooks, codebook_size, dim, eps = 12, 5, 4, 1e-5
        depth = StaticDepthDecoder(
            {
                "hidden_size": dim,
                "num_hidden_layers": 0,
                "norm_eps": eps,
                "head_dim": dim,
                "rope_parameters": {"full_attention": {"rope_theta": 1e4}},
            },
            dim,
            num_codebooks,
            codebook_size,
        ).eval()
        inputs = (
            torch.zeros(1, dim),
            torch.zeros(num_codebooks, dtype=torch.int32),
            torch.ones(num_codebooks),
        )
        with torch.no_grad():
            depth.depth_linear.bias.zero_()
            depth.mask_embedding.copy_(torch.tensor([0.0, 0.004, -0.008, 0.002]))
            depth.out_tables.copy_(
                torch.arange(depth.out_tables.numel()).reshape_as(depth.out_tables)
                % 13
                / 13
            )
            exported = torch.export.export(depth, inputs, strict=True)
            normalized = torch.nn.functional.rms_norm(
                depth.mask_embedding, (dim,), eps=eps
            )
            normalized = torch.nn.functional.rms_norm(normalized, (dim,), eps=eps)
            expected = torch.einsum("d,bcd->bc", normalized, depth.out_tables)
            torch.testing.assert_close(exported.module()(*inputs), expected)

        if not HAS_QNN_PASSES:
            self.skipTest("QNN Python bindings are not installed")
        with mock.patch("executorch.backends.qualcomm.utils.utils.setup_qnn_sdk"):
            compiler_specs = generate_qnn_executorch_compiler_spec(
                soc_model=QcomChipset.SM8650,
                backend_options=generate_htp_compiler_spec(use_fp16=True),
            )
        exported = get_qnn_pass_manager_cls()().transform_for_export_pipeline(exported)
        edge_program = to_edge(
            exported, compile_config=EdgeCompileConfig(_skip_dim_order=True)
        ).exported_program()
        RecomposeRmsNorm(edge_program=edge_program, compiler_specs=compiler_specs)(
            edge_program.graph_module
        )
        self.assertEqual(
            [
                node.format_node()
                for node in edge_program.graph.nodes
                if node.target == exir_ops.edge.aten.rms_norm.default
                and node.args[2] is None
            ],
            [],
        )

    def test_frame_embedding_sums_one_row_per_codebook(self):
        embed = StaticFrameEmbedding(n_cb=3, codebook_size=5, text_hidden=4)
        with torch.no_grad():
            embed.table.copy_(torch.arange(15 * 4, dtype=torch.float).view(15, 4))
            got = embed(torch.tensor([1, 0, 4], dtype=torch.int32))
        expected = embed.table[[1, 5, 14]].sum(0).view(1, 1, 4)
        self.assertTrue(torch.equal(got, expected))

    def test_audio_features_mark_valid_frames(self):
        t = torch.arange(16000) / 16000
        features = audio_features(torch.sin(2 * math.pi * 440 * t), max_frames=256)
        # HF pads the clip to whole hops: 1 + ceil((samples - n_fft) / hop).
        frames = 1 + -(-(16000 - 400) // 160)
        self.assertEqual(features.shape, (1, 129, 256))
        self.assertEqual(int(features[0, 128].sum()), frames)
        self.assertTrue(torch.all(features[0, :, frames:] == 0))

    def test_audio_encoder_ignores_padding(self):
        torch.manual_seed(0)
        enc_cfg = {
            "num_mel_bins": 16,
            "conv_channels": 8,
            "hidden_size": 32,
            "sliding_window": 4,
            "text_config": {
                "hidden_size": 32,
                "layer_types": ["conv", "full_attention"],
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "norm_eps": 1e-5,
                "conv_L_cache": 3,
                "rope_parameters": {"rope_theta": 1e4},
            },
        }
        encoder = StaticAudioEncoder(
            enc_cfg, text_hidden=24, max_frames=64, hidden_ffn=48
        ).eval()
        valid = 37
        clean = torch.zeros(1, 17, 64)
        clean[0, :16, :valid] = torch.randn(16, valid)
        clean[0, 16, :valid] = 1
        noisy = clean.clone()
        noisy[0, :16, valid:] = torch.randn(16, 64 - valid)
        with torch.no_grad():
            a, b = encoder(clean), encoder(noisy)
        tokens = -(-valid // 8)
        self.assertEqual(a.shape, (1, 8, 24))
        self.assertTrue(torch.allclose(a[:, :tokens], b[:, :tokens], atol=1e-6))


if __name__ == "__main__":
    unittest.main()
