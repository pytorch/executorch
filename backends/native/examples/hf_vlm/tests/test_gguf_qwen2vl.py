# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import gguf
import torch
from executorch.backends.native.examples.hf_vlm.gguf_qwen2vl import load_qwen2vl_gguf
from executorch.extension.llm.export.gguf import ExportableGGUFTensor
from transformers import (
    Qwen2VLConfig,
    Qwen2VLForConditionalGeneration,
    Qwen2VLImageProcessorPil,
)


def _tiny_model(
    tied: bool = True, hidden: int = 32
) -> Qwen2VLForConditionalGeneration:
    # The M-RoPE sections sum to half the head size, hidden // 4.
    sections = [hidden // 16, hidden * 3 // 32, hidden * 3 // 32]
    config = Qwen2VLConfig(
        text_config={
            "vocab_size": 64,
            "hidden_size": hidden,
            "intermediate_size": 2 * hidden,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "rope_parameters": {"rope_type": "default", "mrope_section": sections},
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0,
        },
        vision_config={
            "depth": 2,
            "embed_dim": 16,
            "hidden_size": hidden,
            "num_heads": 2,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
        },
        tie_word_embeddings=tied,
        image_token_id=3,
        video_token_id=4,
    )
    return Qwen2VLForConditionalGeneration(config).eval()


def _quantize(weight: torch.Tensor, qtype: gguf.GGMLQuantizationType) -> torch.Tensor:
    q = gguf.GGMLQuantizationType
    if qtype not in (q.Q4_K, q.Q6_K):
        return torch.from_numpy(gguf.quantize(weight.numpy(), qtype))
    # gguf-py cannot quantize K-quants: draw random blocks whose fixed scales keep
    # the dequantized weights small and finite.
    block_size, block_bytes = gguf.GGML_QUANT_SIZES[qtype]
    rows, columns = weight.shape
    blocks = torch.randint(
        0, 256, (rows * columns // block_size, block_bytes), dtype=torch.uint8
    )
    scale = torch.tensor([0.002], dtype=torch.float16).view(torch.uint8)
    if qtype == q.Q4_K:
        blocks[:, 0:2] = scale  # d
        blocks[:, 2:4] = scale  # dmin
        blocks[:, 4:8] = 2  # scales of sub-blocks 0-3
        blocks[:, 8:12] = 15  # minimums of sub-blocks 0-3
        blocks[:, 12:16] = 0xF2  # scale 2 and minimum 15 of sub-blocks 4-7
    else:
        blocks[:, 192:208] = 1  # sub-block scales
        blocks[:, 208:210] = scale  # d
    return blocks.reshape(rows, -1)


def _encode_decoder(
    model: Qwen2VLForConditionalGeneration,
    qtype: gguf.GGMLQuantizationType = gguf.GGMLQuantizationType.Q8_0,
) -> dict[str, torch.Tensor]:
    decoder = model.model.language_model
    params = decoder.state_dict()
    names = {
        "embed_tokens.weight": "token_embd.weight",
        "norm.weight": "output_norm.weight",
    }
    for i in range(len(decoder.layers)):
        for original, stored in (
            ("input_layernorm", "attn_norm"),
            ("post_attention_layernorm", "ffn_norm"),
            ("self_attn.q_proj", "attn_q"),
            ("self_attn.k_proj", "attn_k"),
            ("self_attn.v_proj", "attn_v"),
            ("self_attn.o_proj", "attn_output"),
            ("mlp.gate_proj", "ffn_gate"),
            ("mlp.up_proj", "ffn_up"),
            ("mlp.down_proj", "ffn_down"),
        ):
            for suffix in ("weight", "bias"):
                key = f"layers.{i}.{original}.{suffix}"
                if key in params:
                    names[key] = f"blk.{i}.{stored}.{suffix}"
    encoded = {}
    for fqn, name in names.items():
        tensor = params[fqn]
        if tensor.ndim == 2:
            raw = _quantize(tensor, qtype)
            encoded[name] = raw
            tensor.copy_(torch.from_numpy(gguf.dequantize(raw.numpy(), qtype)))
        else:
            encoded[name] = tensor.clone()
    return encoded


def _encode_vision(
    model: Qwen2VLForConditionalGeneration, legacy_ffn: bool = True
) -> dict[str, torch.Tensor]:
    vision = model.model.visual
    params = vision.state_dict()
    names = {
        "merger.ln_q": "v.post_ln",
        "merger.mlp.0": "mm.0",
        "merger.mlp.2": "mm.2",
    }
    # The legacy Qwen2-VL writer swapped gguf-py's FFN names.
    fc1, fc2 = ("ffn_down", "ffn_up") if legacy_ffn else ("ffn_up", "ffn_down")
    for i in range(len(vision.blocks)):
        for original, stored in (
            ("norm1", "ln1"),
            ("norm2", "ln2"),
            ("attn.proj", "attn_out"),
            ("mlp.fc1", fc1),
            ("mlp.fc2", fc2),
        ):
            names[f"blocks.{i}.{original}"] = f"v.blk.{i}.{stored}"
    for name, value in params.items():
        if value.ndim > 1:
            value.copy_(value.half().float())
    encoded = {"v.position_embd.weight": torch.zeros(10, 10)}
    patch = params["patch_embed.proj.weight"].half()
    encoded["v.patch_embd.weight"] = patch[:, :, 0].contiguous()
    encoded["v.patch_embd.weight.1"] = patch[:, :, 1].contiguous()
    for i in range(len(vision.blocks)):
        for suffix in ("weight", "bias"):
            qkv = params[f"blocks.{i}.attn.qkv.{suffix}"]
            if suffix == "weight":
                qkv = qkv.half()
            for part, value in zip("qkv", qkv.chunk(3)):
                encoded[f"v.blk.{i}.attn_{part}.{suffix}"] = value
    for fqn, name in names.items():
        encoded[f"{name}.weight"] = (
            params[f"{fqn}.weight"].half()
            if params[f"{fqn}.weight"].ndim > 1
            else params[f"{fqn}.weight"]
        )
        encoded[f"{name}.bias"] = params[f"{fqn}.bias"]
    return encoded


def _write(
    path: Path,
    arch: str,
    tensors: dict[str, torch.Tensor],
    metadata: dict[str, bool | int | float | list[int] | list[float]] | None = None,
    *,
    projector_type: str | None = "qwen2vl_merger",
    raw_type: gguf.GGMLQuantizationType = gguf.GGMLQuantizationType.Q8_0,
) -> None:
    writer = gguf.GGUFWriter(path, arch)
    if arch == "clip" and projector_type is not None:
        writer.add_string("clip.projector_type", projector_type)
    for name, value in (metadata or {}).items():
        if isinstance(value, list):
            writer.add_array(name, value)
        elif isinstance(value, bool):
            writer.add_bool(name, value)
        elif isinstance(value, float):
            writer.add_float32(name, value)
        else:
            writer.add_uint32(name, value)
    for name in sorted(tensors, reverse=True):
        value = tensors[name]
        is_raw = value.dtype == torch.uint8
        writer.add_tensor(name, value.numpy(), raw_dtype=raw_type if is_raw else None)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


class Qwen2VLGGUFTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.decoder_path = Path(directory) / "decoder.gguf"
        self.mmproj_path = Path(directory) / "mmproj.gguf"
        with torch.random.fork_rng():
            torch.manual_seed(17)
            self.reference = _tiny_model()
        self.decoder = _encode_decoder(self.reference)
        self.mmproj = _encode_vision(self.reference)
        _write(self.decoder_path, "qwen2vl", self.decoder)
        _write(self.mmproj_path, "clip", self.mmproj)

    def _load(
        self,
        *,
        dequantize: bool = False,
        tied: bool = True,
        image_processor: Qwen2VLImageProcessorPil | None = None,
        hidden: int = 32,
    ) -> Qwen2VLForConditionalGeneration:
        model = _tiny_model(tied=tied, hidden=hidden)
        load_qwen2vl_gguf(
            model,
            str(self.decoder_path),
            str(self.mmproj_path),
            dequantize=dequantize,
            image_processor=image_processor,
        )
        return model

    def test_matching_metadata(self) -> None:
        processor = Qwen2VLImageProcessorPil(image_mean=[0.48145466] * 3)
        _write(
            self.decoder_path,
            "qwen2vl",
            self.decoder,
            {
                "qwen2vl.attention.head_count": 2,
                "qwen2vl.rope.dimension_sections": [2, 3, 3, 0],
                "tokenizer.ggml.eos_token_id": 2,
            },
        )
        _write(
            self.mmproj_path,
            "clip",
            self.mmproj,
            {
                "clip.vision.feed_forward_length": 0,
                "clip.vision.attention.layer_norm_epsilon": 1e-6,
                "clip.vision.image_mean": [0.48145466] * 3,
                "clip.use_gelu": False,
                "clip.use_silu": False,
            },
        )
        model = self._load(image_processor=processor)
        torch.testing.assert_close(
            model.model.visual.patch_embed.proj.weight,
            self.reference.model.visual.patch_embed.proj.weight,
        )

    def test_rejects_inconsistent_metadata(self) -> None:
        processor = Qwen2VLImageProcessorPil(image_mean=[0.5] * 3, image_std=[0.25] * 3)
        for name, value in (
            ("qwen2vl.attention.head_count", 4),
            ("qwen2vl.attention.head_count_kv", 2),
            ("qwen2vl.attention.layer_norm_rms_epsilon", 0.01),
            ("qwen2vl.rope.freq_base", 10_000.0),
            ("qwen2vl.rope.dimension_sections", [2, 3, 3, 1]),
            ("tokenizer.ggml.eos_token_id", 7),
            ("clip.vision.attention.head_count", 4),
            ("clip.vision.attention.layer_norm_epsilon", 0.01),
            ("clip.vision.image_mean", [0.4] * 3),
            ("clip.vision.image_std", [0.25, 0.25]),
            ("clip.use_gelu", True),
        ):
            with self.subTest(field=name):
                if name.startswith("clip."):
                    path, arch, tensors = self.mmproj_path, "clip", self.mmproj
                else:
                    path, arch, tensors = self.decoder_path, "qwen2vl", self.decoder
                _write(path, arch, tensors, {name: value})
                with self.assertRaisesRegex(ValueError, f"{name} is .* expected"):
                    self._load(image_processor=processor)
                _write(path, arch, tensors)

    def test_rejects_wrong_decoder_architecture(self) -> None:
        _write(self.decoder_path, "llama", self.decoder)
        with self.assertRaisesRegex(
            ValueError, r"general\.architecture must be 'qwen2vl', got 'llama'"
        ):
            self._load()

    def test_rejects_wrong_mmproj_architecture(self) -> None:
        _write(self.mmproj_path, "llama", self.mmproj)
        with self.assertRaisesRegex(
            ValueError, r"general\.architecture must be 'clip', got 'llama'"
        ):
            self._load()

    def test_rejects_wrong_projector_type(self) -> None:
        _write(self.mmproj_path, "clip", self.mmproj, projector_type="mlp")
        with self.assertRaisesRegex(
            ValueError, r"clip\.projector_type must be 'qwen2vl_merger', got 'mlp'"
        ):
            self._load()

    def test_rejects_missing_projector_type(self) -> None:
        _write(self.mmproj_path, "clip", self.mmproj, projector_type=None)
        with self.assertRaisesRegex(
            ValueError, r"clip\.projector_type must be 'qwen2vl_merger', got None"
        ):
            self._load()

    def test_packed_and_float_twin_match_eager(self) -> None:
        packed = self._load()
        dequantized = self._load(dequantize=True)
        for model in (packed, dequantized):
            self.assertIs(
                model.lm_head.weight, model.model.language_model.embed_tokens.weight
            )
            for fqn, parameter in model.named_parameters(remove_duplicate=False):
                self.assertEqual(parameter.dtype, torch.float32)
                if isinstance(parameter, ExportableGGUFTensor):
                    parameter = parameter.dequantize()
                torch.testing.assert_close(
                    parameter,
                    self.reference.get_parameter(fqn),
                    rtol=0,
                    atol=0,
                    msg=fqn,
                )
        embedding = packed.model.language_model.embed_tokens.weight
        self.assertIsInstance(embedding, ExportableGGUFTensor)
        torch.testing.assert_close(embedding.raw, self.decoder["token_embd.weight"])
        self.assertFalse(
            any(isinstance(p, ExportableGGUFTensor) for p in dequantized.parameters())
        )

        args = {
            "input_ids": torch.tensor([[1, 3, 3, 5]]),
            "pixel_values": torch.linspace(-1, 1, 8 * 24).reshape(8, 24),
            "image_grid_thw": torch.tensor([[1, 2, 4]]),
            "position_ids": torch.arange(4).unsqueeze(0),
            "use_cache": False,
        }
        with torch.inference_mode():
            expected = self.reference(**args).logits
            for model in (packed, dequantized):
                torch.testing.assert_close(model(**args).logits, expected)

    def _check_decoder_quantization(self, qtype: gguf.GGMLQuantizationType) -> None:
        with torch.random.fork_rng():
            torch.manual_seed(17)
            reference = _tiny_model(hidden=256)
            decoder = _encode_decoder(reference, qtype)
        _write(self.decoder_path, "qwen2vl", decoder, raw_type=qtype)
        _write(self.mmproj_path, "clip", _encode_vision(reference))
        stored = gguf.GGUFReader(self.decoder_path).tensors
        self.assertEqual({t.tensor_type for t in stored if len(t.shape) == 2}, {qtype})
        packed = self._load(hidden=256)
        dequantized = self._load(hidden=256, dequantize=True)

        if qtype != gguf.GGMLQuantizationType.BF16:
            embedding = packed.model.language_model.embed_tokens.weight
            self.assertIsInstance(embedding, ExportableGGUFTensor)
            self.assertEqual(embedding.ggml_type, qtype.name.lower())
            torch.testing.assert_close(embedding.raw, decoder["token_embd.weight"])
        self.assertFalse(
            any(isinstance(p, ExportableGGUFTensor) for p in dequantized.parameters())
        )
        for model in (packed, dequantized):
            for fqn, parameter in model.named_parameters(remove_duplicate=False):
                if isinstance(parameter, ExportableGGUFTensor):
                    parameter = parameter.dequantize()
                torch.testing.assert_close(
                    parameter, reference.get_parameter(fqn), rtol=0, atol=0, msg=fqn
                )

        args = {
            "input_ids": torch.tensor([[1, 3, 3, 5]]),
            "pixel_values": torch.linspace(-1, 1, 8 * 24).reshape(8, 24),
            "image_grid_thw": torch.tensor([[1, 2, 4]]),
            "position_ids": torch.arange(4).unsqueeze(0),
            "use_cache": False,
        }
        with torch.inference_mode():
            expected = reference(**args).logits
            for model in (packed, dequantized):
                torch.testing.assert_close(model(**args).logits, expected)

    def test_bf16_decoder_matches_dequantized_reference(self) -> None:
        self._check_decoder_quantization(gguf.GGMLQuantizationType.BF16)

    def test_q4_0_decoder_matches_dequantized_reference(self) -> None:
        self._check_decoder_quantization(gguf.GGMLQuantizationType.Q4_0)

    def test_q4_k_decoder_matches_dequantized_reference(self) -> None:
        self._check_decoder_quantization(gguf.GGMLQuantizationType.Q4_K)

    def test_q6_k_decoder_matches_dequantized_reference(self) -> None:
        self._check_decoder_quantization(gguf.GGMLQuantizationType.Q6_K)

    def test_rejects_quantized_vision_tensor(self) -> None:
        name = "mm.0.weight"
        weight = self.mmproj[name].float().numpy()
        model = _tiny_model()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        for qtype in (gguf.GGMLQuantizationType.Q8_0, gguf.GGMLQuantizationType.BF16):
            with self.subTest(qtype=qtype.name):
                raw = torch.from_numpy(gguf.quantize(weight, qtype))
                tensors = {**self.mmproj, name: raw}
                _write(self.mmproj_path, "clip", tensors, raw_type=qtype)
                with self.assertRaisesRegex(
                    ValueError, rf"'mm\.0\.weight' has unsupported type {qtype.name}"
                ):
                    load_qwen2vl_gguf(
                        model, str(self.decoder_path), str(self.mmproj_path)
                    )
                for fqn, value in model.state_dict().items():
                    torch.testing.assert_close(
                        value, before[fqn], rtol=0, atol=0, msg=fqn
                    )

    def test_current_ffn_naming(self) -> None:
        _write(
            self.mmproj_path, "clip", _encode_vision(self.reference, legacy_ffn=False)
        )
        visual = self._load().model.visual
        for fqn, parameter in visual.named_parameters():
            torch.testing.assert_close(
                parameter,
                self.reference.model.visual.get_parameter(fqn),
                rtol=0,
                atol=0,
                msg=fqn,
            )

    def test_files_without_the_gguf_suffix(self) -> None:
        self.decoder_path = self.decoder_path.rename(self.decoder_path.with_suffix(""))
        self.mmproj_path = self.mmproj_path.rename(self.mmproj_path.with_suffix(""))
        torch.testing.assert_close(
            self._load().model.visual.patch_embed.proj.weight,
            self.reference.model.visual.patch_embed.proj.weight,
        )

    def test_rejects_unsupported_decoder_type_before_assignment(self) -> None:
        name = "blk.0.attn_norm.weight"
        tensors = {**self.decoder, name: self.decoder[name].to(torch.int32)}
        _write(self.decoder_path, "qwen2vl", tensors)
        model = _tiny_model()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        with self.assertRaisesRegex(ValueError, r"attn_norm\.weight.* type I32"):
            load_qwen2vl_gguf(model, str(self.decoder_path), str(self.mmproj_path))
        for fqn, value in model.state_dict().items():
            torch.testing.assert_close(value, before[fqn], rtol=0, atol=0, msg=fqn)

    def test_explicit_lm_head(self) -> None:
        head = torch.ones_like(self.reference.lm_head.weight)
        _write(self.decoder_path, "qwen2vl", {**self.decoder, "output.weight": head})
        model = self._load(tied=False)
        self.assertIsNot(
            model.lm_head.weight, model.model.language_model.embed_tokens.weight
        )
        torch.testing.assert_close(model.lm_head.weight, head)

    def test_rejects_missing_untied_head(self) -> None:
        with self.assertRaisesRegex(ValueError, r"missing.*output\.weight"):
            self._load(tied=False)

    def test_rejects_missing_vision_fragment(self) -> None:
        name = "v.blk.1.attn_v.bias"
        del self.mmproj[name]
        _write(self.mmproj_path, "clip", self.mmproj)
        with self.assertRaisesRegex(ValueError, r"missing.*v\.blk\.1\.attn_v\.bias"):
            self._load()

    def test_rejects_unknown_vision_tensor_in_either_file(self) -> None:
        name = "v.unexpected.weight"
        for path, arch, tensors in (
            (self.mmproj_path, "clip", self.mmproj),
            (self.decoder_path, "qwen2vl", self.decoder),
        ):
            with self.subTest(architecture=arch):
                _write(path, arch, {**tensors, name: torch.zeros(1)})
                with self.assertRaisesRegex(
                    ValueError, r"unknown.*v\.unexpected\.weight"
                ):
                    self._load()
                _write(path, arch, tensors)

    def test_rejects_duplicate(self) -> None:
        name = "v.blk.0.attn_q.bias"
        temp_name = "v.blk.0.attn_x.bias"
        _write(self.mmproj_path, "clip", {**self.mmproj, temp_name: self.mmproj[name]})
        data = self.mmproj_path.read_bytes()
        self.assertEqual(data.count(temp_name.encode()), 1)
        self.mmproj_path.write_bytes(data.replace(temp_name.encode(), name.encode()))
        with self.assertRaisesRegex(ValueError, r"duplicated tensor.*attn_q\.bias"):
            self._load()

    def test_rejects_shape_mismatch_in_vision_fragment(self) -> None:
        name = "v.patch_embd.weight.1"
        self.mmproj[name] = self.mmproj[name][:, :-1].contiguous()
        _write(self.mmproj_path, "clip", self.mmproj)
        with self.assertRaisesRegex(ValueError, r"v\.patch_embd\.weight\.1.*has shape"):
            self._load()

    def test_rejects_nonzero_position_placeholder(self) -> None:
        self.mmproj["v.position_embd.weight"][1, 2] = 1
        _write(self.mmproj_path, "clip", self.mmproj)
        with self.assertRaisesRegex(ValueError, "must be a 10x10 F32 zero placeholder"):
            self._load()
