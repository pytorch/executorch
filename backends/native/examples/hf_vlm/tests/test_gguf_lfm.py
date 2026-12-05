# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from executorch.backends.native.examples.hf_vlm.gguf_lfm import load_lfm_gguf
from executorch.extension.llm.export.gguf import ExportableGGUFTensor
from transformers import (
    Lfm2Config,
    Lfm2ForCausalLM,
    Lfm2MoeConfig,
    Lfm2MoeForCausalLM,
    Lfm2VlConfig,
    Lfm2VlForConditionalGeneration,
    Lfm2VlImageProcessor,
)

_Entry = tuple[str, tuple[int, ...], int, bytes]
_Field = str | int | float | bool | list[int] | list[float] | list[str]


def _string(value: str) -> bytes:
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def _field(value: _Field) -> bytes:
    if isinstance(value, list):
        encoded = [_field(v) for v in value]
        return struct.pack(
            "<IIQ", 9, struct.unpack("<I", encoded[0][:4])[0], len(value)
        ) + b"".join(v[4:] for v in encoded)
    if isinstance(value, str):
        return struct.pack("<I", 8) + _string(value)
    if isinstance(value, bool):
        return struct.pack("<I?", 7, value)
    if isinstance(value, int):
        return struct.pack("<Ii", 5, value)
    return struct.pack("<If", 6, value)


def _write_gguf(path: Path, fields: dict[str, _Field], entries: list[_Entry]) -> None:
    # GGUF v3 and Q8_0 bytes are authored here, without gguf-py's writer/map/codec.
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(entries), len(fields)))
    for name, value in fields.items():
        header.extend(_string(name) + _field(value))
    payload = bytearray()
    for name, shape, kind, data in entries:
        payload.extend(bytes(-len(payload) % 32))
        header.extend(_string(name) + struct.pack("<I", len(shape)))
        header.extend(struct.pack(f"<{len(shape)}Q", *reversed(shape)))
        header.extend(struct.pack("<IQ", kind, len(payload)))
        payload.extend(data)
    header.extend(bytes(-len(header) % 32))
    path.write_bytes(header + payload)


def _values(
    shape: tuple[int, ...], offset: int, kind: int
) -> tuple[bytes, torch.Tensor]:
    count = torch.Size(shape).numel()
    if kind == 8:
        raw, dense = bytearray(), []
        for block in range(count // 32):
            scale = (1 + block % 3) / 2048
            q = [(i * 7 + block * 11 + offset * 13) % 127 - 63 for i in range(32)]
            raw.extend(struct.pack("<e32b", scale, *q))
            dense.extend(scale * v for v in q)
        return bytes(raw), torch.tensor(dense).reshape(shape)
    value = (((torch.arange(count) * 7 + offset * 13) % 59 - 29) / 512).reshape(shape)
    if len(shape) == 1 and count != 3:
        value += 1
    value = value.to(torch.float16 if kind == 1 else torch.float32)
    return value.numpy().tobytes(), value.float()


class _Fixture:
    def __init__(
        self,
        *,
        vl: bool = False,
        moe: bool = False,
        tied: bool = True,
        mixed: bool = False,
        conv_bias: bool = False,
    ) -> None:
        self.vl, self.moe, self.tied = vl, moe, tied
        self.decoder: list[_Entry] = []
        self.mmproj: list[_Entry] = []
        self.expected: dict[str, torch.Tensor] = {}
        self.text_config = {
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "layer_types": ["conv", "full_attention", "conv"],
            "max_position_embeddings": 128,
            "conv_L_cache": 3,
            "conv_bias": conv_bias,
            "tie_word_embeddings": tied,
            "norm_eps": 1e-5,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0,
        }
        if moe:
            self.text_config.update(
                moe_intermediate_size=32,
                num_dense_layers=1,
                num_experts=3,
                num_experts_per_tok=2,
                use_expert_bias=True,
            )
        else:
            self.text_config.update(block_auto_adjust_ff_dim=False)
        arch = "lfm2moe" if moe else "lfm2"
        self.text_fields: dict[str, _Field] = {
            "general.architecture": arch,
            "general.type": "model",
            f"{arch}.block_count": 3,
            f"{arch}.context_length": 128,
            f"{arch}.embedding_length": 32,
            f"{arch}.feed_forward_length": 64,
            f"{arch}.vocab_size": 64,
            f"{arch}.attention.head_count": 4,
            f"{arch}.attention.head_count_kv": [0, 2, 0],
            f"{arch}.attention.layer_norm_rms_epsilon": 1e-5,
            f"{arch}.attention.key_length": 8,
            f"{arch}.attention.value_length": 8,
            f"{arch}.rope.dimension_count": 8,
            f"{arch}.rope.freq_base": 1000000.0,
            f"{arch}.shortconv.l_cache": 3,
            "tokenizer.ggml.bos_token_id": 1,
            "tokenizer.ggml.eos_token_id": 2,
            "tokenizer.ggml.padding_token_id": 0,
            "tokenizer.ggml.tokens": [f"token{i}" for i in range(64)],
        }
        if moe:
            self.text_fields.update(
                {
                    f"{arch}.leading_dense_block_count": 1,
                    f"{arch}.expert_feed_forward_length": 32,
                    f"{arch}.expert_count": 3,
                    f"{arch}.expert_used_count": 2,
                    f"{arch}.expert_gating_func": 2,
                    f"{arch}.expert_weights_norm": True,
                    f"{arch}.expert_weights_scale": 1.0,
                }
            )
        self.vision_fields: dict[str, _Field] = {
            "general.architecture": "clip",
            "general.type": "mmproj",
            "clip.projector_type": "lfm2",
            "clip.has_vision_encoder": True,
            "clip.has_audio_encoder": False,
            "clip.has_text_encoder": False,
            "clip.use_gelu": True,
            "clip.vision.patch_size": 16,
            "clip.vision.image_size": 32,
            "clip.vision.embedding_length": 16,
            "clip.vision.feed_forward_length": 32,
            "clip.vision.block_count": 1,
            "clip.vision.attention.head_count": 4,
            "clip.vision.attention.layer_norm_epsilon": 1e-6,
            "clip.vision.projection_dim": 32,
            "clip.vision.projector.scale_factor": 2,
            "clip.vision.image_mean": [0.5] * 3,
            "clip.vision.image_std": [0.5] * 3,
        }
        self._text(mixed=mixed, conv_bias=conv_bias)
        if vl:
            self._vision()

    def _add(
        self,
        name: str,
        fqn: str,
        shape: tuple[int, ...],
        kind: int = 8,
        *,
        vision: bool = False,
    ) -> None:
        data, value = _values(shape, len(self.expected), kind)
        (self.mmproj if vision else self.decoder).append((name, shape, kind, data))
        self.expected[fqn] = value

    def _text(self, *, mixed: bool, conv_bias: bool) -> None:
        root = "model.language_model" if self.vl else "model"
        self._add("token_embd.weight", f"{root}.embed_tokens.weight", (64, 32))
        self._add("token_embd_norm.weight", f"{root}.embedding_norm.weight", (32,), 0)
        for i in range(3):
            src, dst = f"blk.{i}", f"{root}.layers.{i}"
            for name, fqn in (("attn_norm", "operator_norm"), ("ffn_norm", "ffn_norm")):
                self._add(f"{src}.{name}.weight", f"{dst}.{fqn}.weight", (32,), 0)
            if i == 1:
                for name, fqn, shape in (
                    ("attn_q", "q_proj", (32, 32)),
                    ("attn_k", "k_proj", (16, 32)),
                    ("attn_v", "v_proj", (16, 32)),
                    ("attn_output", "out_proj", (32, 32)),
                    ("attn_q_norm", "q_layernorm", (8,)),
                    ("attn_k_norm", "k_layernorm", (8,)),
                ):
                    self._add(
                        f"{src}.{name}.weight",
                        f"{dst}.self_attn.{fqn}.weight",
                        shape,
                        8 if len(shape) == 2 else 0,
                    )
            else:
                for name, shape in (
                    ("conv", (32, 3)),
                    ("in_proj", (96, 32)),
                    ("out_proj", (32, 32)),
                ):
                    fqn = f"{dst}.conv.{name}.weight"
                    self._add(
                        f"{src}.shortconv.{name}.weight",
                        fqn,
                        shape,
                        0 if name == "conv" else 8,
                    )
                    if name == "conv":
                        self.expected[fqn] = self.expected[fqn].unsqueeze(1)
                    if conv_bias:
                        self._add(
                            f"{src}.shortconv.{name}.bias",
                            f"{dst}.conv.{name}.bias",
                            (shape[0],),
                            0,
                        )
            if self.moe and i > 0:
                gate = f"{dst}.feed_forward.experts.gate_up_proj"
                self._add(f"{src}.ffn_gate_exps.weight", gate, (3, 32, 32))
                first = self.expected[gate]
                self._add(
                    f"{src}.ffn_up_exps.weight", gate, (3, 32, 32), 1 if mixed else 8
                )
                self.expected[gate] = torch.cat((first, self.expected[gate]), dim=1)
                self._add(
                    f"{src}.ffn_down_exps.weight",
                    f"{dst}.feed_forward.experts.down_proj",
                    (3, 32, 32),
                )
                self._add(
                    f"{src}.ffn_gate_inp.weight",
                    f"{dst}.feed_forward.gate.weight",
                    (3, 32),
                    0,
                )
                self.decoder.append(
                    (
                        f"{src}.exp_probs_b.bias",
                        (3,),
                        0,
                        struct.pack("<3f", 0.75, -0.25, 0.125),
                    )
                )
                self.expected[f"{dst}.feed_forward.expert_bias"] = torch.tensor(
                    [0.75, -0.25, 0.125]
                )
            else:
                for name, target, shape in (
                    ("ffn_gate", "w1", (64, 32)),
                    ("ffn_up", "w3", (64, 32)),
                    ("ffn_down", "w2", (32, 64)),
                ):
                    self._add(
                        f"{src}.{name}.weight",
                        f"{dst}.feed_forward.{target}.weight",
                        shape,
                    )
        if self.tied:
            self.expected["lm_head.weight"] = self.expected[
                f"{root}.embed_tokens.weight"
            ]
        else:
            self._add("output.weight", "lm_head.weight", (64, 32), 1)

    def _vision(self) -> None:
        root = "model.vision_tower"
        self._add(
            "v.patch_embd.weight",
            f"{root}.embeddings.patch_embedding.weight",
            (16, 3, 16, 16),
            1,
            vision=True,
        )
        # Independently index CHW GGUF columns into the HF patch vector's HWC order.
        patch_weight = self.expected[f"{root}.embeddings.patch_embedding.weight"]
        columns = torch.tensor(
            [
                c * 256 + h * 16 + w
                for h in range(16)
                for w in range(16)
                for c in range(3)
            ]
        )
        self.expected[f"{root}.embeddings.patch_embedding.weight"] = (
            patch_weight.reshape(16, 768)[:, columns]
        )
        self._add(
            "v.patch_embd.bias",
            f"{root}.embeddings.patch_embedding.bias",
            (16,),
            0,
            vision=True,
        )
        self._add(
            "v.position_embd.weight",
            f"{root}.embeddings.position_embedding.weight",
            (4, 16),
            0,
            vision=True,
        )
        for name, target, shape in (
            ("ln1", "layer_norm1", (16,)),
            ("ln2", "layer_norm2", (16,)),
            ("attn_q", "self_attn.q_proj", (16, 16)),
            ("attn_k", "self_attn.k_proj", (16, 16)),
            ("attn_v", "self_attn.v_proj", (16, 16)),
            ("attn_out", "self_attn.out_proj", (16, 16)),
            ("ffn_up", "mlp.fc1", (32, 16)),
            ("ffn_down", "mlp.fc2", (16, 32)),
        ):
            self._vision_module(
                f"v.blk.0.{name}", f"{root}.encoder.layers.0.{target}", shape
            )
        self._vision_module("v.post_ln", f"{root}.post_layernorm", (16,))
        for name, target, shape in (
            ("mm.input_norm", "layer_norm", (64,)),
            ("mm.1", "linear_1", (32, 64)),
            ("mm.2", "linear_2", (32, 32)),
        ):
            self._vision_module(name, f"model.multi_modal_projector.{target}", shape)

    def _vision_module(self, name: str, target: str, shape: tuple[int, ...]) -> None:
        self._add(
            f"{name}.weight",
            f"{target}.weight",
            shape,
            1 if len(shape) == 2 else 0,
            vision=True,
        )
        self._add(f"{name}.bias", f"{target}.bias", (shape[0],), 0, vision=True)

    def model(self, *, golden: bool = False) -> torch.nn.Module:
        if self.vl:
            config = Lfm2VlConfig(
                text_config=self.text_config,
                tie_word_embeddings=self.tied,
                image_token_id=63,
                projector_hidden_size=32,
                vision_config={
                    "hidden_size": 16,
                    "intermediate_size": 32,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 4,
                    "num_patches": 4,
                    "patch_size": 16,
                    "vision_use_head": False,
                },
            )
            model = Lfm2VlForConditionalGeneration(config)
        elif self.moe:
            model = Lfm2MoeForCausalLM(Lfm2MoeConfig(**self.text_config))
        else:
            model = Lfm2ForCausalLM(Lfm2Config(**self.text_config))
        model.eval()
        if golden:
            model.load_state_dict(self.expected, strict=True)
        return model

    def write(self, directory: str) -> tuple[str, str | None]:
        decoder = Path(directory) / "decoder.gguf"
        _write_gguf(decoder, self.text_fields, self.decoder)
        mmproj = None
        if self.vl:
            mmproj = Path(directory) / "mmproj.gguf"
            _write_gguf(mmproj, self.vision_fields, self.mmproj)
        return str(decoder), str(mmproj) if mmproj else None


class GgufLfmTest(unittest.TestCase):
    def _assert_rejected(
        self, fixture: _Fixture, regex: str, model: torch.nn.Module | None = None
    ) -> None:
        model = fixture.model() if model is None else model
        before = dict(model.named_parameters(remove_duplicate=False)) | dict(
            model.named_buffers(remove_duplicate=False)
        )
        with tempfile.TemporaryDirectory() as directory:
            paths = fixture.write(directory)
            with patch(
                "executorch.backends.native.examples.hf_vlm.gguf_lfm.assign_one"
            ) as assign:
                with self.assertRaisesRegex(ValueError, regex):
                    load_lfm_gguf(model, *paths)
                assign.assert_not_called()
        after = dict(model.named_parameters(remove_duplicate=False)) | dict(
            model.named_buffers(remove_duplicate=False)
        )
        self.assertEqual(before.keys(), after.keys())
        for name in before:
            self.assertIs(after[name], before[name], name)

    def _assert_weights(self, model: torch.nn.Module, fixture: _Fixture) -> None:
        self.assertEqual(model.state_dict().keys(), fixture.expected.keys())
        for name, value in model.state_dict().items():
            self.assertEqual(value.dtype, torch.float32, name)
            actual = (
                value.dequantize() if isinstance(value, ExportableGGUFTensor) else value
            )
            torch.testing.assert_close(
                actual, fixture.expected[name], rtol=0, atol=0, msg=name
            )

    def test_dense_packed_unpermuted_qk_and_conv(self) -> None:
        fixture = _Fixture()
        model = fixture.model()
        with tempfile.TemporaryDirectory() as directory:
            load_lfm_gguf(model, *fixture.write(directory))
        self._assert_weights(model, fixture)
        self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
        for name, target in (
            ("blk.1.attn_q.weight", model.model.layers[1].self_attn.q_proj.weight),
            ("blk.1.attn_k.weight", model.model.layers[1].self_attn.k_proj.weight),
            (
                "blk.0.shortconv.in_proj.weight",
                model.model.layers[0].conv.in_proj.weight,
            ),
        ):
            data = next(e[3] for e in fixture.decoder if e[0] == name)
            self.assertEqual(target.raw.numpy().tobytes(), data)
        self.assertEqual(model.model.layers[0].conv.conv.weight.shape, (32, 1, 3))

    def test_dense_packed_hf_output_parity(self) -> None:
        fixture = _Fixture()
        model, golden = fixture.model(), fixture.model(golden=True)
        with tempfile.TemporaryDirectory() as directory:
            load_lfm_gguf(model, *fixture.write(directory))
        with torch.no_grad():
            actual = model(torch.tensor([[3, 5, 7]]), use_cache=False)
            expected = golden(torch.tensor([[3, 5, 7]]), use_cache=False)
        torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)

    def test_dense_dequantized_hf_output_and_cache_parity(self) -> None:
        fixture = _Fixture(conv_bias=True, tied=False)
        model, golden = fixture.model(), fixture.model(golden=True)
        with tempfile.TemporaryDirectory() as directory:
            load_lfm_gguf(model, *fixture.write(directory), dequantize=True)
        self._assert_weights(model, fixture)
        self.assertIsNone(model.model.embed_tokens.padding_idx)
        with torch.no_grad():
            actual = model(torch.tensor([[3, 5, 7]]), use_cache=True)
            expected = golden(torch.tensor([[3, 5, 7]]), use_cache=True)
            torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)
            actual = model(
                torch.tensor([[9]]),
                past_key_values=actual.past_key_values,
                use_cache=True,
            )
            expected = golden(
                torch.tensor([[9]]),
                past_key_values=expected.past_key_values,
                use_cache=True,
            )
            torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)

    def test_dense_vl_all_weights_and_source_hf_outputs(self) -> None:
        fixture = _Fixture(vl=True)
        model, golden = fixture.model(), fixture.model(golden=True)
        with tempfile.TemporaryDirectory() as directory:
            load_lfm_gguf(
                model,
                *fixture.write(directory),
                dequantize=True,
                image_processor=Lfm2VlImageProcessor(),
            )
        self._assert_weights(model, fixture)
        inputs = {
            "input_ids": torch.tensor([[5, 63, 7, 9]]),
            "pixel_values": torch.linspace(-1, 1, 4 * 768).reshape(1, 4, 768),
            "spatial_shapes": torch.tensor([[2, 2]]),
            "pixel_attention_mask": torch.ones(1, 4, dtype=torch.bool),
            "use_cache": False,
        }
        with torch.no_grad():
            actual, expected = model(**inputs), golden(**inputs)
        torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)
        torch.testing.assert_close(
            actual.image_hidden_states, expected.image_hidden_states, rtol=0, atol=0
        )
        self.assertIs(
            model.lm_head.weight, model.model.language_model.embed_tokens.weight
        )

    def test_moe_gate_up_join_preserves_each_expert_rows(self) -> None:
        fixture = _Fixture(moe=True)
        model = fixture.model()
        with tempfile.TemporaryDirectory() as directory:
            load_lfm_gguf(model, *fixture.write(directory))
        self._assert_weights(model, fixture)
        for i in (1, 2):
            value = model.model.layers[i].feed_forward.experts.gate_up_proj
            gate = next(
                e[3] for e in fixture.decoder if e[0] == f"blk.{i}.ffn_gate_exps.weight"
            )
            up = next(
                e[3] for e in fixture.decoder if e[0] == f"blk.{i}.ffn_up_exps.weight"
            )
            row_bytes = 32 * 34
            expected = b"".join(
                gate[e * row_bytes : (e + 1) * row_bytes]
                + up[e * row_bytes : (e + 1) * row_bytes]
                for e in range(3)
            )
            self.assertEqual(value.raw.numpy().tobytes(), expected)
            self.assertIsInstance(
                model.model.layers[i].feed_forward.expert_bias, torch.Tensor
            )
            self.assertNotIn(
                f"model.layers.{i}.feed_forward.expert_bias",
                dict(model.named_parameters()),
            )

    def test_moe_mixed_join_and_nonzero_bias_hf_cache_parity(self) -> None:
        fixture = _Fixture(moe=True, mixed=True)
        model, golden = fixture.model(), fixture.model(golden=True)
        with tempfile.TemporaryDirectory() as directory:
            load_lfm_gguf(model, *fixture.write(directory), dequantize=True)
        self._assert_weights(model, fixture)
        self.assertNotIsInstance(
            model.model.layers[1].feed_forward.experts.gate_up_proj,
            ExportableGGUFTensor,
        )
        router = model.model.layers[1].feed_forward
        x = torch.zeros(1, 32)
        _, probabilities, selected = router.gate(x, router.expert_bias)
        self.assertEqual(selected.tolist(), [[0, 2]])
        torch.testing.assert_close(probabilities, torch.full((1, 2), 0.5 / (1 + 1e-6)))
        with torch.no_grad():
            actual, expected = model(torch.tensor([[4, 6, 8]]), use_cache=True), golden(
                torch.tensor([[4, 6, 8]]), use_cache=True
            )
            torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)
            actual = model(
                torch.tensor([[10]]),
                past_key_values=actual.past_key_values,
                use_cache=True,
            )
            expected = golden(
                torch.tensor([[10]]),
                past_key_values=expected.past_key_values,
                use_cache=True,
            )
            torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)

    def test_mixed_join_dequantizes_even_without_reference_flag(self) -> None:
        fixture = _Fixture(moe=True, mixed=True)
        model = fixture.model()
        with tempfile.TemporaryDirectory() as directory:
            load_lfm_gguf(model, *fixture.write(directory))
        self._assert_weights(model, fixture)
        self.assertNotIsInstance(
            model.model.layers[1].feed_forward.experts.gate_up_proj,
            ExportableGGUFTensor,
        )

    def test_missing_tensors_precede_all_assignment(self) -> None:
        for vl, moe, name in (
            (False, False, "blk.2.shortconv.conv.weight"),
            (True, False, "mm.2.bias"),
            (False, True, "blk.2.exp_probs_b.bias"),
            (False, True, "blk.1.ffn_up_exps.weight"),
            (False, True, "blk.1.ffn_gate_inp.weight"),
        ):
            with self.subTest(name=name):
                fixture = _Fixture(vl=vl, moe=moe)
                entries = fixture.mmproj if name.startswith("mm.") else fixture.decoder
                entries[:] = [e for e in entries if e[0] != name]
                self._assert_rejected(fixture, "missing tensors")

    def test_unknown_duplicate_shape_and_type_precede_assignment(self) -> None:
        for case, message in (
            ("unknown", "unknown GGUF tensor"),
            ("duplicate", "duplicated tensor"),
            ("shape", "has shape"),
            ("type", "unsupported type"),
        ):
            with self.subTest(case=case):
                fixture = _Fixture(vl=True)
                name, shape, kind, data = fixture.mmproj[-1]
                if case == "unknown":
                    fixture.mmproj.append(("audio.extra.weight", shape, kind, data))
                elif case == "duplicate":
                    fixture.mmproj.append(fixture.mmproj[-1])
                elif case == "shape":
                    fixture.mmproj[-1] = (name, (2, 16), kind, data)
                else:
                    fixture.mmproj[-1] = (
                        name,
                        shape,
                        2,
                        bytes(torch.Size(shape).numel() // 32 * 18),
                    )
                self._assert_rejected(fixture, message)

    def test_text_mtp_and_audio_are_not_ignored(self) -> None:
        for name in ("mtp.0.attn_norm.weight", "a.blk.0.attn_q.weight"):
            fixture = _Fixture()
            fixture.decoder.append((name, (32,), 0, bytes(128)))
            self._assert_rejected(fixture, "unknown GGUF tensor")

    def test_metadata_mismatch_and_bool_wrong_numeric_type_preassign(self) -> None:
        for moe, name, value in (
            (False, "lfm2.embedding_length", True),
            (False, "lfm2.attention.layer_norm_rms_epsilon", True),
            (False, "lfm2.attention.head_count_kv", [0, 3, 0]),
            (False, "lfm2.shortconv.l_cache", 4),
            (False, "lfm2.feed_forward_length", 96),
            (False, "lfm2.rope.freq_base", 10000.0),
            (True, "lfm2moe.expert_count", 4),
            (True, "lfm2moe.expert_gating_func", 1),
            (True, "lfm2moe.expert_weights_norm", 1),
            (True, "lfm2moe.expert_weights_scale", 0.5),
            (True, "lfm2moe.leading_dense_block_count", 0),
        ):
            with self.subTest(name=name):
                fixture = _Fixture(moe=moe)
                fixture.text_fields[name] = value
                self._assert_rejected(fixture, "expected.*Hugging Face")

    def test_vision_metadata_mismatches_preassign(self) -> None:
        for name, value in (
            ("clip.projector_type", "qwen2vl_merger"),
            ("clip.has_vision_encoder", 1),
            ("clip.has_audio_encoder", True),
            ("clip.vision.attention.layer_norm_epsilon", 1e-5),
            ("clip.vision.projector.scale_factor", 3),
            ("clip.use_gelu", False),
        ):
            with self.subTest(name=name):
                fixture = _Fixture(vl=True)
                fixture.vision_fields[name] = value
                self._assert_rejected(fixture, "must be|expected")

    def test_router_quantization_rejected_preassign(self) -> None:
        fixture = _Fixture(moe=True)
        for i, (name, shape, _kind, _data) in enumerate(fixture.decoder):
            if name == "blk.1.ffn_gate_inp.weight":
                fixture.decoder[i] = (name, shape, 8, _values(shape, 1, 8)[0])
        self._assert_rejected(fixture, "unsupported type")

    def test_model_parameter_and_buffer_coverage_preassign(self) -> None:
        for mode in ("parameter", "buffer", "nonpersistent", "missing_bias"):
            with self.subTest(mode=mode):
                fixture = _Fixture(moe=True)
                model = fixture.model()
                if mode == "parameter":
                    model.register_parameter(
                        "unknown", torch.nn.Parameter(torch.ones(2))
                    )
                elif mode == "buffer":
                    model.register_buffer("unknown", torch.ones(2))
                elif mode == "nonpersistent":
                    model.register_buffer("unknown", torch.ones(2), persistent=False)
                else:
                    del model.model.layers[1].feed_forward.expert_bias
                self._assert_rejected(
                    fixture, "state mismatch|unknown runtime buffers", model
                )

    def test_convolution_geometry_and_model_norm_preassign(self) -> None:
        fixture = _Fixture()
        model = fixture.model()
        model.model.layers[0].conv.conv.dilation = (2,)
        self._assert_rejected(fixture, "convolution geometry", model)
        model = fixture.model()
        model.model.layers[1].self_attn.q_layernorm.variance_epsilon = 1e-4
        self._assert_rejected(fixture, "normalization epsilon", model)

    def test_patch_linear_shape_and_extra_tied_head_preassign(self) -> None:
        fixture = _Fixture(vl=True)
        model = fixture.model()
        model.model.vision_tower.embeddings.patch_embedding.weight = torch.nn.Parameter(
            torch.ones(16, 767)
        )
        self._assert_rejected(fixture, "linear patch projection", model)
        fixture = _Fixture()
        fixture.decoder.append(("output.weight", (64, 32), 1, bytes(64 * 32 * 2)))
        self._assert_rejected(fixture, "unknown GGUF tensor")

    def test_processor_normalization_preassign(self) -> None:
        fixture = _Fixture(vl=True)
        model = fixture.model()
        processor = Lfm2VlImageProcessor(image_mean=[0.0] * 3)
        with tempfile.TemporaryDirectory() as directory, patch(
            "executorch.backends.native.examples.hf_vlm.gguf_lfm.assign_one"
        ) as assign:
            with self.assertRaisesRegex(ValueError, "image_mean"):
                load_lfm_gguf(
                    model, *fixture.write(directory), image_processor=processor
                )
            assign.assert_not_called()

    def test_old_writer_missing_comparable_metadata_still_requires_weights(
        self,
    ) -> None:
        fixture = _Fixture(vl=True)
        fixture.text_fields = {"general.architecture": "lfm2"}
        fixture.vision_fields = {
            "general.architecture": "clip",
            "clip.projector_type": "lfm2",
        }
        model = fixture.model()
        with tempfile.TemporaryDirectory() as directory:
            load_lfm_gguf(model, *fixture.write(directory), dequantize=True)
        self._assert_weights(model, fixture)

    def test_model_type_and_mmproj_contract(self) -> None:
        fixture = _Fixture()
        model = fixture.model()
        with self.assertRaisesRegex(ValueError, "text-only"):
            load_lfm_gguf(model, "absent.gguf", "absent-mmproj.gguf")
        model.config.model_type = "llama"
        with self.assertRaisesRegex(ValueError, "Expected an LFM"):
            load_lfm_gguf(model, "absent.gguf")
        model = _Fixture(vl=True).model()
        with self.assertRaisesRegex(ValueError, "requires mmproj"):
            load_lfm_gguf(model, "absent.gguf")
