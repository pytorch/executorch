# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import importlib.util
import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from executorch.backends.cuda.nvfp4_tensor import CudaNVFP4Tensor
from executorch.examples.models.muse_glimmer._quantize_ptq import (
    _nvfp4_global_scale,
    _pack,
    _pack_nvfp4,
    quantize_checkpoint,
)
from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import (
    load_torchao_model,
)
from executorch.examples.models.muse_glimmer.loaders.convert_hf_checkpoint import (
    _main,
    convert_checkpoint,
)
from executorch.examples.models.muse_glimmer.model.model import MuseGlimmerConfig
from executorch.examples.models.muse_glimmer.model.torchao_8da4w_reference import (
    Int4WeightInt8ActTensor,
)
from executorch.extension.llm.export.nvfp4 import ExportableNVFP4Tensor
from safetensors.torch import save_file

D, F, HEADS, KV_HEADS, HEAD_DIM, VOCAB, LAYERS = 64, 128, 2, 1, 32, 48, 4
GROUP = 32
PREFIX = "model.language_model."
TEXT = {
    "hidden_size": D,
    "num_hidden_layers": LAYERS,
    "num_attention_heads": HEADS,
    "num_key_value_heads": KV_HEADS,
    "head_dim": HEAD_DIM,
    "vocab_size": VOCAB,
    "intermediate_size": F,
    "max_position_embeddings": 64,
    "rms_norm_eps": 1e-5,
    "post_norm_eps": 1e-8,
    "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
    "output_multiplier": 0.25,
    "final_logit_softcapping": 20.0,
    "sliding_window": 16,
    "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
    "layer_rope_theta": [500000.0] * 3 + [0],
    "qk_scale_factor": 43.7840518911 / math.sqrt(HEAD_DIM),
    "hidden_activation": "silu",
    "attention_bias": False,
    "tie_word_embeddings": False,
}
QUANT = {
    "quant_method": "fractional_q4",
    "bits": 4,
    "group_size": GROUP,
    "format": "packed",
}
LAYOUT = {
    "group_size": GROUP,
    "packing_order": "low_nibble_even_col",
    "code_range": [0, 15],
    "quant_axis": -1,
}
QAT_SPEC = {
    "schema_version": "muse_glimmer_1_5_qat_spec_v1",
    "global_nope_layer_indices": [3],
    "sliding_window_layer_indices": [0, 1, 2],
    "weights": {"format": "fractional_q4", "bits": 4, "group_size": GROUP},
    "activations": {
        "format": "int8",
        "granularity": "dynamic_per_token",
        "symmetry": "symmetric",
    },
    "kv_cache": {
        "format": "fractional_q4",
        "bits": 4,
        "group_size": 32,
        "layer_indices": [3],
    },
}
NVFP4_KV = {
    "format": "nvfp4",
    "bits": 4,
    "block_size": 16,
    "block_scale_format": "fp8_e4m3fn",
    "global_scale": "unit (1.0 fixed; no dynamic global scale)",
    "serving_default": "bfloat16 unless NVFP4 KV is enabled",
}
NVFP4_QAT_SPEC = QAT_SPEC | {
    "weights": {
        "format": "nvfp4",
        "bits": 4,
        "element_format": "fp4_e2m1",
        "block_size": 16,
        "block_scale_format": "fp8_e4m3fn",
        "global_scale": "fp32 per_tensor = 2688.0 / clamp(amax, min=1e-12)",
        "rounding": "rtne",
    },
    "activations": {
        "attention_and_lm_head": "bfloat16 (unquantized)",
        "mlp": {
            "format": "nvfp4",
            "element_format": "fp4_e2m1",
            "block_size": 16,
            "block_scale_format": "fp8_e4m3fn",
            "global_scale": "dynamic per_token fp32 = 2688.0 / row_amax",
            "rounding": "rtne",
        },
    },
    "kv_cache": NVFP4_KV,
}
INPUT_SCALES = {
    "fc1": [0.01 * (i + 1) for i in range(LAYERS)],
    "fc2": [0.1 * (i + 1) for i in range(LAYERS)],
}


def _shapes():
    q, kv = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
    shapes = {"embed_tokens.weight": (VOCAB, D), "norm.weight": (D,)}
    for i in range(LAYERS):
        p = f"layers.{i}."
        for norm in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            shapes[f"{p}{norm}.weight"] = (D,)
        for name, shape in (
            ("self_attn.q_proj", (q, D)),
            ("self_attn.k_proj", (kv, D)),
            ("self_attn.v_proj", (kv, D)),
            ("self_attn.gate_proj", (q, D)),
            ("self_attn.o_proj", (D, q)),
            ("mlp.gate_proj", (F, D)),
            ("mlp.up_proj", (F, D)),
            ("mlp.down_proj", (D, F)),
        ):
            shapes[f"{p}{name}.weight"] = shape
    return {PREFIX + k: v for k, v in shapes.items()} | {"lm_head.weight": (VOCAB, D)}


def _save(directory, tensors, config):
    names = sorted(tensors)
    shards = {
        "model-00001-of-00002.safetensors": names[::2],
        "model-00002-of-00002.safetensors": names[1::2],
    }
    weight_map = {}
    for file, keys in shards.items():
        save_file({k: tensors[k] for k in keys}, str(directory / file))
        weight_map.update(dict.fromkeys(keys, file))
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    (directory / "config.json").write_text(json.dumps(config))


def _write_checkpoints(root, qat_spec=QAT_SPEC):
    """A BF16 checkpoint and its packed INT4 copy, quantized row by row in HF
    order, with ``qat_spec`` beside the packed one.

    Returns the packed checkpoint's tensors.
    """
    g = torch.Generator().manual_seed(0)
    bf16, packed = {}, {}
    for name, shape in _shapes().items():
        weight = (torch.randn(shape, generator=g) * 0.05).bfloat16()
        if len(shape) == 1:
            bf16[name] = packed[name] = weight
            continue
        bf16[name] = weight
        fields = _pack(weight, GROUP)
        prefix = name.removesuffix(".weight")
        packed[f"{prefix}.weight_packed"] = fields["codes"]
        packed[f"{prefix}.weight_scale"] = fields["scale"]
        packed[f"{prefix}.weight_offset"] = fields["offset"]
    for name, tensors, extra in (
        ("bf16", bf16, {}),
        ("int4", packed, {"quantization_config": QUANT}),
    ):
        directory = root / name
        directory.mkdir()
        _save(
            directory,
            tensors,
            {"model_type": "muse_glimmer", "text_config": TEXT} | extra,
        )
    (root / "int4" / "packed_quant_config.json").write_text(json.dumps(LAYOUT))
    if qat_spec is not None:
        (root / "int4" / "qat_quantization_spec.json").write_text(json.dumps(qat_spec))
    return packed


def _nvfp4_group(name):
    """The HF tensors that share ``name``'s global scale, by ``(layer, module)``."""
    parts = name.removeprefix(PREFIX).split(".")
    if parts[0] == "layers" and parts[3] in ("q_proj", "k_proj", "v_proj"):
        return parts[1], "self_attn"
    if parts[0] == "layers" and parts[3] == "gate_proj":
        return parts[1], parts[2]
    if parts[0] == "layers" and parts[3] == "up_proj":
        return parts[1], "mlp"
    return name


def _write_nvfp4_checkpoints(root, qat_spec=NVFP4_QAT_SPEC):
    """A BF16 checkpoint, its NVFP4 PTQ and a ModelOpt NVFP4 package of the
    same weights in HF row order, which stores ``-0`` as code 0.

    Layer 2's MLP stores ``weight_scale_2`` two FP32 ulps above ``amax / 2688``.
    Returns the package's tensors and quantization config.
    """
    g = torch.Generator().manual_seed(0)
    bf16 = {
        name: (torch.randn(shape, generator=g) * 0.05).bfloat16()
        for name, shape in _shapes().items()
    }
    # Zero blocks have zero block scales; -0 keeps its sign only in the PTQ.
    down = bf16[f"{PREFIX}layers.0.mlp.down_proj.weight"]
    down[0, :16], down[1, :16] = 0.0, -0.0
    groups = {}
    for name, weight in bf16.items():
        if weight.ndim == 2:
            groups.setdefault(_nvfp4_group(name), []).append(name)
    packed = {name: w for name, w in bf16.items() if w.ndim == 1}
    layers = {"model.vision_tower.blocks.0.mlp.fc1": {"quant_algo": "MXFP8"}}
    for names in groups.values():
        amax = torch.stack([bf16[name].abs().max() for name in names]).max()
        ws2 = amax.float() / 2688.0
        if names[0].startswith(f"{PREFIX}layers.2.mlp."):
            ws2 = torch.nextafter(torch.nextafter(ws2, ws2 + 1), ws2 + 1)
        for name in names:
            prefix = name.removesuffix(".weight")
            codes, scales = _pack_nvfp4(bf16[name], _nvfp4_global_scale(amax))
            lo, hi = codes & 15, codes >> 4
            codes = torch.where(lo == 8, 0, lo) | torch.where(hi == 8, 0, hi) << 4
            mlp = ".mlp." in name
            packed[f"{prefix}.weight"] = codes.to(torch.uint8)
            packed[f"{prefix}.weight_scale"] = scales.view(torch.float8_e4m3fn)
            packed[f"{prefix}.weight_scale_2"] = (
                ws2.clone() if mlp else ws2.reshape(1).clone()
            )
            if mlp:
                layer = int(name.split(".")[3])
                fc = "fc2" if "down_proj" in name else "fc1"
                packed[f"{prefix}.input_scale"] = torch.tensor(
                    INPUT_SCALES[fc][layer], dtype=torch.float32
                )
            layers[prefix] = {
                "quant_algo": "NVFP4" if mlp else "W4A16_NVFP4",
                "group_size": 16,
            }
    quant = {
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "kv_cache_quant_algo": None,
        "exclude_modules": ["model.vision_projection"],
        "quantized_layers": layers,
    }
    for name, tensors, extra in (
        ("bf16", bf16, {}),
        ("nvfp4", packed, {"quantization_config": quant}),
    ):
        directory = root / name
        directory.mkdir()
        _save(
            directory,
            tensors,
            {"model_type": "muse_glimmer", "text_config": TEXT} | extra,
        )
    if qat_spec is not None:
        (root / "nvfp4" / "qat_quantization_spec.json").write_text(json.dumps(qat_spec))
    (root / "scales.json").write_text(json.dumps(INPUT_SCALES))
    return packed, quant


def _load_state(directory):
    with torch.serialization.safe_globals(
        [Int4WeightInt8ActTensor, ExportableNVFP4Tensor]
    ):
        return torch.load(directory / "model.pt", weights_only=True)


def _unsigned_zero_codes(w):
    codes = w.qdata.view(torch.uint8)
    lo, hi = codes & 15, codes >> 4
    return torch.where(lo == 8, 0, lo) | torch.where(hi == 8, 0, hi) << 4


def _step_ulps(x, n):
    return (x.view(torch.int32) + n).view(torch.float32)


def _negative_zero_codes(w):
    codes = w.qdata.view(torch.uint8)
    return int(((codes & 15) == 8).sum() + ((codes >> 4) == 8).sum())


def _assert_same_state(test, a, b):
    test.assertEqual(sorted(a), sorted(b))
    for key, x in a.items():
        y = b[key]
        test.assertIs(type(x), type(y), key)
        if isinstance(x, Int4WeightInt8ActTensor):
            test.assertEqual(x.group_size, y.group_size, key)
            for field in ("codes", "scale", "offset"):
                u, v = getattr(x, field), getattr(y, field)
                test.assertEqual(u.dtype, v.dtype, key)
                test.assertTrue(
                    torch.equal(u.view(torch.uint8), v.view(torch.uint8)), key
                )
        else:
            test.assertEqual(x.dtype, torch.float32, key)
            test.assertTrue(torch.equal(x, y), key)


class ConvertHfCheckpointTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_matches_ptq_of_the_same_codes(self):
        """The packed checkpoint converts to what _quantize_ptq.py writes from
        the BF16 weights it was quantized from: names, fusion, rotary row order,
        codes, scales, offsets, norm gains and params, bit for bit, apart from
        the 1.5 numerics the QAT spec adds."""
        _write_checkpoints(self.root)
        convert_checkpoint(self.root / "int4", self.root / "converted")
        quantize_checkpoint(self.root / "bf16", self.root / "ptq", group_size=GROUP)
        _assert_same_state(
            self, _load_state(self.root / "converted"), _load_state(self.root / "ptq")
        )
        converted, ptq = (
            json.loads((self.root / name / "params.json").read_text())
            for name in ("converted", "ptq")
        )
        self.assertEqual(
            converted,
            ptq
            | {"fp32_norm_gains": True, "swiglu_fp32": True, "kv_fq4_group_size": 32},
        )

    def test_nested_language_model_layout(self):
        """A later release revision nests the text layout under
        ``language_model`` beside a vision section, and adds QAT spec fields;
        it converts as the top-level layout does."""
        _write_checkpoints(self.root)
        convert_checkpoint(self.root / "int4", self.root / "flat")
        (self.root / "int4" / "packed_quant_config.json").write_text(
            json.dumps(
                {
                    "language_model": LAYOUT,
                    "vision_encoder": {"group_size": 32, "formats": ["int4_affine"]},
                }
            )
        )
        (self.root / "int4" / "qat_quantization_spec.json").write_text(
            json.dumps(QAT_SPEC | {"exported_weight_dtype": "packed_int4"})
        )
        convert_checkpoint(self.root / "int4", self.root / "nested")
        for name in ("model.pt", "params.json"):
            self.assertEqual(
                (self.root / "flat" / name).read_bytes(),
                (self.root / "nested" / name).read_bytes(),
                name,
            )
        for bad in (
            {"language_model": LAYOUT | {"group_size": 64}},
            {"language_model": "see the README"},
            [LAYOUT],
        ):
            with self.subTest(layout=bad):
                (self.root / "int4" / "packed_quant_config.json").write_text(
                    json.dumps(bad)
                )
                with self.assertRaisesRegex(ValueError, "packed_quant_config"):
                    convert_checkpoint(self.root / "int4", self.root / "bad")

    def test_copies_every_field(self):
        packed = _write_checkpoints(self.root)
        convert_checkpoint(self.root / "int4", self.root / "out")
        state = _load_state(self.root / "out")
        fused = state["layers.1.self_attn.qkv_proj.weight"]
        q, kv = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
        for field, suffix in (
            ("codes", "weight_packed"),
            ("scale", "weight_scale"),
            ("offset", "weight_offset"),
        ):
            parts = getattr(fused, field).split([q, kv, kv, q])
            for part, name, rotary in zip(
                parts,
                ("q_proj", "k_proj", "v_proj", "gate_proj"),
                (True, True, False, False),
            ):
                hf = packed[f"{PREFIX}layers.1.self_attn.{name}.{suffix}"]
                if rotary:
                    # Native rows interleave each head's two HF halves.
                    hf = (
                        hf.unflatten(0, (-1, 2, HEAD_DIM // 2))
                        .transpose(1, 2)
                        .reshape_as(hf)
                    )
                self.assertTrue(torch.equal(part, hf), (field, name))
        down = state["layers.2.mlp.down_proj.weight"]
        self.assertTrue(
            torch.equal(
                down.codes, packed[f"{PREFIX}layers.2.mlp.down_proj.weight_packed"]
            )
        )
        self.assertEqual(down.group_size, GROUP)
        norm = packed[f"{PREFIX}layers.0.input_layernorm.weight"]
        self.assertTrue(
            torch.equal(
                state["layers.0.self_attn.qkv_proj_norm.weight"], (norm + 1).float()
            )
        )
        self.assertTrue(
            torch.equal(
                state["output_norm.weight"], packed[f"{PREFIX}norm.weight"].float()
            )
        )

    def test_rotary_rows_and_nibble_order(self):
        """Native rows 2j and 2j + 1 of each head are HF rows j and j + hd / 2
        of that head, and byte 0x21 holds code 1 in its even column and code 2
        in its odd column."""
        packed = _write_checkpoints(self.root)
        q = HEADS * HEAD_DIM
        name = f"{PREFIX}layers.0.self_attn.q_proj"
        rows = torch.arange(q, dtype=torch.int32)
        packed[f"{name}.weight_packed"][:, 0] = (rows % 256).to(torch.uint8)
        packed[f"{name}.weight_packed"][0, 1] = 0x21
        packed[f"{name}.weight_scale"][0, 0] = 1.0
        packed[f"{name}.weight_offset"][0, 0] = 0.0
        config = json.loads((self.root / "int4" / "config.json").read_text())
        _save(self.root / "int4", packed, config)
        convert_checkpoint(self.root / "int4", self.root / "out")
        qkv = _load_state(self.root / "out")["layers.0.self_attn.qkv_proj.weight"]
        half = HEAD_DIM // 2
        for h in range(HEADS):
            for j in range(half):
                native = h * HEAD_DIM + 2 * j
                self.assertEqual(qkv.codes[native, 0].item(), (h * HEAD_DIM + j) % 256)
                self.assertEqual(
                    qkv.codes[native + 1, 0].item(), (h * HEAD_DIM + half + j) % 256
                )
        # HF row 0 stays native row 0.
        self.assertEqual(qkv._rows(slice(0, 1))[0, 2:4].tolist(), [1.0, 2.0])

    def test_qat_spec_selects_the_15_numerics(self):
        _write_checkpoints(self.root)
        convert_checkpoint(self.root / "int4", self.root / "out")
        config = MuseGlimmerConfig.from_json(str(self.root / "out" / "params.json"))
        self.assertTrue(config.fp32_norm_gains)
        self.assertTrue(config.swiglu_fp32)
        self.assertEqual(config.kv_fq4_group_size, 32)
        self.assertEqual(config.max_seq_len, TEXT["max_position_embeddings"])

        model, _ = load_torchao_model(str(self.root / "out"), max_seq_len=16)
        self.assertIsInstance(
            model.layers[0].self_attn.qkv_proj.weight, Int4WeightInt8ActTensor
        )
        with torch.inference_mode():
            logits = model(torch.tensor([[3, 7, 11]]), torch.arange(3))
        self.assertTrue(torch.isfinite(logits).all())

    def test_optional_qat_layer_lists(self):
        """The K/V and sliding layer lists may be left out, as the release's
        earlier revision does."""
        _write_checkpoints(self.root)
        spec = {
            k: v for k, v in QAT_SPEC.items() if k != "sliding_window_layer_indices"
        }
        spec["kv_cache"] = {
            k: v for k, v in QAT_SPEC["kv_cache"].items() if k != "layer_indices"
        }
        (self.root / "int4" / "qat_quantization_spec.json").write_text(json.dumps(spec))
        convert_checkpoint(self.root / "int4", self.root / "out")
        config = MuseGlimmerConfig.from_json(str(self.root / "out" / "params.json"))
        self.assertEqual(config.kv_fq4_group_size, 32)

    def test_rejects_an_unsupported_qat_spec(self):
        """A spec that is not a 1.5 one, or declares another weight,
        activation or K/V recipe, is refused before anything is written."""
        kv = QAT_SPEC["kv_cache"]
        activations = QAT_SPEC["activations"]
        for spec in (
            None,
            [QAT_SPEC],
            "muse_glimmer_1_5_qat_spec_v1",
            QAT_SPEC | {"schema_version": "other"},
            {k: v for k, v in QAT_SPEC.items() if k != "activations"},
            QAT_SPEC | {"weights": QAT_SPEC["weights"] | {"group_size": 256}},
            QAT_SPEC | {"activations": activations | {"granularity": "per_tensor"}},
            QAT_SPEC | {"activations": activations | {"format": "bf16"}},
            QAT_SPEC | {"global_nope_layer_indices": [2]},
            QAT_SPEC | {"sliding_window_layer_indices": [0, 1, 2, 3]},
            QAT_SPEC | {"kv_cache": kv | {"layer_indices": [1, 3]}},
            QAT_SPEC | {"kv_cache": kv | {"format": "int4"}},
            QAT_SPEC | {"kv_cache": kv | {"group_size": 48}},
            QAT_SPEC | {"kv_cache": None},
            QAT_SPEC | {"kv_cache": NVFP4_KV},
            NVFP4_QAT_SPEC,
        ):
            with self.subTest(spec=spec), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _write_checkpoints(root)
                (root / "int4" / "qat_quantization_spec.json").write_text(
                    json.dumps(spec)
                )
                with self.assertRaisesRegex(ValueError, "QAT"):
                    convert_checkpoint(root / "int4", root / "out")
                self.assertEqual(
                    sorted(p.name for p in root.iterdir()), ["bf16", "int4"]
                )

    def test_refuses_nonfinite_scales_and_offsets(self):
        packed = _write_checkpoints(self.root)
        config = json.loads((self.root / "int4" / "config.json").read_text())
        for field in ("weight_scale", "weight_offset"):
            for value in (float("nan"), float("inf")):
                with self.subTest(field=field, value=value):
                    name = f"{PREFIX}layers.1.self_attn.o_proj.{field}"
                    bad = packed[name].clone()
                    bad[0, 0] = value
                    _save(self.root / "int4", packed | {name: bad}, config)
                    with self.assertRaisesRegex(ValueError, "Nonfinite"):
                        convert_checkpoint(self.root / "int4", self.root / "out")
                    self.assertFalse((self.root / "out").exists())

    def test_requires_the_qat_spec(self):
        _write_checkpoints(self.root, qat_spec=None)
        with self.assertRaisesRegex(ValueError, "qat_quantization_spec.json"):
            convert_checkpoint(self.root / "int4", self.root / "out")

    def test_rejects_unsupported_text_settings(self):
        _write_checkpoints(self.root)
        config = self.root / "int4" / "config.json"
        hf = json.loads(config.read_text())
        for change in (
            {"qk_scale_factor": 3.87},
            {"hidden_activation": "gelu"},
            {"attention_bias": True},
            {"tie_word_embeddings": True},
            {"rope_parameters": {"rope_theta": 500000.0, "rope_type": "llama3"}},
        ):
            with self.subTest(change=change):
                config.write_text(
                    json.dumps(hf | {"text_config": hf["text_config"] | change})
                )
                with self.assertRaisesRegex(ValueError, "1.5 text config"):
                    convert_checkpoint(self.root / "int4", self.root / "out")

    def test_reads_every_text_tensor(self):
        """Vision tensors are skipped; any other unread tensor is refused."""
        packed = _write_checkpoints(self.root)
        config = json.loads((self.root / "int4" / "config.json").read_text())
        vision = {
            "model.vision_tower.blocks.0.ln_1.weight": torch.ones(2),
            "model.vision_tower.blocks.0.attn.q_proj.weight_packed": torch.ones(2),
            "model.vision_tower.blocks.0.attn.q_proj.weight_scale": torch.ones(2),
            "model.vision_tower.blocks.0.attn.q_proj.weight_min": torch.ones(2),
            "model.vision_adapter.fc.weight": torch.ones(2),
            "model.vision_projection.weight": torch.ones(2),
        }
        _save(self.root / "int4", packed | vision, config)
        convert_checkpoint(self.root / "int4", self.root / "out")
        extra = {f"{PREFIX}layers.0.self_attn.q_norm.weight": torch.ones(2)}
        _save(self.root / "int4", packed | vision | extra, config)
        with self.assertRaisesRegex(ValueError, "q_norm"):
            convert_checkpoint(self.root / "int4", self.root / "out2")

    def test_refuses_an_unquantized_checkpoint(self):
        _write_checkpoints(self.root)
        with self.assertRaisesRegex(ValueError, "_quantize_ptq.py"):
            convert_checkpoint(self.root / "bf16", self.root / "out")
        self.assertFalse((self.root / "out").exists())

    def test_refuses_another_layout(self):
        _write_checkpoints(self.root)
        layout = self.root / "int4" / "packed_quant_config.json"
        for change in (
            {"packing_order": "high_nibble_even_col"},
            {"group_size": 64},
            {"code_range": [-8, 7]},
        ):
            with self.subTest(change=change):
                layout.write_text(json.dumps(LAYOUT | change))
                with self.assertRaisesRegex(ValueError, "packed_quant_config"):
                    convert_checkpoint(self.root / "int4", self.root / "out")
        layout.unlink()
        with self.assertRaisesRegex(ValueError, "packed_quant_config"):
            convert_checkpoint(self.root / "int4", self.root / "out")

    def test_refuses_misshapen_packed_fields(self):
        packed = _write_checkpoints(self.root)
        name = f"{PREFIX}layers.0.mlp.up_proj.weight_scale"
        for bad in (packed[name].float(), packed[name][:, :1].contiguous()):
            with self.subTest(dtype=bad.dtype, shape=tuple(bad.shape)):
                _save(
                    self.root / "int4",
                    packed | {name: bad},
                    {
                        "model_type": "muse_glimmer",
                        "text_config": TEXT,
                        "quantization_config": QUANT,
                    },
                )
                with self.assertRaisesRegex(ValueError, "mlp.up_proj"):
                    convert_checkpoint(self.root / "int4", self.root / "out")

    def test_cli_refuses_an_existing_output(self):
        _write_checkpoints(self.root)
        argv = [
            "convert_hf_checkpoint",
            "--checkpoint-dir",
            str(self.root / "int4"),
            "--output-dir",
            str(self.root / "out"),
        ]
        with mock.patch.object(sys, "argv", argv):
            _main()
            self.assertTrue((self.root / "out" / "model.pt").is_file())
            with self.assertRaises(FileExistsError):
                _main()


class ConvertHfNVFP4CheckpointTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def _rewrite(self, tensors, quant):
        _save(
            self.root / "nvfp4",
            tensors,
            {
                "model_type": "muse_glimmer",
                "text_config": TEXT,
                "quantization_config": quant,
            },
        )

    def test_matches_ptq_of_the_same_weights(self):
        """The ModelOpt package converts to what ``_quantize_ptq.py --scheme
        nvfp4`` writes from its BF16 weights with the same static input scales,
        apart from the sign of zero codes and the 1.5 numerics of the QAT spec;
        the global scales come from the BF16 amax, not ``weight_scale_2``. The
        fixture's block scales come from ``_pack_nvfp4`` as well, so the
        comparison with the official release is what checks ModelOpt's block
        scales against the PTQ's."""
        _write_nvfp4_checkpoints(self.root)
        convert_checkpoint(self.root / "nvfp4", self.root / "converted")
        quantize_checkpoint(
            self.root / "bf16",
            self.root / "ptq",
            scheme="nvfp4",
            input_scales=self.root / "scales.json",
        )
        converted = _load_state(self.root / "converted")
        ptq = _load_state(self.root / "ptq")
        self.assertEqual(sorted(converted), sorted(ptq))
        negative_zeros = 0
        for key, x in converted.items():
            y = ptq[key]
            self.assertIs(type(x), type(y), key)
            if not isinstance(x, ExportableNVFP4Tensor):
                self.assertEqual(x.dtype, torch.float32, key)
                self.assertTrue(torch.equal(x, y), key)
                continue
            self.assertEqual(
                (x.shape, x.block_size, x.orig_dtype),
                (y.shape, y.block_size, y.orig_dtype),
                key,
            )
            self.assertTrue(
                torch.equal(_unsigned_zero_codes(x), _unsigned_zero_codes(y)), key
            )
            self.assertEqual(_negative_zero_codes(x), 0, key)
            negative_zeros += _negative_zero_codes(y)
            self.assertTrue(torch.equal(x.scale, y.scale), key)
            self.assertEqual(x.per_tensor_scale.dtype, torch.float32, key)
            self.assertTrue(torch.equal(x.per_tensor_scale, y.per_tensor_scale), key)
            self.assertEqual(x.global_scale, y.global_scale, key)
            self.assertEqual(x.act_per_tensor_scale, y.act_per_tensor_scale, key)
            self.assertEqual(x.act_per_tensor_scale is None, ".mlp." not in key)
            self.assertTrue(torch.equal(x.dequantize(), y.dequantize()), key)
        self.assertGreater(negative_zeros, 0)
        params, ptq_params = (
            json.loads((self.root / name / "params.json").read_text())
            for name in ("converted", "ptq")
        )
        self.assertEqual(
            params, ptq_params | {"fp32_norm_gains": True, "swiglu_fp32": True}
        )
        self.assertFalse(params["fuse_qkv"] or params["fuse_gate_up"])
        self.assertEqual(params["kv_fq4_group_size"], 0)

        model, config = load_torchao_model(
            str(self.root / "converted"), max_seq_len=16, backend="cuda"
        )
        self.assertTrue(config.fp32_norm_gains and config.swiglu_fp32)
        self.assertTrue(config.fuse_qko and config.fuse_gate_up)
        gate_up = model.layers[0].mlp.gate_up_proj.weight
        self.assertIsInstance(gate_up, CudaNVFP4Tensor)
        self.assertEqual(
            gate_up.act_per_tensor_scale.item(),
            torch.tensor(INPUT_SCALES["fc1"][0]).item(),
        )

    def test_rotary_rows_and_nibble_order(self):
        """Native rows 2j and 2j + 1 of each head carry the codes and block
        scales of HF rows j and j + hd / 2 of that head, and byte 0x21 holds
        code 1 in its even column and code 2 in its odd column."""
        packed, quant = _write_nvfp4_checkpoints(self.root)
        half = HEAD_DIM // 2
        for proj, rows in (
            ("q_proj", HEADS * HEAD_DIM),
            ("k_proj", KV_HEADS * HEAD_DIM),
        ):
            name = f"{PREFIX}layers.0.self_attn.{proj}"
            labels = torch.arange(rows, dtype=torch.int32)
            packed[f"{name}.weight"][:, 0] = (labels % 256).to(torch.uint8)
            packed[f"{name}.weight_scale"][:, 1] = (
                (labels % 64 + 8).to(torch.uint8).view(torch.float8_e4m3fn)
            )
        name = f"{PREFIX}layers.0.self_attn.q_proj"
        packed[f"{name}.weight"][0, 1] = 0x21
        self._rewrite(packed, quant)
        convert_checkpoint(self.root / "nvfp4", self.root / "out")
        state = _load_state(self.root / "out")
        for proj, heads in (("q_proj", HEADS), ("k_proj", KV_HEADS)):
            w = state[f"layers.0.self_attn.{proj}.weight"]
            codes = w.qdata.view(torch.uint8)
            for h in range(heads):
                for j in range(half):
                    native, hf = h * HEAD_DIM + 2 * j, h * HEAD_DIM + j
                    for row, label in ((native, hf), (native + 1, hf + half)):
                        self.assertEqual(codes[row, 0].item(), label % 256)
                        self.assertEqual(w.scale[row, 1].item(), label % 64 + 8)
        q = state["layers.0.self_attn.q_proj.weight"]
        scale = q.scale[0, 0].view(torch.float8_e4m3fn).float()
        gs = torch.tensor(q.global_scale, dtype=torch.float32)
        want = (torch.tensor([0.5, 1.0]) * (scale / gs)).bfloat16()
        self.assertTrue(torch.equal(q.dequantize()[0, 2:4], want))

    @unittest.skipUnless(
        importlib.util.find_spec("triton"), "The CUDA NVFP4 epilogue needs Triton"
    )
    def test_15_numerics_keep_the_cuda_logits(self):
        """With the CUDA gate/up epilogue, run on CPU, the FP32 norm gains and
        FP32 SwiGLU of the QAT spec give the logits of the params
        ``_quantize_ptq.py --scheme nvfp4`` writes without them."""
        from executorch.examples.models.muse_glimmer.source_transformations.nvfp4 import (
            install_nvfp4_gate_up_epilogues,
        )

        _write_nvfp4_checkpoints(self.root)
        convert_checkpoint(self.root / "nvfp4", self.root / "spec")
        shutil.copytree(self.root / "spec", self.root / "ptq")
        params = self.root / "ptq" / "params.json"
        params.write_text(
            json.dumps(
                json.loads(params.read_text())
                | {"fp32_norm_gains": False, "swiglu_fp32": False}
            )
        )
        logits = []
        for name in ("spec", "ptq"):
            model, _ = load_torchao_model(
                str(self.root / name), max_seq_len=16, backend="cuda"
            )
            self.assertEqual(install_nvfp4_gate_up_epilogues(model), LAYERS)
            with torch.inference_mode():
                logits.append(model(torch.tensor([[3, 7, 11, 5]]), torch.arange(4)))
        self.assertTrue(torch.isfinite(logits[0]).all())
        self.assertTrue(torch.equal(*logits))

    def test_accepts_weight_scale_2_within_8_ulps(self):
        packed, quant = _write_nvfp4_checkpoints(self.root)
        names = [
            f"{PREFIX}layers.1.mlp.{n}_proj.weight_scale_2" for n in ("gate", "up")
        ]
        exact = packed[names[0]]
        for ulps, ok in ((8, True), (-8, True), (9, False), (-9, False)):
            with self.subTest(ulps=ulps), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "out"
                self._rewrite(
                    packed | {name: _step_ulps(exact, ulps) for name in names}, quant
                )
                if not ok:
                    with self.assertRaisesRegex(ValueError, "not a BF16 amax / 2688"):
                        convert_checkpoint(self.root / "nvfp4", out)
                    continue
                convert_checkpoint(self.root / "nvfp4", out)
                state = _load_state(out)
                for proj in ("gate", "up"):
                    w = state[f"layers.1.mlp.{proj}_proj.weight"]
                    self.assertTrue(torch.equal(w.per_tensor_scale, exact))

    def test_rejects_an_unsupported_qat_spec(self):
        """A spec that is not a 1.5 NVFP4 one, or declares another weight,
        activation or K/V recipe, is refused before anything is written."""
        weights = NVFP4_QAT_SPEC["weights"]
        activations = NVFP4_QAT_SPEC["activations"]
        mlp = activations["mlp"]
        for spec in (
            None,
            [NVFP4_QAT_SPEC],
            NVFP4_QAT_SPEC | {"schema_version": "other"},
            QAT_SPEC,
            {k: v for k, v in NVFP4_QAT_SPEC.items() if k != "weights"},
            NVFP4_QAT_SPEC | {"weights": weights | {"format": "mxfp4"}},
            NVFP4_QAT_SPEC | {"weights": weights | {"bits": 8}},
            NVFP4_QAT_SPEC | {"weights": weights | {"block_size": 32}},
            NVFP4_QAT_SPEC | {"weights": weights | {"block_scale_format": "ue8m0"}},
            {k: v for k, v in NVFP4_QAT_SPEC.items() if k != "activations"},
            NVFP4_QAT_SPEC | {"activations": activations | {"mlp": "bfloat16"}},
            NVFP4_QAT_SPEC
            | {"activations": activations | {"mlp": mlp | {"format": "int8"}}},
            NVFP4_QAT_SPEC
            | {"activations": activations | {"attention_and_lm_head": "mxfp8"}},
            NVFP4_QAT_SPEC | {"global_nope_layer_indices": [2]},
            NVFP4_QAT_SPEC | {"sliding_window_layer_indices": [0, 1, 2, 3]},
            NVFP4_QAT_SPEC | {"kv_cache": NVFP4_KV | {"layer_indices": [1, 3]}},
            NVFP4_QAT_SPEC | {"kv_cache": NVFP4_KV | {"format": "fractional_q4"}},
            NVFP4_QAT_SPEC | {"kv_cache": QAT_SPEC["kv_cache"]},
            NVFP4_QAT_SPEC | {"kv_cache": None},
            NVFP4_QAT_SPEC | {"kv_cache": NVFP4_KV | {"block_size": 32}},
            NVFP4_QAT_SPEC | {"kv_cache": NVFP4_KV | {"bits": 8}},
            NVFP4_QAT_SPEC | {"kv_cache": NVFP4_KV | {"block_scale_format": "ue8m0"}},
            NVFP4_QAT_SPEC | {"kv_cache": NVFP4_KV | {"global_scale": "dynamic"}},
            NVFP4_QAT_SPEC | {"kv_cache": NVFP4_KV | {"global_scale": "unity"}},
        ):
            with self.subTest(spec=spec), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _write_nvfp4_checkpoints(root)
                (root / "nvfp4" / "qat_quantization_spec.json").write_text(
                    json.dumps(spec)
                )
                with self.assertRaisesRegex(ValueError, "QAT"):
                    convert_checkpoint(root / "nvfp4", root / "out")
                self.assertFalse((root / "out").exists())

    def test_refuses_inconsistent_scales(self):
        packed, quant = _write_nvfp4_checkpoints(self.root)
        k = f"{PREFIX}layers.1.self_attn.k_proj.weight_scale_2"
        up = f"{PREFIX}layers.1.mlp.up_proj.input_scale"
        mlp = [f"{PREFIX}layers.1.mlp.{n}_proj.weight_scale_2" for n in ("gate", "up")]
        scalar = "Expected a positive finite FP32 scalar"
        for change, error in (
            (
                {k: _step_ulps(packed[k], 1)},
                r"Unequal weight_scale_2 in .*: \[.*, .*\]",
            ),
            ({up: packed[up] * 2}, r"Unequal input_scale in .*: \[.*, .*\]"),
            ({name: packed[name] * 1.001 for name in mlp}, "not a BF16 amax / 2688"),
            ({name: torch.tensor(1e-16) for name in mlp}, "below 1e-12 / 2688"),
            ({name: torch.tensor(1e-40) for name in mlp}, "below 1e-12 / 2688"),
            ({mlp[0]: -packed[mlp[0]]}, f"{scalar} weight_scale_2"),
            ({up: torch.tensor(float("nan"))}, f"{scalar} input_scale"),
        ):
            with self.subTest(error=error):
                self._rewrite(packed | change, quant)
                with self.assertRaisesRegex(ValueError, error):
                    convert_checkpoint(self.root / "nvfp4", self.root / "out")
        self.assertFalse((self.root / "out").exists())

    def test_refuses_misshapen_fields(self):
        packed, quant = _write_nvfp4_checkpoints(self.root)
        q = f"{PREFIX}layers.0.self_attn.q_proj"
        fields = "Expected uint8 codes and E4M3 block scales"
        scalar = "Expected a positive finite FP32 scalar weight_scale_2"
        for name, bad, error in (
            ("weight", packed[f"{q}.weight"][:, :-4].contiguous(), fields),
            ("weight", packed[f"{q}.weight"].view(torch.int8), fields),
            ("weight_scale", packed[f"{q}.weight_scale"][:, :1].contiguous(), fields),
            ("weight_scale", packed[f"{q}.weight_scale"].view(torch.uint8), fields),
            ("weight_scale_2", packed[f"{q}.weight_scale_2"].reshape(1, 1), scalar),
            ("weight_scale_2", packed[f"{q}.weight_scale_2"].double(), scalar),
        ):
            with self.subTest(name=name, dtype=bad.dtype, shape=tuple(bad.shape)):
                self._rewrite(packed | {f"{q}.{name}": bad}, quant)
                with self.assertRaisesRegex(ValueError, f"{error}.*q_proj"):
                    convert_checkpoint(self.root / "nvfp4", self.root / "out")
        self.assertFalse((self.root / "out").exists())

    def test_refuses_another_layout(self):
        packed, quant = _write_nvfp4_checkpoints(self.root)
        q = f"{PREFIX}layers.0.self_attn.q_proj"
        up = f"{PREFIX}layers.0.mlp.up_proj"
        layers = quant["quantized_layers"]
        missing = {k: v for k, v in packed.items() if k != f"{up}.input_scale"}
        stray = packed | {f"{q}.input_scale": torch.tensor(0.5)}
        w4a16 = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
        nvfp4 = {"quant_algo": "NVFP4", "group_size": 16}
        negative_scale, nan_scale = (
            packed
            | {
                f"{q}.weight_scale": packed[f"{q}.weight_scale"]
                .view(torch.uint8)
                .index_fill(1, torch.tensor([0]), byte)
                .view(torch.float8_e4m3fn)
            }
            for byte in (0xB8, 0x7F)
        )
        block_scales = "Negative or NaN block scales for layers.0.self_attn.q_proj"
        for tensors, change, error in (
            (missing, {}, f"Missing tensor: {up}.input_scale"),
            (stray, {}, f"Unexpected text tensors.*{q}.input_scale"),
            (packed, {"quant_algo": "NVFP4"}, "quant_algo 'NVFP4'"),
            (packed, {"quantized_layers": layers | {q: nvfp4}}, "Expected W4A16_NVFP4"),
            (packed, {"quantized_layers": layers | {up: w4a16}}, "Expected NVFP4"),
            (
                packed,
                {"quantized_layers": layers | {up: nvfp4 | {"group_size": 32}}},
                "Expected NVFP4",
            ),
            (packed, {"quant_method": "nvfp4"}, "Unsupported quantized checkpoint"),
            (negative_scale, {}, block_scales),
            (nan_scale, {}, block_scales),
        ):
            with self.subTest(error=error):
                self._rewrite(tensors, quant | change)
                with self.assertRaisesRegex(ValueError, error):
                    convert_checkpoint(self.root / "nvfp4", self.root / "out")
        self.assertFalse((self.root / "out").exists())


if __name__ == "__main__":
    unittest.main()
