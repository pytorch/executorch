# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import functools
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from executorch.backends.cuda.nvfp4_tensor import CudaNVFP4Tensor
from executorch.examples.models.muse_glimmer._quantize_ptq import (
    _nvfp4_global_scale,
    _pack_nvfp4,
    quantize_checkpoint,
)
from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import (
    load_torchao_model,
)
from executorch.examples.models.muse_glimmer.model.model import (
    materialize_runtime_buffers,
    MuseGlimmerConfig,
    MuseGlimmerModel,
)
from executorch.examples.models.muse_glimmer.model.torchao_8da4w_reference import (
    Int4WeightInt8ActTensor,
)
from executorch.extension.llm.export.nvfp4 import ExportableNVFP4Tensor
from safetensors.torch import save_file
from torchao.prototype.mx_formats.kernels import f4_unpacked_to_f32, unpack_uint4

D, F, HEADS, KV_HEADS, HEAD_DIM, VOCAB, LAYERS = 64, 128, 2, 1, 32, 48, 4
Q = HEADS * HEAD_DIM
PREFIX = "model.language_model."
FUSED = {"self_attn": ("q", "k", "v", "og"), "mlp": ("gate", "up")}
HF_NAMES = {"og": "self_attn.gate_proj", "gate": "mlp.gate_proj", "up": "mlp.up_proj"}


def _reference_nvfp4(x):
    """Per-tensor NVFP4 fake quantization with CUDA arithmetic: the quantize-
    dequantized BF16 tensor, its E2M1 values and E4M3 block scales."""
    rows = x.to(torch.bfloat16).float().reshape(-1, x.shape[-1])
    gs = torch.reciprocal(rows.abs().amax().clamp(min=1e-12)) * 2688.0
    blocks = rows.reshape(rows.shape[0], -1, 16)
    block_max = blocks.abs().amax(dim=-1, keepdim=True)
    # On CUDA, dividing by 6 multiplies by FP32(1/6).
    sixth = torch.tensor(1 / 6, dtype=torch.float32)
    scale = (block_max * sixth * gs).clamp(0, 448.0).to(torch.float8_e4m3fn)
    nonzero = scale.float() > 0
    val = blocks * (gs / torch.where(nonzero, scale.float(), 1.0))
    a = val.abs()
    q = torch.where(
        a <= 0.25,
        0.0,
        torch.where(
            a < 0.75,
            0.5,
            torch.where(
                a <= 1.25,
                1.0,
                torch.where(
                    a < 1.75,
                    1.5,
                    torch.where(
                        a <= 2.5,
                        2.0,
                        torch.where(a < 3.5, 3.0, torch.where(a <= 5.0, 4.0, 6.0)),
                    ),
                ),
            ),
        ),
    )  # noqa: B950
    q = torch.copysign(torch.where(nonzero, q, 0.0), val)
    out = (q * (scale.float() / gs)).reshape_as(x).to(torch.bfloat16)
    return out, q.reshape_as(x), scale.squeeze(-1)


def _reference_qdq(x):
    return _reference_nvfp4(x)[0]


def _interleave(w):
    return w.unflatten(0, (-1, 2, HEAD_DIM // 2)).transpose(1, 2).reshape_as(w)


def _shapes(kv_heads=KV_HEADS):
    kv = kv_heads * HEAD_DIM
    shapes = {
        "embed_tokens.weight": (VOCAB, D),
        "norm.weight": (D,),
    }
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
            ("self_attn.q_proj", (Q, D)),
            ("self_attn.k_proj", (kv, D)),
            ("self_attn.v_proj", (kv, D)),
            ("self_attn.gate_proj", (Q, D)),
            ("self_attn.o_proj", (D, Q)),
            ("mlp.gate_proj", (F, D)),
            ("mlp.up_proj", (F, D)),
            ("mlp.down_proj", (D, F)),
        ):
            shapes[f"{p}{name}.weight"] = shape
    return {PREFIX + k: v for k, v in shapes.items()} | {"lm_head.weight": (VOCAB, D)}


def _hf_name(layer, module, name):
    return (
        f"{PREFIX}layers.{layer}.{HF_NAMES.get(name, f'{module}.{name}_proj')}.weight"
    )


def _groups():
    """HF names of every set of tensors that shares one NVFP4 global scale."""
    groups = [[f"{PREFIX}embed_tokens.weight"], ["lm_head.weight"]]
    for i in range(LAYERS):
        for module, names in FUSED.items():
            groups.append([_hf_name(i, module, n) for n in names])
        groups.append([f"{PREFIX}layers.{i}.self_attn.o_proj.weight"])
        groups.append([f"{PREFIX}layers.{i}.mlp.down_proj.weight"])
    return groups


def _write_checkpoint(directory, snap, kv_heads=KV_HEADS):
    g = torch.Generator().manual_seed(0)
    weights = {}
    for name, shape in _shapes(kv_heads).items():
        scale = 0.1 if len(shape) == 1 else 0.05
        weights[name] = (torch.randn(shape, generator=g) * scale).bfloat16()
    if snap:
        # Pre-snapped like an NVFP4 QAT export: each fused group quantized as one tensor.
        for group in _groups():
            fused = torch.cat([weights[n] for n in group])
            fused[0, :16] = 0
            fused[1, :3] = -0.0
            fused = _reference_qdq(fused)
            for name, part in zip(
                group, fused.split([weights[n].shape[0] for n in group])
            ):
                weights[name] = part.clone()
    names = sorted(weights)
    shards = {"model-00001-of-00002.safetensors": names[::2]}
    shards["model-00002-of-00002.safetensors"] = names[1::2]
    weight_map = {}
    for file, keys in shards.items():
        save_file({k: weights[k] for k in keys}, str(directory / file))
        weight_map.update(dict.fromkeys(keys, file))
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    text = {
        "hidden_size": D,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": kv_heads,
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
    }
    (directory / "config.json").write_text(
        json.dumps({"model_type": "muse_glimmer", "text_config": text})
    )
    return weights


def _input_scales():
    return {
        "fc1": [0.01 * (i + 1) for i in range(LAYERS)],
        "fc2": [0.1 * (i + 1) for i in range(LAYERS)],
    }


def _bits(x):
    return x.contiguous().view(torch.int16)


def _nvfp4_checkpoint(root, kv_heads=KV_HEADS):
    """An NVFP4 PTQ directory with static FFN activation scales under ``root``
    (created). Two KV heads of head_dim 32 fit the NVFP4 KV cache's 4-byte
    columns; the default one does not."""
    (root / "hf").mkdir(parents=True)
    _write_checkpoint(root / "hf", snap=True, kv_heads=kv_heads)
    scales = root / "scales.json"
    scales.write_text(json.dumps(_input_scales()))
    quantize_checkpoint(
        root / "hf", root / "nvfp4", scheme="nvfp4", input_scales=scales
    )
    return root / "nvfp4"


def _tiny_mmproj_config():
    from executorch.examples.models.muse_glimmer.vision.precompute import (
        MuseGlimmerVisionConfig,
    )

    return MuseGlimmerVisionConfig(
        latent_dim=64,
        n_heads=2,
        n_layers=2,
        mlp_hidden=128,
        adapter_dim=64,
        encoder_output_dim=256,
        hidden_size=D,
    )


def _stub_vision_model():
    vision = torch.nn.Identity()
    vision.config = _tiny_mmproj_config()
    return vision


@contextlib.contextmanager
def _tiny_mmproj(root):
    """A small mmproj GGUF quantized like the release one (Q8_0 attention and
    projection, Q4_1 FFN and adapter) whose projection matches the synthetic
    decoder, loaded with its own vision config whatever the exporter asks
    for."""
    import gguf
    from executorch.examples.models.muse_glimmer.loaders import checkpoint_loader

    T = gguf.GGMLQuantizationType
    config = _tiny_mmproj_config()
    gen = torch.Generator().manual_seed(0)
    path = str(root / "mmproj.gguf")
    writer = gguf.GGUFWriter(path, "clip")

    def add(name, *shape, dtype=T.F32):
        t = torch.randn(*shape, generator=gen) * 0.05
        if dtype == T.F32:
            writer.add_tensor(name, t.numpy())
        elif dtype == T.BF16:
            data = t.to(torch.bfloat16).view(torch.uint8).numpy()
            writer.add_tensor(name, data, raw_dtype=T.BF16)
        else:
            writer.add_tensor(
                name, gguf.quants.quantize(t.numpy(), dtype), raw_dtype=dtype
            )

    d, h = config.latent_dim, config.mlp_hidden
    add("v.patch_embd.weight", d, config.patch_dim)
    add("v.position_embd.weight", 1024, d)
    for ln in (
        "v.pre_ln",
        "v.post_ln",
        *(f"v.blk.{i}.ln{j}" for i in range(config.n_layers) for j in (1, 2)),
    ):
        add(f"{ln}.weight", d)
        add(f"{ln}.bias", d)
    for i in range(config.n_layers):
        for leaf, n, k, dtype in (
            ("attn_q", d, d, T.Q8_0),
            ("attn_k", d, d, T.Q8_0),
            ("attn_v", d, d, T.Q8_0),
            ("attn_out", d, d, T.Q8_0),
            ("ffn_up", h, d, T.Q4_1),
            ("ffn_down", d, h, T.Q4_1),
        ):
            add(f"v.blk.{i}.{leaf}.weight", n, k, dtype=dtype)
            add(f"v.blk.{i}.{leaf}.bias", n)
    add(
        "mm.adapter_fc.weight",
        config.adapter_dim,
        config.encoder_output_dim,
        dtype=T.Q4_1,
    )
    add("mm.adapter_proj.weight", config.adapter_dim, config.adapter_dim, dtype=T.BF16)
    add("mm.vision_proj.weight", D, config.adapter_dim, dtype=T.Q8_0)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    original = checkpoint_loader.load_mmproj_vision_model

    def load(path, *args, **kwargs):
        return original(path, *args, **{**kwargs, "config": config})

    with mock.patch.object(
        checkpoint_loader, "load_mmproj_vision_model", side_effect=load
    ):
        yield path


@contextlib.contextmanager
def _kept_programs():
    """The programs ``export_cuda_batching`` returns while the context is open."""
    from executorch.examples.models.muse_glimmer.export import export_solo

    kept = []
    export = export_solo.export_cuda_batching

    def run(*args, **kwargs):
        kept.append(export(*args, **kwargs))
        return kept[-1]

    with mock.patch.object(export_solo, "export_cuda_batching", side_effect=run):
        yield kept


def _assert_vision_program(test, program, methods, kv_cache_dtype):
    """``program`` has ``methods`` and the vision ones, says it has a vision
    encoder, and its ``forward_from_embeddings`` stores ``kv_cache_dtype`` on
    the synthetic decoder's full-attention layer."""
    from executorch.backends.cuda.passes.lower_offgraph_kv import (
        OFFGRAPH_KV_COMPILE_SPEC,
        offgraph_kv_layer_dtypes,
        parse_offgraph_kv_manifest,
    )
    from executorch.exir.lowered_backend_module import get_lowered_submodules

    plans = {plan.name: plan for plan in program.executorch_program.execution_plan}
    vision = {"vision_encoder", "embed_text", "forward_from_embeddings"}
    test.assertLessEqual(vision | set(methods), set(plans))
    flag = plans["has_vision_encoder"]
    test.assertTrue(flag.values[flag.outputs[0]].val.bool_val)
    graph = program.exported_program("forward_from_embeddings").graph_module
    lowered = get_lowered_submodules(graph)
    test.assertEqual(len(lowered), 1)
    specs = {spec.key: spec.value for spec in lowered[0][1].compile_specs}
    manifest = parse_offgraph_kv_manifest(specs[OFFGRAPH_KV_COMPILE_SPEC])
    test.assertEqual(manifest["layout"], "batched-sequence")
    test.assertEqual(
        offgraph_kv_layer_dtypes(manifest),
        ["bf16"] * (LAYERS - 1) + [kv_cache_dtype],
    )


class QuantizePtqNVFP4Test(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.src = self.root / "hf"
        self.src.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def _convert(self, snap=True, **kwargs):
        weights = _write_checkpoint(self.src, snap)
        out = self.root / "out"
        quantize_checkpoint(self.src, out, scheme="nvfp4", **kwargs)
        with torch.serialization.safe_globals([ExportableNVFP4Tensor]):
            state = torch.load(out / "model.pt", weights_only=True)
        params = json.loads((out / "params.json").read_text())
        return weights, state, params, out

    def _native(self, weights, layer, module, name):
        w = weights[_hf_name(layer, module, name)]
        return _interleave(w) if name in ("q", "k") else w

    def test_presnapped_checkpoint_decodes_bit_exactly(self):
        weights, state, _, _ = self._convert(snap=True)
        quantized = [v for v in state.values() if isinstance(v, ExportableNVFP4Tensor)]
        self.assertEqual(len(quantized), 2 + 8 * LAYERS)
        expected = {
            "embed_tokens.weight": weights[f"{PREFIX}embed_tokens.weight"],
            "lm_head.weight": weights["lm_head.weight"],
        }
        for i in range(LAYERS):
            for module, names in FUSED.items():
                for name in names:
                    expected[f"layers.{i}.{module}.{name}_proj.weight"] = self._native(
                        weights, i, module, name
                    )
            for module, name in (("self_attn", "o"), ("mlp", "down")):
                expected[f"layers.{i}.{module}.{name}_proj.weight"] = weights[
                    _hf_name(i, module, name)
                ]
        global_scales = {}
        for group in _groups():
            amax = torch.cat([weights[n] for n in group]).float().abs().max()
            for name in group:
                key = name.removeprefix(PREFIX)
                key = key.replace("self_attn.gate_proj", "self_attn.og_proj")
                global_scales[key] = _nvfp4_global_scale(amax)
        negative_zeros = 0
        for key, want in expected.items():
            w = state[key]
            self.assertEqual(w.qdata.dtype, torch.uint32)
            self.assertEqual(w.scale.dtype, torch.uint8)
            self.assertEqual(w.per_tensor_scale.dtype, torch.float32)
            values = f4_unpacked_to_f32(unpack_uint4(w.qdata.view(torch.uint8)))
            scale = w.scale.view(torch.float8_e4m3fn).float().repeat_interleave(16, 1)
            self.assertEqual(w.global_scale, global_scales[key].item(), key)
            gs = torch.tensor(w.global_scale, dtype=torch.float32)
            decoded = (values * (scale / gs)).bfloat16()
            self.assertTrue(torch.equal(_bits(decoded), _bits(want)), key)
            self.assertTrue(torch.equal(_bits(w.dequantize()), _bits(want)), key)
            cuda = CudaNVFP4Tensor.from_exportable(w)
            self.assertTrue(torch.equal(_bits(cuda.dequantize()), _bits(want)), key)
            negative_zeros += int((_bits(want) == -32768).sum())
        self.assertGreater(negative_zeros, 0)

    def test_matches_reference_on_unsnapped_weights(self):
        weights, state, _, _ = self._convert(snap=False)
        for group in _groups():
            fused = torch.cat([weights[n] for n in group])
            _, q, scale = _reference_nvfp4(fused)
            rows = [weights[n].shape[0] for n in group]
            amax = fused.float().abs().max()
            for name, part_q, part_scale in zip(
                group, q.split(rows), scale.split(rows)
            ):
                key = name.removeprefix(PREFIX)
                key = key.replace("self_attn.gate_proj", "self_attn.og_proj")
                if key.endswith(("q_proj.weight", "k_proj.weight")):
                    part_q, part_scale = _interleave(part_q), _interleave(part_scale)
                w = state[key]
                values = f4_unpacked_to_f32(unpack_uint4(w.qdata.view(torch.uint8)))
                self.assertTrue(torch.equal(values, part_q), key)
                self.assertTrue(torch.equal(values.signbit(), part_q.signbit()), key)
                self.assertTrue(torch.equal(w.scale, part_scale.view(torch.uint8)), key)
                self.assertEqual(w.per_tensor_scale.item(), (amax / 2688.0).item())

    def test_block_scale_order(self):
        # BF16 block maxima whose E4M3 scale differs from those of the other
        # operation orders: the scale divides by 6 on CUDA, then multiplies by gs.
        sixth = torch.tensor(1 / 6, dtype=torch.float32)

        def e4m3(v):
            return v.clamp(0, 448).to(torch.float8_e4m3fn).view(torch.uint8)

        grid = torch.arange(1, 0x7F80, dtype=torch.int16).view(torch.bfloat16).float()
        for other in (lambda m, gs: m * gs * sixth, lambda m, gs: m / 6 * gs):
            for amax in grid[(grid > 1) & (grid < 64)]:
                gs = _nvfp4_global_scale(amax)
                maxima = grid[(grid <= amax) & (grid > amax * 2**-12)]
                want = e4m3(maxima * sixth * gs)
                differ = want != e4m3(other(maxima, gs))
                if differ.any():
                    break
            self.assertTrue(differ.any())
            weight = torch.zeros(int(differ.sum()) + 1, 16, dtype=torch.bfloat16)
            weight[0, 0] = amax
            weight[1:, 0] = -maxima[differ]
            _, scales = _pack_nvfp4(weight, gs)
            self.assertTrue(torch.equal(scales[1:, 0], want[differ]))

    def test_rounding_ties_and_zero_blocks(self):
        # gs = 1 and a block maximum of 6 give a block scale of exactly 1.
        ties = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0]
        weight = torch.zeros(3, 16, dtype=torch.bfloat16)
        weight[0, 0] = 2688
        weight[1] = torch.tensor(ties + [-t for t in ties])
        weight[2] = -(2**-40)
        gs = _nvfp4_global_scale(weight.float().abs().max())
        self.assertEqual(gs.item(), 1.0)
        codes, scales = _pack_nvfp4(weight, gs)
        self.assertEqual(scales[1].view(torch.float8_e4m3fn).float().tolist(), [1.0])
        magnitudes = [0, 2, 2, 4, 4, 6, 6, 7]
        want = magnitudes + [m | 8 for m in magnitudes]
        self.assertEqual(unpack_uint4(codes[1:2]).flatten().tolist(), want)
        # A block whose scale underflows to 0 holds zeros with the input signs.
        self.assertEqual(scales[2].tolist(), [0])
        self.assertEqual(codes[2].tolist(), [0x88] * 8)

    def test_zero_scale_blocks_keep_signed_zeros(self):
        weight = torch.zeros(3, 16, dtype=torch.bfloat16)
        weight[0, 0] = 1.0
        weight[1] = -0.0
        weight[2, 1::2] = -0.0
        amax = weight.float().abs().max()
        gs = _nvfp4_global_scale(amax)
        codes, scales = _pack_nvfp4(weight, gs)
        self.assertEqual(scales[1:].flatten().tolist(), [0, 0])
        w = ExportableNVFP4Tensor(
            codes.view(torch.uint32),
            scales,
            amax / 2688.0,
            block_size=16,
            orig_dtype=torch.bfloat16,
            global_scale=gs.item(),
        )
        self.assertTrue(torch.equal(_bits(w.dequantize()), _bits(weight)))
        cuda = CudaNVFP4Tensor.from_exportable(w)
        self.assertTrue(torch.equal(_bits(cuda.dequantize()), _bits(weight)))

    def test_fused_groups_share_one_global_scale(self):
        _, state, _, _ = self._convert(snap=False)
        for i in range(LAYERS):
            for module, names in FUSED.items():
                parts = [state[f"layers.{i}.{module}.{n}_proj.weight"] for n in names]
                scales = {(w.per_tensor_scale.item(), w.global_scale) for w in parts}
                self.assertEqual(len(scales), 1)
            self.assertNotEqual(
                state[f"layers.{i}.self_attn.q_proj.weight"].per_tensor_scale.item(),
                state[f"layers.{i}.self_attn.o_proj.weight"].per_tensor_scale.item(),
            )

    def test_params_and_strict_load(self):
        weights, state, params, out = self._convert()
        self.assertFalse(params["fuse_qkv"])
        self.assertFalse(params["fuse_gate_up"])
        self.assertEqual(params["n_layers"], LAYERS)
        self.assertEqual(params["global_attn_cfg"], "[16,16,16,0]")
        config = MuseGlimmerConfig.from_json(str(out / "params.json"))
        config.max_seq_len = 16
        with torch.device("meta"):
            model = MuseGlimmerModel(config)
        model.load_state_dict(state, strict=True, assign=True)
        materialize_runtime_buffers(model, torch.bfloat16)
        dense = {
            k: v.dequantize() if isinstance(v, ExportableNVFP4Tensor) else v
            for k, v in state.items()
        }
        with torch.device("meta"):
            reference = MuseGlimmerModel(config)
        reference.load_state_dict(dense, strict=True, assign=True)
        materialize_runtime_buffers(reference, torch.bfloat16)
        tokens, pos = torch.tensor([[3, 7, 11, 5]]), torch.arange(4)
        with torch.inference_mode():
            logits = model.eval()(tokens, pos)
            self.assertTrue(torch.isfinite(logits).all())
            self.assertTrue(torch.equal(logits, reference.eval()(tokens, pos)))

    def test_static_activation_scales(self):
        scales = _input_scales()
        for layout in (scales, {"modelopt_input_scale_2x": scales, "amax": {}}):
            path = self.root / "scales.json"
            path.write_text(json.dumps(layout))
            _, state, _, out = self._convert(input_scales=path)
            for key, w in state.items():
                if not isinstance(w, ExportableNVFP4Tensor):
                    continue
                parts = key.split(".")
                if len(parts) == 5 and parts[2] == "mlp":
                    name = "fc2" if parts[3] == "down_proj" else "fc1"
                    want = torch.tensor(scales[name][int(parts[1])]).item()
                    self.assertEqual(w.act_per_tensor_scale, want, key)
                else:
                    self.assertIsNone(w.act_per_tensor_scale, key)
            (out / "model.pt").unlink()
            (out / "params.json").unlink()
            out.rmdir()

    def test_dynamic_activations_without_scales(self):
        _, state, _, _ = self._convert()
        for w in state.values():
            if isinstance(w, ExportableNVFP4Tensor):
                self.assertIsNone(w.act_per_tensor_scale)

    def test_rejects_bad_input_scales(self):
        _write_checkpoint(self.src, snap=True)
        path = self.root / "scales.json"
        bad = (
            {"fc1": [0.1] * LAYERS},
            {"fc1": [0.1] * (LAYERS - 1), "fc2": [0.1] * LAYERS},
            {"fc1": [0.1] * LAYERS, "fc2": [0.0] * LAYERS},
            {"fc1": [True] * LAYERS, "fc2": [0.1] * LAYERS},
            {"fc1": [float("inf")] * LAYERS, "fc2": [0.1] * LAYERS},
        )
        for scales in bad:
            path.write_text(json.dumps(scales))
            with self.assertRaisesRegex(ValueError, "input scales"):
                quantize_checkpoint(
                    self.src, self.root / "out", scheme="nvfp4", input_scales=path
                )
        with self.assertRaisesRegex(ValueError, "nvfp4"):
            quantize_checkpoint(self.src, self.root / "out", input_scales=path)
        self.assertFalse((self.root / "out").exists())

    def test_cuda_loader_fuses_with_one_global_scale(self):
        path = self.root / "scales.json"
        path.write_text(json.dumps(_input_scales()))
        _, state, _, out = self._convert(input_scales=path)
        with self.assertRaisesRegex(ValueError, "CUDA"):
            load_torchao_model(str(out), max_seq_len=16)
        model, config = load_torchao_model(str(out), max_seq_len=16, backend="cuda")
        self.assertTrue(config.fuse_qko and config.fuse_gate_up)
        for i, layer in enumerate(model.layers):
            attn, mlp = layer.self_attn, layer.mlp
            prefix = f"layers.{i}."
            q = state[f"{prefix}self_attn.q_proj.weight"]
            for linear in (attn.qko_proj, attn.v_proj):
                self.assertIsInstance(linear.weight, CudaNVFP4Tensor)
                self.assertEqual(linear.weight.per_tensor_scale.numel(), 1)
                self.assertEqual(
                    linear.weight.per_tensor_scale.item(), q.per_tensor_scale.item()
                )
                self.assertEqual(linear.weight.global_scale.numel(), 1)
                self.assertEqual(linear.weight.global_scale.item(), q.global_scale)
                self.assertIsNone(linear.weight.act_per_tensor_scale)
            want = torch.cat(
                [
                    state[f"{prefix}self_attn.{n}_proj.weight"].dequantize()
                    for n in ("q", "k", "og")
                ]
            )
            self.assertTrue(
                torch.equal(_bits(attn.qko_proj.weight.dequantize()), _bits(want))
            )
            gate_up = mlp.gate_up_proj.weight
            self.assertIsInstance(gate_up, CudaNVFP4Tensor)
            self.assertEqual(gate_up.per_tensor_scale.numel(), 1)
            fc1, fc2 = _input_scales()["fc1"][i], _input_scales()["fc2"][i]
            self.assertEqual(
                gate_up.act_per_tensor_scale.item(), torch.tensor(fc1).item()
            )
            down = mlp.down_proj.weight
            self.assertEqual(down.act_per_tensor_scale.item(), torch.tensor(fc2).item())
        self.assertIsInstance(model.lm_head.weight, CudaNVFP4Tensor)
        self.assertIsInstance(model.embed_tokens.weight, CudaNVFP4Tensor)


class ExportSoloTorchaoNVFP4Test(unittest.TestCase):
    """``export_solo.py --torchao`` with an NVFP4 model.pt, up to the export."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.ckpt = _nvfp4_checkpoint(root)
        self.output_dir = root / "pte"

    def tearDown(self):
        self.tmp.cleanup()

    def _main(self, *args, offgraph=True, ckpt=None):
        from executorch.examples.models.muse_glimmer.export import export_solo

        captured = {}

        def export(path):
            def run(model, config, output_dir, **kwargs):
                captured.update(model=model, config=config, path=path, **kwargs)

            return run

        argv = ["export_solo.py", "--torchao", str(ckpt or self.ckpt), *args]
        argv += ["--use-offgraph-kv-cache"] if offgraph else ["--max-seq-len", "64"]
        argv += ["--output-dir", str(self.output_dir)]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(
            export_solo, "export_cuda_batching", export("offgraph")
        ), mock.patch.object(
            export_solo, "_export_cuda", export("ingraph")
        ), mock.patch.object(
            torch.cuda, "is_available", return_value=True
        ):
            export_solo.main()
        self.captured = captured
        return captured["model"], captured["config"]

    def _act_dtypes(self, model):
        layer = model.layers[0]
        return {
            "qko": layer.self_attn.qko_proj.weight.act_dtype,
            "v": layer.self_attn.v_proj.weight.act_dtype,
            "o": layer.self_attn.o_proj.weight.act_dtype,
            "gate_up": layer.mlp.gate_up_proj.weight.act_dtype,
            "down": layer.mlp.down_proj.weight.act_dtype,
            "lm_head": model.lm_head.weight.act_dtype,
        }

    def test_cuda_loads_and_marks_nvfp4_weights(self):
        model, config = self._main("--backend", "cuda")
        self.assertEqual(config.n_layers, LAYERS)
        bf16 = ("qko", "v", "o", "lm_head")
        self.assertEqual(
            self._act_dtypes(model),
            {k: "bf16" if k in bf16 else "nvfp4" for k in self._act_dtypes(model)},
        )
        for i, layer in enumerate(model.layers):
            gate_up, down = layer.mlp.gate_up_proj.weight, layer.mlp.down_proj.weight
            fc1, fc2 = _input_scales()["fc1"][i], _input_scales()["fc2"][i]
            self.assertEqual(
                gate_up.act_per_tensor_scale.item(), torch.tensor(fc1).item()
            )
            self.assertEqual(down.act_per_tensor_scale.item(), torch.tensor(fc2).item())
            self.assertEqual(gate_up.global_scale.numel(), 1)
        self.assertIsInstance(model.embed_tokens.weight, CudaNVFP4Tensor)

    @mock.patch.object(torch.cuda, "get_device_capability", return_value=(12, 0))
    def test_attention_activation_dtype_flag(self, _):
        model, _ = self._main("--backend", "cuda", "--nvfp4-attn-act", "mxfp8")
        acts = self._act_dtypes(model)
        self.assertEqual([acts[k] for k in ("qko", "v", "o")], ["mxfp8"] * 3)
        self.assertEqual(acts["lm_head"], "bf16")

    def test_in_graph_kv_cache(self):
        """NVFP4 checkpoints also export with the in-graph KV cache, NVFP4 KV
        on the full-attention layers included; 8da4w ones still need the
        off-graph cache."""
        model, config = self._main(
            "--backend", "cuda", "--kv-cache-dtype", "nvfp4", offgraph=False
        )
        self.assertEqual(self.captured["path"], "ingraph")
        self.assertEqual(self.captured["kv_cache_dtype"], "nvfp4")
        self.assertEqual(config.max_seq_len, 64)
        acts = self._act_dtypes(model)
        self.assertEqual((acts["qko"], acts["gate_up"]), ("bf16", "nvfp4"))
        root = Path(self.tmp.name)
        (root / "hf8").mkdir()
        _write_checkpoint(root / "hf8", snap=False)
        quantize_checkpoint(root / "hf8", root / "8da4w", group_size=32)
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            self._main("--backend", "cuda", offgraph=False, ckpt=root / "8da4w")

    def test_mlx_backend_rejects_nvfp4(self):
        """The CLI refuses a non-CUDA backend before it loads the model."""
        from executorch.examples.models.muse_glimmer.export import common

        for backend in ("mlx", "cpu"):
            with self.assertRaisesRegex(NotImplementedError, "--backend cuda"):
                common.validate_torchao_export(
                    backend, torch.bfloat16, use_offgraph_kv_cache=True, nvfp4=True
                )
        stderr = io.StringIO()
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(stderr):
            self._main("--backend", "mlx")
        self.assertIn("TorchAO NVFP4 export requires --backend cuda", stderr.getvalue())

    def test_vision_exports_with_the_offgraph_cache(self):
        """--mmproj with an NVFP4 checkpoint reaches the CUDA batching export
        with the text-only activation policy, over a BF16 KV cache and, with
        two KV heads, over an NVFP4 one."""
        from executorch.examples.models.muse_glimmer.loaders import checkpoint_loader

        text = self._act_dtypes(self._main("--backend", "cuda")[0])
        kv2 = _nvfp4_checkpoint(Path(self.tmp.name) / "kv2", kv_heads=2)
        for ckpt, kv_cache_dtype, kv_heads in (
            (self.ckpt, "bf16", KV_HEADS),
            (kv2, "nvfp4", 2),
        ):
            vision, table = _stub_vision_model(), torch.zeros(1)
            with self.subTest(kv_cache_dtype=kv_cache_dtype), mock.patch.object(
                checkpoint_loader,
                "load_mmproj_vision_model",
                return_value=(vision, table, None),
            ) as load:
                model, config = self._main(
                    *("--backend", "cuda", "--kv-layout", "sequence"),
                    *("--kv-cache-dtype", kv_cache_dtype, "--mmproj", "v.gguf"),
                    ckpt=ckpt,
                )
                load.assert_called_once()
                self.assertEqual(self.captured["path"], "offgraph")
                self.assertIs(self.captured["vision_model"], vision)
                self.assertIs(self.captured["pos_embed_table"], table)
                self.assertEqual(self.captured["kv_cache_dtype"], kv_cache_dtype)
                self.assertEqual(config.n_kv_heads, kv_heads)
                self.assertEqual(self._act_dtypes(model), text)
                self.assertIsInstance(model.embed_tokens.weight, CudaNVFP4Tensor)

    def test_invalid_kv_cache_precedes_forward_size_validation(self):
        from executorch.examples.models.muse_glimmer.export.export_solo import (
            export_cuda_batching,
        )

        model, config = load_torchao_model(
            str(self.ckpt), backend="cuda", max_seq_len=64
        )
        attn = next(
            layer.self_attn for layer in model.layers if not layer.self_attn.is_sliding
        )
        attn.use_rope = True
        attn.k_norm = torch.nn.LayerNorm(attn.head_dim)
        for dtype, message in (
            ("q4_gs32_zpf16", "requires NoPE"),
            ("nvfp4", "requires the gainless QK norm"),
        ):
            with self.subTest(dtype=dtype), self.assertRaisesRegex(ValueError, message):
                export_cuda_batching(
                    model,
                    config,
                    str(self.output_dir),
                    kv_layout="sequence",
                    kv_cache_dtype=dtype,
                    max_step_tokens=16,
                    max_cells=17,
                    forward_sizes=(2,),
                )

    def test_vision_projection_must_match_the_decoder(self):
        """The batching export refuses a loaded vision projection whose rows
        are not the decoder's dim, whatever its Linear declares, before
        tracing; a vision module of another type is not checked."""
        from executorch.examples.models.muse_glimmer.export.export_solo import (
            export_cuda_batching,
        )
        from executorch.examples.models.muse_glimmer.model.vision_tower import (
            MuseGlimmerVisionEncoder,
        )

        kv2 = _nvfp4_checkpoint(Path(self.tmp.name) / "kv2", kv_heads=2)
        model, config = load_torchao_model(str(kv2), backend="cuda", max_seq_len=64)
        vision_config = _tiny_mmproj_config()
        with torch.device("meta"):
            vision = MuseGlimmerVisionEncoder(vision_config)
            vision.vision_proj.weight = torch.nn.Parameter(
                torch.empty(2 * D, vision_config.adapter_dim), requires_grad=False
            )
        self.assertEqual(vision.vision_proj.out_features, D)
        # Restoring all of sys.modules would discard imports made during export.
        for name in (
            "executorch.backends.cuda.quantize_op_dispatch",
            "executorch.backends.cuda.helion",
            "executorch.examples.models.muse_glimmer.source_transformations.cuda",
            "executorch.examples.models.muse_glimmer.source_transformations.nvfp4_kv",
        ):
            if name in sys.modules:
                self.addCleanup(sys.modules.__setitem__, name, sys.modules[name])
            else:
                self.addCleanup(sys.modules.pop, name, None)
            sys.modules[name] = None

        for layout, dtype, helion in (
            ("cell", "bf16", False),
            ("sequence", "q4_gs32_zpf16", False),
            ("sequence", "nvfp4", False),
            ("sequence", "bf16", True),
        ):
            export = functools.partial(
                export_cuda_batching,
                model,
                config,
                str(self.output_dir),
                max_step_tokens=16,
                max_cells=17,
                pos_embed_table=torch.zeros(1),
                kv_layout=layout,
                kv_cache_dtype=dtype,
                helion_attention=helion,
                helion_capability=(12, 0) if helion else None,
            )
            with self.subTest(kv_cache_dtype=dtype, helion=helion):
                with self.assertRaisesRegex(
                    ValueError, f"outputs {2 * D} features.*{D}"
                ):
                    export(vision_model=vision, forward_sizes=(1, 4))
                with self.assertRaisesRegex(ValueError, "forward_sizes must include 1"):
                    export(
                        vision_model=_stub_vision_model(),
                        forward_sizes=(2, 4),
                    )

    def test_vision_needs_the_offgraph_cache(self):
        """The CLI refuses --mmproj with the in-graph cache before it loads
        the model; the off-graph cache and 8da4w accept it."""
        from executorch.examples.models.muse_glimmer.export import common
        from executorch.examples.models.muse_glimmer.loaders import checkpoint_loader

        message = "vision encoder only with --use-offgraph-kv-cache"
        with self.assertRaisesRegex(NotImplementedError, message):
            common.validate_torchao_export(
                "cuda",
                torch.bfloat16,
                use_offgraph_kv_cache=False,
                nvfp4=True,
                vision=True,
            )
        common.validate_torchao_export(
            "cuda", torch.bfloat16, use_offgraph_kv_cache=True, nvfp4=True, vision=True
        )
        common.validate_torchao_export(
            "cuda", torch.bfloat16, use_offgraph_kv_cache=True, vision=True
        )
        stderr = io.StringIO()
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(
            stderr
        ), mock.patch.object(checkpoint_loader, "load_torchao_model") as load:
            self._main("--backend", "cuda", "--mmproj", "v.gguf", offgraph=False)
        self.assertIn(message, stderr.getvalue())
        load.assert_not_called()

    def _cuda_export_with_vision(self, kv_cache_dtype):
        """A real CUDA batching export of the NVFP4 decoder with a small
        Q4_1/Q8_0 vision encoder over a ``kv_cache_dtype`` KV cache; an NVFP4
        one takes two KV heads (one of head_dim 32 does not fit its 4-byte
        columns)."""
        from executorch.examples.models.muse_glimmer.export import export_solo

        root = Path(self.tmp.name)
        ckpt = self.ckpt
        if kv_cache_dtype == "nvfp4":
            ckpt = _nvfp4_checkpoint(root / "kv2", kv_heads=2)
        argv = ["export_solo.py", "--torchao", str(ckpt), "--backend", "cuda"]
        argv += ["--use-offgraph-kv-cache", "--kv-layout", "sequence"]
        argv += ["--kv-cache-dtype", kv_cache_dtype, "--max-kv-seqs", "1"]
        argv += ["--max-step-tokens", "16", "--forward-sizes", "1,4"]
        argv += ["--max-seq-len", "64", "--max-vision-patches", "64"]
        argv += ["--output-dir", str(self.output_dir)]
        with _tiny_mmproj(root) as mmproj, _kept_programs() as programs:
            with mock.patch.object(sys, "argv", argv + ["--mmproj", mmproj]):
                export_solo.main()
        (program,) = programs
        _assert_vision_program(self, program, (), kv_cache_dtype)
        self.assertNotIn("draft_forward", program.methods)
        self.assertTrue((self.output_dir / "model.pte").is_file())
        self.assertTrue((self.output_dir / "pos_embed.bin").is_file())

    def test_cuda_export_with_vision_bf16(self):
        self._cuda_export_with_vision("bf16")

    def test_cuda_export_with_vision_q4_gs32_zpf16(self):
        self._cuda_export_with_vision("q4_gs32_zpf16")

    def test_cuda_export_with_vision_nvfp4(self):
        self._cuda_export_with_vision("nvfp4")

    def test_8da4w_vision_still_exports(self):
        from executorch.examples.models.muse_glimmer.loaders import checkpoint_loader

        root = Path(self.tmp.name)
        (root / "hf8").mkdir()
        _write_checkpoint(root / "hf8", snap=False)
        quantize_checkpoint(root / "hf8", root / "8da4w", group_size=32)
        vision, table = _stub_vision_model(), object()
        with mock.patch.object(
            checkpoint_loader,
            "load_mmproj_vision_model",
            return_value=(vision, table, None),
        ):
            self._main("--backend", "cuda", "--mmproj", "v.gguf", ckpt=root / "8da4w")
        self.assertEqual(self.captured["path"], "offgraph")
        self.assertIs(self.captured["vision_model"], vision)
        self.assertIs(self.captured["pos_embed_table"], table)

    def test_dflash_target_loader_passes_the_backend(self):
        from executorch.examples.models.muse_glimmer.export.export_dflash import (
            _load_target,
        )

        args = (None, None, str(self.ckpt))
        model, _ = _load_target(*args, "cuda", torch.bfloat16, 16, False)
        self.assertIsInstance(model.layers[0].mlp.gate_up_proj.weight, CudaNVFP4Tensor)
        with self.assertRaisesRegex(ValueError, "CUDA backend"):
            _load_target(*args, "mlx", torch.bfloat16, 16, False)


def _tiny_draft():
    """A DFlash draft for the synthetic checkpoint's target."""
    from executorch.examples.models.muse_glimmer.model.dflash_model import (
        DFlashConfig,
        DFlashDraftModel,
    )

    config = DFlashConfig(
        dim=D,
        n_layers=1,
        n_heads=HEADS,
        n_kv_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        ffn_dim=F,
        vocab_size=VOCAB,
        block_size=4,
        target_layers=[0, LAYERS - 1],
        mask_token_id=VOCAB - 1,
        max_seq_len=64,
    )
    torch.manual_seed(0)
    draft = DFlashDraftModel(config, max_context_length=64).to(torch.bfloat16).eval()
    return draft, config


class ExportDFlashTorchaoNVFP4Test(unittest.TestCase):
    """``export_dflash.py --target-torchao`` with an NVFP4 model.pt: CUDA with
    the off-graph KV cache in the sequence layout only."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.ckpt = _nvfp4_checkpoint(root)
        self.output_dir = root / "pte"
        self.draft, self.draft_config = _tiny_draft()

    def tearDown(self):
        self.tmp.cleanup()

    def _patch_draft_loaders(self, stack):
        from executorch.examples.models.muse_glimmer.loaders import dflash_loader

        config, loaded = self.draft_config, (self.draft, self.draft_config)
        for name, value in (
            ("read_dflash_gguf_config", config),
            ("load_dflash_gguf", loaded),
        ):
            stack.enter_context(
                mock.patch.object(dflash_loader, name, return_value=value)
            )

    def _main(self, *args, ckpt=None):
        """``export_dflash.main`` up to the CUDA batching export."""
        from executorch.examples.models.muse_glimmer.export import (
            export_dflash,
            export_solo,
        )

        captured = {}

        def run(model, config, output_dir, **kwargs):
            captured.update(model=model, config=config, **kwargs)

        argv = ["export_dflash.py", "--target-torchao", str(ckpt or self.ckpt)]
        argv += ["--draft-gguf", "draft.gguf", "--output-dir", str(self.output_dir)]
        with contextlib.ExitStack() as stack:
            self._patch_draft_loaders(stack)
            stack.enter_context(mock.patch.object(sys, "argv", argv + list(args)))
            stack.enter_context(
                mock.patch.object(export_solo, "export_cuda_batching", run)
            )
            stack.enter_context(
                mock.patch.object(torch.cuda, "is_available", return_value=True)
            )
            export_dflash.main()
        return captured

    def test_offgraph_sequence_export_accepts_the_target(self):
        from executorch.examples.models.muse_glimmer.export import common
        from executorch.examples.models.muse_glimmer.model.dflash_model import (
            DFlashPackedExportModel,
        )

        common.validate_torchao_export(
            "cuda",
            torch.bfloat16,
            use_offgraph_kv_cache=True,
            nvfp4=True,
            dflash=True,
            kv_layout="sequence",
        )
        captured = self._main(
            "--backend", "cuda", "--use-offgraph-kv-cache", "--kv-layout", "sequence"
        )
        model = captured["model"]
        self.assertEqual(captured["kv_layout"], "sequence")
        self.assertEqual(captured["kv_cache_dtype"], "bf16")
        self.assertIs(captured["dflash_draft"], self.draft)
        layer = model.layers[0]
        acts = {
            "qko": layer.self_attn.qko_proj.weight.act_dtype,
            "gate_up": layer.mlp.gate_up_proj.weight.act_dtype,
            "down": layer.mlp.down_proj.weight.act_dtype,
            "lm_head": model.lm_head.weight.act_dtype,
        }
        self.assertEqual(
            acts,
            {"qko": "bf16", "gate_up": "nvfp4", "down": "nvfp4", "lm_head": "bf16"},
        )
        self.assertEqual(
            layer.mlp.down_proj.weight.act_per_tensor_scale.item(),
            torch.tensor(_input_scales()["fc2"][0]).item(),
        )
        self.assertIsInstance(model.embed_tokens.weight, CudaNVFP4Tensor)
        packed = DFlashPackedExportModel(model, self.draft)
        self.assertIs(packed.lm_head, model.lm_head)
        self.assertIs(packed.embed_tokens, model.embed_tokens)

    def test_quantized_target_kv_caches(self):
        """The target's KV cache format does not depend on its weights: an
        NVFP4 target exports over a q4_gs32_zpf16 cache. An NVFP4 cache packs
        this checkpoint's one KV head of head_dim 32 into 18-byte columns,
        which sdpa_varlen cannot read, so the export refuses it once the
        target loads."""
        sequence = ["--backend", "cuda", "--use-offgraph-kv-cache"]
        sequence += ["--kv-layout", "sequence"]
        captured = self._main(*sequence, "--kv-cache-dtype", "q4_gs32_zpf16")
        self.assertEqual(captured["kv_cache_dtype"], "q4_gs32_zpf16")
        self.assertEqual(captured["kv_layout"], "sequence")
        self.assertIsInstance(captured["model"].embed_tokens.weight, CudaNVFP4Tensor)
        with self.assertRaisesRegex(ValueError, "into 18 bytes"):
            self._main(*sequence, "--kv-cache-dtype", "nvfp4")

    def test_vision_with_the_target(self):
        """--mmproj adds the vision encoder to an NVFP4 DFlash export, over a
        BF16 or a 4-bit target KV cache and, with two KV heads, over an NVFP4
        one."""
        from executorch.examples.models.muse_glimmer.loaders import checkpoint_loader

        sequence = ["--backend", "cuda", "--use-offgraph-kv-cache"]
        sequence += ["--kv-layout", "sequence", "--mmproj", "v.gguf"]
        kv2 = _nvfp4_checkpoint(Path(self.tmp.name) / "kv2", kv_heads=2)
        for ckpt, kv_cache_dtype, kv_heads in (
            (self.ckpt, "bf16", KV_HEADS),
            (self.ckpt, "q4_gs32_zpf16", KV_HEADS),
            (kv2, "nvfp4", 2),
        ):
            vision, table = object(), torch.zeros(1)
            with self.subTest(kv_cache_dtype=kv_cache_dtype), mock.patch.object(
                checkpoint_loader,
                "load_mmproj_vision_model",
                return_value=(vision, table, None),
            ):
                captured = self._main(
                    *sequence, "--kv-cache-dtype", kv_cache_dtype, ckpt=ckpt
                )
                self.assertIs(captured["vision_model"], vision)
                self.assertIs(captured["pos_embed_table"], table)
                self.assertIs(captured["dflash_draft"], self.draft)
                self.assertEqual(captured["kv_cache_dtype"], kv_cache_dtype)
                self.assertEqual(captured["config"].n_kv_heads, kv_heads)
                layer = captured["model"].layers[0]
                self.assertEqual(
                    (
                        layer.self_attn.qko_proj.weight.act_dtype,
                        layer.mlp.gate_up_proj.weight.act_dtype,
                        captured["model"].lm_head.weight.act_dtype,
                    ),
                    ("bf16", "nvfp4", "bf16"),
                )

    def test_rejects_in_graph_cell_and_mlx(self):
        """The CLI and the API refuse the in-graph cache (with or without
        --mmproj), the cell layout and the MLX backend before they load the
        target."""
        from executorch.examples.models.muse_glimmer.export import export_dflash
        from executorch.examples.models.muse_glimmer.loaders import checkpoint_loader

        layout = "NVFP4 DFlash targets require --use-offgraph-kv-cache and --kv-layout sequence"
        offgraph = ["--use-offgraph-kv-cache"]
        sequence = [*offgraph, "--kv-layout", "sequence"]
        api = {"use_offgraph_kv_cache": True, "kv_layout": "sequence"}
        for args, options, message, error in (
            (["--backend", "cuda"], {}, layout, ValueError),
            (
                ["--backend", "cuda", "--kv-layout", "sequence", "--mmproj", "v.gguf"],
                {"kv_layout": "sequence", "mmproj": "v.gguf"},
                layout,
                ValueError,
            ),
            (
                ["--backend", "cuda", *offgraph],
                {"use_offgraph_kv_cache": True},
                layout,
                ValueError,
            ),
            (
                ["--backend", "mlx", *sequence],
                {**api, "backend": "mlx"},
                "TorchAO NVFP4 export requires --backend cuda",
                NotImplementedError,
            ),
        ):
            with self.subTest(args=args), mock.patch.object(
                checkpoint_loader, "load_torchao_model"
            ) as load:
                stderr = io.StringIO()
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(stderr):
                    self._main(*args)
                self.assertIn(message, stderr.getvalue())
                with self.assertRaisesRegex(error, message):
                    export_dflash.export_dflash(
                        str(self.output_dir),
                        target_torchao=str(self.ckpt),
                        draft_gguf="draft.gguf",
                        **{"backend": "cuda", **options},
                    )
                load.assert_not_called()

    def test_cuda_export(self):
        """A real CUDA DFlash export of the NVFP4 target (only the draft GGUF
        loaders are replaced by the tiny draft)."""
        from executorch.examples.models.muse_glimmer.export import export_dflash

        with contextlib.ExitStack() as stack:
            self._patch_draft_loaders(stack)
            export_dflash.export_dflash(
                str(self.output_dir),
                target_torchao=str(self.ckpt),
                draft_gguf="draft.gguf",
                backend="cuda",
                use_offgraph_kv_cache=True,
                kv_layout="sequence",
                max_kv_seqs=1,
                max_step_tokens=16,
                forward_sizes=[1, 4],
                max_draft_owners=1,
            )
        self.assertTrue((self.output_dir / "model.pte").is_file())

    def _cuda_export_with_vision(self, kv_cache_dtype):
        """A real CUDA DFlash export of the NVFP4 target with the tiny draft
        and a small Q4_1/Q8_0 vision encoder over a ``kv_cache_dtype`` target
        KV cache; an NVFP4 one takes two target KV heads."""
        from executorch.examples.models.muse_glimmer.export import export_dflash

        root = Path(self.tmp.name)
        ckpt = self.ckpt
        if kv_cache_dtype == "nvfp4":
            ckpt = _nvfp4_checkpoint(root / "kv2", kv_heads=2)
        with contextlib.ExitStack() as stack:
            self._patch_draft_loaders(stack)
            mmproj = stack.enter_context(_tiny_mmproj(root))
            programs = stack.enter_context(_kept_programs())
            export_dflash.export_dflash(
                str(self.output_dir),
                target_torchao=str(ckpt),
                draft_gguf="draft.gguf",
                mmproj=mmproj,
                max_vision_patches=64,
                backend="cuda",
                use_offgraph_kv_cache=True,
                kv_layout="sequence",
                kv_cache_dtype=kv_cache_dtype,
                max_kv_seqs=1,
                max_step_tokens=16,
                forward_sizes=[1, 4],
                max_draft_owners=1,
            )
        (program,) = programs
        _assert_vision_program(self, program, ("draft_forward",), kv_cache_dtype)
        self.assertTrue((self.output_dir / "model.pte").is_file())
        self.assertTrue((self.output_dir / "pos_embed.bin").is_file())

    def test_cuda_export_with_vision_bf16(self):
        self._cuda_export_with_vision("bf16")

    def test_cuda_export_with_vision_q4_gs32_zpf16(self):
        self._cuda_export_with_vision("q4_gs32_zpf16")

    def test_cuda_export_with_vision_nvfp4(self):
        self._cuda_export_with_vision("nvfp4")


class QuantizePtq8da4wTest(unittest.TestCase):
    def test_8da4w_still_loads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "hf").mkdir()
            _write_checkpoint(root / "hf", snap=False)
            quantize_checkpoint(root / "hf", root / "out", group_size=32)
            params = json.loads((root / "out" / "params.json").read_text())
            self.assertTrue(params["fuse_qkv"] and params["fuse_gate_up"])
            model, _ = load_torchao_model(str(root / "out"), max_seq_len=16)
            self.assertIsInstance(
                model.layers[0].self_attn.qkv_proj.weight, Int4WeightInt8ActTensor
            )
            with torch.inference_mode():
                logits = model(torch.tensor([[3, 7]]), torch.arange(2))
            self.assertTrue(torch.isfinite(logits).all())


# quantize_ptq_cuda_test runs the CUDA exports on a GPU host. Without CUDA they
# are not defined rather than skipped.
if not torch.cuda.is_available():
    del ExportDFlashTorchaoNVFP4Test.test_cuda_export
    del ExportSoloTorchaoNVFP4Test.test_cuda_export_with_vision_bf16
    del ExportSoloTorchaoNVFP4Test.test_cuda_export_with_vision_q4_gs32_zpf16
    del ExportSoloTorchaoNVFP4Test.test_cuda_export_with_vision_nvfp4
    del ExportDFlashTorchaoNVFP4Test.test_cuda_export_with_vision_bf16
    del ExportDFlashTorchaoNVFP4Test.test_cuda_export_with_vision_q4_gs32_zpf16
    del ExportDFlashTorchaoNVFP4Test.test_cuda_export_with_vision_nvfp4


if __name__ == "__main__":
    unittest.main()
