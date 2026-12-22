# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import itertools
import json
import math
import os
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from executorch.examples.models.muse_glimmer._quantize_ptq import (
    _decoder_weights,
    _load_and_pack_weights,
)
from executorch.examples.models.muse_glimmer.model.model import (
    bf16_norm_gain,
    MuseGlimmerAttention,
    MuseGlimmerConfig,
    MuseGlimmerModel,
    RMSNorm,
    round_norm_gains_to_bf16,
    scale_query,
)
from executorch.examples.models.muse_glimmer.model.torchao_8da4w_reference import (
    Int4WeightInt8ActTensor,
    quantize_per_token_int8,
)
from executorch.examples.models.muse_glimmer.source_transformations.torchao_8da4w import (
    replace_8da4w_weights,
)
from executorch.exir import EdgeCompileConfig, to_edge
from torch import nn

K, N, GROUP_SIZE = 64, 48, 32
# Layer 0 is a sliding-window RoPE layer, layer 3 a global NoPE layer.
ATTENTION_CONFIG = {
    "dim": 64,
    "n_layers": 4,
    "n_heads": 4,
    "n_kv_heads": 2,
    "head_dim": 16,
    "vocab_size": 32,
    "global_attn_cfg": "[8,8,8,0]",
    "max_seq_len": 16,
}
QUERY_SCALE = 43.7840518911 / math.sqrt(16)


def _reference_quantize(x):
    # FP32 products and quotients computed in FP64 round exactly once to FP32.
    xf = x.bfloat16().float().cpu().numpy().astype(np.float64)
    amax = np.abs(xf).max(-1, keepdims=True)
    scale = (amax * (np.float32(1) / np.float32(127))).astype(np.float32)
    scale = np.maximum(scale, np.float32(2**-24)).astype(np.float16)
    codes = (xf / scale.astype(np.float64)).astype(np.float32)
    codes = np.clip(np.rint(codes), -127, 127).astype(np.int8)
    return torch.from_numpy(codes), torch.from_numpy(scale)


def _reference_qdq(x):
    codes, scale = _reference_quantize(x)
    return (codes.float() * scale.float()).bfloat16()


def _bf16_grid(low, high):
    x = torch.arange(1, 0x7F80, dtype=torch.int16).view(torch.bfloat16).float()
    return x[(x > low) & (x < high)]


def _edge_rows():
    grid = _bf16_grid(2**-24 * 127, 65504 * 127)
    scale = (grid * (1 / 127)).clamp_min(2**-24).half().float()
    clamped = grid[grid / scale > 127.5][:4]
    ties = torch.tensor([127, 2.5, -2.5, 3.5, 0.5, -0.5, 1.5, -126.5])
    rows = [torch.zeros(K), torch.cat([ties, torch.zeros(K - ties.numel())])]
    for amax in clamped:
        rows.append(torch.linspace(-1, 1, K) * amax)
    g = torch.Generator().manual_seed(0)
    rows.append(torch.randn(K, generator=g) * 2.0 ** torch.randint(-20, 20, (K,)))
    rows.append(torch.randn(K, generator=g))
    return torch.stack(rows), clamped


def _weight():
    g = torch.Generator().manual_seed(1)
    codes = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, generator=g)
    scale = (torch.rand(N, K // GROUP_SIZE, generator=g) * 0.02 + 0.001).half()
    offset = (torch.rand(N, K // GROUP_SIZE, generator=g) * -15).half()
    return Int4WeightInt8ActTensor(codes, scale, offset, GROUP_SIZE)


def _model(weight):
    linear = nn.Linear(K, N, bias=False)
    linear.weight = nn.Parameter(weight, requires_grad=False)
    return nn.Sequential(linear)


def _activations():
    g = torch.Generator().manual_seed(2)
    return (torch.randn(2, 5, K, generator=g) * 3).bfloat16()


class QuantizePerTokenInt8Test(unittest.TestCase):
    def _check(self, x):
        codes, scale = quantize_per_token_int8(x)
        ref_codes, ref_scale = _reference_quantize(x)
        self.assertEqual(codes.dtype, torch.float32)
        self.assertEqual(scale.dtype, torch.float32)
        self.assertEqual(scale.shape, (*x.shape[:-1], 1))
        self.assertTrue(torch.equal(codes, codes.round()))
        self.assertTrue(torch.equal(codes.to(torch.int8).cpu(), ref_codes))
        self.assertTrue(torch.equal(scale.half().cpu(), ref_scale))
        return codes, scale

    def test_edge_cases(self):
        rows, clamped = _edge_rows()
        self.assertGreater(clamped.numel(), 0)
        codes, scale = self._check(rows)
        self.assertEqual(scale[0].item(), 2**-24)
        self.assertTrue(torch.equal(codes[0], torch.zeros(K)))
        self.assertEqual(scale[1].item(), 1.0)
        self.assertEqual(codes[1, :8].tolist(), [127, 2, -2, 4, 0, 0, 2, -126])
        self.assertEqual(codes.abs().max().item(), 127)

    def test_input_dtypes(self):
        g = torch.Generator().manual_seed(3)
        x = torch.randn(3, 4, K, generator=g)
        self._check(x)
        self._check(x.bfloat16())
        self.assertTrue(
            all(
                torch.equal(a, b)
                for a, b in zip(
                    quantize_per_token_int8(x), quantize_per_token_int8(x.bfloat16())
                )
            )
        )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_matches_cpu(self):
        rows, _ = _edge_rows()
        for x in (rows, rows.bfloat16(), torch.randn(4, 3, K)):
            cuda_codes, cuda_scale = self._check(x.cuda())
            cpu_codes, cpu_scale = quantize_per_token_int8(x)
            self.assertTrue(torch.equal(cuda_codes.cpu(), cpu_codes))
            self.assertTrue(torch.equal(cuda_scale.cpu(), cpu_scale))


class Replace8da4wWeightsTest(unittest.TestCase):
    def test_eager_reference_linear(self):
        weight, x = _weight(), _activations()
        expected = nn.functional.linear(_reference_qdq(x), weight._rows(slice(None)))
        self.assertTrue(torch.equal(nn.functional.linear(x, weight), expected))
        with self.assertRaisesRegex(ValueError, "not finite"):
            nn.functional.linear(torch.full((1, K), 1e38), weight)

    def test_default_linear_sees_qdq_activations(self):
        model, x = _model(_weight()), _activations()
        replace_8da4w_weights(model)
        layer = model[0]
        expected = nn.functional.linear(
            _reference_qdq(x).float(), layer.dequantize(torch.float32)
        ).bfloat16()
        self.assertTrue(torch.equal(model(x), expected))

    def test_packed_linear_sees_qdq_activations(self):
        weight, x = _weight(), _activations()
        seen = []

        def packed_linear(xq, codes, scale, offset):
            seen.append((xq, codes, scale, offset))
            return xq.new_zeros(*xq.shape[:-1], N)

        model = _model(weight)
        replace_8da4w_weights(model, packed_linear=packed_linear)
        model(x)
        xq, codes, scale, offset = seen[0]
        self.assertTrue(torch.equal(xq, _reference_qdq(x)))
        self.assertTrue(torch.equal(codes, weight.codes))
        self.assertTrue(torch.equal(scale, weight.scale))
        self.assertTrue(torch.equal(offset, weight.offset))

    def test_packed_linear_quantizes_raw_activations(self):
        weight, x = _weight(), _activations()

        def integer_linear(raw, codes, scale, offset):
            self.assertIs(raw, x)
            act_codes, act_scale = quantize_per_token_int8(raw)
            self.assertTrue(
                torch.equal(
                    (act_codes * act_scale).bfloat16(),
                    _reference_qdq(x),
                )
            )
            groups = (scale.shape[1], GROUP_SIZE)
            q = torch.stack([codes & 15, codes >> 4], -1).flatten(-2)
            q = q.long().unflatten(-1, groups)
            c = act_codes.long().unflatten(-1, groups)
            dots = torch.einsum("...gk,ngk->...ng", c, q)
            group_sums = c.sum(-1).unsqueeze(-2)
            y = (scale.double() * (dots + offset.double() * group_sums)).sum(-1)
            return (act_scale.double() * y).bfloat16()

        model = _model(weight)
        replace_8da4w_weights(
            model, packed_linear=integer_linear, quantize_activations=False
        )
        reference = _model(weight)
        replace_8da4w_weights(reference)
        expected = reference(x)
        torch.testing.assert_close(
            model(x),
            expected,
            rtol=2**-7,
            atol=2**-7 * expected.abs().max().item(),
        )

    def test_backend_hooks(self):
        """pack_codes rewrites linear codes once; the embedding and the fused
        gate/up MLP get their own hooks with the canonical buffers and the
        unquantized MLP input."""
        from executorch.examples.models.muse_glimmer.model.model import (
            MuseGlimmerConfig,
            MuseGlimmerMLP,
        )

        config = MuseGlimmerConfig(dim=K, ffn_dim_multiplier=1.0)
        mlp = MuseGlimmerMLP(config)
        weights = {}
        for name, n in (("gate_up_proj", 2 * config.ffn_dim), ("down_proj", K)):
            g = torch.Generator().manual_seed(n)
            codes = torch.randint(0, 256, (n, K // 2), dtype=torch.uint8, generator=g)
            scale = (torch.rand(n, K // GROUP_SIZE, generator=g) * 0.02).half()
            offset = (torch.rand(n, K // GROUP_SIZE, generator=g) * -15).half()
            weights[name] = Int4WeightInt8ActTensor(codes, scale, offset, GROUP_SIZE)
            getattr(mlp, name).weight = nn.Parameter(weights[name], requires_grad=False)
        embedding = nn.Embedding(N, K)
        embedding.weight = nn.Parameter(_weight(), requires_grad=False)
        model = nn.ModuleDict({"mlp": mlp, "embed": embedding})
        packed, calls = [], []

        def pack_codes(codes):
            packed.append(codes)
            return codes ^ 0xFF

        def packed_linear(x, codes, scale, offset):
            calls.append(("linear", x, codes))
            return x.new_zeros(*x.shape[:-1], codes.shape[0])

        def packed_gated_linear(x, codes, scale, offset):
            calls.append(("gated", x, codes, scale, offset))
            return x.new_zeros(*x.shape[:-1], codes.shape[0] // 2)

        def packed_embedding(ids, codes, scale, offset):
            calls.append(("embedding", ids, codes, scale, offset))
            return torch.zeros(*ids.shape, K, dtype=torch.bfloat16)

        replace_8da4w_weights(
            model,
            packed_linear=packed_linear,
            quantize_activations=False,
            pack_codes=pack_codes,
            packed_embedding=packed_embedding,
            packed_gated_linear=packed_gated_linear,
        )
        self.assertEqual(len(packed), 2)
        x = _activations()
        model["mlp"](x)
        ids = torch.tensor([[1, 7]])
        model["embed"](ids)
        gated, down, embed = calls
        self.assertEqual(gated[0], "gated")
        self.assertTrue(torch.equal(gated[1], model["mlp"].norm(x)))
        self.assertTrue(torch.equal(gated[2], weights["gate_up_proj"].codes ^ 0xFF))
        self.assertTrue(torch.equal(gated[3], weights["gate_up_proj"].scale))
        self.assertTrue(torch.equal(gated[4], weights["gate_up_proj"].offset))
        self.assertEqual(down[0], "linear")
        self.assertTrue(torch.equal(down[2], weights["down_proj"].codes ^ 0xFF))
        self.assertEqual(embed[0], "embedding")
        self.assertIs(embed[1], ids)
        weight = embedding.weight
        for got, want in zip(embed[2:], (weight.codes, weight.scale, weight.offset)):
            self.assertTrue(torch.equal(got, want))

    def test_mlp_swiglu_rounding(self):
        """By default silu(gate) is rounded to BF16 before the product; with
        swiglu_fp32 SiLU, gate * sigmoid(gate), and the product stay FP32 and
        round once."""
        from executorch.examples.models.muse_glimmer.model.model import (
            MuseGlimmerConfig,
            MuseGlimmerMLP,
        )

        torch.manual_seed(0)
        state = MuseGlimmerMLP(MuseGlimmerConfig(dim=K)).bfloat16().state_dict()
        x = torch.randn(3, 5, K).bfloat16()
        outputs = []
        for swiglu_fp32 in (False, True):
            mlp = MuseGlimmerMLP(MuseGlimmerConfig(dim=K, swiglu_fp32=swiglu_fp32))
            mlp.bfloat16().load_state_dict(state)
            gate, up = mlp.gate_up_proj(mlp.norm(x)).chunk(2, -1)
            if swiglu_fp32:
                g = gate.float()
                silu = g * torch.sigmoid(g)
                gated = (silu * up.float()).bfloat16()
            else:
                gated = nn.functional.silu(gate) * up
            outputs.append(mlp(x))
            self.assertTrue(torch.equal(outputs[-1], mlp.down_proj(gated)))
        self.assertFalse(torch.equal(*outputs))

    def _checkpoint_model(self):
        from executorch.examples.models.muse_glimmer.model.model import RMSNorm

        embedding = nn.Embedding(N, K)
        embedding.weight = nn.Parameter(_weight(), requires_grad=False)
        model = nn.Sequential(embedding, RMSNorm(K), _model(_weight())[0])
        storages = {model[1].weight.untyped_storage().data_ptr()}
        for weight in (model[0].weight, model[2].weight):
            for t in (weight.codes, weight.scale, weight.offset):
                storages.add(t.untyped_storage().data_ptr())
        return model, storages

    def test_packed_weights_are_parameter_copies(self):
        """With pack_codes the weights are parameters, which AOTInductor does
        not clone, and no tensor is a view of a checkpoint tensor, so a
        memory-mapped checkpoint is released once the caller drops it."""
        model, checkpoint = self._checkpoint_model()
        replace_8da4w_weights(
            model,
            packed_linear=lambda x, codes, scale, offset: x,
            quantize_activations=False,
            pack_codes=lambda codes: codes ^ 0xFF,
            packed_embedding=lambda ids, codes, scale, offset: ids,
        )
        self.assertEqual([name for name, _ in model.named_buffers()], ["1.weight"])
        tensors = [*model.parameters(), *model.buffers()]
        self.assertEqual(len(tensors), 7)
        for tensor in tensors:
            self.assertNotIn(tensor.untyped_storage().data_ptr(), checkpoint)

    def test_weights_without_pack_codes_are_checkpoint_buffers(self):
        """Without pack_codes the weights stay buffers viewing the checkpoint's
        codes and norm gains (which already hold BF16 sums)."""
        for hooks in ({}, {"packed_linear": lambda xq, codes, scale, offset: xq}):
            model, checkpoint = self._checkpoint_model()
            replace_8da4w_weights(model, **hooks)
            self.assertEqual(list(model.parameters()), [])
            shared = {
                name
                for name, buffer in model.named_buffers()
                if buffer.untyped_storage().data_ptr() in checkpoint
            }
            expected = {"0.codes", "1.weight", "2.codes"}
            if hooks:
                expected |= {"2.scale", "2.offset"}
            self.assertEqual(shared, expected)

    def test_hook_misuse_raises(self):
        with self.assertRaisesRegex(ValueError, "pack_codes requires packed_linear"):
            replace_8da4w_weights(_model(_weight()), pack_codes=lambda c: c)
        with self.assertRaisesRegex(ValueError, "quantize_activations=False"):
            replace_8da4w_weights(
                _model(_weight()),
                packed_linear=lambda *a: a[0],
                packed_gated_linear=lambda *a: a[0],
            )

    def test_packed_gated_linear_needs_a_fused_mlp(self):
        from executorch.examples.models.muse_glimmer.model.model import (
            MuseGlimmerConfig,
            MuseGlimmerMLP,
        )

        mlp = MuseGlimmerMLP(MuseGlimmerConfig(dim=K, fuse_gate_up=False))
        for name in ("gate_proj", "up_proj", "down_proj"):
            getattr(mlp, name).weight = nn.Parameter(_weight(), requires_grad=False)
        with self.assertRaisesRegex(ValueError, "packed_gated_linear needs a fused"):
            replace_8da4w_weights(
                nn.ModuleDict({"mlp": mlp}),
                packed_linear=lambda *a: a[0],
                quantize_activations=False,
                packed_gated_linear=lambda *a: a[0],
            )

    def test_quantize_activations_requires_packed_linear(self):
        with self.assertRaisesRegex(ValueError, "requires packed_linear"):
            replace_8da4w_weights(_model(_weight()), quantize_activations=False)


def _attention(layer, **overrides):
    torch.manual_seed(0)
    config = MuseGlimmerConfig(**ATTENTION_CONFIG, **overrides)
    attn = MuseGlimmerAttention(config, layer)
    attn.qkv_proj.bfloat16()
    attn.o_proj.bfloat16()
    attn.kv_cache.bfloat16()
    return attn


def _attention_mask(attn, positions):
    slots = torch.arange(attn.kv_cache.k_cache.shape[2])
    mask = slots[None, :] <= positions[:, None]
    if attn.is_sliding:
        mask &= slots[None, :] > positions[:, None] - attn.window_size
    return mask[None, None]


def _kv_round_trip(x, group_size):
    """4-bit codes with an FP16 scale and offset per group along the last dim,
    dequantized."""
    rows = x.float().unflatten(-1, (-1, group_size))
    low, high = rows.amin(-1, keepdim=True), rows.amax(-1, keepdim=True)
    span = torch.where(high > low, high - low, high.abs())
    scale = (span * (1 / 15)).clamp_min(2**-24).half().float()
    offset = (low / scale).half().float()
    codes = torch.round(rows / scale - offset).clamp(0, 15)
    return ((codes + offset) * scale).flatten(-2).to(x.dtype)


def interleaved_rope(x, positions, inv_freq):
    """RoPE on adjacent pairs (2i, 2i + 1) of x [B, H, T, D], in FP32."""
    phase = torch.outer(positions.float(), inv_freq)
    cos, sin = phase.cos(), phase.sin()
    pairs = x.float().unflatten(-1, (-1, 2))
    even, odd = pairs[..., 0], pairs[..., 1]
    rotated = torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1)
    return rotated.flatten(-2).to(x.dtype)


def _reference_attention(attn, x, positions, mask, fold_query_scale=False):
    """The reference forward's attention: the gainless QK norm, the BF16 query
    times the Python-float query scale before RoPE, the K/V 4-bit round trip
    after RoPE where the layer has one, then SDPA at its default scale.
    ``fold_query_scale`` folds the query scale into the SDPA scale instead."""
    batch, tokens, _ = x.shape
    heads, kv_heads, head_dim = attn.n_heads, attn.n_kv_heads, attn.head_dim
    q, k, v, og = attn.qkv_proj(attn.qkv_proj_norm(x)).split(
        [attn.q_dim, attn.kv_dim, attn.kv_dim, attn.q_dim], -1
    )
    q = q.view(batch, tokens, heads, head_dim)
    k = k.view(batch, tokens, kv_heads, head_dim)
    if attn.q_norm is not None:
        q = F.rms_norm(q, (head_dim,), eps=attn.q_norm.eps)
        k = F.rms_norm(k, (head_dim,), eps=attn.k_norm.eps)
    if not fold_query_scale:
        q = q * QUERY_SCALE
    q, k = q.transpose(1, 2), k.transpose(1, 2)
    v = v.view(batch, tokens, kv_heads, head_dim).transpose(1, 2)
    if attn.use_rope:
        q = interleaved_rope(q, positions, attn.inv_freq)
        k = interleaved_rope(k, positions, attn.inv_freq)
    if attn.kv_fq4_group_size:
        k = _kv_round_trip(k, attn.kv_fq4_group_size)
        v = _kv_round_trip(v, attn.kv_fq4_group_size)
    k, v = attn.kv_cache.update(positions, k, v)
    scale = QUERY_SCALE / math.sqrt(head_dim) if fold_query_scale else None
    y = F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, enable_gqa=True, scale=scale
    )
    y = torch.sigmoid(og.view(batch, tokens, heads, head_dim)) * y.transpose(1, 2)
    return attn.o_proj(y.reshape(batch, tokens, -1))


class QueryScalingTest(unittest.TestCase):
    def test_attention_matches_the_reference_order(self):
        """The normed query is scaled and rounded to BF16 before RoPE and
        attention runs at 1/sqrt(head_dim), bitwise the reference order, on a
        RoPE and a NoPE layer, prefill then decode, also with an FP32 residual
        stream and the K/V 4-bit round trip. Folding the query scale into the
        attention scale gives different prefill outputs."""
        for overrides, dtype in (
            ({}, torch.bfloat16),
            ({"residual_fp32": True, "kv_fq4_group_size": 8}, torch.float32),
        ):
            with self.subTest(**overrides):
                self._check_reference_order(overrides, dtype)

    def _check_reference_order(self, overrides, dtype):
        x = torch.randn(1, 7, ATTENTION_CONFIG["dim"]).to(dtype)
        for layer in (0, 3):
            attn = _attention(layer, **overrides)
            if overrides:
                self.assertEqual(attn.kv_fq4_group_size, 0 if layer == 0 else 8)
            reference, folded = copy.deepcopy(attn), copy.deepcopy(attn)
            self.assertEqual(attn.q_scale, QUERY_SCALE)
            self.assertEqual(attn.attn_scale, 1 / math.sqrt(16))
            differs = []
            for positions, rows in (
                (torch.arange(6), x[:, :6]),
                (torch.tensor([6]), x[:, 6:]),
            ):
                mask = _attention_mask(attn, positions)
                with torch.no_grad():
                    actual = attn(rows, positions, mask)
                    expected = _reference_attention(reference, rows, positions, mask)
                    other = _reference_attention(folded, rows, positions, mask, True)
                self.assertTrue(torch.equal(actual, expected), layer)
                differs.append(not torch.equal(actual, other))
            # A single decode token can round alike under both orders.
            self.assertTrue(differs[0], layer)

    def test_query_without_qk_norm_keeps_the_folded_scale(self):
        """With ``use_qk_norm=False`` the query is not scaled on its own: the
        attention scale stays the folded ``43.7840518911 / sqrt(head_dim) /
        sqrt(head_dim)``, and the attention equals the reference order without
        the norm and with the folded scale, prefill then decode."""
        x = torch.randn(1, 7, ATTENTION_CONFIG["dim"]).bfloat16()
        for layer in (0, 3):
            attn = _attention(layer, use_qk_norm=False)
            self.assertIsNone(attn.q_norm)
            self.assertEqual(attn.attn_scale, QUERY_SCALE / math.sqrt(16))
            reference = copy.deepcopy(attn)
            for positions, rows in (
                (torch.arange(6), x[:, :6]),
                (torch.tensor([6]), x[:, 6:]),
            ):
                mask = _attention_mask(attn, positions)
                with torch.no_grad():
                    actual = attn(rows, positions, mask)
                    expected = _reference_attention(
                        reference, rows, positions, mask, fold_query_scale=True
                    )
                self.assertTrue(torch.equal(actual, expected), layer)

    def test_scale_query_equals_eager_scalar_product(self):
        """``scale_query`` equals eager's BF16 (or FP16) tensor times the Python
        float bit for bit, for every finite value and the query scale of head
        dims 16, 64, 128 and 256, on the CPU and on CUDA when available. The
        scale as a constant of the query's dtype differs."""
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        bits = torch.arange(1 << 16, dtype=torch.int32).to(torch.int16)
        for device, dtype in itertools.product(devices, (torch.bfloat16, torch.half)):
            q = bits.view(dtype)
            q = q[torch.isfinite(q)].to(device)
            for head_dim in (16, 64, 128, 256):
                scale = 43.7840518911 / math.sqrt(head_dim)
                expected = (q * scale).view(torch.int16)
                actual = scale_query(q, scale)
                self.assertEqual(actual.dtype, dtype)
                self.assertTrue(
                    torch.equal(actual.view(torch.int16), expected),
                    (device, dtype, head_dim),
                )
                narrowed = (q * torch.tensor(scale, dtype=dtype)).view(torch.int16)
                self.assertFalse(torch.equal(narrowed, expected))

    def test_query_scale_stays_fp32_through_edge_lowering(self):
        """The query scale multiplies the FP32 query, so the edge program keeps
        it FP32 and reproduces eager's BF16 query times the Python float. The
        same product written on the BF16 query lowers its scale to a BF16
        constant (10.9375 for head_dim 16) and does not."""
        attn = _attention(0)
        xq = torch.randn(1, 5, 4, 16).bfloat16()
        expected = F.rms_norm(xq, (16,), eps=1e-5) * QUERY_SCALE

        class Scaled(nn.Module):
            def forward(self, xq):
                return scale_query(attn.q_norm(xq), attn.q_scale)

        class Bf16Product(nn.Module):
            def forward(self, xq):
                return attn.q_norm(xq) * QUERY_SCALE

        config = EdgeCompileConfig(_check_ir_validity=False)
        for module, bitwise in ((Scaled(), True), (Bf16Product(), False)):
            self.assertTrue(torch.equal(module(xq), expected))
            program = torch.export.export(module, (xq,), strict=True)
            edge = to_edge(program, compile_config=config).exported_program()
            self.assertEqual(torch.equal(edge.module()(xq), expected), bitwise)


def _set_fp32_gains(model, weight_dtype, generator):
    """Give every weighted norm an FP32 gain ``w + center`` folded from random
    weights ``w`` of ``weight_dtype``; returns name -> (w, center)."""
    norms = {}
    for name, module in model.named_modules():
        if isinstance(module, RMSNorm):
            center = 0.0 if name == "output_norm" else 1.0
            w = (0.3 * torch.randn(module.weight.shape, generator=generator)).to(
                weight_dtype
            )
            module.weight = nn.Parameter(w.float() + center)
            norms[name] = (w, center)
    return norms


class NormGainTest(unittest.TestCase):
    def test_gains_round_as_the_reference(self):
        """Each stored gain ``w + center`` becomes the reference's BF16 weight
        plus its gain center in BF16, ``bf16(bf16(w) + center)`` (center 1 for
        the zero-centered norms, 0 for the output norm), held in FP32: for BF16
        weights and, here, for FP32 ones, where rounding the FP32 gain once
        gives a different value. A second call changes nothing."""
        generator = torch.Generator().manual_seed(0)
        for weight_dtype in (torch.bfloat16, torch.float32):
            model = MuseGlimmerModel(MuseGlimmerConfig(**ATTENTION_CONFIG))
            norms = _set_fp32_gains(model, weight_dtype, generator)
            self.assertEqual(len(norms), 4 * ATTENTION_CONFIG["n_layers"] + 1)
            modules = dict(model.named_modules())
            stored = {name: modules[name].weight.detach() for name in norms}
            round_norm_gains_to_bf16(model)
            once = []
            for name, (w, center) in norms.items():
                gain = modules[name].weight
                self.assertEqual(gain.dtype, torch.float32)
                expected = (w.bfloat16() + center).float()
                self.assertTrue(torch.equal(gain, expected), name)
                once.append(not torch.equal(stored[name].bfloat16().float(), expected))
            self.assertEqual(any(once), weight_dtype == torch.float32)
            round_norm_gains_to_bf16(model)
            for name, (w, center) in norms.items():
                expected = (w.bfloat16() + center).float()
                self.assertTrue(torch.equal(modules[name].weight, expected), name)

    def test_rounding_drops_negative_zero(self):
        """An output-norm gain of -0.0 becomes the reference sum's +0.0, also
        when every other gain already holds a BF16 value."""
        model = MuseGlimmerModel(MuseGlimmerConfig(**ATTENTION_CONFIG))
        gain = torch.full((ATTENTION_CONFIG["dim"],), 0.5)
        gain[0] = -0.0
        model.output_norm.weight = nn.Parameter(gain)
        round_norm_gains_to_bf16(model)
        self.assertFalse(model.output_norm.weight[0].signbit())
        self.assertTrue(torch.equal(model.output_norm.weight[1:], gain[1:]))

    def test_rounding_every_bf16_weight(self):
        """For every finite BF16 weight ``w`` and both gain centers, the stored
        FP32 gain ``w + center`` becomes ``bf16(w + center)``, which is also
        its plain BF16 cast, so gains folded from BF16 weights load as before.
        Those BF16 gains are kept bit for bit, held in BF16 or FP32, at every
        magnitude; every finite BF16 value becomes the independent reference's
        value, a negative zero becoming positive, and rounding any result again
        changes nothing."""
        weights = torch.arange(1 << 16, dtype=torch.int32).to(torch.int16)
        weights = weights.view(torch.bfloat16)
        weights = weights[torch.isfinite(weights)]
        for center in (0.0, 1.0):
            stored = weights.float() + center
            gain = bf16_norm_gain(stored, center)
            expected = (weights + center).view(torch.int16)
            self.assertTrue(torch.equal(gain.view(torch.int16), expected), center)
            self.assertTrue(torch.equal(stored.bfloat16().view(torch.int16), expected))
            for held in (gain, gain.float()):
                kept = bf16_norm_gain(held, center).view(torch.int16)
                self.assertTrue(torch.equal(kept, expected), center)
            every = bf16_norm_gain(weights, center).view(torch.int16)
            reference = reference_gains(weights, center).view(torch.int16)
            self.assertTrue(torch.equal(every, reference), center)
            again = bf16_norm_gain(every.view(torch.bfloat16), center)
            self.assertTrue(torch.equal(again.view(torch.int16), every), center)

    def test_fp32_folded_ties(self):
        """FP32 weights on the midpoint of two BF16 weights, whose FP32 sums
        ``w + 1`` hold BF16 values that no BF16 weight forms, get the reference
        gain through ``bf16_norm_gain`` and ``load_torchao_model``'s rounding.
        Where the FP32 fold itself rounded ``w`` onto such a midpoint, a weight
        on the midpoint stores the same gain and that gain's reference is
        given; -257 folds to -256, the converter's gain for -258, which is
        kept."""
        w = torch.tensor([-0.658203125, -0.525390625, -0.560546875])
        stored = w + 1
        self.assertEqual(stored.tolist(), [0.341796875, 0.474609375, 0.439453125])
        self.assertTrue(torch.equal(stored.bfloat16().float(), stored))
        reference = w.bfloat16() + 1
        self.assertEqual(reference.tolist(), [0.34375, 0.4765625, 0.4375])
        self.assertTrue(torch.equal(bf16_norm_gain(stored, 1.0), reference))
        model = MuseGlimmerModel(MuseGlimmerConfig(**ATTENTION_CONFIG))
        gain = torch.ones(ATTENTION_CONFIG["dim"])
        gain[:3] = stored
        model.layers[0].mlp.norm.weight = nn.Parameter(gain)
        round_norm_gains_to_bf16(model)
        self.assertTrue(
            torch.equal(model.layers[0].mlp.norm.weight[:3], reference.float())
        )

        near, tie = torch.tensor([0.4951171576976776, 0.4951171875])
        self.assertEqual((near + 1).item(), (tie + 1).item())
        self.assertEqual(bf16_norm_gain(near + 1, 1.0).item(), 1.5)
        self.assertEqual((tie.bfloat16() + 1).item(), 1.5)
        self.assertEqual((near.bfloat16() + 1).item(), 1.4921875)
        collision = torch.tensor([-257.0]) + 1
        self.assertEqual(bf16_norm_gain(collision, 1.0).item(), -256.0)
        self.assertEqual((torch.tensor([-258.0]).bfloat16() + 1).item(), -256.0)

    def test_fp16_folded_gains_are_approximate(self):
        """A gain folded in FP16 has already rounded its weight: the FP16
        weights 0.254638671875 and 0.255126953125 both fold to 1.2548828125
        and load as 1.25, while their reference gains are 1.25 and
        1.2578125."""
        w = torch.tensor([0.254638671875, 0.255126953125])
        stored = (w + 1).half()
        self.assertEqual(stored.tolist(), [1.2548828125] * 2)
        self.assertEqual(bf16_norm_gain(stored, 1.0).tolist(), [1.25, 1.25])
        self.assertEqual((w.bfloat16() + 1).tolist(), [1.25, 1.2578125])

    def test_rounding_requires_the_decoder(self):
        """The output norm is found by identity, so the rounding takes only the
        decoder model, not a DFlash draft or another module of RMSNorms."""
        from executorch.examples.models.muse_glimmer.model.dflash_model import (
            DFlashConfig,
            DFlashDraftModel,
        )

        draft = DFlashDraftModel(
            DFlashConfig(
                dim=32,
                n_layers=1,
                n_heads=4,
                n_kv_heads=2,
                head_dim=8,
                ffn_dim=48,
                vocab_size=96,
                target_layers=[0],
                max_seq_len=64,
                mask_token_id=0,
            ),
            max_context_length=64,
        )
        for model in (draft, nn.ModuleDict({"output_norm": RMSNorm(8)})):
            with self.assertRaises(TypeError):
                round_norm_gains_to_bf16(model)

    def test_converter_gains(self):
        """The PTQ converter stores each gain as the reference's
        ``bf16(w + center)`` of the BF16 checkpoint weight, held in FP32, and
        ``load_torchao_model`` loads them unchanged, also beyond 256 in
        magnitude (the weight -258 gives the gain -256 with center 1)."""
        from executorch.examples.models.muse_glimmer._quantize_ptq import (
            quantize_checkpoint,
        )
        from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import (
            load_torchao_model,
        )
        from safetensors.torch import save_file

        config = {
            "hidden_size": 256,
            "intermediate_size": 256,
            "head_dim": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "vocab_size": 8,
            "num_hidden_layers": 1,
            "max_position_embeddings": 16,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "rope_parameters": {"rope_theta": 500000.0},
            "output_multiplier": 0.19611613513,
            "final_logit_softcapping": 20.0,
            "sliding_window": 8,
            "layer_types": ["full_attention"],
            "layer_rope_theta": [0],
        }
        generator = torch.Generator().manual_seed(0)
        weights = {}
        for name, (_, shape) in _decoder_weights(config).items():
            w = (0.3 * torch.randn(shape, generator=generator)).bfloat16()
            if len(shape) == 1:
                w[:4] = torch.tensor([-258.0, 1032.0, -0.0, 65280.0])
            weights[name] = w
        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d, "src"), Path(d, "out")
            src.mkdir()
            save_file(weights, src / "model.safetensors")
            index = {"weight_map": {name: "model.safetensors" for name in weights}}
            (src / "model.safetensors.index.json").write_text(json.dumps(index))
            hf = {"model_type": "muse_glimmer", "text_config": config}
            (src / "config.json").write_text(json.dumps(hf))
            packed = _load_and_pack_weights(src, config, 256)
            quantize_checkpoint(src, out)
            model, _ = load_torchao_model(str(out), max_seq_len=16)
        gains = dict(model.named_parameters())
        norms = 0
        for name, (key, shape) in _decoder_weights(config).items():
            if len(shape) != 1:
                continue
            norms += 1
            w, center = weights[name], 0.0 if key == "output_norm.weight" else 1.0
            expected = (w + center).float()
            self.assertEqual(packed[key].dtype, torch.float32)
            self.assertTrue(torch.equal(packed[key], expected), key)
            self.assertEqual(
                torch.equal(packed[key], w.float() + center), center == 0.0
            )
            gain = gains[key].detach()
            self.assertEqual(gain.dtype, torch.float32)
            self.assertTrue(
                torch.equal(gain.view(torch.int32), expected.view(torch.int32)), key
            )
            self.assertEqual(gain[0].item(), -256.0 if center else -258.0)
        self.assertEqual(norms, 5)

    def test_gguf_safetensors_and_mlx_loaders(self):
        """Through ``load_gguf_model``, ``load_prequantized_model`` and
        ``load_mlx_model``, checkpoint gains become ``bf16(bf16(w) + center)``,
        formed from the stored values before the cast to the activation dtype:
        FP32 gains, FP16 gains (65504, the largest FP16 value, becomes the BF16
        65536, not an FP16 infinity) and BF16 gains, which are kept (a saved
        gain of -256 stays -256); compared as bit patterns, an output-norm
        weight of -0.0 gives +0.0. For the FP32 weight 0.011700012721121311 the
        GGUF and safetensors gain ``w + 1`` is 1.0117000341415405, whose BF16
        cast is 1.0078125; the reference gain is 1.015625."""
        config = MuseGlimmerConfig(**ATTENTION_CONFIG)
        firsts = {torch.float32: 1.015625, torch.half: 65536.0, torch.bfloat16: -256.0}
        for dtype, first in firsts.items():
            norms = norm_weights(config, dtype)
            for source, load in public_loaders(config, norms).items():
                with tempfile.TemporaryDirectory() as d:
                    model, _ = load(d)
                gains = {
                    n: p
                    for n, p in model.named_parameters()
                    if n.endswith("norm.weight")
                }
                self.assertEqual(gains.keys(), norms.keys(), source)
                for fqn, (w, center) in norms.items():
                    gain = gains[fqn].detach()
                    self.assertEqual(gain.dtype, torch.bfloat16, (source, fqn))
                    expected = (w.bfloat16() + center).view(torch.int16)
                    self.assertTrue(
                        torch.equal(gain.view(torch.int16), expected),
                        (source, dtype, fqn),
                    )
                gain = gains["layers.0.post_attn_norm.weight"][0].item()
                self.assertEqual(gain, first, (source, dtype))
        self.assertFalse(gains["output_norm.weight"][1].signbit())
        stored = norm_weights(config, torch.float32)["layers.0.post_attn_norm.weight"]
        stored = stored[0][0] + 1
        self.assertEqual(stored.item(), 1.0117000341415405)
        self.assertEqual(stored.bfloat16().item(), 1.0078125)

    def test_fp16_storage_saturates(self):
        """With FP16 activations (the MLX default) the loaders store the BF16
        gains in FP16; the FP16 weight 65504, whose BF16 gain is 65536,
        saturates to 65504 instead of becoming infinite."""
        config = MuseGlimmerConfig(**ATTENTION_CONFIG)
        for dtype in (torch.float32, torch.half, torch.bfloat16):
            norms = norm_weights(config, dtype)
            loads = public_loaders(config, norms, activation_dtype=torch.half)
            for source, load in loads.items():
                with tempfile.TemporaryDirectory() as d:
                    model, _ = load(d)
                for fqn, (w, center) in norms.items():
                    gain = model.get_parameter(fqn).detach()
                    self.assertEqual(gain.dtype, torch.half, (source, fqn))
                    expected = (w.bfloat16() + center).float()
                    expected = expected.clamp(-65504, 65504).half()
                    self.assertTrue(
                        torch.equal(gain.view(torch.int16), expected.view(torch.int16)),
                        (source, dtype, fqn),
                    )
                    self.assertTrue(torch.isfinite(gain).all(), (source, fqn))

    def test_mlx_cli_stores_finite_fp16_gains(self):
        """The MLX export CLI loads prequantized and BF16 checkpoints with its
        FP16 activation dtype, so a gain beyond the FP16 range saturates (the
        FP16 weight 65504 is stored as 65504) instead of becoming infinite when
        the export casts the model to FP16."""
        from executorch.examples.models.muse_glimmer.export import export_solo
        from executorch.examples.models.muse_glimmer.loaders import checkpoint_loader

        config = MuseGlimmerConfig(**ATTENTION_CONFIG)
        norms = norm_weights(config, torch.half)
        cli = ["export_solo", "--backend", "mlx", "--max-seq-len", "16"]
        with tempfile.TemporaryDirectory() as d:
            argv = cli + ["--prequantized", write_norm_safetensors(d, config, norms)]
            with (
                patch.object(export_solo, "export_and_lower") as export,
                patch("sys.argv", argv),
            ):
                export_solo.main()
        model = export.call_args.args[0].to(torch.half)
        for fqn, (w, center) in norms.items():
            gain = model.get_parameter(fqn).detach()
            expected = (w.bfloat16() + center).float().clamp(-65504, 65504).half()
            self.assertTrue(
                torch.equal(gain.view(torch.int16), expected.view(torch.int16)), fqn
            )
        argv = cli + ["--checkpoint-dir", "unused"]
        with (
            patch.object(
                checkpoint_loader, "load_and_quantize", return_value=(None, config)
            ) as load,
            patch.object(export_solo, "export_and_lower"),
            patch("sys.argv", argv),
        ):
            export_solo.main()
        self.assertEqual(load.call_args.args[4], torch.half)


def reference_gains(stored, center):
    """``bf16_norm_gain`` written independently: a value that some BF16 weight
    ``w`` forms as ``bf16(w + center)`` is kept (a negative zero as +0.0), any
    other value becomes ``bf16(bf16(stored - center) + center)``."""
    weights = torch.arange(1 << 16, dtype=torch.int32).to(torch.int16)
    weights = weights.view(torch.bfloat16)
    formable = set((weights[torch.isfinite(weights)] + center).float().tolist())
    keep = torch.tensor([v in formable for v in stored.float().tolist()])
    formed = (stored.float() - center).bfloat16() + center
    return torch.where(keep, stored.bfloat16() + 0.0, formed)


COUNTEREXAMPLE_WEIGHT = 0.011700012721121311


def norm_weights(config, dtype):
    """Norm weights ``w`` of ``dtype`` and their gain centers, by model FQN.

    The weights lie on a grid where ``w + center`` is exact, except element 0:
    ``COUNTEREXAMPLE_WEIGHT`` in FP32, 65504 in FP16 and -258 in BF16 (whose
    BF16 gain is -256 with center 1). Element 1 is -0.0.
    """
    generator = torch.Generator().manual_seed(0)
    norms = {}
    for fqn, value in MuseGlimmerModel(config).state_dict().items():
        if fqn.endswith("norm.weight"):
            if dtype == torch.float32:
                w = 0.3 * torch.randn(value.shape, generator=generator)
                w = (w.clamp(-0.99, 0.99) * 2**23).round() / 2**23
                w[0] = COUNTEREXAMPLE_WEIGHT
            else:
                w = torch.randint(-100, 101, value.shape, generator=generator) / 128
                w[0] = 65504.0 if dtype == torch.half else -258.0
            w[1] = -0.0
            norms[fqn] = (w.to(dtype), 0.0 if fqn == "output_norm.weight" else 1.0)
    return norms


def public_loaders(config, norms, activation_dtype=torch.bfloat16, **params):
    """Writes each checkpoint format and loads it through its public loader.
    ``params`` set the safetensors ``params.json``; GGUF and MLX take
    ``config``. GGUF packs for CUDA with BF16 activations, else for MLX."""
    from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import (
        load_gguf_model,
        load_mlx_model,
        load_prequantized_model,
    )

    return {
        "gguf": lambda d: load_gguf_model(
            write_norm_gguf(d, config, norms),
            backend="cuda" if activation_dtype == torch.bfloat16 else "mlx",
            config=replace(config),
            activation_dtype=activation_dtype,
        ),
        "safetensors": lambda d: load_prequantized_model(
            write_norm_safetensors(d, config, norms, **params),
            max_seq_len=config.max_seq_len,
            backend="mlx",
            activation_dtype=activation_dtype,
        ),
        "mlx": lambda d: load_mlx_model(
            write_norm_mlx(d, config, norms),
            config=replace(config),
            activation_dtype=activation_dtype,
        ),
    }


def _absolute_gain(w, center):
    """The stored absolute gain: ``w + 1``, and the output norm's ``w`` as is."""
    return (w.float() + center).to(w.dtype) if center else w


def _atomic_weights(config, norms, gain):
    """Random BF16 projections of the unfused model and the given norm tensors."""
    atomic = replace(config, fuse_qkv=False, fuse_gate_up=False)
    generator = torch.Generator().manual_seed(1)
    weights = {}
    for fqn, value in MuseGlimmerModel(atomic).state_dict().items():
        if fqn in norms:
            weights[fqn] = gain(*norms[fqn])
        elif fqn.endswith(".weight"):
            weights[fqn] = (
                0.02 * torch.randn(value.shape, generator=generator)
            ).bfloat16()
    return weights


def _invert(key_map, config):
    names = {}
    for pattern, target in key_map.items():
        layers = range(config.n_layers) if "{}" in pattern else [None]
        for i in layers:
            names.setdefault(target.format(i), pattern.format(i))
    return names


def write_norm_gguf(d, config, norms):
    """A GGUF with BF16 projections and absolute gains ``w + center`` in the
    weights' dtype."""
    import gguf
    from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import (
        _GGUF_KEY_MAP,
    )

    path = os.path.join(d, "model.gguf")
    names = _invert(_GGUF_KEY_MAP, config)
    writer = gguf.GGUFWriter(path, "muse_glimmer")
    for fqn, value in _atomic_weights(config, norms, _absolute_gain).items():
        if value.dtype == torch.bfloat16:
            raw = value.view(torch.int16).numpy().view(np.uint16)
            writer.add_tensor(names[fqn], raw, raw_dtype=gguf.GGMLQuantizationType.BF16)
        else:
            writer.add_tensor(names[fqn], value.numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def write_norm_safetensors(d, config, norms, **params):
    """A quantize_and_save-style directory with absolute gains in the weights'
    dtype."""
    from safetensors.torch import save_file

    weights = _atomic_weights(config, norms, _absolute_gain)
    save_file(weights, os.path.join(d, "model.safetensors"))
    fields = {k: v for k, v in asdict(config).items() if k != "residual_fp32"}
    with open(os.path.join(d, "params.json"), "w") as f:
        json.dump({**fields, **params}, f)
    return d


def write_norm_mlx(d, config, norms):
    """An MLX directory with BF16 projections and norm weights stored as the
    delta ``w`` (the output norm's ``w`` is its gain)."""
    from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import (
        _MLX_HF_KEY_MAP,
    )
    from safetensors.torch import save_file

    names = _invert(_MLX_HF_KEY_MAP, config)
    weights = _atomic_weights(config, norms, lambda w, c: w)
    save_file(
        {names[fqn]: value for fqn, value in weights.items()},
        os.path.join(d, "model.safetensors"),
    )
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump({"quantization": {"bits": 4, "group_size": 64}}, f)
    return d


if __name__ == "__main__":
    unittest.main()
