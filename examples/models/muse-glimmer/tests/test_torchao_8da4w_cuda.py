# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TorchAO 8da4w checkpoints on the CUDA q4_zpf16 kernels.

A tiny random checkpoint in the 8da4w format (model.pt + params.json) is
loaded with ``load_torchao_model`` and compared with its eager reference
tensors, transformed for CUDA and exported off the graph.

    python -m pytest examples/models/muse-glimmer/tests/test_torchao_8da4w_cuda.py
"""

import contextlib
import copy
import importlib.util
import io
import json
import os
import re
import tempfile
import types
import unittest
from dataclasses import asdict
from unittest.mock import patch

import torch
import torch.nn.functional as F
from executorch.examples.models.muse_glimmer._quantize_ptq import _pack
from executorch.examples.models.muse_glimmer.export import common
from executorch.examples.models.muse_glimmer.export.export_solo import (
    export_cuda_batching,
    main,
    step_forward,
)
from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import (
    load_torchao_model,
)
from executorch.examples.models.muse_glimmer.model.model import (
    MuseGlimmerConfig,
    MuseGlimmerModel,
)
from executorch.examples.models.muse_glimmer.model.torchao_8da4w_reference import (
    Int4WeightInt8ActTensor,
    quantize_per_token_int8,
)
from executorch.examples.models.muse_glimmer.source_transformations.torchao_8da4w import (
    replace_8da4w_weights,
)
from executorch.exir import EdgeCompileConfig, to_edge
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.extension.llm.cache.reference_cache import (
    CacheConfig,
    LayerPolicy,
    SequenceReferenceCache,
)
from executorch.extension.llm.cache.update_and_attend import REGISTRY

CONFIG = MuseGlimmerConfig(
    dim=256,
    n_layers=4,
    n_heads=4,
    n_kv_heads=2,
    head_dim=64,
    ffn_dim_multiplier=2.0,
    vocab_size=256,
    global_attn_cfg="[16,16,16,0]",
    max_seq_len=64,
)
# qkv_proj, o_proj and down_proj per layer, and the lm_head.
LINEARS = 3 * CONFIG.n_layers + 1
MAX_STEP = 16
TOKENS = torch.randint(
    0, CONFIG.vocab_size, (1, 13), generator=torch.Generator().manual_seed(3)
)


def write_checkpoint(path, group_size=256):
    """Random weights packed by `_quantize_ptq._pack`; FP32 norm gains near 1."""
    generator = torch.Generator().manual_seed(0)
    state = {}
    with torch.device("meta"):
        shapes = {k: p.shape for k, p in MuseGlimmerModel(CONFIG).named_parameters()}
    for name, shape in shapes.items():
        if len(shape) == 2:
            weight = torch.randn(*shape, generator=generator) * 0.05
            state[name] = Int4WeightInt8ActTensor(
                **_pack(weight, group_size), group_size=group_size
            )
        else:
            state[name] = 1 + 0.1 * torch.randn(*shape, generator=generator)
    torch.save(state, os.path.join(path, "model.pt"))
    with open(os.path.join(path, "params.json"), "w") as f:
        json.dump(asdict(CONFIG), f)


def unpack(codes):
    """Canonical packed codes [N, K/2] (element 2m in the low nibble of byte
    m) -> codes [N, K]."""
    return torch.stack([codes & 15, codes >> 4], -1).flatten(-2)


def unpack_kernel_layout(qdata):
    """``pack_q4_zpf16_linear`` codes [N, K/2] (byte j of each 256-column block
    holds codes j and j + 128) -> codes [N, K]."""
    blocks = qdata.unflatten(-1, (-1, 128))
    return torch.cat([blocks & 15, blocks >> 4], -1).flatten(-2)


def exact_w4a8(x, q, scale, offset):
    """FP64 [..., N]: the shared activation formula times the weight's codes
    ``q`` [N, K], each group's integer dot exact; and the bound of the
    kernels' FP32 residual, a_scale * sum_g |scale * (offset + 8) * asum|."""
    act_codes, act_scale = quantize_per_token_int8(x)
    groups = (scale.shape[1], q.shape[1] // scale.shape[1])
    a = act_codes.double().unflatten(-1, groups)
    dots = torch.einsum("...gk,ngk->...ng", a, q.double().unflatten(-1, groups))
    sums = a.sum(-1).unsqueeze(-2)
    y = (scale.double() * (dots + offset.double() * sums)).sum(-1)
    centered = (scale.double() * (offset.double() + 8)).abs()
    residual = (sums.abs() * centered).sum(-1)
    return act_scale.double() * y, act_scale.double() * residual


def exact_linear(x, codes, scale, offset):
    """The shared activation formula and the exact integer W4A8 product,
    rounded once to BF16."""
    return exact_w4a8(x, unpack(codes), scale, offset)[0].bfloat16()


def silu_mul(y):
    half = y.shape[-1] // 2
    return F.silu(y[..., :half]) * y[..., half:]


def exact_gated_linear(x, codes, scale, offset):
    return silu_mul(exact_linear(x, codes, scale, offset))


def bf16_linear(x, codes, scale, offset):
    """The eager reference tensors' math: the quantize-dequantized activation
    and the reconstructed weight rounded to BF16, one rounding of their
    product."""
    act_codes, act_scale = quantize_per_token_int8(x)
    a = (act_codes * act_scale).bfloat16().double()
    groups = (scale.shape[1], codes.shape[1] * 2 // scale.shape[1])
    q = unpack(codes).float().unflatten(-1, groups)
    w = (q + offset.float()[..., None]) * scale.float()[..., None]
    return (a @ w.flatten(-2).bfloat16().double().T).bfloat16()


def bf16_gated_linear(x, codes, scale, offset):
    return silu_mul(bf16_linear(x, codes, scale, offset))


def relative_error(actual, expected):
    return float((actual.float() - expected.float()).norm() / expected.float().norm())


# The CUDA tests import the Triton kernels inside them, so hosts without Triton
# (macOS) collect this file and run its validation tests.
HAS_TRITON = importlib.util.find_spec("triton") is not None
requires_cuda_and_triton = unittest.skipUnless(
    torch.cuda.is_available() and HAS_TRITON, "requires CUDA and Triton"
)


@requires_cuda_and_triton
class Cuda8da4wTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.ckpt = cls.tmp.name
        write_checkpoint(cls.ckpt)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        """Prefill and decode logits of the eager reference tensors and of the
        same checkpoint through the shared transform with the exact integer
        W4A8 math, and with the reference tensors' BF16 math."""
        self.reference = self.load().cuda()
        self.exact = self.load(exact_linear, exact_gated_linear).cuda()
        self.expected = {
            name: self.logits(model)
            for name, model in (
                ("reference", self.reference),
                ("exact", self.exact),
                ("bf16", self.load(bf16_linear, bf16_gated_linear).cuda()),
            )
        }

    def load(self, linear=None, gated_linear=None):
        model, _ = load_torchao_model(self.ckpt, max_seq_len=CONFIG.max_seq_len)
        if linear is not None:
            replace_8da4w_weights(
                model,
                packed_linear=linear,
                quantize_activations=False,
                packed_gated_linear=gated_linear,
            )
        return model

    @staticmethod
    def logits(model):
        with torch.no_grad():
            return (
                model(TOKENS[:, :12].cuda(), torch.arange(12, device="cuda"))[0],
                model(TOKENS[:, 12:].cuda(), torch.tensor([12], device="cuda"))[0],
            )

    def check_logits(self, logits, expected):
        """A sanity bound. The kernels are checked per linear on the model's
        real inputs; end to end, this tiny random model amplifies one-ulp BF16
        differences in a linear's output, through the INT8 codes they flip
        downstream, to up to 3% of the logits, and the BF16 roundings of the
        reference move them by 6% (prefill) and 10% (decode)."""
        for actual, want in zip(logits, expected):
            self.assertLess(relative_error(actual, want), 0.1)

    def test_transform_reproduces_the_reference(self):
        """The shared transform with the reference tensors' BF16 math, the
        CUDA call's hooks included, reproduces the eager reference model: the
        transform keeps the model's structure (norms, gating, embedding)."""
        for actual, want in zip(self.expected["bf16"], self.expected["reference"]):
            self.assertLessEqual(relative_error(actual, want), 1e-6)

    def cuda_model(self):
        from executorch.examples.models.muse_glimmer.source_transformations.cuda import (
            replace_8da4w_weights_for_cuda,
        )

        model, _ = load_torchao_model(self.ckpt, max_seq_len=CONFIG.max_seq_len)
        replace_8da4w_weights_for_cuda(model)
        return model.cuda()

    def test_linears_on_real_inputs(self):
        """On every linear's real input (qkv after its norm, o_proj after the
        sigmoid gate, gate/up after the MLP norm, down_proj after
        silu(gate) * up, the lm_head after the output norm), the INT8 codes
        and scales are bitwise the shared formula's, and the output is the
        exact integer W4A8 result within BF16 output rounding plus the
        kernels' FP32 residual and accumulation slack."""
        from executorch.backends.cuda import (
            q4_zpf16_a8_linear as q4_zpf16_a8_linear_module,
        )
        from executorch.backends.cuda.triton.kernels.int8_act_quant import (
            int8_act_quant,
        )

        inputs = {"linear": [], "gated": []}

        def recording(kind, op):
            def record(x, qdata, scale, offset):
                y = op(x, qdata, scale, offset)
                inputs[kind].append((x, qdata, scale, offset, y))
                return y

            return record

        with (
            patch.object(
                q4_zpf16_a8_linear_module,
                "q4_zpf16_a8_linear",
                recording("linear", q4_zpf16_a8_linear_module.q4_zpf16_a8_linear),
            ),
            patch.object(
                q4_zpf16_a8_linear_module,
                "q4_zpf16_a8_gated_linear",
                recording("gated", q4_zpf16_a8_linear_module.q4_zpf16_a8_gated_linear),
            ),
        ):
            model = self.cuda_model()
        with torch.no_grad():
            model(TOKENS[:, :12].cuda(), torch.arange(12, device="cuda"))
        self.assertEqual(len(inputs["linear"]), LINEARS)
        self.assertEqual(len(inputs["gated"]), CONFIG.n_layers)
        for kind, records in inputs.items():
            for x, qdata, scale, offset, y in records:
                self.assertEqual(x.dtype, torch.bfloat16)
                flat = x.reshape(-1, x.shape[-1])
                codes, a_scale, _ = int8_act_quant(flat, x.shape[-1] // scale.shape[1])
                expected_codes, expected_scale = quantize_per_token_int8(flat)
                self.assertTrue(torch.equal(codes, expected_codes.to(torch.int8)))
                self.assertTrue(torch.equal(a_scale, expected_scale.half().squeeze(-1)))
                exact, residual = exact_w4a8(
                    flat, unpack_kernel_layout(qdata), scale, offset
                )
                if kind == "linear":
                    bound = exact.abs() * 2**-8 + residual * 2**-21
                    bound += exact.abs().amax(0, keepdim=True) * 2**-16
                else:
                    # Gate and up are rounded to BF16 before the gating, as
                    # the unfused linear's output would be.
                    exact = silu_mul(exact.bfloat16().double())
                    bound = exact.abs() * 2**-6 + exact.abs().amax() * 2**-12
                    bound += residual.amax() * 2**-21
                error = (y.reshape(exact.shape).double() - exact).abs()
                self.assertTrue(bool((error <= bound).all()), kind)

    def test_embedding_is_bitwise(self):
        model = self.cuda_model()
        ids = torch.tensor([[0, 5, 255, 17]], device="cuda")
        self.assertTrue(
            torch.equal(model.embed_tokens(ids), self.reference.embed_tokens(ids))
        )

    def test_transformed_model(self):
        model = self.cuda_model()
        norms = [
            m.weight
            for name, m in model.named_modules()
            if name.endswith("norm") and hasattr(m, "weight")
        ]
        self.assertEqual(len(norms), 4 * CONFIG.n_layers + 1)
        self.assertTrue(all(w.dtype == torch.float32 for w in norms))
        with torch.no_grad():
            prefill = model(TOKENS[:, :12].cuda(), torch.arange(12, device="cuda"))
            decode = model(TOKENS[:, 12:].cuda(), torch.tensor([12], device="cuda"))
        self.check_logits((prefill[0], decode[0]), self.expected["exact"])

    def run_offgraph(self, model, prefill, decode):
        """A 12-token prefill and a decode over a fresh reference cache."""
        # The reference cache allocates its history on the default device.
        with torch.device("cuda"):
            cache = SequenceReferenceCache(
                CacheConfig(
                    n_layers=CONFIG.n_layers,
                    n_kv_heads=CONFIG.n_kv_heads,
                    head_dim=CONFIG.head_dim,
                    capacity=CONFIG.max_seq_len,
                    layers=tuple(
                        (
                            LayerPolicy.ring(layer.self_attn.window_size)
                            if layer.self_attn.is_sliding
                            else LayerPolicy.flat()
                        )
                        for layer in model.layers
                    ),
                )
            )
        key = f"muse-8da4w-cuda-{id(cache)}"
        REGISTRY.install(key, cache)
        self.addCleanup(REGISTRY.uninstall, key)
        positions = torch.arange(12, device="cuda")
        with torch.no_grad(), REGISTRY.active(key):
            return (
                prefill(TOKENS[:, :12].cuda(), positions, positions),
                decode(
                    TOKENS[:, 12:].cuda(),
                    torch.tensor([12], device="cuda"),
                    torch.tensor([0], device="cuda"),
                ),
            )

    def test_offgraph_programs_run_prefill_and_decode(self):
        """The exported off-graph step programs, run over the reference
        cache, match the exact integer W4A8 model run off the graph eagerly
        (the off-graph attention rounds differently from the in-graph one)."""
        from executorch.examples.models.muse_glimmer.source_transformations.cuda import (
            enable_offgraph_kv_cache,
        )

        exact = copy.deepcopy(self.exact)
        enable_offgraph_kv_cache(exact, MAX_STEP)
        step = types.MethodType(step_forward, exact)
        expected = self.run_offgraph(exact, step, step)
        model = self.cuda_model()
        enable_offgraph_kv_cache(model, MAX_STEP)
        width = torch.export.Dim("width", min=5, max=MAX_STEP)
        rows = torch.export.Dim("rows", min=1, max=MAX_STEP)
        with (
            common.BoundMethodForward(model, types.MethodType(step_forward, model)),
            torch.no_grad(),
        ):
            others = torch.export.export(
                model,
                (
                    torch.zeros((1, MAX_STEP), dtype=torch.long, device="cuda"),
                    torch.arange(MAX_STEP, device="cuda"),
                    torch.zeros(5, dtype=torch.long, device="cuda"),
                ),
                dynamic_shapes=({1: width}, {0: width}, {0: rows}),
                strict=True,
            ).module()
            decode = torch.export.export(
                model,
                (
                    torch.zeros((1, 1), dtype=torch.long, device="cuda"),
                    torch.zeros(1, dtype=torch.long, device="cuda"),
                    torch.zeros(1, dtype=torch.long, device="cuda"),
                ),
                strict=True,
            ).module()
        self.check_logits(self.run_offgraph(model, others, decode), expected)

    def test_q4_gs32_zpf16_store_takes_over_the_global_layers_k_norm(self):
        """With 8da4w weights, each global (NoPE) layer still computes the K
        norm, head transposes and projection columns the q4_gs32_zpf16 off-graph store
        takes over, in the edge program the CUDA partitioner keeps whole."""
        from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
        from executorch.backends.cuda.passes.lower_offgraph_kv import _store_prologue
        from executorch.examples.models.muse_glimmer.source_transformations.cuda import (
            enable_offgraph_kv_cache,
        )

        model = self.cuda_model()
        enable_offgraph_kv_cache(model, MAX_STEP)
        with (
            common.BoundMethodForward(model, types.MethodType(step_forward, model)),
            torch.no_grad(),
        ):
            program = torch.export.export(
                model,
                (
                    torch.zeros((1, 4), dtype=torch.long, device="cuda"),
                    torch.arange(4, device="cuda"),
                    torch.zeros(4, dtype=torch.long, device="cuda"),
                ),
                strict=True,
            )
        preserved, _ = CudaPartitioner([]).ops_to_not_decompose(program)
        edge = to_edge(
            program,
            compile_config=EdgeCompileConfig(
                _check_ir_validity=False, preserve_ops=preserved
            ),
        ).exported_program()
        target = exir_ops.edge.kvcache.update_and_attend.default
        prologues = [_store_prologue(n) for n in edge.graph.nodes if n.target == target]
        self.assertEqual(CONFIG.n_layers, len(prologues))
        self.assertTrue(any(p is not None for p in prologues))
        for layer, prologue in zip(model.layers, prologues):
            attn = layer.self_attn
            if attn.use_rope:
                self.assertIsNone(prologue)
                continue
            self.assertEqual(CONFIG.norm_eps, prologue.k_norm_eps)
            # K and V are read in place from the fused [q; k; v; og] projection.
            self.assertTrue(attn.fuse_qkv and not attn.fuse_qko)
            k_end = attn.q_dim + attn.kv_dim
            self.assertEqual((attn.q_dim, k_end, attn.n_kv_heads), prologue.k_cols)
            self.assertEqual(
                (k_end, k_end + attn.kv_dim, attn.n_kv_heads), prologue.v_cols
            )


@requires_cuda_and_triton
class Cuda8da4wExportTest(unittest.TestCase):
    def test_single_sequence_export(self):
        """Every linear quantizes its input once and runs the kernel of its
        method's M bound; nothing dequantizes a weight; norm gains stay FP32."""
        from executorch.exir.lowered_backend_module import get_lowered_submodules

        with (
            tempfile.TemporaryDirectory() as ckpt,
            tempfile.TemporaryDirectory() as out,
        ):
            write_checkpoint(ckpt)
            model, config = load_torchao_model(ckpt, max_seq_len=CONFIG.max_seq_len)
            program = export_cuda_batching(
                model,
                config,
                out,
                max_step_tokens=MAX_STEP,
                max_cells=MAX_STEP + 1,
                forward_sizes=(1, 4),
                device_sampling=False,
                kv_layout="sequence",
                max_kv_seqs=1,
            )
            self.assertTrue(os.path.exists(os.path.join(out, "model.pte")))
        kernels = {
            "forward_1": ("q4_zpf16_a8_gemv", "q4_zpf16_a8_gate_up_gemv"),
            "forward_4": ("q4_zpf16_a8_gemm_m4", "q4_zpf16_a8_gate_up_m4"),
            "forward_others": ("q4_zpf16_a8_gemm_m16", "q4_zpf16_a8_gate_up_m16"),
        }
        for name, (linear, gated) in kernels.items():
            (lowered,) = get_lowered_submodules(
                program.exported_program(name).graph_module
            )
            inner = lowered[1].original_module
            ops = {}
            for node in inner.graph.nodes:
                op = re.search(r"triton\W+(\w+)", str(node.target))
                if op:
                    ops[op.group(1)] = ops.get(op.group(1), 0) + 1
            self.assertEqual(
                ops,
                {
                    "q4_zpf16_embedding": 1,
                    "int8_act_quant": LINEARS + CONFIG.n_layers,
                    linear: LINEARS,
                    gated: CONFIG.n_layers,
                },
                name,
            )
            self.assertFalse(
                any(
                    "dequantize_int4_tensor" in str(n.target) for n in inner.graph.nodes
                )
            )
            norms = {
                k: v for k, v in inner.state_dict.items() if k.endswith("norm.weight")
            }
            self.assertEqual(len(norms), 4 * CONFIG.n_layers + 1, name)
            self.assertTrue(all(v.dtype == torch.float32 for v in norms.values()))

    def test_single_sequence_q4_gs32_zpf16_kv_export(self):
        """With 8da4w weights the full-attention layers store q4_gs32_zpf16 K/V: every
        forward's manifest names them, and the program publishes them."""
        from executorch.backends.cuda.passes.lower_offgraph_kv import (
            OFFGRAPH_KV_COMPILE_SPEC,
        )
        from executorch.exir.lowered_backend_module import get_lowered_submodules
        from executorch.extension.llm.export.model_metadata import (
            OFFGRAPH_KV_FORMATS,
            OFFGRAPH_KV_FORMATS_METHOD,
        )
        from executorch.runtime import Runtime, Verification

        with (
            tempfile.TemporaryDirectory() as ckpt,
            tempfile.TemporaryDirectory() as out,
        ):
            write_checkpoint(ckpt)
            model, config = load_torchao_model(ckpt, max_seq_len=CONFIG.max_seq_len)
            kv_dtypes = [
                "bf16" if CONFIG.layer_window_size(i) else "q4_gs32_zpf16"
                for i in range(CONFIG.n_layers)
            ]
            self.assertEqual({"bf16", "q4_gs32_zpf16"}, set(kv_dtypes))
            program = export_cuda_batching(
                model,
                config,
                out,
                max_step_tokens=MAX_STEP,
                max_cells=MAX_STEP + 1,
                forward_sizes=(1, 4),
                device_sampling=False,
                kv_layout="sequence",
                max_kv_seqs=1,
                kv_cache_dtype="q4_gs32_zpf16",
            )
            for name in ("forward_1", "forward_4", "forward_others"):
                (lowered,) = get_lowered_submodules(
                    program.exported_program(name).graph_module
                )
                specs = {spec.key: spec.value for spec in lowered[1].compile_specs}
                manifest = json.loads(specs[OFFGRAPH_KV_COMPILE_SPEC])
                self.assertEqual(
                    kv_dtypes, [layer["kv_dtype"] for layer in manifest["layers"]]
                )
                # Exactly the layers whose cache keeps the whole history.
                self.assertEqual(
                    [dtype == "q4_gs32_zpf16" for dtype in kv_dtypes],
                    [layer["policy"] == "flat" for layer in manifest["layers"]],
                )
            loaded = Runtime.get().load_program(
                os.path.join(out, "model.pte"), verification=Verification.Minimal
            )
            formats = loaded.load_method(OFFGRAPH_KV_FORMATS_METHOD).execute([])[0]
            self.assertEqual(
                formats.tolist(), [OFFGRAPH_KV_FORMATS[d] for d in kv_dtypes]
            )


class Cuda8da4wValidationTest(unittest.TestCase):
    def test_validation(self):
        validate = common.validate_torchao_export
        validate("cuda", torch.bfloat16, use_offgraph_kv_cache=True)
        validate("mlx", torch.bfloat16, use_offgraph_kv_cache=True, vision=True)
        with self.assertRaisesRegex(ValueError, "use-offgraph-kv-cache"):
            validate("cuda", torch.bfloat16, use_offgraph_kv_cache=False)
        with self.assertRaisesRegex(ValueError, "bfloat16"):
            validate("cuda", torch.float16, use_offgraph_kv_cache=True)
        for option in ("dflash", "vision"):
            with self.assertRaisesRegex(NotImplementedError, "text decoder only"):
                validate(
                    "cuda", torch.bfloat16, use_offgraph_kv_cache=True, **{option: True}
                )

    @unittest.skipUnless(HAS_TRITON, "export_cuda_batching imports Triton kernels")
    def test_export_rejects_vision_and_dflash(self):
        with tempfile.TemporaryDirectory() as ckpt:
            write_checkpoint(ckpt)
            model, config = load_torchao_model(ckpt, max_seq_len=CONFIG.max_seq_len)
            options = {"max_step_tokens": MAX_STEP, "max_cells": MAX_STEP + 1}
            for extra in (
                {"vision_model": torch.nn.Identity(), "pos_embed_table": torch.ones(1)},
                {"dflash_draft": torch.nn.Identity()},
            ):
                with self.assertRaisesRegex(NotImplementedError, "text decoder only"):
                    export_cuda_batching(
                        copy.deepcopy(model), config, ckpt, **options, **extra
                    )

    def test_cli_rejects_in_graph_and_vision(self):
        for extra, message in (
            ([], "requires --use-offgraph-kv-cache"),
            (
                ["--use-offgraph-kv-cache", "--mmproj", "vision.gguf"],
                "text decoder only",
            ),
        ):
            argv = ["export_solo", "--torchao", "ckpt", "--backend", "cuda", *extra]
            stderr = io.StringIO()
            with (
                patch("sys.argv", argv),
                contextlib.redirect_stderr(stderr),
                self.assertRaises(SystemExit),
            ):
                main()
            self.assertIn("--torchao: TorchAO 8da4w", stderr.getvalue())
            self.assertIn(message, stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
