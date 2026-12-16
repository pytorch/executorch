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
from dataclasses import replace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from executorch.examples.models.muse_glimmer.export import common
from executorch.examples.models.muse_glimmer.export.export_solo import (
    export_cuda_batching,
    main,
    step_forward,
)
from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import (
    load_torchao_model,
)
from executorch.examples.models.muse_glimmer.model.model import MuseGlimmerConfig
from executorch.examples.models.muse_glimmer.model.torchao_8da4w_reference import (
    quantize_per_token_int8,
)
from executorch.examples.models.muse_glimmer.source_transformations.torchao_8da4w import (
    replace_8da4w_weights,
)
from executorch.examples.models.muse_glimmer.tests.torchao_8da4w_fixture import (
    write_8da4w_checkpoint,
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
        write_8da4w_checkpoint(cls.ckpt, CONFIG)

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
            write_8da4w_checkpoint(ckpt, CONFIG)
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
            write_8da4w_checkpoint(ckpt, CONFIG)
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

    def test_dflash_draft_export(self):
        """A DFlash draft traces the target's packed 8da4w embedding and output
        head, which the target forwards share; a q4_gs32_zpf16 target cache
        leaves the draft's cache BF16."""
        from executorch.backends.cuda.cuda_weight_collector import (
            decode_cuda_aoti_metadata,
        )
        from executorch.backends.cuda.passes.lower_offgraph_kv import (
            OFFGRAPH_KV_COMPILE_SPEC,
        )
        from executorch.examples.models.muse_glimmer.model.dflash_model import (
            DFlashConfig,
            DFlashDraftModel,
        )
        from executorch.exir.lowered_backend_module import get_lowered_submodules

        draft_config = DFlashConfig(
            dim=CONFIG.dim,
            n_layers=1,
            n_heads=4,
            n_kv_heads=2,
            head_dim=64,
            ffn_dim=256,
            vocab_size=CONFIG.vocab_size,
            block_size=4,
            target_layers=[1, 3],
            mask_token_id=CONFIG.vocab_size - 1,
            max_seq_len=CONFIG.max_seq_len,
        )
        for kv_cache_dtype in ("bf16", "q4_gs32_zpf16"):
            with (
                self.subTest(kv_cache_dtype=kv_cache_dtype),
                tempfile.TemporaryDirectory() as ckpt,
                tempfile.TemporaryDirectory() as out,
            ):
                write_8da4w_checkpoint(ckpt, CONFIG)
                # As export_dflash.py loads it.
                model, config = load_torchao_model(
                    ckpt, max_seq_len=CONFIG.max_seq_len, defer_runtime_buffers=True
                )
                model.activation_dtype = torch.bfloat16
                torch.manual_seed(0)
                draft = DFlashDraftModel(draft_config, max_context_length=32)
                program = export_cuda_batching(
                    model,
                    config,
                    out,
                    max_step_tokens=MAX_STEP,
                    max_cells=MAX_STEP + 1,
                    forward_sizes=(1, 4),
                    device_sampling=False,
                    dflash_draft=draft.to(torch.bfloat16).eval(),
                    max_draft_owners=1,
                    kv_layout="sequence",
                    max_kv_seqs=1,
                    kv_cache_dtype=kv_cache_dtype,
                )
                self.assertTrue(os.path.exists(os.path.join(out, "model.pte")))
                weights = {}
                for name in ("forward_1", "forward_others", "draft_forward"):
                    (lowered,) = get_lowered_submodules(
                        program.exported_program(name).graph_module
                    )
                    inner = lowered[1].original_module
                    ops = {
                        op.group(1)
                        for node in inner.graph.nodes
                        if (op := re.search(r"triton\W+(\w+)", str(node.target)))
                    }
                    self.assertTrue(
                        {"q4_zpf16_embedding", "int8_act_quant"} <= ops, name
                    )
                    self.assertFalse(
                        any(
                            "dequantize_int4_tensor" in str(n.target)
                            for n in inner.graph.nodes
                        ),
                        name,
                    )
                    weights[name] = {
                        entry.fqn: entry.storage_key
                        for entry in decode_cuda_aoti_metadata(
                            lowered[1].processed_bytes
                        ).entries
                        if entry.fqn.startswith(("embed_tokens.", "lm_head."))
                    }
                    specs = {s.key: s.value for s in lowered[1].compile_specs}
                    layers = json.loads(specs[OFFGRAPH_KV_COMPILE_SPEC])["layers"]
                    dtypes = {layer.get("kv_dtype", "bf16") for layer in layers}
                    if name == "draft_forward" or kv_cache_dtype == "bf16":
                        self.assertEqual(dtypes, {"bf16"}, name)
                    else:
                        self.assertIn("q4_gs32_zpf16", dtypes, name)
                # One copy of the packed embedding and output head.
                self.assertEqual(
                    {fqn.split(".")[0] for fqn in weights["draft_forward"]},
                    {"embed_tokens", "lm_head"},
                )
                self.assertEqual(weights["forward_1"], weights["draft_forward"])
                self.assertEqual(weights["forward_others"], weights["draft_forward"])


def _export_dense_mask_vision(vision, table, out):
    """A vision-only CUDA program taking the encoder's two dense masks, as
    exports before key ranges did."""
    from executorch.backends.cuda.cuda_backend import CudaBackend
    from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
    from executorch.exir import ExecutorchBackendConfig, to_edge_transform_and_lower
    from executorch.exir.passes import MemoryPlanningPass

    program = to_edge_transform_and_lower(
        {"vision_encoder": common.export_vision_encoder(vision, table, 128)},
        partitioner={
            "vision_encoder": [
                CudaPartitioner(
                    [CudaBackend.generate_method_name_compile_spec("vision_encoder")]
                )
            ]
        },
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
        constant_methods={"get_max_vision_patches": 128},
    ).to_executorch(
        ExecutorchBackendConfig(
            memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False)
        )
    )
    common.save_pte(program, out, table)


def assert_embedding_residency(test, program, *, device):
    """Where the vision methods keep their rows: on the device, assembled there
    for ``forward_from_embeddings``, or on the host."""
    from executorch.exir.schema import DeviceType

    plans = {plan.name: plan for plan in program.executorch_program.execution_plan}

    def placement(name, values):
        plan = plans[name]
        infos = [plan.values[i].val.extra_tensor_info for i in values(plan)]
        return [info.device_type if info else DeviceType.CPU for info in infos]

    rows = DeviceType.CUDA if device else DeviceType.CPU
    test.assertEqual(
        placement("forward_from_embeddings", lambda plan: plan.inputs), [rows] * 3
    )
    test.assertEqual(
        placement("embed_text", lambda plan: plan.inputs), [DeviceType.CPU]
    )
    for name in ("embed_text", "vision_encoder"):
        test.assertEqual(placement(name, lambda plan: plan.outputs), [rows], name)


@requires_cuda_and_triton
class Cuda8da4wVisionTest(unittest.TestCase):
    def test_vision_export_shares_decoder_weights_and_cache(self):
        from executorch.backends.cuda.cuda_weight_collector import (
            decode_cuda_aoti_metadata,
        )
        from executorch.backends.cuda.passes.lower_offgraph_kv import (
            OFFGRAPH_KV_COMPILE_SPEC,
            OFFGRAPH_KV_STEP_WIDTH_COMPILE_SPEC,
        )
        from executorch.examples.models.muse_glimmer.vision.precompute import (
            MuseGlimmerVisionConfig,
        )
        from executorch.exir.scalar_type import ScalarType

        # The native CUDA test consumes serving-compatible artifacts in OSS CI.
        # The export test also runs independently of a linked CUDA runtime.
        native_dir = os.environ.get("ET_MUSE_8DA4W_VISION_DIR")
        for with_draft in (False, True):
            with self.subTest(
                with_draft=with_draft
            ), tempfile.TemporaryDirectory() as tmp:
                out = tmp
                if native_dir:
                    out = os.path.join(native_dir, "dflash2" if with_draft else "solo")
                    os.makedirs(out, exist_ok=True)
                program = self._export(out, with_draft, serving=bool(native_dir))
                expected = {"vision_encoder", "embed_text", "forward_from_embeddings"}
                self.assertLessEqual(expected, set(program.methods))
                self.assertEqual("draft_forward" in program.methods, with_draft)
                self.assertTrue(os.path.isfile(os.path.join(out, "pos_embed.bin")))

                token = self._delegate(program, "forward_1")
                prefill = self._delegate(program, "forward_from_embeddings")
                embed = self._delegate(program, "embed_text")
                vision = self._delegate(program, "vision_encoder")
                vision_ops = [str(n.target) for n in vision.original_module.graph.nodes]
                self.assertFalse(any("scaled_dot_product" in t for t in vision_ops))
                # The windowed layer attends through the key ranges, the global
                # layer without them.
                attention = [
                    n
                    for n in vision.original_module.graph.nodes
                    if "sdpa_key_ranges" in str(n.target)
                ]
                vision_cfg = MuseGlimmerVisionConfig(n_layers=2)
                self.assertEqual(
                    [n.args[3] is None for n in attention],
                    [vision_cfg.layer_is_global(i) for i in range(2)],
                )
                for node in attention:
                    if node.args[3] is not None:
                        self.assertEqual(node.args[3].op, "placeholder")
                        self.assertEqual(node.args[3].meta["val"].dtype, torch.int32)
                (plan,) = (
                    plan
                    for plan in program.executorch_program.execution_plan
                    if plan.name == "vision_encoder"
                )
                self.assertEqual(len(plan.inputs), 8)
                key_ranges = plan.values[plan.inputs[6]].val
                self.assertEqual(key_ranges.scalar_type, ScalarType.INT)
                self.assertEqual(key_ranges.sizes[1], 2)

                for lowered, op in (
                    (prefill, "triton.int8_act_quant"),
                    (embed, "triton.q4_zpf16_embedding"),
                ):
                    ops = [str(n.target) for n in lowered.original_module.graph.nodes]
                    self.assertTrue(any(op in target for target in ops), ops)
                    self.assertFalse(any("dequantize_int4_tensor" in t for t in ops))
                # The original delegate graph is pre-lowering. Check the packed
                # Q4_1 and Q8_0 buffers in the compiled artifact instead.
                self.assertEqual(
                    {
                        entry.sizes
                        for entry in decode_cuda_aoti_metadata(
                            vision.processed_bytes
                        ).entries
                        if entry.dtype == ScalarType.BYTE
                    },
                    {(64, 3840 if native_dir else 160), (CONFIG.dim, 68)},
                )

                def specs(lowered):
                    return {spec.key: spec.value for spec in lowered.compile_specs}

                cache = specs(prefill)
                registry_key = "llm_cache_registry_key"
                self.assertEqual(cache[OFFGRAPH_KV_STEP_WIDTH_COMPILE_SPEC], b"1:0")
                for lowered in (token, self._delegate(program, "forward_others")):
                    self.assertEqual(
                        specs(lowered)[OFFGRAPH_KV_COMPILE_SPEC],
                        cache[OFFGRAPH_KV_COMPILE_SPEC],
                    )
                    self.assertEqual(
                        specs(lowered).get(registry_key), cache.get(registry_key)
                    )
                manifest = json.loads(cache[OFFGRAPH_KV_COMPILE_SPEC])
                self.assertEqual(manifest["layout"], "batched-sequence")
                self.assertEqual(
                    [layer.get("kv_dtype", "bf16") for layer in manifest["layers"]],
                    ["bf16", "bf16", "bf16", "bf16" if with_draft else "q4_gs32_zpf16"],
                )
                for lowered in (embed, vision):
                    self.assertNotIn(OFFGRAPH_KV_COMPILE_SPEC, specs(lowered))
                draft = None
                if with_draft:
                    draft = self._delegate(program, "draft_forward")
                    self.assertEqual(cache[registry_key], b"muse_glimmer_target")
                    self.assertEqual(specs(draft)[registry_key], b"muse_glimmer_draft")

                self._assert_shared_decoder_weights(token, prefill, embed, draft)
                self.assertTrue(os.path.isfile(os.path.join(out, "aoti_cuda_blob.ptd")))
                self._assert_decoder_outputs(program, with_draft)
                assert_embedding_residency(self, program, device=True)
        if native_dir:
            # The host-embedding ABI of the same models, for the native
            # comparison and as older programs.
            for with_draft in (False, True):
                out = os.path.join(
                    native_dir, "dflash2_host" if with_draft else "solo_host"
                )
                os.makedirs(out, exist_ok=True)
                program = self._export(
                    out, with_draft, serving=True, device_embeddings=False
                )
                self._assert_decoder_outputs(program, with_draft)
                assert_embedding_residency(self, program, device=False)

    @staticmethod
    def _delegate(program, method):
        from executorch.exir.lowered_backend_module import get_lowered_submodules

        ep = program.exported_program(method)
        ((_, lowered, _),) = get_lowered_submodules(ep.graph_module)
        return lowered

    def _assert_shared_decoder_weights(self, token, prefill, embed, draft):
        from executorch.backends.cuda.cuda_weight_collector import (
            decode_cuda_aoti_metadata,
        )

        def weights(lowered, prefix):
            return {
                entry.fqn: entry.storage_key
                for entry in decode_cuda_aoti_metadata(lowered.processed_bytes).entries
                if entry.fqn.startswith(prefix)
            }

        for prefix, other in (("lm_head.", prefill), ("embed_tokens.", embed)):
            shared = weights(token, prefix)
            self.assertTrue(shared)
            self.assertEqual(weights(other, prefix), shared)
            if draft is not None:
                self.assertEqual(weights(draft, prefix), shared)

    def _assert_decoder_outputs(self, program, with_draft):
        from executorch.exir.scalar_type import ScalarType
        from executorch.exir.schema import DeviceType

        plans = {plan.name: plan for plan in program.executorch_program.execution_plan}

        def placement(name):
            plan = plans[name]
            infos = [
                plan.values[output].val.extra_tensor_info for output in plan.outputs
            ]
            return [
                (info.device_type, info.device_index) if info else (DeviceType.CPU, 0)
                for info in infos
            ]

        for name, width in (
            ("forward_1", 1),
            ("forward_from_embeddings", MAX_STEP),
        ):
            plan = plans[name]
            self.assertEqual(len(plan.outputs), 2 if with_draft else 1)
            if with_draft:
                taps = plan.values[plan.outputs[1]].val
                self.assertEqual(tuple(taps.sizes), (1, width, 2 * CONFIG.dim))
                self.assertEqual(taps.scalar_type, ScalarType.BFLOAT16)
        # forward_from_embeddings returns its logits and taps where the token
        # forwards return theirs.
        for name in ("forward_others", "forward_from_embeddings"):
            self.assertEqual(placement(name), placement("forward_1"))

    @staticmethod
    def _export(out, with_draft, *, serving=False, device_embeddings=True):
        from executorch.examples.models.gemma4_31b.cuda_packers import (
            convert_quantized_tensors_for_cuda,
        )
        from executorch.examples.models.muse_glimmer.model.dflash_model import (
            DFlashConfig,
            DFlashDraftModel,
        )
        from executorch.examples.models.muse_glimmer.model.vision_tower import (
            MuseGlimmerVisionEncoder,
        )
        from executorch.examples.models.muse_glimmer.vision.precompute import (
            MuseGlimmerVisionConfig,
            precompute_vision_inputs,
        )
        from executorch.extension.llm.export.gguf import ExportableGGUFTensor

        # The production factory requires the existing image-token IDs and the
        # host vision input widths. Keep the decoder and vision depth tiny.
        # CUDA sequence pools start at 512 rows by default. The active request
        # in the native smoke test still uses a short context.
        fixture_config = (
            replace(CONFIG, vocab_size=200192, max_seq_len=512) if serving else CONFIG
        )
        write_8da4w_checkpoint(out, fixture_config, vocab_tile_rows=CONFIG.vocab_size)
        model, config = load_torchao_model(
            out,
            max_seq_len=fixture_config.max_seq_len,
            defer_runtime_buffers=with_draft,
        )
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1)
            # One sparse layer, then the global last layer.
            vision_cfg = MuseGlimmerVisionConfig(
                n_layers=2,
                mlp_hidden=64,
                adapter_dim=64,
                hidden_size=config.dim,
            )
            if not serving:
                vision_cfg = replace(
                    vision_cfg,
                    patch_size=4,
                    pos_emb_grid_h=8,
                    pos_emb_grid_w=8,
                    latent_dim=64,
                    n_heads=2,
                    encoder_output_dim=256,
                )
            vision = MuseGlimmerVisionEncoder(vision_cfg).to(torch.bfloat16).eval()
            table = (
                torch.randn(
                    vision_cfg.pos_emb_grid_h * vision_cfg.pos_emb_grid_w,
                    vision_cfg.latent_dim,
                    dtype=torch.bfloat16,
                )
                * 0.01
            )
            for linear, fmt, block_bytes, header in (
                (vision.adapter_fc, "q4_1", 20, (0.01, -0.08)),
                (vision.vision_proj, "q8_0", 34, (0.001,)),
            ):
                raw = torch.randint(
                    256,
                    (linear.out_features, linear.in_features // 32, block_bytes),
                    dtype=torch.uint8,
                )
                header_bytes = torch.tensor(header, dtype=torch.float16).view(
                    torch.uint8
                )
                raw[..., : header_bytes.numel()] = header_bytes
                linear.weight = torch.nn.Parameter(
                    ExportableGGUFTensor.from_raw(raw.flatten(1), fmt),
                    requires_grad=False,
                )
            convert_quantized_tensors_for_cuda(vision)
            if serving:
                # The native test's images: 2x4 patches in one window, and 2x34
                # and 34x2 patches across two windows of 64 and 4 patches, side
                # by side and stacked. A 34x66 grid, with windows split in both
                # directions, checks only preprocessing: it exceeds the encoder's
                # patch limit.
                pattern = torch.arange(476 * 924 * 3, dtype=torch.int64) * 37 % 256
                for name, image, encode in (
                    ("vision_reference", torch.full((3, 28, 56), 127.0), True),
                    (
                        "vision_reference_wide",
                        pattern[: 28 * 476 * 3].view(28, 476, 3).permute(2, 0, 1),
                        True,
                    ),
                    (
                        "vision_reference_tall",
                        pattern[: 28 * 476 * 3].view(476, 28, 3).permute(2, 0, 1),
                        True,
                    ),
                    (
                        "vision_reference_split",
                        pattern.view(476, 924, 3).permute(2, 0, 1),
                        False,
                    ),
                ):
                    inputs = precompute_vision_inputs(
                        (image.float() / 255 - 0.5) / 0.5, table, vision_cfg
                    )
                    if encode:
                        with torch.no_grad():
                            expected = vision(*inputs.as_args()).float().contiguous()
                        expected.numpy().tofile(os.path.join(out, f"{name}.bin"))
                    for field, tensor in (
                        ("key_ranges", inputs.key_ranges),
                        ("sparse_perm", inputs.sparse_perm),
                        ("inv_perm", inputs.inv_perm),
                        ("pixel_perm", inputs.pixel_perm),
                    ):
                        tensor.numpy().tofile(os.path.join(out, f"{name}_{field}.bin"))
                if not with_draft and device_embeddings:
                    _export_dense_mask_vision(
                        vision, table, os.path.join(out, "vision_masks")
                    )
            draft = None
            if with_draft:
                model.activation_dtype = torch.bfloat16
                draft_cfg = DFlashConfig(
                    dim=config.dim,
                    n_layers=1,
                    n_heads=config.n_heads,
                    n_kv_heads=config.n_kv_heads,
                    head_dim=config.head_dim,
                    ffn_dim=config.dim,
                    vocab_size=config.vocab_size,
                    block_size=4,
                    target_layers=[1, 3],
                    mask_token_id=config.vocab_size - 1,
                    max_seq_len=config.max_seq_len,
                    conv_kernel_size=3,
                    conv_group_size=32,
                    selector_rank=8,
                    selector_top_k=8,
                )
                draft = DFlashDraftModel(draft_cfg, max_context_length=32)
                draft = draft.to(torch.bfloat16).eval()
        return export_cuda_batching(
            model,
            config,
            out,
            max_step_tokens=MAX_STEP,
            max_cells=MAX_STEP + 1,
            forward_sizes=(1, 4),
            device_sampling=with_draft,
            dflash_draft=draft,
            max_draft_owners=1,
            vision_model=vision,
            pos_embed_table=table,
            max_vision_patches=128 if serving else 64,
            kv_layout="sequence",
            max_kv_seqs=1,
            kv_cache_dtype="bf16" if with_draft else "q4_gs32_zpf16",
            device_embeddings=device_embeddings,
        )


class Cuda8da4wValidationTest(unittest.TestCase):
    def test_validation(self):
        validate = common.validate_torchao_export
        for backend in ("cuda", "mlx"):
            validate(backend, torch.bfloat16, use_offgraph_kv_cache=True)
        with self.assertRaisesRegex(ValueError, "use-offgraph-kv-cache"):
            validate("cuda", torch.bfloat16, use_offgraph_kv_cache=False)
        with self.assertRaisesRegex(ValueError, "bfloat16"):
            validate("cuda", torch.float16, use_offgraph_kv_cache=True)
        with self.assertRaisesRegex(NotImplementedError, "cpu"):
            validate("cpu", torch.bfloat16, use_offgraph_kv_cache=True)

    def test_cli_rejects_in_graph_vision(self):
        argv = [
            "export_solo",
            "--torchao",
            "target",
            "--backend",
            "cuda",
            "--mmproj",
            "vision.gguf",
        ]
        stderr = io.StringIO()
        with (
            patch("sys.argv", argv),
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit),
        ):
            main()
        self.assertIn("--torchao: TorchAO 8da4w", stderr.getvalue())
        self.assertIn("requires --use-offgraph-kv-cache", stderr.getvalue())

    def test_solo_cli_routes_vision_to_cuda_batching(self):
        from executorch.examples.models.muse_glimmer.export import export_solo
        from executorch.examples.models.muse_glimmer.loaders import checkpoint_loader

        target, vision, table = torch.nn.Identity(), object(), object()
        for host_embeddings in (False, True):
            with self.subTest(host_embeddings=host_embeddings):
                argv = [
                    "export_solo",
                    "--torchao",
                    "target",
                    "--backend",
                    "cuda",
                    "--use-offgraph-kv-cache",
                    "--mmproj",
                    "vision.gguf",
                    "--max-vision-patches",
                    "64",
                    "--kv-layout",
                    "sequence",
                    "--kv-cache-dtype",
                    "q4_gs32_zpf16",
                ] + (["--host-embeddings"] if host_embeddings else [])
                with (
                    patch("sys.argv", argv),
                    patch("torch.cuda.is_available", return_value=True),
                    patch.object(
                        checkpoint_loader,
                        "load_torchao_model",
                        return_value=(target, CONFIG),
                    ),
                    patch.object(
                        checkpoint_loader,
                        "load_mmproj_vision_model",
                        return_value=(vision, table, None),
                    ) as load_vision,
                    patch.object(
                        common, "has_torchao_8da4w_weights", return_value=True
                    ),
                    patch.object(export_solo, "apply_nvfp4_attn_act"),
                    patch.object(export_solo, "export_cuda_batching") as export,
                ):
                    main()
                load_vision.assert_called_once_with(
                    "vision.gguf", backend="cuda", activation_dtype=torch.bfloat16
                )
                export.assert_called_once()
                self.assertEqual(export.call_args.args[:2], (target, CONFIG))
                kwargs = export.call_args.kwargs
                self.assertIs(kwargs["vision_model"], vision)
                self.assertIs(kwargs["pos_embed_table"], table)
                self.assertEqual(kwargs["max_vision_patches"], 64)
                self.assertEqual(kwargs["kv_layout"], "sequence")
                self.assertEqual(kwargs["kv_cache_dtype"], "q4_gs32_zpf16")
                self.assertEqual(kwargs["device_embeddings"], not host_embeddings)

    def test_host_embeddings_needs_a_cuda_batching_vision_export(self):
        argv = [
            "export_solo",
            "--torchao",
            "target",
            "--backend",
            "cuda",
            "--use-offgraph-kv-cache",
            "--host-embeddings",
        ]
        stderr = io.StringIO()
        with (
            patch("sys.argv", argv),
            patch("torch.cuda.is_available", return_value=True),
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit),
        ):
            main()
        self.assertIn("--host-embeddings needs", stderr.getvalue())

    def test_dflash_cli_routes_vision_to_cuda_batching(self):
        from executorch.examples.models.muse_glimmer.export import (
            export_dflash,
            export_solo,
        )
        from executorch.examples.models.muse_glimmer.loaders import (
            checkpoint_loader,
            dflash_loader,
        )

        target, draft = torch.nn.Identity(), torch.nn.Identity()
        vision, table = object(), object()
        draft_config = types.SimpleNamespace(selector_top_k=0, conv_kernel_size=0)
        for host_embeddings in (False, True):
            with self.subTest(host_embeddings=host_embeddings):
                argv = [
                    "export_dflash",
                    "--target-torchao",
                    "target",
                    "--draft-gguf",
                    "draft.gguf",
                    "--backend",
                    "cuda",
                    "--use-offgraph-kv-cache",
                    "--mmproj",
                    "vision.gguf",
                    "--max-vision-patches",
                    "64",
                    "--kv-layout",
                    "sequence",
                    "--max-kv-seqs",
                    "1",
                ] + (["--host-embeddings"] if host_embeddings else [])
                with (
                    patch("sys.argv", argv),
                    patch("torch.cuda.is_available", return_value=True),
                    patch.object(
                        checkpoint_loader,
                        "load_torchao_model",
                        return_value=(target, CONFIG),
                    ) as load_target,
                    patch.object(
                        dflash_loader,
                        "read_dflash_gguf_config",
                        return_value=draft_config,
                    ),
                    patch.object(
                        dflash_loader,
                        "load_dflash_gguf",
                        return_value=(draft, draft_config),
                    ),
                    patch.object(
                        checkpoint_loader,
                        "load_mmproj_vision_model",
                        return_value=(vision, table, None),
                    ) as load_vision,
                    patch.object(export_solo, "apply_nvfp4_attn_act") as apply,
                    patch.object(export_solo, "export_cuda_batching") as export,
                ):
                    export_dflash.main()
                self.assertEqual(apply.call_args.args, (target, "cuda", None))
                self.assertEqual(load_target.call_args.args, ("target",))
                self.assertTrue(load_target.call_args.kwargs["defer_runtime_buffers"])
                load_vision.assert_called_once_with(
                    "vision.gguf", backend="cuda", activation_dtype=torch.bfloat16
                )
                export.assert_called_once()
                self.assertEqual(export.call_args.args[:2], (target, CONFIG))
                kwargs = export.call_args.kwargs
                self.assertIs(kwargs["dflash_draft"], draft)
                self.assertIs(kwargs["vision_model"], vision)
                self.assertIs(kwargs["pos_embed_table"], table)
                self.assertEqual(kwargs["max_vision_patches"], 64)
                self.assertEqual(kwargs["kv_layout"], "sequence")
                self.assertEqual(kwargs["max_kv_seqs"], 1)
                self.assertEqual(kwargs["device_embeddings"], not host_embeddings)

    def test_dflash_host_embeddings_needs_a_cuda_batching_vision_export(self):
        from executorch.examples.models.muse_glimmer.export import export_dflash

        argv = [
            "export_dflash",
            "--target-gguf",
            "target.gguf",
            "--draft-gguf",
            "draft.gguf",
            "--backend",
            "cuda",
            "--use-offgraph-kv-cache",
            "--host-embeddings",
        ]
        stderr = io.StringIO()
        with (
            patch("sys.argv", argv),
            patch("torch.cuda.is_available", return_value=True),
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit),
        ):
            export_dflash.main()
        self.assertIn("--host-embeddings needs", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
