# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TorchAO 8da4w checkpoints on the CUDA q4_zpf16 kernels.

A tiny random checkpoint in the 8da4w format (model.pt + params.json) is
loaded with ``load_torchao_model`` and compared with its eager reference
tensors, with and without the FP32 SwiGLU, transformed for CUDA and exported
off the graph.

    python -m pytest examples/models/muse-glimmer/tests/test_torchao_8da4w_cuda.py
"""

import contextlib
import copy
import importlib.util
import io
import json
import math
import os
import re
import sys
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
QUERY_SCALE = 43.7840518911 / math.sqrt(CONFIG.head_dim)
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


def silu_mul_fp32(y):
    half = y.shape[-1] // 2
    gate = y[..., :half].float()
    silu = gate * torch.sigmoid(gate)
    return (silu * y[..., half:].float()).to(y.dtype)


def exact_gated_linear(x, codes, scale, offset):
    return silu_mul_fp32(exact_linear(x, codes, scale, offset))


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
    return silu_mul_fp32(bf16_linear(x, codes, scale, offset))


def swiglu_flag(node):
    """The ``swiglu_fp32`` argument of an exported gate/up op node."""
    names = [argument.name for argument in node.target._schema.arguments]
    index = names.index("swiglu_fp32")
    if "swiglu_fp32" in node.kwargs:
        return node.kwargs["swiglu_fp32"]
    return node.args[index] if index < len(node.args) else False


def check_query_scaled_before_rope(test, program):
    """Every attention of an edge program multiplies its FP32 query by the
    FP32 query scale, and attends at 1/sqrt(head_dim)."""
    signature = program.graph_signature
    # The partitioned program holds the lifted constants as buffers.
    names = {
        **signature.inputs_to_lifted_tensor_constants,
        **signature.inputs_to_buffers,
    }
    values = {**program.state_dict, **program.constants}
    scales = [
        values[names[node.args[1].name]]
        for node in program.graph.nodes
        if node.target == exir_ops.edge.aten.mul.Tensor
        and getattr(node.args[1], "name", None) in names
        and node.args[0].meta["val"].dtype == torch.float32
    ]
    query_scale = torch.tensor(QUERY_SCALE)
    test.assertEqual(
        sum(
            s.dtype == torch.float32 and torch.equal(s.cpu(), query_scale)
            for s in scales
        ),
        CONFIG.n_layers,
    )
    attend = exir_ops.edge.kvcache.update_and_attend.default
    test.assertEqual(
        [node.args[5] for node in program.graph.nodes if node.target == attend],
        [1 / math.sqrt(CONFIG.head_dim)] * CONFIG.n_layers,
    )


def relative_error(actual, expected):
    return float((actual.float() - expected.float()).norm() / expected.float().norm())


@contextlib.contextmanager
def fp64_matmul():
    """Computes the eager reference tensors' matmul as ``bf16_linear`` does, in
    FP64 and rounded once. A BF16 GEMM accumulates in FP32 and rounds some
    near-ties differently."""
    linear = F.linear

    def fp64_linear(x, weight, bias=None):
        if isinstance(weight, Int4WeightInt8ActTensor):
            return linear(x, weight, bias)
        y = x.double() @ weight.double().T
        return (y if bias is None else y + bias.double()).to(x.dtype)

    with patch.object(F, "linear", fp64_linear):
        yield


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
        cls.ckpt = os.path.join(cls.tmp.name, "swiglu_fp32")
        cls.default_ckpt = os.path.join(cls.tmp.name, "default")
        for path, swiglu_fp32 in ((cls.ckpt, True), (cls.default_ckpt, False)):
            os.makedirs(path)
            write_8da4w_checkpoint(path, replace(CONFIG, swiglu_fp32=swiglu_fp32))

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

    def load(self, linear=None, gated_linear=None, ckpt=None):
        model, _ = load_torchao_model(ckpt or self.ckpt, max_seq_len=CONFIG.max_seq_len)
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
        transform keeps the model's structure (norms, gating, embedding). The
        same holds for the eager reference's default gating, which rounds
        silu(gate) to BF16 and gives different logits. Both sides use the FP64
        product: this tiny model amplifies one BF16 step in a linear's output
        to up to 3% of the logits (see check_logits)."""
        with fp64_matmul():
            reference = self.logits(self.reference)
            default = self.logits(self.load(ckpt=self.default_ckpt).cuda())
        for actual, want in zip(self.expected["bf16"], reference):
            self.assertLessEqual(relative_error(actual, want), 1e-6)

        def eager_order(x, codes, scale, offset):
            return silu_mul(bf16_linear(x, codes, scale, offset))

        hooks = self.logits(
            self.load(bf16_linear, eager_order, ckpt=self.default_ckpt).cuda()
        )
        for actual, want, fp32 in zip(hooks, default, reference):
            self.assertLessEqual(relative_error(actual, want), 1e-6)
            self.assertFalse(torch.equal(want, fp32))

    def cuda_model(self, ckpt=None):
        from executorch.examples.models.muse_glimmer.source_transformations.cuda import (
            replace_8da4w_weights_for_cuda,
        )

        model, _ = load_torchao_model(ckpt or self.ckpt, max_seq_len=CONFIG.max_seq_len)
        replace_8da4w_weights_for_cuda(model)
        return model.cuda()

    def test_linears_on_real_inputs(self):
        """On every linear's real input (qkv after its norm, o_proj after the
        sigmoid gate, gate/up after the MLP norm, down_proj after
        silu(gate) * up, the lm_head after the output norm), the INT8 codes
        and scales are bitwise the shared formula's, and the output is the
        exact integer W4A8 result within BF16 output rounding plus the
        kernels' FP32 residual and accumulation slack. The gate/up kernels
        take the FP32 SwiGLU exactly when the checkpoint's config sets it."""
        for ckpt, swiglu_fp32 in ((self.ckpt, True), (self.default_ckpt, False)):
            with self.subTest(swiglu_fp32=swiglu_fp32):
                self._check_linears_on_real_inputs(ckpt, swiglu_fp32)

    def _check_linears_on_real_inputs(self, ckpt, swiglu_fp32):
        from executorch.backends.cuda import (
            q4_zpf16_a8_linear as q4_zpf16_a8_linear_module,
        )
        from executorch.backends.cuda.triton.kernels.int8_act_quant import (
            int8_act_quant,
        )

        inputs = {"linear": [], "gated": []}

        def recording(kind, op):
            def record(x, qdata, scale, offset, **options):
                fp32 = kind == "gated" and swiglu_fp32
                self.assertEqual(options, {"swiglu_fp32": True} if fp32 else {})
                y = op(x, qdata, scale, offset, **options)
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
            model = self.cuda_model(ckpt)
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
                    if swiglu_fp32:
                        exact = silu_mul_fp32(exact.bfloat16()).double()
                    else:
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
        """The transformed model scales every query before RoPE and holds every
        norm gain as bf16(bf16(gain - center) + center) in FP32."""
        model = self.cuda_model()
        norms = {
            name: m.weight
            for name, m in model.named_modules()
            if name.endswith("norm") and hasattr(m, "weight")
        }
        self.assertEqual(len(norms), 4 * CONFIG.n_layers + 1)
        self.assertTrue(all(w.dtype == torch.float32 for w in norms.values()))
        state = load_state(self.ckpt)
        for name, gain in norms.items():
            center = 0.0 if name == "output_norm" else 1.0
            stored = state[f"{name}.weight"]
            expected = ((stored - center).bfloat16() + center).float()
            self.assertTrue(torch.equal(gain.cpu(), expected), name)
        for layer in model.layers:
            self.assertEqual(layer.self_attn.q_scale, QUERY_SCALE)
            self.assertEqual(layer.self_attn.attn_scale, 1 / math.sqrt(CONFIG.head_dim))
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
        method's M bound, the gate/up kernels with the FP32 SwiGLU exactly when
        the checkpoint's config sets it; nothing dequantizes a weight; norm
        gains stay FP32; every attention scales its query before RoPE."""
        for swiglu_fp32 in (False, True):
            with self.subTest(swiglu_fp32=swiglu_fp32):
                self._check_single_sequence_export(swiglu_fp32)

    def _check_single_sequence_export(self, swiglu_fp32):
        from executorch.exir.lowered_backend_module import get_lowered_submodules

        with (
            tempfile.TemporaryDirectory() as ckpt,
            tempfile.TemporaryDirectory() as out,
        ):
            write_8da4w_checkpoint(ckpt, replace(CONFIG, swiglu_fp32=swiglu_fp32))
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
                if op and op.group(1) == gated:
                    self.assertIs(swiglu_flag(node), swiglu_fp32)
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
            # FP32 gains holding the rounded BF16 values.
            for v in norms.values():
                self.assertEqual(v.dtype, torch.float32)
                self.assertTrue(torch.equal(v, v.bfloat16().float()))
            check_query_scaled_before_rope(self, inner)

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
                check_query_scaled_before_rope(self, lowered[1].original_module)
            loaded = Runtime.get().load_program(
                os.path.join(out, "model.pte"), verification=Verification.Minimal
            )
            formats = loaded.load_method(OFFGRAPH_KV_FORMATS_METHOD).execute([])[0]
            self.assertEqual(
                formats.tolist(), [OFFGRAPH_KV_FORMATS[d] for d in kv_dtypes]
            )

    def test_dflash_draft_export(self):
        """A DFlash draft traces the target's packed 8da4w embedding and output
        head, which the target forwards share."""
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
        with (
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
                self.assertTrue({"q4_zpf16_embedding", "int8_act_quant"} <= ops, name)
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
                self.assertEqual(dtypes, {"bf16"}, name)
            # One copy of the packed embedding and output head.
            self.assertEqual(
                {fqn.split(".")[0] for fqn in weights["draft_forward"]},
                {"embed_tokens", "lm_head"},
            )
            self.assertEqual(weights["forward_1"], weights["draft_forward"])
            self.assertEqual(weights["forward_others"], weights["draft_forward"])


@requires_cuda_and_triton
class Cuda8da4wVisionTest(unittest.TestCase):
    def test_vision_export_shares_decoder_weights_and_cache(self):
        """A DFlash export over a q4_gs32_zpf16 target cache with the shared
        image/video encoder. The runtime also serves the target without its
        draft from this program."""
        from executorch.backends.cuda.cuda_weight_collector import (
            decode_cuda_aoti_metadata,
        )
        from executorch.backends.cuda.passes.lower_offgraph_kv import (
            OFFGRAPH_KV_COMPILE_SPEC,
            OFFGRAPH_KV_STEP_WIDTH_COMPILE_SPEC,
        )
        from executorch.exir.scalar_type import ScalarType

        # The native CUDA test consumes serving-compatible artifacts in OSS CI.
        # The export test also runs independently of a linked CUDA runtime.
        native_dir = os.environ.get("ET_MUSE_8DA4W_VISION_DIR")
        with tempfile.TemporaryDirectory() as tmp:
            out = tmp
            if native_dir:
                out = os.path.join(native_dir, "dflash2")
                os.makedirs(out, exist_ok=True)
            program = self._export(out, serving=bool(native_dir))
            self.assertLessEqual(
                {
                    "vision_encoder",
                    "embed_text",
                    "forward_from_embeddings",
                    "draft_forward",
                },
                set(program.methods),
            )
            for name in ("model.pte", "pos_embed.bin", "aoti_cuda_blob.ptd"):
                self.assertTrue(os.path.isfile(os.path.join(out, name)), name)

        token = self._delegate(program, "forward_1")
        others = self._delegate(program, "forward_others")
        prefill = self._delegate(program, "forward_from_embeddings")
        embed = self._delegate(program, "embed_text")
        vision = self._delegate(program, "vision_encoder")
        draft = self._delegate(program, "draft_forward")

        linear, embedding = "triton.int8_act_quant", "triton.q4_zpf16_embedding"
        for lowered, expected in (
            (token, (linear, embedding)),
            (others, (linear, embedding)),
            (draft, (linear, embedding)),
            (prefill, (linear,)),
            (embed, (embedding,)),
        ):
            ops = [str(n.target) for n in lowered.original_module.graph.nodes]
            for op in expected:
                self.assertTrue(any(op in target for target in ops), ops)
            self.assertFalse(any("dequantize_int4_tensor" in t for t in ops))
        # The original delegate graph is pre-lowering. Check the packed
        # Q4_1 and Q8_0 buffers in the compiled artifact instead.
        self.assertEqual(
            {
                entry.sizes
                for entry in decode_cuda_aoti_metadata(vision.processed_bytes).entries
                if entry.dtype == ScalarType.BYTE
            },
            {(64, 3840 if native_dir else 160), (CONFIG.dim, 68)},
        )

        def specs(lowered):
            return {spec.key: spec.value for spec in lowered.compile_specs}

        def kv_dtypes(manifest):
            return [layer.get("kv_dtype", "bf16") for layer in manifest["layers"]]

        cache = specs(prefill)
        registry_key = "llm_cache_registry_key"
        self.assertEqual(cache[OFFGRAPH_KV_STEP_WIDTH_COMPILE_SPEC], b"1:0")
        self.assertEqual(cache[registry_key], b"muse_glimmer_target")
        for lowered in (token, others):
            for key in (OFFGRAPH_KV_COMPILE_SPEC, registry_key):
                self.assertEqual(specs(lowered)[key], cache[key])
        manifest = json.loads(cache[OFFGRAPH_KV_COMPILE_SPEC])
        self.assertEqual(manifest["layout"], "batched-sequence")
        self.assertEqual(kv_dtypes(manifest), ["bf16", "bf16", "bf16", "q4_gs32_zpf16"])
        for lowered in (embed, vision):
            self.assertNotIn(OFFGRAPH_KV_COMPILE_SPEC, specs(lowered))
        # The target's KV format leaves the draft's cache BF16.
        self.assertEqual(specs(draft)[registry_key], b"muse_glimmer_draft")
        draft_manifest = json.loads(specs(draft)[OFFGRAPH_KV_COMPILE_SPEC])
        self.assertEqual(set(kv_dtypes(draft_manifest)), {"bf16"})

        self._assert_shared_decoder_weights(token, others, prefill, embed, draft)
        self._assert_decoder_outputs(program)

    @staticmethod
    def _delegate(program, method):
        from executorch.exir.lowered_backend_module import get_lowered_submodules

        ep = program.exported_program(method)
        ((_, lowered, _),) = get_lowered_submodules(ep.graph_module)
        return lowered

    def _assert_shared_decoder_weights(self, token, others, prefill, embed, draft):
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
            for lowered in (other, others, draft):
                self.assertEqual(weights(lowered, prefix), shared)

    def _assert_decoder_outputs(self, program):
        from executorch.exir.scalar_type import ScalarType

        plans = {plan.name: plan for plan in program.executorch_program.execution_plan}
        for name, width in (
            ("forward_1", 1),
            ("forward_from_embeddings", MAX_STEP),
        ):
            plan = plans[name]
            self.assertEqual(len(plan.outputs), 2)
            taps = plan.values[plan.outputs[1]].val
            self.assertEqual(tuple(taps.sizes), (1, width, 2 * CONFIG.dim))
            self.assertEqual(taps.scalar_type, ScalarType.BFLOAT16)

    @staticmethod
    def _export(out, serving):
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
            precompute_video_inputs,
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
            defer_runtime_buffers=True,
        )
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1)
            vision_cfg = MuseGlimmerVisionConfig(
                enable_video=True,
                pos_emb_ij=True,
                n_layers=1,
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
                image = torch.full((3, 28, 56), (127 / 255 - 0.5) / 0.5)
                inputs = precompute_vision_inputs(image, table, vision_cfg)
                with torch.no_grad():
                    expected = vision(*inputs.as_args()).float().contiguous()
                expected.numpy().tofile(os.path.join(out, "vision_reference.bin"))
                for width in (56, 112):
                    pixels = torch.arange(56 * width * 3).view(56, width, 3) % 256
                    pair = torch.stack([pixels, 255 - pixels]).permute(0, 3, 1, 2)
                    pair = (pair.float() / 127.5 - 1).bfloat16().float()
                    if width == 112:
                        still = precompute_vision_inputs(pair[0], table, vision_cfg)
                        with torch.no_grad():
                            expected = vision(*still.as_args()).float().contiguous()
                        expected.numpy().tofile(os.path.join(out, "image_112.bin"))
                    inputs = precompute_video_inputs(pair, table, vision_cfg)
                    with torch.no_grad():
                        expected = vision(*inputs.as_args()).float().contiguous()
                    expected.numpy().tofile(os.path.join(out, f"video_{width}.bin"))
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
        program = export_cuda_batching(
            model,
            config,
            out,
            max_step_tokens=MAX_STEP,
            max_cells=MAX_STEP + 1,
            forward_sizes=(1, 4),
            # Only the native test runs the samplers.
            device_sampling=serving,
            dflash_draft=draft,
            max_draft_owners=1,
            vision_model=vision,
            pos_embed_table=table,
            max_vision_patches=64,
            kv_layout="sequence",
            max_kv_seqs=1,
            kv_cache_dtype="q4_gs32_zpf16",
        )
        if serving:
            Cuda8da4wVisionTest._export_image_encoder(
                os.path.join(out, "image_encoder"), vision, table
            )
        return program

    @staticmethod
    def _export_image_encoder(out, vision, table):
        """The same weights as an image-only encoder with the legacy position
        grid, alone in a program, for the native projector check."""
        from executorch.backends.cuda.cuda_backend import CudaBackend
        from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
        from executorch.examples.models.muse_glimmer.vision.precompute import (
            precompute_vision_inputs,
        )
        from executorch.exir import ExecutorchBackendConfig, to_edge_transform_and_lower
        from executorch.exir.passes import MemoryPlanningPass

        vision.config = replace(vision.config, enable_video=False, pos_emb_ij=False)
        image = torch.full((3, 28, 56), (127 / 255 - 0.5) / 0.5)
        inputs = precompute_vision_inputs(image, table, vision.config)
        with torch.no_grad():
            expected = vision(*inputs.as_args()).float().contiguous()
        method = "vision_encoder"
        edge = to_edge_transform_and_lower(
            {method: common.export_vision_encoder(vision, table, 64)},
            partitioner=[
                CudaPartitioner([CudaBackend.generate_method_name_compile_spec(method)])
            ],
            compile_config=EdgeCompileConfig(
                _check_ir_validity=False, _skip_dim_order=True
            ),
            constant_methods={"get_max_vision_patches": 64},
        )
        program = edge.to_executorch(
            ExecutorchBackendConfig(
                extract_delegate_segments=True,
                memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False),
            )
        )
        common.save_pte(program, out, table)
        expected.numpy().tofile(os.path.join(out, "vision_reference.bin"))


def load_state(ckpt):
    with torch.serialization.safe_globals([Int4WeightInt8ActTensor]):
        return torch.load(os.path.join(ckpt, "model.pt"), weights_only=True)


def norm_gains(model):
    return {
        name: m.weight
        for name, m in model.named_modules()
        if name.endswith("norm") and hasattr(m, "weight")
    }


class Torchao8da4wLoaderTest(unittest.TestCase):
    def test_norm_gains(self):
        """The loader rounds each FP32 checkpoint gain ``w + center`` to
        bf16(bf16(w) + center), center 0 for the output norm, held in FP32."""
        with tempfile.TemporaryDirectory() as ckpt:
            write_8da4w_checkpoint(ckpt, CONFIG)
            model, _ = load_torchao_model(ckpt, max_seq_len=CONFIG.max_seq_len)
            state = load_state(ckpt)
        gains = norm_gains(model)
        self.assertEqual(len(gains), 4 * CONFIG.n_layers + 1)
        for name, gain in gains.items():
            stored = state[f"{name}.weight"]
            center = 0.0 if name == "output_norm" else 1.0
            expected = ((stored - center).bfloat16() + center).float()
            self.assertEqual(gain.dtype, torch.float32)
            self.assertTrue(torch.equal(gain, expected), name)
            self.assertFalse(torch.equal(expected, stored), name)

    def test_mlx_transform_norm_gains(self):
        """The MLX 8da4w transform keeps the loader's norm gains,
        bf16(bf16(w) + center) in FP32. Both the standard and Helion MLX packed
        linears are stubbed so this runs without the MLX backend."""
        name = "executorch.backends.mlx.custom_kernel_ops.packed_int4_linear"
        packed_int4_linear = types.ModuleType(name)
        packed_int4_linear.packed_8da4w_linear = bf16_linear
        helion = types.ModuleType(
            "executorch.backends.mlx.custom_kernel_ops.packed_int4_linear_helion"
        )
        helion.kernels_loaded = lambda: False
        helion.packed_8da4w_linear_helion = None
        with tempfile.TemporaryDirectory() as ckpt:
            write_8da4w_checkpoint(ckpt, CONFIG)
            model, _ = load_torchao_model(ckpt, max_seq_len=CONFIG.max_seq_len)
            state = load_state(ckpt)
        with patch.dict(
            sys.modules, {name: packed_int4_linear, helion.__name__: helion}
        ):
            common.transform_torchao_model_for_mlx(model)
        gains = norm_gains(model)
        self.assertEqual(len(gains), 4 * CONFIG.n_layers + 1)
        for norm, gain in gains.items():
            stored = state[f"{norm}.weight"]
            center = 0.0 if norm == "output_norm" else 1.0
            expected = ((stored - center).bfloat16() + center).float()
            self.assertEqual(gain.dtype, torch.float32)
            self.assertTrue(torch.equal(gain, expected), norm)


def interleaved_rope(x, positions, inv_freq):
    """RoPE on adjacent pairs (2i, 2i + 1) of x [B, H, T, D], in FP32."""
    phase = torch.outer(positions.float(), inv_freq)
    cos, sin = phase.cos(), phase.sin()
    pairs = x.float().unflatten(-1, (-1, 2))
    even, odd = pairs[..., 0], pairs[..., 1]
    rotated = torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1)
    return rotated.flatten(-2).to(x.dtype)


@unittest.skipUnless(HAS_TRITON, "requires Triton")
class CudaAttentionQueryScalingTest(unittest.TestCase):
    def test_attention_forwards_scale_the_query_before_rope(self):
        """The off-graph, length-aware and TurboQuant attention forwards hand
        attention the normed query scaled before RoPE in BF16, bitwise as the
        reference order computes it, and 1/sqrt(head_dim). Without QK norm
        they hand attention the unscaled query and the folded scale."""
        for use_qk_norm in (True, False):
            with self.subTest(use_qk_norm=use_qk_norm):
                self._check_forwards(replace(CONFIG, use_qk_norm=use_qk_norm))

    def _check_forwards(self, config):
        from executorch.examples.models.muse_glimmer.source_transformations.cuda import (
            _lenaware_attention_forward,
            _offgraph_attention_forward,
            _turboquant_attention_forward,
        )

        class TurboQuantCache(torch.nn.Module):
            centroids = rotation = None

            def update(self, positions, k, v):
                return k, k, v, v

        torch.manual_seed(0)
        model = MuseGlimmerModel(config)
        for layer in model.layers:
            layer.self_attn.qkv_proj.bfloat16()
            layer.self_attn.o_proj.bfloat16()
            layer.self_attn.kv_cache.bfloat16()
        x = torch.randn(1, 5, config.dim).bfloat16()
        positions = torch.arange(3, 8)
        calls = []

        def update_and_attend(q, k, v, positions, layer_idx, scale, dtype):
            calls.append((q, scale))
            return torch.zeros_like(q)

        def sdpa(q, k, v, mask, dropout, causal, scale, gqa, kv_len):
            calls.append((q, scale))
            return torch.zeros_like(q)

        def tq4_sdpa(q, *args):
            calls.append((q, args[8]))
            return torch.zeros_like(q)

        for i, layer in enumerate(model.layers):
            attn = layer.self_attn
            attn.layer_idx = i
            qkv = attn.qkv_proj(attn.qkv_proj_norm(x))
            q = qkv[..., : attn.q_dim].view(1, 5, attn.n_heads, attn.head_dim)
            if config.use_qk_norm:
                q = F.rms_norm(q, (attn.head_dim,), eps=config.norm_eps)
                q = q * QUERY_SCALE
                scale = 1 / math.sqrt(attn.head_dim)
            else:
                scale = QUERY_SCALE / math.sqrt(attn.head_dim)
            expected = q.transpose(1, 2)
            if attn.use_rope:
                expected = interleaved_rope(expected, positions, attn.inv_freq)
            forwards = [_offgraph_attention_forward]
            if not attn.is_sliding:
                forwards += [
                    _lenaware_attention_forward,
                    _turboquant_attention_forward,
                ]
            for forward in forwards:
                calls.clear()
                with (
                    patch.object(
                        torch.ops.kvcache, "update_and_attend", update_and_attend
                    ),
                    patch.object(torch.ops.triton, "sdpa", sdpa),
                    patch.object(torch.ops.triton, "tq4_sdpa", tq4_sdpa, create=True),
                    (
                        patch.object(attn, "kv_cache", TurboQuantCache())
                        if forward is _turboquant_attention_forward
                        else contextlib.nullcontext()
                    ),
                    torch.no_grad(),
                ):
                    forward(attn, x, positions, None)
                ((actual, actual_scale),) = calls
                self.assertTrue(torch.equal(actual, expected), (i, forward))
                self.assertEqual(actual_scale, scale)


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

    def test_video_requires_offgraph_and_one_full_pooling_group(self):
        for backend in ("mlx", "cuda"):
            common.validate_video_vision_export(backend, True, 16)
            with self.assertRaisesRegex(ValueError, "off-graph"):
                common.validate_video_vision_export(backend, False, 16)
            with self.assertRaisesRegex(ValueError, "16 vision patches"):
                common.validate_video_vision_export(backend, True, 15)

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
        for video in (False, True):
            with self.subTest(video=video):
                self._check_solo_vision_cli(video)

    def _check_solo_vision_cli(self, video):
        from executorch.examples.models.muse_glimmer.export import export_solo
        from executorch.examples.models.muse_glimmer.loaders import checkpoint_loader
        from executorch.examples.models.muse_glimmer.vision.precompute import (
            MuseGlimmerVisionConfig,
        )

        target, table = torch.nn.Identity(), object()
        vision = types.SimpleNamespace(
            config=MuseGlimmerVisionConfig(pos_emb_ij=video, enable_video=video)
        )
        argv = [
            "export_solo",
            "--torchao",
            "target",
            "--backend",
            "cuda",
            "--use-offgraph-kv-cache",
            "--mmproj",
            "vision.gguf",
            *(["--vision-video"] if video else []),
            "--max-vision-patches",
            "64",
            "--kv-layout",
            "sequence",
            "--kv-cache-dtype",
            "q4_gs32_zpf16",
        ]
        with (
            patch("sys.argv", argv),
            patch("torch.cuda.is_available", return_value=True),
            patch.object(
                checkpoint_loader, "load_torchao_model", return_value=(target, CONFIG)
            ),
            patch.object(
                checkpoint_loader,
                "load_mmproj_vision_model",
                return_value=(vision, table, None),
            ) as load_vision,
            patch.object(common, "has_torchao_8da4w_weights", return_value=True),
            patch.object(export_solo, "apply_nvfp4_attn_act"),
            patch.object(export_solo, "export_cuda_batching") as export,
        ):
            main()
        load_vision.assert_called_once_with(
            "vision.gguf",
            config=MuseGlimmerVisionConfig(pos_emb_ij=video, enable_video=video),
            backend="cuda",
            activation_dtype=torch.bfloat16,
        )
        export.assert_called_once()
        self.assertEqual(export.call_args.args[:2], (target, CONFIG))
        kwargs = export.call_args.kwargs
        self.assertIs(kwargs["vision_model"], vision)
        self.assertIs(kwargs["pos_embed_table"], table)
        self.assertEqual(kwargs["max_vision_patches"], 64)
        self.assertEqual(kwargs["kv_layout"], "sequence")
        self.assertEqual(kwargs["kv_cache_dtype"], "q4_gs32_zpf16")

    def test_dflash_cli_routes_vision_to_cuda_batching(self):
        for video in (False, True):
            with self.subTest(video=video):
                self._check_dflash_vision_cli(video)

    def _check_dflash_vision_cli(self, video):
        from executorch.examples.models.muse_glimmer.export import (
            export_dflash,
            export_solo,
        )
        from executorch.examples.models.muse_glimmer.loaders import (
            checkpoint_loader,
            dflash_loader,
        )
        from executorch.examples.models.muse_glimmer.vision.precompute import (
            MuseGlimmerVisionConfig,
        )

        target, draft = torch.nn.Identity(), torch.nn.Identity()
        vision, table = object(), object()
        draft_config = types.SimpleNamespace(selector_top_k=0, conv_kernel_size=0)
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
            "--vision-video" if video else "--vision-pos-emb-ij",
            "--max-vision-patches",
            "64",
            "--kv-layout",
            "sequence",
            "--max-kv-seqs",
            "1",
        ]
        with (
            patch("sys.argv", argv),
            patch("torch.cuda.is_available", return_value=True),
            patch.object(
                checkpoint_loader, "load_torchao_model", return_value=(target, CONFIG)
            ) as load_target,
            patch.object(
                dflash_loader, "read_dflash_gguf_config", return_value=draft_config
            ),
            patch.object(
                dflash_loader, "load_dflash_gguf", return_value=(draft, draft_config)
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
            "vision.gguf",
            config=MuseGlimmerVisionConfig(pos_emb_ij=True, enable_video=video),
            backend="cuda",
            activation_dtype=torch.bfloat16,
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


if __name__ == "__main__":
    unittest.main()
