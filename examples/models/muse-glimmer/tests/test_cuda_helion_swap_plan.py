# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The Helion attention swap plans every attention layer of the Muse Glimmer CUDA export, on CPU.

The real export path (``export_solo.export_cuda_batching``) on a tiny model
with the plan's attention geometry (32 q / 2 kv heads, head dim 128, three
sliding layers and one global), under the Muse Glimmer 1.5 evaluation's flags:
the batched-sequence off-graph KV cache of one sequence, q4_gs32_zpf16 K/V for
the global layer, a 1M-token context, 4096-token steps, forward sizes 1 and 4.
The test stops the export at ``to_edge_transform_and_lower``, runs each cache
method through ``to_edge`` and the CUDA backend's passes through the off-graph
KV lowering on CPU (as ``CudaBackend.preprocess`` does, without moving the
program to the device), whose Helion attention emitter decides each call, its
emission stood in for: no capture, no GPU.

``forward_others``, the dynamic prefill method, has every call swapped: the
sliding layers' and the global layer's (over a BF16 scratch of the whole 1M-row
pool, which fits the swap's scratch limit). The static methods' calls are decode-width steps, which the plan
leaves by design. Nothing is left for any other reason, so the strict mode
passes. With Helion installed, the plan's source reads ``seq_info`` as
``seq_info.py`` lays it out; the swap and that source import no
``helion._testing`` module. A change to what the plan reads of this program
fails here at its own diff: the declared shape or dtype of ``seq_info``, the
off-graph KV lowering's buffers and calls, the model's attention, or the kernel
source's reads of ``seq_info``. (The C++ runtime and ``sdpa_varlen``'s kernels
hard-code the field positions too, which this test does not see;
``seq_info.py`` names them.)

``MuseInferenceSwapPlanTest`` plans the export muse-inference serves
(``packaging/export_cuda.py``): BF16 K/V, 16 sequences per program, a
131072-token context, 512-token steps. Every attention layer of its dynamic
prefill swaps, with the kernel source's varlen spelling (one launch serves
every sequence of a packed step); over q4_gs32_zpf16 K/V its global layer keeps
``sdpa_varlen``, by design.
"""

import ast
import contextlib
import importlib.util
import tempfile
import types
import unittest
from collections import Counter
from dataclasses import replace
from unittest.mock import patch

if importlib.util.find_spec("triton") is None:
    # the CUDA backend and its export passes import Triton (no macOS wheels)
    raise unittest.SkipTest("the CUDA export's passes need Triton")

import torch  # noqa: E402
from executorch.backends.aoti.passes.replace_view_copy_with_view import (  # noqa: E402
    ReplaceViewCopyWithViewPass,
)
from executorch.backends.cuda.cuda_backend import CudaBackend
from executorch.backends.cuda.helion import helion_attention_swap
from executorch.backends.cuda.passes import helion_cute
from executorch.examples.models.muse_glimmer.export.export_solo import (
    export_cuda_batching,
    HELION_ATTENTION_CAPABILITY_METHOD,
    HELION_ATTENTION_METHOD,
)
from executorch.examples.models.muse_glimmer.model.model import (
    MuseGlimmerConfig,
    MuseGlimmerModel,
)
from executorch.exir import EdgeCompileConfig, to_edge
from executorch.exir.backend.compile_spec_schema import CompileSpec

# The evaluation's flags: --max-seq-len 1048576 --max-step-tokens 4096
# --forward-sizes 1,4 --kv-cache-dtype q4_gs32_zpf16 --max-kv-seqs 1
MAX_SEQ_LEN = 1 << 20
MAX_STEP_TOKENS = 4096
FORWARD_SIZES = (1, 4)

# Muse Glimmer's attention (32 q / 2 kv heads, head dim 128, three sliding
# layers of window 2048 per global layer) on a tiny trunk.
CONFIG = MuseGlimmerConfig(
    dim=256,
    n_layers=4,
    n_heads=32,
    n_kv_heads=2,
    head_dim=128,
    ffn_dim_multiplier=2.0,
    vocab_size=256,
    norm_eps=1e-5,
    rope_theta=500_000.0,
    use_qk_norm=True,
    use_attn_o_gate=True,
    output_soft_cap_temp=20.0,
    global_attn_cfg="[2048,2048,2048,0]",
    every_n_layers_nope=4,
    normalize_tok_embeddings=True,
    output_multiplier=0.19611613513,
    post_norm_eps=1e-8,
    max_seq_len=MAX_SEQ_LEN,
)


class _Captured(Exception):
    pass


# The constant methods of the latest ``_exported`` export.
_CONSTANTS: dict = {}


def _exported(
    max_seq_len: int,
    max_step_tokens: int,
    max_kv_seqs: int,
    kv_cache_dtype: str,
    helion_attention: bool = False,
    helion_q4_gemm: bool = False,
    helion_capability: tuple[int, int] | None = None,
    export_gpu: tuple[int, int] | None = (12, 0),
):
    """The programs and partitioners ``export_cuda_batching`` hands to
    ``to_edge_transform_and_lower`` for the tiny model at these flags."""
    torch.manual_seed(0)
    config = replace(CONFIG, max_seq_len=max_seq_len)
    model = MuseGlimmerModel(config).to(torch.bfloat16).eval()
    model.activation_dtype = torch.bfloat16
    captured = {}

    def capture(programs, partitioner, **kwargs):
        captured.update(programs=programs, partitioner=partitioner)
        _CONSTANTS.clear()
        _CONSTANTS.update(kwargs.get("constant_methods") or {})
        raise _Captured

    with (
        tempfile.TemporaryDirectory() as out,
        patch("executorch.exir.to_edge_transform_and_lower", side_effect=capture),
        patch.object(helion_attention_swap, "plan_capability", return_value=export_gpu),
    ):
        try:
            export_cuda_batching(
                model,
                config,
                out,
                max_step_tokens=max_step_tokens,
                max_cells=max_step_tokens + 1,
                forward_sizes=FORWARD_SIZES,
                device_sampling=False,
                kv_layout="sequence",
                max_kv_seqs=max_kv_seqs,
                kv_cache_dtype=kv_cache_dtype,
                helion_attention=helion_attention,
                helion_q4_gemm=helion_q4_gemm,
                helion_capability=helion_capability,
            )
        except _Captured:
            pass
    return captured["programs"], captured["partitioner"]


class _SwapPlan(unittest.TestCase):
    programs: dict
    partitioner: dict

    def _plan(self, name: str, strict: bool = True):
        """What the Helion attention emitter decides for method ``name``:
        to_edge, then the CUDA backend's passes through the off-graph KV
        lowering, on CPU, the emitter's emission stood in for (no capture: it
        records the call and keeps ``sdpa_varlen``), then its finish pass. The
        export GPU and Helion's plan are taken as given."""
        # Without Helion (OSS CI's CPU job) the plan's kernel source, which
        # imports helion.language, is stood in for; with it, decide reads it.
        source = (
            patch.object(helion_attention_swap, "plan_source")
            if importlib.util.find_spec("helion") is None
            else contextlib.nullcontext()
        )
        (partitioner,) = self.partitioner[name]
        specs = [
            *partitioner.delegation_spec.compile_specs,
            CompileSpec(helion_attention_swap.COMPILE_SPEC_KEY, b"ON"),
            CompileSpec(
                helion_attention_swap.STRICT_COMPILE_SPEC_KEY,
                b"ON" if strict else b"OFF",
            ),
        ]
        program = to_edge(
            {name: self.programs[name]},
            compile_config=EdgeCompileConfig(
                _check_ir_validity=False, _skip_dim_order=True
            ),
        ).exported_program(name)
        ReplaceViewCopyWithViewPass()(program.graph_module)
        emitted = []

        def emit(attention, call, swap, q, k, v, seq_info):
            emitted.append(
                types.SimpleNamespace(
                    swap=swap,
                    layer_id=call.layer_id,
                    key_shape=tuple(k.shape),
                    seq_info_shape=tuple(seq_info.shape),
                    length=q.shape[2],
                )
            )
            return helion_attention_swap.sdpa_varlen_attention(call, q, k, v, seq_info)

        with patch.object(
            helion_attention_swap.HelionPrefillAttention, "_emit", emit
        ), patch.object(
            helion_attention_swap, "plan_capability", return_value=(12, 0)
        ), patch.object(
            helion_attention_swap, "missing_helion_plan", return_value=None
        ), patch.object(
            helion_attention_swap, "require_cute_export"
        ), source:
            for custom_pass in CudaBackend.get_custom_passes(specs):
                if isinstance(
                    custom_pass, helion_attention_swap.FinishHelionPrefillAttentionPass
                ):
                    attention = custom_pass.attention
                    self.assertEqual(attention.strict, strict)
                    self.program = program
                    custom_pass(program)
                    return types.SimpleNamespace(
                        swaps=[d.swap for d in attention.decisions if d.swap],
                        skips=[d.kept for d in attention.decisions if d.kept],
                        emitted=emitted,
                    )
                if getattr(custom_pass, "requires_exported_program", False):
                    custom_pass(program)
                else:
                    custom_pass(program.graph_module)
        self.fail("the CUDA backend's passes have no Helion attention emitter")


class HelionAttentionSwapPlanTest(_SwapPlan):
    @classmethod
    def setUpClass(cls) -> None:
        cls.programs, cls.partitioner = _exported(
            MAX_SEQ_LEN, MAX_STEP_TOKENS, 1, "q4_gs32_zpf16"
        )

    def test_every_attention_layer_of_the_dynamic_prefill_is_swapped(self) -> None:
        plan = self._plan("forward_others")
        self.assertEqual(
            Counter(swap.kind for swap in plan.swaps),
            {"sliding": 3, "global_q4": 1},
            [skip.reason for skip in plan.skips],
        )
        self.assertFalse(plan.skips)
        (global_call,) = [e for e in plan.emitted if e.swap.kind == "global_q4"]
        # the 1M-row pool's BF16 scratch (1 GiB) fits the swap's limit: every
        # history runs on the plan
        self.assertEqual(global_call.key_shape[0], MAX_SEQ_LEN)
        for swap in plan.swaps:
            self.assertEqual(
                swap.scale,
                MuseGlimmerModel(replace(CONFIG, max_seq_len=64))
                .layers[0]
                .self_attn.attn_scale,
            )
            self.assertEqual(
                swap.window, 2048 if swap.kind.startswith("sliding") else 0
            )
        if importlib.util.find_spec("helion") is not None:
            # the plan reads seq_info's fields where seq_info.py puts them
            self.assertIsInstance(
                helion_attention_swap.plan_source(2048, plan.swaps[0].scale), str
            )

    def test_operands_the_export_gpu_cannot_back_keep_sdpa_varlen(self) -> None:
        # The capture and the C export each back a swapped call's operands
        # whole (the 1M-row pool's): with less free memory on the export GPU
        # than they need (stood in for), every such call keeps sdpa_varlen,
        # reported and never emitted; the strict mode refuses, naming the bytes.
        swapped = len(self._plan("forward_others").swaps)
        with patch.object(helion_cute, "free_device_bytes", return_value=256 << 20):
            plan = self._plan("forward_others", strict=False)
            self.assertEqual((plan.swaps, plan.emitted), ([], []))
            kept = [skip for skip in plan.skips if not skip.by_design]
            self.assertEqual(len(kept), swapped)
            for skip in kept:
                self.assertRegex(
                    skip.reason,
                    "^its capture and its C export each allocate [0-9]+ MiB of "
                    "example operands, more than the 256 MiB free",
                )
            with self.assertRaisesRegex(RuntimeError, "MiB of example operands"):
                self._plan("forward_others")

    def test_the_step_length_is_the_token_width(self) -> None:
        """Each swapped call's T, which its torch.cond compares with 256, is the
        step's token width (the tokens input's dim), not the logits selector's
        rows."""
        plan = self._plan("forward_others")
        signature = self.program.graph_signature
        inputs = {
            n.name: n.meta["val"]
            for n in self.program.graph.nodes
            if n.op == "placeholder" and n.name in signature.user_inputs
        }
        tokens, _, logits_to_keep = (inputs[name] for name in signature.user_inputs)
        width, rows = tokens.shape[1], logits_to_keep.shape[0]
        self.assertNotEqual(str(width), str(rows))
        self.assertTrue(plan.emitted)
        for call in plan.emitted:
            self.assertEqual(str(call.length), str(width))

    def test_the_swap_imports_no_helion_testing_module(self) -> None:
        """The swap and its kernel source import only the ``helion`` library,
        never ``helion._testing``."""
        for name in (
            helion_attention_swap.__name__,
            "executorch.backends.cuda.helion.kernels.bf16_kv_attention",
        ):
            # through the module's loader, without running it (a zip PAR has
            # no source files)
            spec = importlib.util.find_spec(name)
            self.assertIsNotNone(spec, name)
            source = spec.loader.get_source(name)
            self.assertIsNotNone(source, name)
            tree = ast.parse(source)
            imported = [
                name
                for node in ast.walk(tree)
                for name in (
                    [alias.name for alias in node.names]
                    if isinstance(node, ast.Import)
                    else (
                        [node.module or ""]
                        if isinstance(node, ast.ImportFrom)
                        else (
                            [node.value]
                            if isinstance(node, ast.Constant)
                            and isinstance(node.value, str)
                            else []
                        )
                    )
                )
            ]
            self.assertFalse(
                [n for n in imported if n.startswith("helion._testing")], name
            )

    def test_static_methods_are_decode_steps(self) -> None:
        for n in FORWARD_SIZES:
            plan = self._plan(f"forward_{n}")
            self.assertFalse(plan.swaps, n)
            self.assertEqual(len(plan.skips), CONFIG.n_layers, n)
            for skip in plan.skips:
                self.assertTrue(skip.by_design, (n, skip.reason))
                self.assertIn("decode-width step", skip.reason)


class HelionAttentionMethodTest(_SwapPlan):
    """export_solo --helion-attention on a program of one sequence: the CUDA
    batching export at --max-seq-len 131072 --max-step-tokens 512 --kv-layout
    sequence --max-kv-seqs 1, BF16 K/V."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.programs, cls.partitioner = _exported(
            131072, 512, 1, "bf16", helion_attention=True
        )
        cls.constants = dict(_CONSTANTS)

    def test_helion_attention_exports_a_second_prefill_method(self) -> None:
        """--helion-attention: forward_others_helion, forward_others with the
        swap on (ON, strict), beside forward_others with it off, so the
        worker can pick either at run time; every other method keeps it off."""
        self.assertIn(HELION_ATTENTION_METHOD, self.programs)
        self.assertIn("forward_others", self.programs)
        # the capability its kernels are compiled for: the export GPU's
        self.assertEqual(self.constants[HELION_ATTENTION_CAPABILITY_METHOD], 120)
        for name in self.programs:
            (method_partitioner,) = self.partitioner[name]
            specs = {
                spec.key: spec.value
                for spec in method_partitioner.delegation_spec.compile_specs
            }
            if name not in ("forward_others", HELION_ATTENTION_METHOD) and not (
                name.startswith("forward_")
            ):
                continue
            on = name == HELION_ATTENTION_METHOD
            self.assertEqual(
                specs[helion_attention_swap.COMPILE_SPEC_KEY],
                b"ON" if on else b"OFF",
                name,
            )
            self.assertEqual(
                specs[helion_attention_swap.STRICT_COMPILE_SPEC_KEY],
                b"ON" if on else b"OFF",
                name,
            )
        # the Helion method plans every attention layer
        plan = self._plan(HELION_ATTENTION_METHOD)
        self.assertEqual(
            Counter(swap.kind for swap in plan.swaps),
            {"sliding": 3, "global": 1},
            [skip.reason for skip in plan.skips],
        )
        self.assertFalse(plan.skips)

    def test_helion_attention_needs_the_sequence_layout(self) -> None:
        """--helion-attention on the cell layout would export a
        forward_others_helion that swaps nothing: the export refuses it."""
        model = MuseGlimmerModel(CONFIG).to(torch.bfloat16).eval()
        with (
            tempfile.TemporaryDirectory() as out,
            self.assertRaisesRegex(ValueError, "kv_layout='sequence'"),
        ):
            export_cuda_batching(
                model,
                CONFIG,
                out,
                max_step_tokens=512,
                max_cells=513,
                forward_sizes=FORWARD_SIZES,
                device_sampling=False,
                kv_layout="cell",
                helion_attention=True,
            )


class HelionQ4GemmMethodTest(unittest.TestCase):
    """export_solo --helion-q4-gemm: the q4_zpf16_a8 GEMM swap in the Helion
    prefill method only, so forward_others keeps every Triton op and the
    run-time capability check covers both swaps (one program serves an RTX 4090
    with its Helion kernels and other GPUs with forward_others)."""

    def test_only_the_helion_method_swaps(self) -> None:
        from executorch.backends.cuda.cuda_backend import CudaBackend
        from executorch.backends.cuda.helion import q4_zpf16_a8_swap

        programs, partitioner = _exported(
            131072, 512, 16, "bf16", helion_attention=True, helion_q4_gemm=True
        )
        helion_passes = (
            "ReplaceQ4Zpf16A8PrefillWithHelionPass",
            "FinishHelionPrefillAttentionPass",
        )
        for name in programs:
            (method_partitioner,) = partitioner[name]
            specs = method_partitioner.delegation_spec.compile_specs
            on = name == HELION_ATTENTION_METHOD
            self.assertEqual(
                q4_zpf16_a8_swap.kernel_mode(specs), "ON" if on else "OFF", name
            )
            with patch.object(
                helion_attention_swap, "plan_capability", return_value=(8, 9)
            ):
                passes = {
                    type(p).__name__ for p in CudaBackend.get_custom_passes(specs)
                }
            # no Helion swap runs in forward_others or the static methods
            self.assertEqual(
                {p for p in helion_passes if p in passes},
                set(helion_passes) if on else set(),
                name,
            )

    def test_helion_capability_of_another_gpu_compiles_the_default_kernels(
        self,
    ) -> None:
        """--helion-capability 8.9 exported on an SM120 GPU: forward_others_helion
        without Helion swaps, and the recorded capability 8.9, so the program
        equals an RTX 4090 export's outside its CUDA libraries (merge_ptes)."""
        from executorch.backends.cuda.helion import q4_zpf16_a8_swap

        for export_gpu, swapped in (((12, 0), False), ((8, 9), True)):
            programs, partitioner = _exported(
                131072,
                512,
                16,
                "bf16",
                helion_attention=True,
                helion_q4_gemm=True,
                helion_capability=(8, 9),
                export_gpu=export_gpu,
            )
            self.assertIn(HELION_ATTENTION_METHOD, programs)
            self.assertEqual(_CONSTANTS[HELION_ATTENTION_CAPABILITY_METHOD], 89)
            (method_partitioner,) = partitioner[HELION_ATTENTION_METHOD]
            specs = method_partitioner.delegation_spec.compile_specs
            mode = "ON" if swapped else "OFF"
            self.assertEqual(q4_zpf16_a8_swap.kernel_mode(specs), mode)
            self.assertEqual(helion_attention_swap.kernel_mode(specs), mode)

    def test_helion_q4_gemm_needs_an_export_gpu_with_its_kernels(self) -> None:
        # SM100 and SM103 run the attention plan but have no Helion GEMM; there
        # another GPU's helion_capability still gives the default kernels.
        from executorch.backends.cuda.helion import q4_zpf16_a8_swap

        def exported(gpu, capability, q4):
            _, partitioner = _exported(
                131072,
                512,
                16,
                "bf16",
                helion_attention=True,
                helion_q4_gemm=q4,
                helion_capability=capability,
                export_gpu=gpu,
            )
            (method_partitioner,) = partitioner[HELION_ATTENTION_METHOD]
            specs = method_partitioner.delegation_spec.compile_specs
            return (
                helion_attention_swap.kernel_mode(specs),
                q4_zpf16_a8_swap.kernel_mode(specs),
            )

        # an export GPU without the plan either
        with self.assertRaisesRegex(ValueError, "no kernels for the export"):
            exported(None, None, True)
        for gpu in ((10, 0), (10, 3)):
            for capability in (None, gpu):
                with self.assertRaisesRegex(ValueError, "no kernels for the export"):
                    exported(gpu, capability, True)
            self.assertEqual(exported(gpu, (8, 9), True), ("OFF", "OFF"))
            self.assertEqual(exported(gpu, None, False), ("ON", "OFF"))

    def test_helion_q4_gemm_needs_the_helion_method(self) -> None:
        model = MuseGlimmerModel(CONFIG).to(torch.bfloat16).eval()
        with (
            tempfile.TemporaryDirectory() as out,
            self.assertRaisesRegex(ValueError, "needs helion_attention"),
        ):
            export_cuda_batching(
                model,
                CONFIG,
                out,
                max_step_tokens=512,
                max_cells=513,
                forward_sizes=FORWARD_SIZES,
                device_sampling=False,
                kv_layout="sequence",
                helion_q4_gemm=True,
            )


class MuseInferenceSwapPlanTest(_SwapPlan):
    """muse-inference's CUDA export: --max-seq-len 131072 --max-step-tokens 512
    --kv-layout sequence --max-kv-seqs 16 --forward-sizes 1,4, BF16 K/V."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.programs, cls.partitioner = _exported(131072, 512, 16, "bf16")

    def test_every_attention_layer_of_the_dynamic_prefill_is_swapped(self) -> None:
        plan = self._plan("forward_others")
        self.assertEqual(
            Counter(swap.kind for swap in plan.swaps),
            {"sliding": 3, "global": 1},
            [skip.reason for skip in plan.skips],
        )
        self.assertFalse(plan.skips)
        # 32 rows of seq_info: the varlen spelling
        for call in plan.emitted:
            self.assertTrue(call.swap.segmented)
            self.assertEqual(
                call.seq_info_shape, (32, helion_attention_swap.SEQ_INFO_WIDTH)
            )
        if importlib.util.find_spec("helion") is not None:
            self.assertIsInstance(
                helion_attention_swap.plan_source(2048, plan.swaps[0].scale, True),
                str,
            )

    def test_q4_global_layer_keeps_sdpa_varlen(self) -> None:
        programs, partitioner = _exported(131072, 512, 16, "q4_gs32_zpf16")
        self.programs, self.partitioner = programs, partitioner
        plan = self._plan("forward_others")
        self.assertEqual(Counter(swap.kind for swap in plan.swaps), {"sliding": 3})
        (skip,) = plan.skips
        self.assertTrue(skip.by_design)
        self.assertIn("in a program of several sequences", skip.reason)
