# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MLX integration tests for the Muse Glimmer pipeline.

Run from an OSS ExecuTorch checkout with the MLX backend installed, via
``run.py``:

    python dev/run.py executorch.examples.models.muse_glimmer.tests.test_mlx_pipeline

Backend-agnostic tests live in ``test_pipeline.py``; CUDA tests in
``test_cuda_pipeline.py``.
"""

import copy
import functools
import itertools
import math
import os
import subprocess
import sys
import tempfile
import types
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from executorch.examples.models.muse_glimmer.model.model import MuseGlimmerModel
from executorch.examples.models.muse_glimmer.tests.test_pipeline import (
    build_random_tiny_model,
    HAS_QUANT_DEPS,
    TINY_CONFIG,
)

# MLX export fixes the prefill chunk at 512, which sets two minimums: the KV
# cache length, and the sliding-window size (the ring buffer requires
# max_write_len <= window). The shared tiny fixture uses a 64-token cache and a
# window of 16, so widen both here.
MLX_CONFIG = replace(TINY_CONFIG, max_seq_len=1024, global_attn_cfg="[512,512,512,0]")
QUERY_SCALE = 43.7840518911 / math.sqrt(TINY_CONFIG.head_dim)


def _require_mlx(testcase: unittest.TestCase):
    try:
        from executorch.examples.models.muse_glimmer.source_transformations import mlx
    except ImportError as e:
        testcase.skipTest(f"MLX backend required (OSS-only): {e}")
    return mlx


def _interleaved_rope(x, positions, inv_freq):
    """RoPE on adjacent pairs (2i, 2i + 1) of x [B, H, T, D], in FP32."""
    phase = torch.outer(positions.float(), inv_freq)
    cos, sin = phase.cos(), phase.sin()
    pairs = x.float().unflatten(-1, (-1, 2))
    even, odd = pairs[..., 0], pairs[..., 1]
    rotated = torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1)
    return rotated.flatten(-2).to(x.dtype)


@functools.cache
def _mlx_transforms():
    """The MLX source transformations. Without the MLX delegate they load with
    the backend package stubbed: the MLX custom ops and KV caches they use are
    plain PyTorch, so the transforms run on any host. The stubbed package and
    its modules are dropped afterwards (except the registered custom ops), so
    the transforms still fail to import where the tests that lower to MLX
    expect it; modules outside it, such as the shared KV-cache op, stay."""
    try:
        from executorch.examples.models.muse_glimmer.source_transformations import mlx

        return mlx
    except ImportError:
        pass
    import executorch.backends
    from executorch.examples.models.muse_glimmer import source_transformations

    name = "executorch.backends.mlx"
    package = types.ModuleType(name)
    package.__path__ = [
        os.path.join(os.path.dirname(executorch.backends.__file__), "mlx")
    ]
    path = os.path.join(os.path.dirname(source_transformations.__file__), "mlx.py")
    module = types.ModuleType("_muse_glimmer_mlx_transforms")
    module.__file__ = path
    loaded = set(sys.modules)
    sys.modules[name] = package
    try:
        with open(path) as f:
            exec(compile(f.read(), path, "exec"), module.__dict__)
    finally:
        for key in set(sys.modules) - loaded - {f"{name}.custom_ops"}:
            if key == name or key.startswith(f"{name}."):
                del sys.modules[key]
        if getattr(executorch.backends, "mlx", None) is package:
            del executorch.backends.mlx
    return module


class MLXSourceTransformTest(unittest.TestCase):
    def setUp(self) -> None:
        _require_mlx(self)

    def test_swaps_attention_modules(self) -> None:
        """Each layer's attention is replaced with the MLX attention module."""
        from executorch.examples.models.muse_glimmer.source_transformations.mlx import (
            mlx_source_transformations,
            MLXMuseGlimmerAttention,
        )

        model = build_random_tiny_model()
        mlx_source_transformations(model, dtype=torch.bfloat16)

        for layer in model.layers:
            self.assertIsInstance(layer.self_attn, MLXMuseGlimmerAttention)

    def test_installs_prefill_entry_points(self) -> None:
        """The MLX transforms install the embed_text / prefill entry points used
        by the vision path (embeds-input prefill + host sampling)."""
        from executorch.examples.models.muse_glimmer.source_transformations.mlx import (
            mlx_source_transformations,
        )

        model = build_random_tiny_model()
        mlx_source_transformations(model, dtype=torch.bfloat16)

        for name in (
            "mlx_embed_text",
            "mlx_prefill_forward",
            "mlx_logits_from_embeds",
        ):
            self.assertTrue(callable(getattr(model, name, None)), name)


class MLXQueryScalingTest(unittest.TestCase):
    """Runs on any host: ``_mlx_transforms`` stubs the MLX delegate."""

    def test_transforms_keep_shared_modules(self):
        """Loading the transforms first, in a fresh process, leaves one
        KV-cache op module and one model module."""
        code = (
            "import importlib\n"
            "from executorch.examples.models.muse_glimmer.tests import test_mlx_pipeline\n"
            "mlx = test_mlx_pipeline._mlx_transforms()\n"
            "cache = importlib.import_module("
            "'executorch.extension.llm.cache.update_and_attend')\n"
            "assert mlx.update_and_attend is cache.update_and_attend\n"
            "model = importlib.import_module("
            "'executorch.examples.models.muse_glimmer.model.model')\n"
            "assert mlx.MuseGlimmerAttention is model.MuseGlimmerAttention\n"
        )
        subprocess.run([sys.executable, "-c", code], check=True, timeout=600)

    def _mlx_model(self, use_offgraph_kv_cache, use_qk_norm=True):
        model = build_random_tiny_model(replace(TINY_CONFIG, use_qk_norm=use_qk_norm))
        _mlx_transforms().mlx_source_transformations(
            model, dtype=torch.bfloat16, use_offgraph_kv_cache=use_offgraph_kv_cache
        )
        return model

    def test_attention_scales_the_query_before_rope(self):
        """In the graph and off it, the MLX attention hands attention the
        normed query times the query scale, rounded to BF16 before RoPE (the
        reference's BF16 query times the Python float), and the scale
        1/sqrt(head_dim), on RoPE (sliding-window) and NoPE (global) layers.
        Without QK norm it hands attention the unscaled query and the folded
        scale, as before."""
        mlx = _mlx_transforms()
        x = torch.randn(1, 5, TINY_CONFIG.dim).bfloat16()
        positions = torch.arange(3, 8)
        calls = []

        def custom_sdpa(q, k, v, start_pos, **kwargs):
            calls.append((q, kwargs["scale"]))
            return torch.zeros_like(q)

        def update_and_attend(q, k, v, positions, layer_idx, scale, dtype):
            calls.append((q, scale))
            return torch.zeros_like(q)

        for offgraph, use_qk_norm in itertools.product((False, True), (True, False)):
            model = self._mlx_model(offgraph, use_qk_norm)
            for layer in model.layers:
                attn = layer.self_attn
                head_dim = attn.head_dim
                qkv = attn.qkv_proj(attn.qkv_proj_norm(x))
                q = qkv[..., : attn.q_dim].view(1, 5, attn.n_heads, head_dim)
                if use_qk_norm:
                    q = F.rms_norm(q, (head_dim,), eps=TINY_CONFIG.norm_eps)
                    q = q * QUERY_SCALE
                expected = q.transpose(1, 2)
                if attn.use_rope and offgraph:
                    expected = _interleaved_rope(expected, positions, attn.inv_freq)
                elif attn.use_rope:
                    expected = torch.ops.mlx.rope(
                        expected, head_dim, 3, True, attn.rope_theta, 1.0, None
                    )
                calls.clear()
                with (
                    patch.object(torch.ops.mlx, "custom_sdpa", custom_sdpa),
                    patch.object(mlx, "update_and_attend", update_and_attend),
                    torch.no_grad(),
                ):
                    attn(x, positions)
                ((actual, scale),) = calls
                key = (offgraph, use_qk_norm, layer)
                self.assertTrue(torch.equal(actual, expected), key)
                folded = QUERY_SCALE / math.sqrt(head_dim)
                self.assertEqual(
                    scale, 1 / math.sqrt(head_dim) if use_qk_norm else folded
                )

    def test_exported_attention_keeps_the_fp32_query_scale(self):
        """Exported and lowered to edge, each MLX attention, in the graph and
        off it, multiplies its FP32 query by the FP32 query scale (as a BF16
        constant it would be 5.46875), rounds the product to BF16 once, and
        attends at 1/sqrt(head_dim); the in-graph attention reproduces the
        eager one to within one BF16 ulp per element (on some hosts the eager
        and lowered kernels differ in the last bit)."""
        from executorch.exir import EdgeCompileConfig, to_edge
        from executorch.exir.dialects._ops import ops as exir_ops

        x = torch.randn(1, 5, TINY_CONFIG.dim).bfloat16()
        positions = torch.arange(5)
        config = EdgeCompileConfig(_check_ir_validity=False)
        for offgraph in (False, True):
            model = self._mlx_model(offgraph)
            # The transforms register the attention ops.
            attend_targets = (
                exir_ops.edge.mlx.custom_sdpa.default,
                exir_ops.edge.kvcache.update_and_attend.default,
            )
            for i in (0, 3):
                attn = model.layers[i].self_attn
                reference = copy.deepcopy(attn)
                program = torch.export.export(attn, (x, positions), strict=False)
                edge = to_edge(program, compile_config=config).exported_program()
                # Edge lifts the scalar to a constant buffer.
                buffers = edge.graph_signature.inputs_to_buffers
                muls = [
                    node
                    for node in edge.graph.nodes
                    if node.target == exir_ops.edge.aten.mul.Tensor
                    and node.args[1].name in buffers
                ]
                self.assertEqual(len(muls), 1, (offgraph, i))
                scale = edge.state_dict[buffers[muls[0].args[1].name]]
                self.assertEqual(scale.dtype, torch.float32)
                self.assertTrue(torch.equal(scale, torch.tensor(QUERY_SCALE)))
                (attend,) = [n for n in edge.graph.nodes if n.target in attend_targets]
                # The scale argument of update_and_attend and custom_sdpa.
                scale = attend.args[5 if offgraph else 7]
                self.assertEqual(scale, 1 / math.sqrt(TINY_CONFIG.head_dim))
                if offgraph:
                    continue
                module = edge.module()
                (mul,) = [n for n in module.graph.nodes if n.name == muls[0].name]
                (cast,) = mul.users
                interpreter = torch.fx.Interpreter(module, garbage_collect_values=False)
                with torch.no_grad():
                    expected = reference(x, positions)
                    actual = interpreter.run(x, positions)
                query = interpreter.env[mul.args[0]]
                self.assertEqual(query.dtype, torch.float32)
                self.assertTrue(torch.equal(query, query.bfloat16().float()))
                self.assertTrue(
                    torch.equal(
                        interpreter.env[cast], (query * QUERY_SCALE).bfloat16()
                    ),
                    i,
                )
                magnitude = expected.abs()
                ulp = torch.nextafter(magnitude, torch.tensor(math.inf)) - magnitude
                error = (actual.float() - expected.float()).abs()
                self.assertTrue((error <= ulp.float()).all(), i)


@unittest.skipUnless(HAS_QUANT_DEPS, "torchao quantization dependencies not available")
class MLXExportTest(unittest.TestCase):
    def setUp(self) -> None:
        _require_mlx(self)

    def test_export_produces_pte(self) -> None:
        """quantize -> pack (MLX) -> export lowers to a .pte via the MLX backend."""
        from executorch.examples.models.muse_glimmer.export.export_solo import (
            export_and_lower,
        )
        from executorch.examples.models.muse_glimmer.tests.test_pipeline import (
            DEFAULT_RECIPE,
        )
        from executorch.extension.llm.export.load import assign_state_dict
        from executorch.extension.llm.export.quant import quantize_model, to_default

        try:
            from executorch.runtime import Runtime, Verification
        except ImportError as e:
            self.skipTest(f"ExecuTorch runtime required: {e}")

        model = build_random_tiny_model()
        state_dict = quantize_model(model, DEFAULT_RECIPE)

        with torch.device("meta"):
            model = MuseGlimmerModel(MLX_CONFIG)
        assign_state_dict(model, state_dict, convert=to_default)
        model.eval()

        with tempfile.TemporaryDirectory() as out_dir:
            export_and_lower(model, MLX_CONFIG, out_dir, backend="mlx")
            pte = os.path.join(out_dir, "model.pte")
            self.assertTrue(os.path.exists(pte))
            program = Runtime.get().load_program(pte, verification=Verification.Minimal)
            self.assertTrue(
                {
                    "embed_text",
                    "forward_from_embeddings",
                }.issubset(program.method_names)
            )
            self.assertNotIn("decode_from_embedding", program.method_names)

    def test_vision_export_produces_pte(self) -> None:
        """Vision is additive to the legacy embeddings-input contract."""
        self._export_vision()

    def test_offgraph_vision_export_produces_pte(self) -> None:
        """The same vision method is additive to the selected-logits ABI."""
        self._export_vision(use_offgraph_kv_cache=True)

    def _export_vision(self, use_offgraph_kv_cache: bool = False) -> None:
        try:
            import gguf  # noqa: F401
        except (ImportError, ModuleNotFoundError):  # noqa: B014
            self.skipTest("gguf package required")

        from executorch.examples.models.muse_glimmer.export.export_solo import (
            export_and_lower,
        )
        from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import (
            load_mmproj_vision_model,
        )
        from executorch.examples.models.muse_glimmer.tests.test_pipeline import (
            _mmproj_vision_config,
            build_mmproj_gguf,
            DEFAULT_RECIPE,
        )
        from executorch.extension.llm.export.load import assign_state_dict
        from executorch.extension.llm.export.quant import quantize_model, to_default

        try:
            from executorch.runtime import Runtime, Verification
        except ImportError as e:
            self.skipTest(f"ExecuTorch runtime required: {e}")

        model = build_random_tiny_model()
        state_dict = quantize_model(model, DEFAULT_RECIPE)
        with torch.device("meta"):
            model = MuseGlimmerModel(MLX_CONFIG)
        assign_state_dict(model, state_dict, convert=to_default)
        model.eval()

        with tempfile.TemporaryDirectory() as tmp:
            gguf_path = os.path.join(tmp, "mmproj.gguf")
            build_mmproj_gguf(gguf_path)
            # The off-graph export also carries the ij grid constant.
            vision_model, pos_table, _ = load_mmproj_vision_model(
                gguf_path,
                config=replace(
                    _mmproj_vision_config(), pos_emb_ij=use_offgraph_kv_cache
                ),
                backend="mlx",
            )
            out_dir = os.path.join(tmp, "out")
            export_and_lower(
                model,
                MLX_CONFIG,
                out_dir,
                backend="mlx",
                vision_model=vision_model,
                pos_embed_table=pos_table,
                max_vision_patches=1024,
                use_offgraph_kv_cache=use_offgraph_kv_cache,
                # The off-graph API must align the separately loaded BF16 tower
                # with an FP16 decoder; the legacy test keeps its original dtype.
                activation_dtype=(
                    torch.float16 if use_offgraph_kv_cache else torch.bfloat16
                ),
            )
            self.assertTrue(os.path.exists(os.path.join(out_dir, "model.pte")))
            self.assertTrue(os.path.exists(os.path.join(out_dir, "pos_embed.bin")))

            program = Runtime.get().load_program(
                os.path.join(out_dir, "model.pte"), verification=Verification.Minimal
            )
            self.assertIn("vision_encoder", program.method_names)
            vision_meta = program.metadata("vision_encoder")
            self.assertEqual(vision_meta.num_inputs(), 9)
            self.assertEqual(vision_meta.num_outputs(), 1)
            self.assertEqual(
                vision_meta.output_tensor_meta(0).sizes(), (1, 256, MLX_CONFIG.dim)
            )
            self.assertEqual(
                vision_meta.output_tensor_meta(0).dtype(),
                5 if use_offgraph_kv_cache else 15,
            )
            self.assertEqual(
                program.load_method("get_max_vision_patches").execute([]), [1024]
            )
            self.assertEqual(
                "get_vision_pos_emb_ij" in program.method_names, use_offgraph_kv_cache
            )
            if use_offgraph_kv_cache:
                self.assertEqual(
                    program.load_method("get_vision_pos_emb_ij").execute([]), [True]
                )
                self.assertNotIn("get_mutable_buffer_metadata", program.method_names)
                self.assertNotIn("draft_forward", program.method_names)
                self.assertEqual(
                    program.load_method("get_logits_to_keep_mode").execute([]), [2]
                )
                self.assertEqual(
                    program.load_method("get_activation_dtype").execute([]), [5]
                )
                self.assertEqual(
                    program.load_method("get_vision_hidden_size").execute([]),
                    [MLX_CONFIG.dim],
                )
                self.assertEqual(
                    program.load_method("get_max_seq_len").execute([]), [512]
                )
                self.assertEqual(
                    program.load_method("get_max_context_len").execute([]),
                    [MLX_CONFIG.max_seq_len],
                )
                decoder_meta = program.metadata("forward_from_embeddings")
                self.assertEqual(decoder_meta.num_inputs(), 3)
                self.assertEqual(decoder_meta.num_outputs(), 1)
                self.assertEqual(
                    [decoder_meta.input_tensor_meta(i).dtype() for i in range(3)],
                    [5, 4, 4],
                )
                self.assertEqual(decoder_meta.output_tensor_meta(0).dtype(), 6)
                self.assertEqual(
                    decoder_meta.output_tensor_meta(0).sizes(),
                    (1, 512, MLX_CONFIG.vocab_size),
                )


class MLXVisionLoaderTest(unittest.TestCase):
    """MLX packing keeps quantized vision weights as raw GGUF tensors (for the
    MLX quantized/gguf custom kernels) rather than the CUDA packed classes."""

    def setUp(self) -> None:
        try:
            import gguf  # noqa: F401
        except (ImportError, ModuleNotFoundError):  # noqa: B014
            self.skipTest("gguf package required")

    def test_mlx_backend_keeps_raw_gguf(self) -> None:
        from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import (
            load_mmproj_vision_model,
        )
        from executorch.examples.models.muse_glimmer.tests.test_pipeline import (
            _mmproj_vision_config,
            build_mmproj_gguf,
        )
        from executorch.extension.llm.export.gguf import ExportableGGUFTensor

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "mmproj.gguf")
            build_mmproj_gguf(path)
            model, pos_table, _ = load_mmproj_vision_model(
                path, config=_mmproj_vision_config(), backend="mlx"
            )

        blk0 = model.blocks[0]
        # Q4_K and Q6_K weights alike stay raw ExportableGGUFTensor for MLX.
        self.assertIsInstance(blk0.attn.q_proj.weight.data, ExportableGGUFTensor)
        self.assertIsInstance(blk0.attn.v_proj.weight.data, ExportableGGUFTensor)
        self.assertIsInstance(model.vision_proj.weight.data, ExportableGGUFTensor)
        # Biases / norms / patch embed stay plain bf16 (both backends).
        self.assertEqual(blk0.attn.q_proj.bias.dtype, torch.bfloat16)
        self.assertEqual(model.conv1_linear.weight.dtype, torch.bfloat16)
        self.assertEqual(pos_table.dtype, torch.bfloat16)


if __name__ == "__main__":
    # run.py executes this module via runpy without installing it as
    # sys.modules["__main__"], so unittest.main()'s default __main__ discovery
    # finds no tests. Collect this module's TestCases explicitly instead.
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for _obj in list(globals().values()):
        if isinstance(_obj, type) and issubclass(_obj, unittest.TestCase):
            suite.addTests(loader.loadTestsFromTestCase(_obj))
    _result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if _result.wasSuccessful() else 1)
