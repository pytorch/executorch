# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CUDA-specific integration tests for the Muse Glimmer pipeline.

Tests pack -> inference -> export on a tiny model using the CUDA backend.
Backend-agnostic tests (quantize, save, load) live in ``test_pipeline.py``.

Requires CUDA.

Usage:
    python -m pytest examples/models/muse-glimmer/tests/test_cuda_pipeline.py -v
"""

import copy
import json
import os
import tempfile
import unittest
from dataclasses import replace

import executorch.backends.cuda.quantize_op_dispatch as _quantize_op_dispatch  # noqa: F401
import torch
from executorch.backends.cuda.coalesced_int4_tensor import CudaCoalescedInt4Tensor
from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
from executorch.backends.cuda.passes.lower_offgraph_kv import _store_prologue
from executorch.examples.models.muse_glimmer.export.common import (
    mutable_buffer_metadata,
)
from executorch.examples.models.muse_glimmer.export.export_solo import (
    export_and_lower,
    load_prequantized_model,
)
from executorch.examples.models.muse_glimmer.inference import (
    _move_to_cuda,
    BOS_TOKEN_ID,
    generate,
)
from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import _finalize
from executorch.examples.models.muse_glimmer.model.model import (
    FlatKVCache,
    materialize_runtime_buffers,
)
from executorch.examples.models.muse_glimmer.source_transformations.cuda import (
    add_dflash_hidden_tapping,
    add_on_device_sampler,
    cuda_source_transformations,
    enable_offgraph_kv_cache,
    offgraph_kv_cache_geometry,
)
from executorch.examples.models.muse_glimmer.tests.test_pipeline import (
    build_random_tiny_model,
    DEFAULT_RECIPE,
    MockTokenizer,
    save_checkpoint,
    TINY_CONFIG,
)
from executorch.exir import EdgeCompileConfig, to_edge
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.extension.llm.cache.reference_cache import (
    CacheConfig,
    LayerPolicy,
    SequenceReferenceCache,
)
from executorch.extension.llm.cache.update_and_attend import REGISTRY
from executorch.extension.llm.export.quant import quantize_model


def _require_cuda(testcase: unittest.TestCase) -> None:
    if not torch.cuda.is_available():
        testcase.skipTest("CUDA required")


class TestMutableBufferMetadataTest(unittest.TestCase):
    def test_combined_model_contains_target_and_draft_kv_caches(self):
        combined = torch.nn.Module()
        combined.target = torch.nn.Module()
        combined.target.kv_cache = FlatKVCache(1, 4, 2, 8)
        combined.draft = torch.nn.Module()
        combined.draft.kv_cache = FlatKVCache(1, 4, 2, 8)

        metadata = json.loads(mutable_buffer_metadata(combined))

        self.assertEqual(1, metadata["version"])
        self.assertCountEqual(
            [
                "target.kv_cache.k_cache",
                "target.kv_cache.v_cache",
                "draft.kv_cache.k_cache",
                "draft.kv_cache.v_cache",
            ],
            metadata["mutable_buffers"],
        )

    def test_offgraph_manifest_replaces_every_kv_cache(self):
        model = build_random_tiny_model()

        manifest = json.loads(enable_offgraph_kv_cache(model, 8))

        self.assertEqual(1, manifest["version"])
        self.assertEqual(TINY_CONFIG.max_seq_len, manifest["maximum_capacity"])
        self.assertEqual(8, manifest["max_write"])
        self.assertEqual(TINY_CONFIG.n_layers, len(manifest["layers"]))
        self.assertFalse(
            any(hasattr(layer.self_attn, "kv_cache") for layer in model.layers)
        )
        self.assertEqual(
            {"flat", "ring"}, {layer["policy"] for layer in manifest["layers"]}
        )

    def test_offgraph_geometry_matches_the_model_layers(self):
        model = build_random_tiny_model()
        enable_offgraph_kv_cache(model, 8)

        geometry = offgraph_kv_cache_geometry(model)

        self.assertEqual(TINY_CONFIG.n_layers, geometry["get_n_caches"])
        for name in ("get_kv_heads", "get_head_dims", "get_windows"):
            self.assertEqual(TINY_CONFIG.n_layers, geometry[name].numel())
        # A sliding layer publishes its window; a global layer publishes 0.
        self.assertEqual(
            [layer.self_attn.is_sliding for layer in model.layers],
            [window > 0 for window in geometry["get_windows"].tolist()],
        )

    def test_offgraph_q4_gs32_zpf16_store_takes_over_the_global_layers_k_norm(self):
        # LowerOffGraphKVPass matches each global (NoPE) layer's K norm, head
        # transposes and projection columns in the edge program the CUDA
        # partitioner keeps whole; a rotated K stays in the graph.
        model = build_random_tiny_model()
        enable_offgraph_kv_cache(model, 8)
        materialize_runtime_buffers(model, dtype=torch.bfloat16)
        tokens = torch.zeros(1, 4, dtype=torch.long)
        with torch.no_grad():
            program = torch.export.export(model, (tokens, torch.arange(4)))
        preserved, _ = CudaPartitioner([]).ops_to_not_decompose(program)
        edge = to_edge(
            program,
            compile_config=EdgeCompileConfig(
                _check_ir_validity=False, preserve_ops=preserved
            ),
        ).exported_program()
        target = exir_ops.edge.kvcache.update_and_attend.default
        prologues = [_store_prologue(n) for n in edge.graph.nodes if n.target == target]
        self.assertEqual(TINY_CONFIG.n_layers, len(prologues))
        self.assertIn(None, prologues)
        self.assertTrue(any(p is not None for p in prologues))
        for layer, prologue in zip(model.layers, prologues):
            attn = layer.self_attn
            if attn.use_rope:
                self.assertIsNone(prologue)
                continue
            self.assertEqual(TINY_CONFIG.norm_eps, prologue.k_norm_eps)
            # K and V are read in place from the fused [q; k; v; og] projection.
            self.assertTrue(attn.fuse_qkv and not attn.fuse_qko)
            k_end = attn.q_dim + attn.kv_dim
            self.assertEqual((attn.q_dim, k_end, attn.n_kv_heads), prologue.k_cols)
            self.assertEqual(
                (k_end, k_end + attn.kv_dim, attn.n_kv_heads), prologue.v_cols
            )

    def test_offgraph_nvfp4_store_takes_over_k_norm_and_rope(self):
        # The NVFP4 store also takes over a rotated K's RoPE: every layer's
        # K norm is matched, and every RoPE layer's rotation.
        model = build_random_tiny_model()
        enable_offgraph_kv_cache(model, 8)
        materialize_runtime_buffers(model, dtype=torch.bfloat16)
        tokens = torch.zeros(1, 4, dtype=torch.long)
        with torch.no_grad():
            program = torch.export.export(model, (tokens, torch.arange(4)))
        preserved, _ = CudaPartitioner([]).ops_to_not_decompose(program)
        edge = to_edge(
            program,
            compile_config=EdgeCompileConfig(
                _check_ir_validity=False, preserve_ops=preserved
            ),
        ).exported_program()
        target = exir_ops.edge.kvcache.update_and_attend.default
        prologues = [
            _store_prologue(n, rope=True)
            for n in edge.graph.nodes
            if n.target == target
        ]
        self.assertEqual(TINY_CONFIG.n_layers, len(prologues))
        for layer, prologue in zip(model.layers, prologues):
            self.assertEqual(TINY_CONFIG.norm_eps, prologue.k_norm_eps)
            self.assertEqual(layer.self_attn.use_rope, prologue.inv_freq is not None)

    def test_offgraph_model_matches_the_in_graph_model(self):
        # Swapping the graph-owned caches for the neutral op must not change
        # what the model computes. The op's reference cache stands in for the
        # runtime, and the steps cross the sliding window.
        in_graph = build_random_tiny_model()
        off_graph = copy.deepcopy(in_graph)
        enable_offgraph_kv_cache(off_graph, 12)
        attn = off_graph.layers[0].self_attn
        cache = SequenceReferenceCache(
            CacheConfig(
                n_layers=TINY_CONFIG.n_layers,
                n_kv_heads=attn.n_kv_heads,
                head_dim=attn.head_dim,
                capacity=TINY_CONFIG.max_seq_len,
                layers=tuple(
                    (
                        LayerPolicy.ring(layer.self_attn.window_size)
                        if layer.self_attn.is_sliding
                        else LayerPolicy.flat()
                    )
                    for layer in off_graph.layers
                ),
            )
        )
        key = f"muse-offgraph-{id(self)}"
        REGISTRY.install(key, cache)
        self.addCleanup(REGISTRY.uninstall, key)

        generator = torch.Generator().manual_seed(0)
        start = 0
        for length in (20, 1, 1, 1, 1, 12):
            tokens = torch.randint(
                0, TINY_CONFIG.vocab_size, (1, length), generator=generator
            )
            input_pos = torch.arange(start, start + length)
            with torch.no_grad():
                expected = in_graph(tokens, input_pos)
                with REGISTRY.active(key):
                    actual = off_graph(tokens, input_pos)
            self.assertTrue(
                torch.equal(expected.argmax(-1), actual.argmax(-1)),
                f"step at {start} diverged",
            )
            self.assertLess((expected - actual).abs().max().item(), 5e-2)
            start += length


class TestCudaInferenceTest(unittest.TestCase):
    def setUp(self):
        _require_cuda(self)

    def test_generate(self):
        """save -> load -> pack -> generate produces valid tokens."""
        with tempfile.TemporaryDirectory() as tmpdir:
            save_checkpoint(tmpdir)
            model, config = load_prequantized_model(
                tmpdir, max_seq_len=TINY_CONFIG.max_seq_len
            )
        _move_to_cuda(model)
        model.eval()
        tokenizer = MockTokenizer(TINY_CONFIG.vocab_size)

        bos = min(BOS_TOKEN_ID, TINY_CONFIG.vocab_size - 1)
        torch.manual_seed(0)
        out = generate(
            model,
            tokenizer,
            prompt="hi",
            max_new_tokens=5,
            temperature=1.0,
            bos_token_id=bos,
            eos_token_id=TINY_CONFIG.vocab_size - 1,
        )
        self.assertIsInstance(out, str)
        self.assertGreater(len(out), 0)

    def test_generate_greedy(self):
        """Near-greedy generation (temperature=0) produces valid output."""
        with tempfile.TemporaryDirectory() as tmpdir:
            save_checkpoint(tmpdir)
            model, config = load_prequantized_model(
                tmpdir, max_seq_len=TINY_CONFIG.max_seq_len
            )
        _move_to_cuda(model)
        model.eval()
        tokenizer = MockTokenizer(TINY_CONFIG.vocab_size)

        bos = min(BOS_TOKEN_ID, TINY_CONFIG.vocab_size - 1)
        out = generate(
            model,
            tokenizer,
            prompt="hi",
            max_new_tokens=3,
            temperature=0.0,
            bos_token_id=bos,
            eos_token_id=TINY_CONFIG.vocab_size - 1,
        )
        self.assertIsInstance(out, str)
        self.assertGreater(len(out), 0)


class TestChunkedPrefillTest(unittest.TestCase):
    """Verify that chunked prefill matches one-token-at-a-time prefill."""

    def setUp(self):
        _require_cuda(self)

    def test_chunked_prefill_matches_sequential(self):
        """Long prompt chunked across ring buffer gives same logits as sequential."""
        with tempfile.TemporaryDirectory() as tmpdir:
            save_checkpoint(tmpdir)
            model_seq, config = load_prequantized_model(
                tmpdir, max_seq_len=TINY_CONFIG.max_seq_len
            )
            model_chunk, _ = load_prequantized_model(
                tmpdir, max_seq_len=TINY_CONFIG.max_seq_len
            )

        _move_to_cuda(model_seq)
        _move_to_cuda(model_chunk)
        model_seq.eval()
        model_chunk.eval()

        # Sliding window from tiny config
        window = 0
        for layer in model_seq.layers:
            if layer.is_sliding:
                window = layer.self_attn.window_size
                break
        chunk_len = 2 * window
        model_chunk.set_max_prefill_chunk(chunk_len)
        prompt_len = TINY_CONFIG.max_seq_len
        torch.manual_seed(0)
        prompt = torch.randint(0, config.vocab_size, (1, prompt_len), device="cuda")

        # Sequential: one token at a time
        with torch.no_grad():
            for i in range(prompt_len):
                tok = prompt[:, i : i + 1]
                pos = torch.tensor([i], dtype=torch.long, device="cuda")
                logits_seq = model_seq(tok, pos)

        # Chunked: max-size chunks, so later chunks wrap the ring buffer.
        with torch.no_grad():
            for start in range(0, prompt_len, chunk_len):
                end = min(start + chunk_len, prompt_len)
                pos = torch.arange(start, end, dtype=torch.long, device="cuda")
                logits_chunk = model_chunk(prompt[:, start:end], pos)

        max_diff = (logits_seq[0, -1].float() - logits_chunk[0, -1].float()).abs().max()
        self.assertTrue(
            torch.allclose(
                logits_seq[0, -1].float(),
                logits_chunk[0, -1].float(),
                atol=1e-2,
                rtol=1e-3,
            ),
            f"Chunked prefill diverged: max_diff={max_diff:.4g}",
        )


class TestDFlashTargetPrefillTest(unittest.TestCase):
    def setUp(self):
        _require_cuda(self)

    def test_target_prefill_matches_target_and_continues_shared_cache(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            save_checkpoint(tmpdir)
            target_ref, config = load_prequantized_model(
                tmpdir, max_seq_len=TINY_CONFIG.max_seq_len
            )
            target_prefill, _ = load_prequantized_model(
                tmpdir, max_seq_len=TINY_CONFIG.max_seq_len
            )

        for model in (target_ref, target_prefill):
            _move_to_cuda(model)
            model.eval()
            cuda_source_transformations(model)
            add_dflash_hidden_tapping(model, [0])

        torch.manual_seed(7)
        prompt = torch.randint(0, config.vocab_size, (1, 7), device="cuda")
        prefill_tokens = prompt[:, :5]
        prefill_pos = torch.arange(5, dtype=torch.long, device="cuda")
        verify_tokens = prompt[:, 5:]
        verify_pos = torch.arange(5, 7, dtype=torch.long, device="cuda")

        with torch.no_grad():
            ref_logits, ref_hidden = target_ref(prefill_tokens, prefill_pos)
            prefill_logits, prefill_hidden = target_prefill.dflash_prefill_forward(
                prefill_tokens, prefill_pos
            )

            ref_verify_logits, ref_verify_hidden = target_ref(verify_tokens, verify_pos)
            shared_verify_logits, shared_verify_hidden = target_prefill(
                verify_tokens, verify_pos
            )

        self.assertEqual(prefill_logits.shape, torch.Size([1, 1, config.vocab_size]))
        torch.testing.assert_close(
            prefill_logits, ref_logits[:, -1:, :], rtol=1e-3, atol=1e-2
        )
        torch.testing.assert_close(prefill_hidden, ref_hidden, rtol=1e-3, atol=1e-2)
        torch.testing.assert_close(
            shared_verify_logits, ref_verify_logits, rtol=1e-3, atol=1e-2
        )
        torch.testing.assert_close(
            shared_verify_hidden, ref_verify_hidden, rtol=1e-3, atol=1e-2
        )


class TestCudaExportTest(unittest.TestCase):
    def setUp(self):
        _require_cuda(self)

    def test_export_from_quantized_checkpoint(self):
        """--prequantized path: load -> pack -> export."""
        from executorch.runtime import Runtime, Verification

        with (
            tempfile.TemporaryDirectory() as ckpt_dir,
            tempfile.TemporaryDirectory() as out_dir,
        ):
            save_checkpoint(ckpt_dir)
            model, config = load_prequantized_model(
                ckpt_dir, max_seq_len=TINY_CONFIG.max_seq_len
            )
            export_and_lower(model, config, out_dir)
            pte = os.path.join(out_dir, "model.pte")
            self.assertTrue(os.path.exists(pte))
            ptd_files = [f for f in os.listdir(out_dir) if f.endswith(".ptd")]
            self.assertGreater(len(ptd_files), 0)
            program = Runtime.get().load_program(pte, verification=Verification.Minimal)
            self.assertTrue(
                {
                    "embed_text",
                    "forward_from_embeddings",
                    "decode_from_embedding",
                }.issubset(program.method_names)
            )

    def test_export_from_bf16_quantize_inline(self):
        """Build bf16 model -> quantize -> pack -> export."""
        model = build_random_tiny_model()
        atomic_sd = quantize_model(model, DEFAULT_RECIPE)

        # _finalize sets config.fuse_* in place, so pass a copy of the shared
        # fixture rather than TINY_CONFIG itself.
        config = replace(TINY_CONFIG)
        model = _finalize(atomic_sd, "cuda", config, torch.bfloat16)

        with tempfile.TemporaryDirectory() as out_dir:
            export_and_lower(model, config, out_dir)
            self.assertTrue(os.path.exists(os.path.join(out_dir, "model.pte")))


class TestNVFP4KVCacheTest(unittest.TestCase):
    """``kv_cache_dtype="nvfp4"``: the model path against the BF16 cache, and
    its export through the CUDA backend with dynamic prefill length."""

    def setUp(self):
        _require_cuda(self)

    def _models(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            save_checkpoint(tmpdir)
            models = [
                load_prequantized_model(tmpdir, max_seq_len=TINY_CONFIG.max_seq_len)[0]
                for _ in range(2)
            ]
        for model, nvfp4 in zip(models, (False, True)):
            _move_to_cuda(model)
            model.eval()
            # As _export_cuda does: rings sized for the longest prefill chunk.
            model.set_max_prefill_chunk(
                min(TINY_CONFIG.max_seq_len - 1, model._sliding_window * 2)
            )
            cuda_source_transformations(model, use_nvfp4_kv_cache=nvfp4)
        return models

    def test_prefill_and_decode_match_bf16_cache(self):
        from executorch.examples.models.muse_glimmer.source_transformations.nvfp4_kv import (
            NVFP4KVCache,
        )

        bf16, nvfp4 = self._models()
        # Only the full-attention layers store NVFP4.
        for layer in nvfp4.layers:
            attn = layer.self_attn
            self.assertEqual(
                isinstance(attn.kv_cache, NVFP4KVCache), not attn.is_sliding
            )
        self.assertTrue(any(not x.self_attn.is_sliding for x in nvfp4.layers))
        torch.manual_seed(3)
        prompt = torch.randint(0, TINY_CONFIG.vocab_size, (1, 60), device="cuda")
        # Prefill, decode, then chunks that wrap the sliding-window rings.
        steps = [(0, 32), (32, 33), (33, 40), (40, 60)]
        with torch.no_grad():
            for start, end in steps:
                pos = torch.arange(start, end, dtype=torch.long, device="cuda")
                ref = bf16(prompt[:, start:end], pos).float()
                out = nvfp4(prompt[:, start:end], pos).float()
                error = ((out - ref).norm() / ref.norm()).item()
                # NVFP4 K/V quantization error only.
                self.assertLess(error, 0.1, (start, end))

    def test_export_lowers_nvfp4_kv_cache(self):
        from executorch.examples.models.muse_glimmer.source_transformations.nvfp4_kv import (
            NVFP4KVCache,
        )
        from executorch.runtime import Runtime, Verification

        with (
            tempfile.TemporaryDirectory() as ckpt_dir,
            tempfile.TemporaryDirectory() as out_dir,
        ):
            save_checkpoint(ckpt_dir)
            model, config = load_prequantized_model(
                ckpt_dir, max_seq_len=TINY_CONFIG.max_seq_len
            )
            export_and_lower(model, config, out_dir, kv_cache_dtype="nvfp4")
            # A BF16 export would leave the model's caches as they were; the
            # sliding-window layers keep theirs.
            for layer in model.layers:
                attn = layer.self_attn
                self.assertEqual(
                    isinstance(attn.kv_cache, NVFP4KVCache), not attn.is_sliding
                )
            pte = os.path.join(out_dir, "model.pte")
            program = Runtime.get().load_program(pte, verification=Verification.Minimal)
            self.assertIn("forward_from_embeddings", program.method_names)


class TestInt4InferenceTest(unittest.TestCase):
    """Test Int4Tensor passthrough with dispatch override."""

    def setUp(self):
        _require_cuda(self)
        with tempfile.TemporaryDirectory() as tmpdir:
            save_checkpoint(tmpdir)
            self.model, self.config = load_prequantized_model(
                tmpdir, max_seq_len=TINY_CONFIG.max_seq_len
            )
        _move_to_cuda(self.model)
        self.model.eval()
        # The model returns logits; enable on-device sampling for these int4
        # inference tests via the CUDA source transform.
        add_on_device_sampler(self.model)

    def _forward(self):
        with torch.no_grad():
            tok = torch.tensor([[1]], dtype=torch.long, device="cuda")
            pos = torch.tensor([0], dtype=torch.long, device="cuda")
            return self.model(tok, pos)

    def test_int4_weights_preserved(self):
        """Packing converts Int4Tensor to CudaCoalescedInt4Tensor."""
        w = self.model.layers[0].mlp.gate_up_proj.weight.data
        self.assertIsInstance(w, CudaCoalescedInt4Tensor)

    def test_inference_produces_valid_output(self):
        out = self._forward()
        self.assertEqual(out.shape, torch.Size([1, 1, self.config.vocab_size]))
        self.assertFalse(out.isnan().any())

    def test_deterministic(self):
        """Same seed produces same output."""
        torch.manual_seed(99)
        out1 = self._forward()
        # Reset KV cache by reloading
        with tempfile.TemporaryDirectory() as tmpdir:
            save_checkpoint(tmpdir)
            model2, _ = load_prequantized_model(
                tmpdir, max_seq_len=TINY_CONFIG.max_seq_len
            )
        _move_to_cuda(model2)
        model2.eval()
        add_on_device_sampler(model2)
        with torch.no_grad():
            tok = torch.tensor([[1]], dtype=torch.long, device="cuda")
            pos = torch.tensor([0], dtype=torch.long, device="cuda")
            torch.manual_seed(99)
            out2 = model2(tok, pos)
        torch.testing.assert_close(out1, out2, rtol=0, atol=0)

    def test_embedding_works(self):
        tok = torch.tensor([[1]], dtype=torch.long, device="cuda")
        emb = self.model.embed_tokens(tok)
        self.assertFalse(emb.isnan().any())


if __name__ == "__main__":
    unittest.main()
