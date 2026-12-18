# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Independent tiny draft math and packed export shape checks, without MG weights."""

import copy
import importlib.resources
import json
import tempfile
import unittest
import unittest.mock
from dataclasses import replace
from functools import partial
from pathlib import Path

import torch
from executorch.examples.models.muse_glimmer.export import common
from executorch.examples.models.muse_glimmer.export.export_dflash import (
    cuda_owner_verifier_programs,
    prepare_cuda_packed_draft,
)
from executorch.examples.models.muse_glimmer.export.export_solo import step_forward
from executorch.examples.models.muse_glimmer.model.dflash_model import (
    DFlashConfig,
    DFlashDraftModel,
    DFlashPackedExportModel,
    MuseGlimmerWithDFlash,
)
from executorch.examples.models.muse_glimmer.model.model import MuseGlimmerModel
from executorch.examples.models.muse_glimmer.source_transformations.cuda import (
    add_dflash_hidden_tapping,
    dflash_cuda_source_transformations,
    enable_dflash_offgraph_kv_cache,
)
from executorch.examples.models.muse_glimmer.tests.test_pipeline import TINY_CONFIG
from executorch.extension.llm.cache.reference_cache import (
    AttendSpec,
    MaskKind,
    ReferenceCache,
)
from executorch.extension.llm.cache.update_and_attend import REGISTRY


def models(block=4, head_dim=8, vocab_size=256, **draft_options):
    torch.manual_seed(123)
    tc = replace(
        TINY_CONFIG,
        dim=32,
        n_layers=2,
        head_dim=head_dim,
        max_seq_len=128,
        vocab_size=vocab_size,
    )
    target = MuseGlimmerModel(tc).to(torch.bfloat16).eval()
    target.activation_dtype = torch.bfloat16
    dc = DFlashConfig(
        dim=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=head_dim,
        ffn_dim=64,
        vocab_size=tc.vocab_size,
        target_layers=[0, 1],
        block_size=block,
        mask_token_id=255,
        max_seq_len=128,
        **draft_options,
    )
    draft = DFlashDraftModel(dc, max_context_length=64).to(torch.bfloat16).eval()
    return target, draft


def owned_schema_resources():
    """Serialize with the source tree's schema where the launcher has none."""
    source = Path(__file__).resolve().parents[4]
    read_resource = importlib.resources.read_binary

    def owned_schema(package, name):
        try:
            return read_resource(package, name)
        except FileNotFoundError:
            # Source-only launchers omit the wheel's copied schema resources.
            if package == "executorch.exir._serialize" and name in (
                "program.fbs",
                "scalar_type.fbs",
            ):
                return (source / "schema" / name).read_bytes()
            raise

    return unittest.mock.patch(
        "importlib.resources.read_binary", side_effect=owned_schema
    )


class PackedOracleCache(ReferenceCache):
    """Test-only grouped noncausal cache: retain context, discard every block."""

    def __init__(self, contexts, block):
        self.contexts = contexts
        self.block = block
        self.history = {}
        self.calls = []

    def update_and_fetch(self, layer, k, v, positions):
        self.calls.append((k.shape[2], positions.clone()))
        specs = []
        at = 0
        for owner, context in enumerate(self.contexts):
            end = at + context + self.block
            new_k, new_v = k[:, :, at:end], v[:, :, at:end]
            old = self.history.get((layer, owner))
            hk = new_k if old is None else torch.cat([old[0], new_k], dim=2)
            hv = new_v if old is None else torch.cat([old[1], new_v], dim=2)
            self.history[layer, owner] = (
                hk[:, :, : -self.block].clone(),
                hv[:, :, : -self.block].clone(),
            )
            specs.append(AttendSpec(hk, hv, MaskKind.NONE, self.block))
            at = end
        if at != k.shape[2]:
            raise ValueError("oracle grouping does not cover K/V")
        return specs


def packed_draft_positions(starts, contexts, block):
    """Build absolute positions and the owner-by-owner order of the packed K/V."""
    ctx_positions, block_positions, order = [], [], []
    ctx_offset, block_offset = 0, sum(contexts)
    for start, count in zip(starts, contexts):
        end = start + count
        ctx_positions.extend(range(start, end))
        block_positions.extend(range(end, end + block))
        order.extend(range(ctx_offset, ctx_offset + count))
        order.extend(range(block_offset, block_offset + block))
        ctx_offset += count
        block_offset += block
    return torch.tensor(ctx_positions + block_positions), torch.tensor(order)


class PackedDraftMathTest(unittest.TestCase):
    def test_gguf_context_capacity_survives_sequence_export(self):
        from executorch.examples.models.muse_glimmer.loaders.dflash_loader import (
            load_dflash_gguf,
        )
        from executorch.examples.models.muse_glimmer.tests.generate_dflash_gguf_fixture import (
            write_original_dflash_gguf,
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "draft.gguf"
            write_original_dflash_gguf(path)
            draft, config = load_dflash_gguf(str(path), backend="cuda", max_seq_len=32)
        target, _ = models()
        target.config.max_seq_len = 32
        _, manifest, methods = prepare_cuda_packed_draft(
            target,
            target.config,
            draft,
            max_step_tokens=8,
            max_cells=64,
            max_owners=1,
            kv_layout="sequence",
            max_kv_seqs=2,
        )
        capacity = methods["get_draft_offgraph_kv_seq_capacity"]
        self.assertEqual(capacity, 64)
        self.assertEqual(json.loads(manifest)["maximum_capacity"], capacity)
        self.assertGreaterEqual(capacity - config.block_size, target.config.max_seq_len)

    def test_uneven_context_nonidentity_order_and_zero_new_context(self):
        target, draft = models()
        refs = [copy.deepcopy(draft), copy.deepcopy(draft)]
        enable_dflash_offgraph_kv_cache(draft, 32)
        combined = MuseGlimmerWithDFlash(target, draft, target.config, draft.config)
        cache = PackedOracleCache([3, 1], 4)
        key = "tiny-dflash-packed"
        REGISTRY.install(key, cache)
        self.addCleanup(REGISTRY.uninstall, key)
        starts = [0, 0]
        for contexts in ([3, 1], [0, 0], [1, 2]):
            cache.contexts = contexts
            tokens = torch.randint(0, 32, (2, 4))
            hidden = torch.randn(1, sum(contexts), 64, dtype=torch.bfloat16)
            pos, order = packed_draft_positions(starts, contexts, 4)
            offset = 0
            expected = []
            for owner, count in enumerate(contexts):
                with torch.no_grad():
                    emb = target.embed_tokens(tokens[owner : owner + 1]).to(
                        torch.bfloat16
                    )
                    h = refs[owner](
                        emb,
                        hidden[:, offset : offset + count],
                        torch.tensor([starts[owner]]),
                    )
                    expected.append(target.lm_head(h).float())
                offset += count
                starts[owner] += count
            with torch.no_grad(), REGISTRY.active(key):
                actual = combined.draft_forward_packed(tokens, hidden, pos, order)
            torch.testing.assert_close(
                actual, torch.cat(expected, dim=1), atol=0.025, rtol=0.025
            )
            self.assertEqual(cache.calls[-1][0], sum(contexts) + 8)
            torch.testing.assert_close(cache.calls[-1][1][:, 0], pos[order])
            self.assertEqual(tuple(actual.shape), (1, 8, target.config.vocab_size))

    def test_dflash2_cached_rounds_match_independent_owners(self):
        """Compare candidate IDs and every conditional score as each owner's history grows."""
        target, original = models()
        config = replace(
            original.config,
            conv_kernel_size=2,
            conv_group_size=8,
            selector_rank=8,
            selector_top_k=4,
            output_multiplier=0.5,
            final_logit_softcapping=3.0,
        )
        target = target.float()
        target.activation_dtype = torch.float32
        draft = DFlashDraftModel(config, max_context_length=64).eval()
        references = [
            MuseGlimmerWithDFlash(target, copy.deepcopy(draft), target.config, config)
            for _ in range(2)
        ]
        enable_dflash_offgraph_kv_cache(draft, 32)
        packed = MuseGlimmerWithDFlash(target, draft, target.config, config)
        key = "packed-dflash2-parity"
        cache = PackedOracleCache([3, 1], config.block_size)
        REGISTRY.install(key, cache)
        self.addCleanup(REGISTRY.uninstall, key)
        tokens = torch.tensor([[11, 0, 0, 0], [22, 0, 0, 0]])
        selector = torch.tensor([1, 2])
        starts = [0, 0]
        for contexts in ([3, 1], [0, 0], [1, 2]):
            with self.subTest(contexts=contexts), torch.no_grad(), REGISTRY.active(key):
                cache.contexts = contexts
                pos, order = packed_draft_positions(starts, contexts, config.block_size)
                hidden = torch.randn(
                    1, sum(contexts), config.n_target_layers * config.dim
                )
                ids, scores = packed.draft_forward_packed(
                    tokens, hidden, pos, order, selector
                )
                for owner, ctx in enumerate(hidden.split(contexts, dim=1)):
                    expected_ids, expected_scores = references[owner].draft_forward(
                        tokens[owner : owner + 1],
                        ctx,
                        torch.tensor([starts[owner]]),
                        proposal_rows=selector,
                    )
                    torch.testing.assert_close(ids[owner : owner + 1], expected_ids)
                    torch.testing.assert_close(
                        scores[owner : owner + 1], expected_scores, atol=2e-5, rtol=2e-5
                    )
                    starts[owner] += contexts[owner]

    def test_dflash2_tiled_topk(self):
        """Compare exact winners across tile boundaries and the full-sort fallback."""
        from executorch.examples.models.muse_glimmer.source_transformations.cuda import (
            dflash2_top_candidates,
        )

        for vocab, k in ((64, 16), (4099, 16), (202048, 16), (202048, 128)):
            # Unique scores identify the exact tokens, including a winner in the tail.
            logits = torch.randperm(vocab).float()[None, None]
            logits[..., -1] = vocab
            values, ids = dflash2_top_candidates(logits, k)
            order = values.argsort(dim=-1, descending=True)
            expected = torch.topk(logits, k)
            torch.testing.assert_close(values.gather(-1, order), expected.values)
            torch.testing.assert_close(ids.gather(-1, order), expected.indices)
        logits = torch.full((2, 4099), -float("inf"))
        _, ids = dflash2_top_candidates(logits, 16)
        for row in ids:
            self.assertEqual(row.unique().numel(), 16)
            self.assertTrue(((0 <= row) & (row < 4099)).all())

    def test_dflash2_export_contract(self):
        """Exercise dynamic owner and prefix sizes with the exported draft."""
        target, original = models()
        config = replace(
            original.config,
            conv_kernel_size=2,
            conv_group_size=8,
            selector_rank=8,
            selector_top_k=4,
        )
        draft = (
            DFlashDraftModel(config, max_context_length=64).to(torch.bfloat16).eval()
        )
        programs, _, metadata = prepare_cuda_packed_draft(
            target,
            target.config,
            draft,
            max_step_tokens=16,
            max_cells=64,
            max_owners=2,
        )
        self.assertEqual(metadata["get_dflash_selector_top_k"], 4)
        call = programs["draft_forward"].module()
        key = "packed-dflash2-contract"
        for owners, steps in ((1, 1), (2, 2), (1, 3)):
            REGISTRY.install(key, PackedOracleCache([0] * owners, 4))
            try:
                with torch.no_grad(), REGISTRY.active(key):
                    ids, scores = call(
                        torch.zeros(owners, 4, dtype=torch.long),
                        torch.empty(1, 0, 64, dtype=torch.bfloat16),
                        torch.arange(4).repeat(owners),
                        torch.arange(4 * owners),
                        torch.arange(steps),
                    )
                self.assertEqual(ids.shape, (owners, steps, 4))
                self.assertEqual(scores.shape, (owners, steps, 4, 4))
            finally:
                REGISTRY.uninstall(key)

    def test_taps_keep_every_row_and_selected_logits_match(self):
        target, _ = models()
        ordinary = copy.deepcopy(target)
        add_dflash_hidden_tapping(target, [0, 1])
        captured = []
        handles = [
            layer.register_forward_pre_hook(
                lambda module, args: captured.append(args[0].clone())
            )
            for layer in ordinary.layers
        ]
        try:
            tokens = torch.tensor([[1, 2, 3, 4, 5, 6]])
            positions = torch.arange(6)
            with torch.no_grad():
                full = ordinary(tokens, positions)
                logits, taps = step_forward(
                    target, tokens, positions, torch.tensor([5, 1, 5])
                )
            torch.testing.assert_close(logits, full[0, [5, 1, 5]])
            torch.testing.assert_close(taps, torch.cat(captured, dim=-1))
            self.assertEqual(tuple(taps.shape), (1, 6, 64))
        finally:
            for handle in handles:
                handle.remove()

    def test_invalid_tap_ids_fail_before_binding(self):
        for ids in ([], [1, 0], [0, 0], [-1], [2], [True]):
            target, _ = models()
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                add_dflash_hidden_tapping(target, ids)
            self.assertFalse(hasattr(target, "_dflash_target_layer_ids"))

    def test_invalid_packed_limits_fail_before_transform(self):
        for overrides in (
            {"max_owners": True},
            {"max_owners": 0},
            {"max_owners": 5},
            {"max_step_tokens": 1},
            {"max_cells": 80},
        ):
            target, draft = models(block=16)
            options = {"max_step_tokens": 16, "max_cells": 128, "max_owners": 4}
            options.update(overrides)
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                prepare_cuda_packed_draft(target, target.config, draft, **options)
            self.assertFalse(hasattr(target, "_dflash_target_layer_ids"))
            self.assertTrue(hasattr(draft.layers[0].self_attn, "kv_cache"))

    def test_dflash2_rejects_legacy_in_graph_transform(self):
        """Keep in-graph CUDA exports from dropping DFlash2 layers."""
        _, original = models(block=4)
        config = replace(
            original.config,
            conv_kernel_size=2,
            conv_group_size=8,
            selector_rank=4,
            selector_top_k=3,
        )
        draft = DFlashDraftModel(config).eval()
        layer_forward = draft.layers[0].forward.__func__
        attention = draft.layers[0].self_attn
        with self.assertRaisesRegex(ValueError, "DFlash2 requires off-graph KV cache"):
            dflash_cuda_source_transformations(draft)
        self.assertIs(draft.layers[0].forward.__func__, layer_forward)
        self.assertIs(draft.layers[0].self_attn, attention)

    def test_single_owner_export_and_malformed_width(self):
        target, draft = models(block=16)
        programs, _, metadata = prepare_cuda_packed_draft(
            target,
            target.config,
            draft,
            max_step_tokens=16,
            max_cells=128,
            max_owners=1,
        )
        self.assertEqual(metadata["get_draft_max_step_tokens"], 32)
        module = programs["draft_forward"].module()
        key = "tiny-single-owner"
        REGISTRY.install(key, PackedOracleCache([0], 16))
        self.addCleanup(REGISTRY.uninstall, key)
        args = (
            torch.zeros(1, 16, dtype=torch.long),
            torch.zeros(1, 0, 64, dtype=torch.bfloat16),
            torch.arange(16),
            torch.arange(16),
        )
        with torch.no_grad(), REGISTRY.active(key):
            self.assertEqual(tuple(module(*args).shape), (1, 16, 256))
        with self.assertRaises((RuntimeError, AssertionError)):
            module(args[0], args[1], torch.arange(17), torch.arange(17))

    def test_dynamic_export_matches_static_at_zero_and_unequal_context(self):
        target, draft = models(block=16)
        programs, manifest, metadata = prepare_cuda_packed_draft(
            target,
            target.config,
            draft,
            max_step_tokens=16,
            max_cells=128,
            max_owners=4,
        )
        self.assertEqual(json.loads(manifest)["max_write"], 80)
        self.assertEqual(metadata["get_block_size"], 16)
        self.assertEqual(metadata["get_draft_max_owners"], 4)
        self.assertEqual(metadata["get_draft_max_step_tokens"], 80)
        state = programs["draft_forward"].state_dict
        self.assertIs(state["embed_tokens.weight"], target.embed_tokens.weight)
        self.assertIs(state["lm_head.weight"], target.lm_head.weight)
        self.assertFalse(any(name.startswith("target.") for name in state))
        self.assertEqual(metadata["get_draft_n_caches"], 2)
        self.assertNotEqual(
            metadata["get_dflash_target_cache_key"],
            metadata["get_dflash_draft_cache_key"],
        )
        combined = MuseGlimmerWithDFlash(target, draft, target.config, draft.config)
        key = "tiny-dynamic-draft"
        for owners, context in ((1, 0), (1, 1), (2, 3), (3, 7), (4, 1), (4, 16)):
            q = owners * 16
            args = (
                torch.zeros(owners, 16, dtype=torch.long),
                torch.randn(1, context, 64, dtype=torch.bfloat16),
                torch.arange(context + q),
                torch.arange(context + q),
            )
            with (
                common.BoundMethodForward(combined, combined.draft_forward_packed),
                torch.no_grad(),
            ):
                static = torch.export.export(combined, args, strict=True)
            counts = [context] + [0] * (owners - 1)
            results = []
            for module in (programs["draft_forward"].module(), static.module()):
                REGISTRY.install(key, PackedOracleCache(counts, 16))
                try:
                    with REGISTRY.active(key), torch.no_grad():
                        results.append(module(*args))
                finally:
                    REGISTRY.uninstall(key)
            torch.testing.assert_close(*results)


class PackedDraftCudaTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_dflash2_gpu_sampler_walks_the_chosen_predecessor(self):
        """Check chained argmax, ties and invalid scores against a scalar walk."""
        from executorch.examples.models.muse_glimmer.source_transformations.cuda import (
            dflash2_sample_argmax,
        )

        for owners, steps, k in ((1, 1, 3), (2, 7, 16), (4, 15, 16)):
            generator = torch.Generator().manual_seed(123)
            ids = torch.randint(200048, (owners, steps, k), generator=generator)
            scores = torch.randn(owners, steps, k, k, generator=generator)
            scores[:, 0, 0] = 0  # Ties choose the first candidate.
            expected = torch.empty(owners, steps, dtype=torch.long)
            for owner in range(owners):
                previous = 0
                for step in range(steps):
                    previous = scores[owner, step, previous].argmax().item()
                    expected[owner, step] = ids[owner, step, previous]
            actual = dflash2_sample_argmax(ids.cuda(), scores.cuda())
            torch.testing.assert_close(actual.cpu(), expected)
        scores[0, 0, 0, 0] = float("nan")
        self.assertEqual(
            dflash2_sample_argmax(ids.cuda(), scores.cuda())[0, 0].item(), -1
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_exported_lowered_model_numerics_all_owner_counts(self):
        target, draft = models(block=16, head_dim=16)
        for owners, _, actual, expected in self._lowered_draft_outputs(target, draft):
            torch.testing.assert_close(actual, expected, atol=0.035, rtol=0.035)
            self.assertEqual(actual.shape, (1, owners * 16, 256))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_lowered_dflash2_candidate_ids_and_conditional_scores(self):
        """Compare the tiled top-k and every predecessor row to eager on CUDA."""
        from executorch.backends.cuda.triton.kernels.topk import MAX_TOPK_WIDTH

        vocab = 2 * MAX_TOPK_WIDTH + 3
        target, draft = models(
            block=16,
            head_dim=16,
            vocab_size=vocab,
            conv_kernel_size=2,
            conv_group_size=8,
            selector_rank=8,
            selector_top_k=4,
        )
        # Separate the unary winners at BF16 precision. Either sign of h[..., 0]
        # puts winners in both full tiles and the short tail.
        with torch.no_grad():
            target.embed_tokens.weight[::2, 0] = 4
            target.embed_tokens.weight[1::2, 0] = -4
            target.lm_head.weight.zero_()
            weights = torch.tensor([1, 2, 4, 8], dtype=torch.bfloat16)
            target.lm_head.weight[[1, 2, MAX_TOPK_WIDTH + 3, vocab - 1], 0] = weights
            target.lm_head.weight[[5, 6, MAX_TOPK_WIDTH + 7, vocab - 2], 0] = -weights
        for owners, steps, actual, expected in self._lowered_draft_outputs(
            target, draft
        ):
            ids, scores = actual
            self.assertEqual(ids.shape, (owners, steps, 4))
            self.assertEqual(scores.shape, (owners, steps, 4, 4))
            torch.testing.assert_close(ids, expected[0], rtol=0, atol=0)
            # Both terms of a conditional score originate in BF16 and can cancel.
            # One BF16 ULP at 16 covers that cancellation near zero.
            torch.testing.assert_close(scores, expected[1], rtol=0.025, atol=0.125)
            self.assertTrue((ids >= 2 * MAX_TOPK_WIDTH).any(dim=-1).all())
            self.assertTrue(
                ((ids >= MAX_TOPK_WIDTH) & (ids < 2 * MAX_TOPK_WIDTH)).any(dim=-1).all()
            )
            if steps > 1:
                self.assertFalse(torch.allclose(scores[:, 1:, 0], scores[:, 1:, 1]))

    def _lowered_draft_outputs(self, target, draft):
        from executorch.backends.cuda.passes.lower_offgraph_kv import (
            CheckOffGraphKVStepWidthPass,
            LowerOffGraphKVPass,
            OFFGRAPH_KV_CELLS_FQN,
            offgraph_kv_mask_fqn,
            OFFGRAPH_KV_READ_LEN_FQN,
            parse_offgraph_kv_manifest,
        )
        from executorch.backends.cuda.triton.replacement_pass import (
            ReplaceEdgeOpWithTritonOpPass,
        )
        from executorch.exir import EdgeCompileConfig, to_edge

        programs, manifest, _ = prepare_cuda_packed_draft(
            target,
            target.config,
            draft,
            max_step_tokens=16,
            max_cells=128,
            max_owners=4,
        )
        edge = to_edge(
            programs["draft_forward"],
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        ).exported_program()
        CheckOffGraphKVStepWidthPass(b"2:0", layout="cell")(edge)
        lowered = LowerOffGraphKVPass(parse_offgraph_kv_manifest(manifest.encode()))(
            edge
        )
        from executorch.backends.cuda.cuda_backend import _move_graph_nodes_to_device

        if draft.candidate_selector is not None:
            ReplaceEdgeOpWithTritonOpPass()(lowered.graph_module)
            self.assertTrue(
                any(
                    node.target is torch.ops.triton.topk
                    for node in lowered.graph_module.graph.nodes
                )
            )
        # Lowering deliberately frees runtime-owned cache storage for compilation.
        # The numerical harness supplies actual storage before the device move.
        for name, value in list(lowered.constants.items()):
            if (
                isinstance(value, torch.Tensor)
                and value.untyped_storage().nbytes() == 0
            ):
                lowered.constants[name] = torch.zeros(value.shape, dtype=value.dtype)
        # The lowered graph is intentionally mutable, so use CUDA's rewrite
        # rather than the upstream functional-ATen export verifier.
        _move_graph_nodes_to_device(lowered.graph_module, torch.device("cuda"))
        oracle = DFlashPackedExportModel(
            target, draft, top_candidates=partial(torch.topk, sorted=False)
        ).cuda()
        key = "tiny-lowered-model"
        for counts, steps in (
            ([0], 1),
            ([3, 1], 3),
            ([0, 2, 4], 7),
            ([0, 0, 0, 0], 15),
            ([1, 0, 3, 2], 3),
            ([4, 4, 4, 4], 15),
        ):
            context = sum(counts)
            order, ctx_pos, block_pos = [], [], []
            offset = 0
            mask = torch.zeros(1, 1, 80, 128, dtype=torch.bool, device="cuda")
            grouped = 0
            for owner, count in enumerate(counts):
                ctx_pos.extend(range(count))
                block_pos.extend(range(count, count + 16))
                order.extend(range(offset, offset + count))
                order.extend(range(context + owner * 16, context + (owner + 1) * 16))
                mask[
                    :, :, owner * 16 : (owner + 1) * 16, grouped : grouped + count + 16
                ] = True
                offset += count
                grouped += count + 16
            args = (
                torch.randint(0, 256, (len(counts), 16), device="cuda"),
                torch.randn(1, context, 64, dtype=torch.bfloat16, device="cuda"),
                torch.tensor(ctx_pos + block_pos, device="cuda"),
                torch.tensor(order, device="cuda"),
            )
            if draft.candidate_selector is not None:
                args += (torch.arange(steps, device="cuda"),)
            lowered.constants[OFFGRAPH_KV_CELLS_FQN] = torch.arange(80, device="cuda")
            lowered.constants[OFFGRAPH_KV_READ_LEN_FQN] = torch.tensor(
                [grouped], device="cuda"
            )
            for layer in range(2):
                lowered.constants[f"__et_offgraph_kv_layer_{layer}_k"] = torch.zeros(
                    1, 128, 2, 16, dtype=torch.bfloat16, device="cuda"
                )
                lowered.constants[f"__et_offgraph_kv_layer_{layer}_v"] = torch.zeros(
                    1, 128, 2, 16, dtype=torch.bfloat16, device="cuda"
                )
                lowered.constants[offgraph_kv_mask_fqn(0)] = mask
            module = lowered.module().cuda()
            REGISTRY.install(key, PackedOracleCache(counts, 16))
            try:
                with torch.no_grad(), REGISTRY.active(key):
                    expected = oracle(*args)
                    actual = module(*args)
            finally:
                REGISTRY.uninstall(key)
            yield len(counts), steps, actual, expected

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cell_step_writes_k_width_and_reads_only_block_queries(self):
        from executorch.backends.cuda.passes.lower_offgraph_kv import cell_step

        torch.manual_seed(34)
        q = torch.randn(1, 4, 8, 16, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, 2, 12, 16, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        cells = torch.tensor([11, 3, 8, 0, 9, 2, 4, 10, 1, 7, 5, 6], device="cuda")
        mask = torch.zeros(1, 1, 16, 20, device="cuda", dtype=torch.bool)
        mask[:, :, :4, cells[:7]] = True
        mask[:, :, 4:8, cells[7:]] = True
        kp = torch.zeros(1, 20, 2, 16, device="cuda", dtype=torch.bfloat16)
        vp = torch.zeros_like(kp)
        actual = cell_step(
            q, k, v, kp, vp, cells, torch.tensor([12], device="cuda"), mask, 16**-0.5
        )
        expected = []
        for qs, ks in ((slice(0, 4), slice(0, 7)), (slice(4, 8), slice(7, 12))):
            expected.append(
                torch.nn.functional.scaled_dot_product_attention(
                    q[:, :, qs].float(),
                    k[:, :, ks].float().repeat_interleave(2, 1),
                    v[:, :, ks].float().repeat_interleave(2, 1),
                    scale=16**-0.5,
                ).to(torch.bfloat16)
            )
        torch.testing.assert_close(actual, torch.cat(expected, 2), atol=0.01, rtol=0.01)
        torch.testing.assert_close(kp[:, cells].transpose(1, 2), k)
        torch.testing.assert_close(vp[:, cells].transpose(1, 2), v)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_tiny_combined_lowering_schema(self):
        import tempfile

        from executorch.examples.models.muse_glimmer.export.export_solo import (
            export_cuda_batching,
        )
        from executorch.exir.lowered_backend_module import get_lowered_submodules

        target, draft = models(block=16, head_dim=16)
        with tempfile.TemporaryDirectory() as out, owned_schema_resources():
            program = export_cuda_batching(
                target,
                target.config,
                out,
                max_step_tokens=16,
                max_cells=128,
                forward_sizes=(1, 2, 4, 8),
                dflash_draft=draft,
                max_draft_owners=4,
            )
            self.assertGreater((Path(out) / "model.pte").stat().st_size, 0)
            self.assertTrue(list(Path(out).glob("*.ptd")))
        self.assertEqual(
            set(program.methods),
            {
                "forward_1",
                "forward_2",
                "forward_4",
                "forward_8",
                "forward_others",
                "draft_forward",
                # Two static owners fit max_write = 16 + 4 * 16 (2 * N * 16 rows).
                "draft_forward_1",
                "draft_forward_2",
                "sample",
                "sample_argmax",
                "dflash_verify",
                "dflash_verify_gumbel",
                "dflash_verify_argmax",
                "dflash_target_sample",
            },
        )
        from executorch.backends.cuda.cuda_weight_collector import (
            decode_cuda_aoti_metadata,
        )

        shared_keys = []
        for name in ("forward_4", "forward_others", "draft_forward"):
            lowered = get_lowered_submodules(
                program.exported_program(name).graph_module
            )
            self.assertEqual(len(lowered), 1)
            specs = {s.key: s.value for s in lowered[0][1].compile_specs}
            self.assertEqual(
                specs["offgraph_kv_step_width"],
                b"2:0" if name == "draft_forward" else b"1:0",
            )
            self.assertEqual(
                specs["llm_cache_registry_key"],
                (
                    b"muse_glimmer_draft"
                    if name == "draft_forward"
                    else b"muse_glimmer_target"
                ),
            )
            self.assertEqual(specs["low_memory_mode"], b"ON")
            self.assertNotIn("autotune_at_compile_time", specs)
            weights = decode_cuda_aoti_metadata(lowered[0][1].processed_bytes)
            shared_keys.append(
                {
                    entry.fqn: entry.storage_key
                    for entry in weights.entries
                    if entry.fqn in ("embed_tokens.weight", "lm_head.weight")
                }
            )
        self.assertEqual(set(shared_keys[0]), {"embed_tokens.weight", "lm_head.weight"})
        self.assertEqual(shared_keys[0], shared_keys[1])
        self.assertEqual(shared_keys[0], shared_keys[2])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_tiny_nvfp4_target_shares_its_head_and_embedding_with_the_draft(self):
        """The draft calls the NVFP4 target's embedding and LM head: every
        method stores their packed components under one content key."""
        import tempfile

        from executorch.backends.cuda.cuda_weight_collector import (
            decode_cuda_aoti_metadata,
        )
        from executorch.examples.models.muse_glimmer.export.export_solo import (
            export_cuda_batching,
        )
        from executorch.examples.models.muse_glimmer.tests.nvfp4_dflash_fixture import (
            nvfp4_tiny_target,
        )
        from executorch.exir.lowered_backend_module import get_lowered_submodules

        bf16_target, draft = models(block=16, head_dim=16)
        target, config = nvfp4_tiny_target(bf16_target.config)
        self.assertEqual(target.lm_head.weight.act_dtype, "bf16")
        with tempfile.TemporaryDirectory() as out, owned_schema_resources():
            program = export_cuda_batching(
                target,
                config,
                out,
                max_step_tokens=16,
                max_cells=128,
                forward_sizes=(1, 4),
                dflash_draft=draft,
                max_draft_owners=2,
                kv_layout="sequence",
                max_kv_seqs=2,
            )
        keys = {}
        for name in ("forward_1", "forward_4", "forward_others", "draft_forward"):
            lowered = get_lowered_submodules(
                program.exported_program(name).graph_module
            )
            entries = decode_cuda_aoti_metadata(lowered[0][1].processed_bytes).entries
            keys[name] = {
                e.fqn: e.storage_key
                for e in entries
                if e.fqn.startswith(("embed_tokens.", "lm_head."))
            }
        shared = keys["draft_forward"]
        self.assertGreater(len(shared), 2)
        self.assertTrue(all(".parametrizations." in fqn for fqn in shared))
        for name, found in keys.items():
            self.assertEqual(found, shared, name)

    def check_nvfp4_kv_cache_keeps_the_draft_cache_bf16(self, nvfp4_weights):
        """kv_cache_dtype="nvfp4" stores the target's full-attention layers as
        NVFP4 rows in every target method and in the published formats; every
        draft method stores BF16."""
        from executorch.backends.cuda.passes.lower_offgraph_kv import (
            OFFGRAPH_KV_COMPILE_SPEC,
            parse_offgraph_kv_manifest,
        )
        from executorch.backends.cuda.triton.kernels.quant_kv import KV_FORMAT_NVFP4
        from executorch.examples.models.muse_glimmer.export.export_solo import (
            export_cuda_batching,
        )
        from executorch.examples.models.muse_glimmer.tests.nvfp4_dflash_fixture import (
            nvfp4_tiny_target,
        )
        from executorch.exir.lowered_backend_module import get_lowered_submodules
        from executorch.extension.llm.export.model_metadata import (
            OFFGRAPH_KV_FORMATS_METHOD,
        )
        from executorch.runtime import Runtime, Verification

        _, draft = models(block=16, head_dim=32)
        # One sliding-window layer and one full-attention layer.
        config = replace(
            TINY_CONFIG,
            dim=32,
            n_layers=2,
            head_dim=32,
            max_seq_len=128,
            global_attn_cfg="[16,0]",
        )
        if nvfp4_weights:
            target, config = nvfp4_tiny_target(config)
        else:
            target = MuseGlimmerModel(config).to(torch.bfloat16).eval()
            target.activation_dtype = torch.bfloat16
        with tempfile.TemporaryDirectory() as out, owned_schema_resources():
            program = export_cuda_batching(
                target,
                config,
                out,
                max_step_tokens=16,
                max_cells=128,
                forward_sizes=(1, 4),
                dflash_draft=draft,
                max_draft_owners=2,
                kv_layout="sequence",
                max_kv_seqs=2,
                kv_cache_dtype="nvfp4",
            )
            loaded = Runtime.get().load_program(
                f"{out}/model.pte", verification=Verification.Minimal
            )
            formats = loaded.load_method(OFFGRAPH_KV_FORMATS_METHOD)
            self.assertEqual(formats.execute([])[0].tolist(), [0, KV_FORMAT_NVFP4])
        # Every method that attends over an off-graph cache.
        cached = set()
        for name in program.methods:
            specs = {
                s.key: s.value
                for _, lowered, _ in get_lowered_submodules(
                    program.exported_program(name).graph_module
                )
                for s in lowered.compile_specs
            }
            if OFFGRAPH_KV_COMPILE_SPEC not in specs:
                continue
            cached.add(name)
            manifest = parse_offgraph_kv_manifest(specs[OFFGRAPH_KV_COMPILE_SPEC])
            stored = [layer["kv_dtype"] for layer in manifest["layers"]]
            if name.startswith("draft_"):
                self.assertEqual(set(stored), {"bf16"}, name)
            else:
                self.assertEqual(manifest["layout"], "batched-sequence")
                self.assertEqual(stored, ["bf16", "nvfp4"], name)
        self.assertLessEqual(
            {"forward_1", "forward_4", "forward_others", "draft_forward"},
            cached,
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_nvfp4_target_kv_cache_keeps_the_draft_cache_bf16(self):
        self.check_nvfp4_kv_cache_keeps_the_draft_cache_bf16(nvfp4_weights=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_bf16_target_nvfp4_kv_cache_keeps_the_draft_cache_bf16(self):
        self.check_nvfp4_kv_cache_keeps_the_draft_cache_bf16(nvfp4_weights=False)


class NVFP4TargetFixtureLayoutTest(unittest.TestCase):
    def test_takes_the_sequence_layout(self):
        """export_cuda_dflash_tiny.py --nvfp4-target defaults to the sequence
        layout and refuses the cell layout."""
        from executorch.examples.models.muse_glimmer.tests.nvfp4_dflash_fixture import (
            nvfp4_target_kv_layout,
        )

        self.assertEqual(nvfp4_target_kv_layout(), "sequence")
        self.assertEqual(nvfp4_target_kv_layout("sequence"), "sequence")
        with self.assertRaisesRegex(ValueError, "requires --kv-layout sequence"):
            nvfp4_target_kv_layout("cell")


class SingleOwnerVerifierExportTest(unittest.TestCase):
    def test_single_owner_accepts_runtime_draft_widths(self):
        methods = cuda_owner_verifier_programs(32, 1, 16)
        zero_temperature = (torch.zeros(1), torch.zeros(1, 2, dtype=torch.long))
        for name, extra in (
            ("dflash_verify_gumbel", zero_temperature),
            ("dflash_verify_argmax", ()),
        ):
            verifier = methods[name].module()
            for width in (3, 4, 16):
                logits = torch.zeros(1, width, 32)
                logits[:, :, 7] = 1
                candidates = torch.full((1, width), 7, dtype=torch.long)
                self.assertEqual(
                    verifier(logits, candidates, *extra).tolist(), [[width - 1, 7]]
                )
                candidates[0, 2] = 5
                self.assertEqual(
                    verifier(logits, candidates, *extra).tolist(), [[1, 7]]
                )


if __name__ == "__main__":
    unittest.main()
