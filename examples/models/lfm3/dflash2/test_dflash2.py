# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import unittest
from unittest import mock

import torch
from executorch.examples.models.lfm3.convert_weights import lfm_3_to_meta
from executorch.examples.models.lfm3.dflash2 import decode, speculate
from executorch.examples.models.lfm3.dflash2.build_draft_vocab import build_draft_vocab
from executorch.examples.models.lfm3.dflash2.convert_draft import (
    convert_dflash2_state_dict,
    interleaved_to_half_split,
    lfm3_dflash2_config,
    load_converted_state_dict,
)
from executorch.examples.models.lfm3.dflash2.proposer import (
    DraftProposer,
    reduced_lm_head,
)
from executorch.examples.models.lfm3.dflash2.target import (
    TargetWithTaps,
    use_rewindable_short_convs,
)
from executorch.examples.models.lfm3.test_utils import (
    DIM,
    generic_model,
    HEAD_DIM,
    HEADS,
    KV_HEADS,
    random_hf_state_dict,
    tiny_hf_config,
    tiny_meta_config,
    VOCAB,
)
from executorch.examples.models.llama.llama_transformer import construct_transformer
from executorch.examples.models.llama.model_args import ModelArgs
from executorch.examples.models.muse_glimmer.model.dflash_model import (
    DFlashDraftModel,
    rotate_half,
)

DRAFT_LAYERS = 2
DRAFT_FFN = 96
TAPS = [1, 2, 4]
BLOCK = 5
RANK = 8
TOP_K = 4
MASK = VOCAB - 1


def tiny_draft_config() -> dict:
    """A drafter ``config.json`` in LiquidAI's format, sized for the tiny target."""
    return {
        "model_type": "lfm3_dflash2_draft",
        "hidden_size": DIM,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "intermediate_size": DRAFT_FFN,
        "num_hidden_layers": DRAFT_LAYERS,
        "block_size": BLOCK,
        "target_layer_ids": TAPS,
        "rope_theta": 1e6,
        "norm_eps": 1e-5,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": RANK,
        "selector_top_k": TOP_K,
        "vocab_size": VOCAB,
        "rope_is_neox_style": False,
    }


def random_liquid_draft_state_dict(seed: int = 0) -> dict[str, torch.Tensor]:
    """Random drafter weights with LiquidAI's parameter names and shapes."""
    g = torch.Generator().manual_seed(seed)

    def w(*shape, scale=0.1):
        return torch.randn(*shape, generator=g) * scale

    groups = DIM // 16
    sd = {
        "fc.weight": w(DIM, len(TAPS) * DIM),
        "hidden_norm.weight": 1 + w(DIM),
        "norm.weight": 1 + w(DIM),
        "candidate_selector.hidden_projection.weight": w(RANK, DIM),
        "candidate_selector.predecessor_codebook": w(VOCAB, RANK),
        "candidate_selector.successor_codebook": w(VOCAB, RANK),
    }
    for i in range(DRAFT_LAYERS):
        p = f"layers.{i}."
        sd.update(
            {
                p + "input_layernorm.weight": 1 + w(DIM),
                p + "post_attention_layernorm.weight": 1 + w(DIM),
                p + "self_attn.q_proj.weight": w(HEADS * HEAD_DIM, DIM),
                p + "self_attn.k_proj.weight": w(KV_HEADS * HEAD_DIM, DIM),
                p + "self_attn.v_proj.weight": w(KV_HEADS * HEAD_DIM, DIM),
                p + "self_attn.out_proj.weight": w(DIM, HEADS * HEAD_DIM),
                p + "self_attn.q_layernorm.weight": 1 + w(HEAD_DIM),
                p + "self_attn.k_layernorm.weight": 1 + w(HEAD_DIM),
                p + "mlp.w1.weight": w(DRAFT_FFN, DIM),
                p + "mlp.w3.weight": w(DRAFT_FFN, DIM),
                p + "mlp.w2.weight": w(DIM, DRAFT_FFN),
                p + "attention_conv.base_kernel": w(2, 2, DIM),
                p + "attention_conv.kernel_projection.weight": w(4 * groups, DIM),
                p + "mlp_conv.base_kernel": w(2, 2, DIM),
                p + "mlp_conv.kernel_projection.weight": w(4 * groups, DIM),
            }
        )
    return sd


def tiny_draft() -> DFlashDraftModel:
    config = lfm3_dflash2_config(tiny_draft_config())
    config.mask_token_id = MASK
    draft = DFlashDraftModel(config, max_context_length=64)
    load_converted_state_dict(
        draft, convert_dflash2_state_dict(random_liquid_draft_state_dict(), HEAD_DIM)
    )
    return draft.eval()


def tiny_target() -> TargetWithTaps:
    config = tiny_meta_config()
    config.update(
        use_kv_cache=False,
        generate_full_logits=True,
        max_seq_len=64,
        max_context_len=64,
    )
    model = construct_transformer(ModelArgs(**config))
    state_dict = lfm_3_to_meta(random_hf_state_dict(), tiny_hf_config())
    model.load_state_dict(state_dict, strict=False)
    return TargetWithTaps(model.eval(), TAPS)


def interleaved_rope(
    x: torch.Tensor, positions: torch.Tensor, theta: float
) -> torch.Tensor:
    """RoPE over pairs (0, 1), (2, 3), ... as LiquidAI's checkpoints expect."""
    freqs = theta ** (-torch.arange(0, x.shape[-1], 2).float() / x.shape[-1])
    angles = positions[:, None].float() * freqs
    cos, sin = angles.cos(), angles.sin()
    even, odd = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = even * cos - odd * sin
    out[..., 1::2] = even * sin + odd * cos
    return out


class ConvertDraftTest(unittest.TestCase):
    def test_every_parameter_loads(self) -> None:
        tiny_draft()  # load_converted_state_dict raises on any mismatch

    def test_rejects_neox_checkpoints(self) -> None:
        config = tiny_draft_config() | {"rope_is_neox_style": True}
        with self.assertRaises(ValueError):
            lfm3_dflash2_config(config)

    def test_permutation_preserves_attention_scores(self) -> None:
        g = torch.Generator().manual_seed(1)
        wq = torch.randn(2 * HEAD_DIM, DIM, generator=g)
        wk = torch.randn(2 * HEAD_DIM, DIM, generator=g)
        x = torch.randn(6, DIM, generator=g)
        positions = torch.arange(6)
        theta = 1e4

        def heads(w, rope):
            return torch.stack(
                [rope(h) for h in (x @ w.T).view(6, 2, HEAD_DIM).unbind(1)]
            )

        def pairs(h):
            return interleaved_rope(h, positions, theta)

        freqs = theta ** (-torch.arange(0, HEAD_DIM, 2).float() / HEAD_DIM)
        angles = positions[:, None].float() * freqs
        cos, sin = angles.cos(), angles.sin()

        def half(h):
            return rotate_half(h[None, None], cos, sin)[0, 0]

        reference = heads(wq, pairs) @ heads(wk, pairs).transpose(-1, -2)
        converted = heads(interleaved_to_half_split(wq, HEAD_DIM), half) @ heads(
            interleaved_to_half_split(wk, HEAD_DIM), half
        ).transpose(-1, -2)
        torch.testing.assert_close(converted, reference, rtol=1e-4, atol=1e-4)


class SpeculateTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.target = tiny_target()
        self.draft = tiny_draft()
        self.prompt = [3, 14, 15, 92, 65, 35]
        self.reference = speculate.plain_greedy(self.target, self.prompt, 24, set())

    def test_taps_have_one_row_per_position(self) -> None:
        logits, taps = self.target(torch.tensor([self.prompt]))
        self.assertEqual(logits.shape[:2], (1, len(self.prompt)))
        self.assertEqual(taps.shape, (1, len(self.prompt), len(TAPS) * DIM))

    def test_random_draft_matches_greedy(self) -> None:
        out, committed = speculate.speculative_greedy(
            self.target, self.draft, self.prompt, 24, set()
        )
        self.assertEqual(out, self.reference)
        self.assertTrue(all(1 <= n <= BLOCK for n in committed))

    def test_partly_correct_drafts_match_greedy(self) -> None:
        # Propose the true continuation with one wrong token, so cycles accept
        # a strict prefix and the taps are trimmed back to the accepted length.
        reference = self.reference
        prompt_len = len(self.prompt)

        def oracle(_draft, _emb, _head, _anchor, context_taps):
            start = context_taps.shape[1] + 1 - prompt_len
            proposal = (reference[start : start + BLOCK - 1] + [0] * BLOCK)[: BLOCK - 1]
            wrong = (start * 3) % (BLOCK - 1)
            proposal[wrong] = (proposal[wrong] + 1) % VOCAB
            return proposal

        with mock.patch.object(speculate, "draft_block", oracle):
            out, committed = speculate.speculative_greedy(
                self.target, self.draft, self.prompt, 24, set()
            )
        self.assertEqual(out, reference)
        self.assertGreater(max(committed), 1)

    def test_stops_at_eos(self) -> None:
        eos = {self.reference[5]}
        out, _ = speculate.speculative_greedy(
            self.target, self.draft, self.prompt, 24, eos
        )
        self.assertEqual(out, speculate.plain_greedy(self.target, self.prompt, 24, eos))
        self.assertEqual(out[-1], self.reference[5])


class CachedDecodeTest(unittest.TestCase):
    """The exported-program loop: KV and conv state roll back by position."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.uncached = tiny_target()
        model = use_rewindable_short_convs(generic_model(max_context_len=64), BLOCK)
        self.cached = TargetWithTaps(model, TAPS)
        draft = tiny_draft()
        self.proposer = DraftProposer(
            draft, model.tok_embeddings, model.output, 64
        ).eval()
        self.prompt = [3, 14, 15, 92, 65, 35, 89, 79, 32, 38, 46]
        self.reference = speculate.plain_greedy(self.uncached, self.prompt, 30, set())

    @torch.no_grad()
    def run_plain(self) -> list[int]:
        return decode.plain_greedy(self.cached, self.prompt, 30, set(), chunk=4)

    def test_plain_decoding_matches_uncached(self) -> None:
        self.assertEqual(self.run_plain(), self.reference)

    @torch.no_grad()
    def test_speculative_decoding_matches_uncached(self) -> None:
        out, committed = decode.speculative_greedy(
            self.cached, self.proposer, self.prompt, 30, set(), chunk=4
        )
        self.assertEqual(out, self.reference)
        self.assertTrue(all(1 <= n <= BLOCK for n in committed))

    @torch.no_grad()
    def test_partly_correct_drafts_roll_back(self) -> None:
        reference, prompt_len = self.reference, len(self.prompt)
        calls = []

        def oracle(anchor, new_taps, input_pos):
            start = int(input_pos) + new_taps.shape[1] + 1 - prompt_len
            proposal = (reference[start : start + BLOCK - 1] + [0] * BLOCK)[: BLOCK - 1]
            wrong = len(calls) % (BLOCK - 1)
            proposal[wrong] = (proposal[wrong] + 1) % VOCAB
            calls.append(wrong)
            return torch.tensor(proposal)

        out, committed = decode.speculative_greedy(
            self.cached, oracle, self.prompt, 30, set(), chunk=4
        )
        self.assertEqual(out, reference)
        self.assertEqual(sorted(set(committed)), list(range(1, BLOCK)))

    @torch.no_grad()
    def test_proposer_matches_eager_draft_block(self) -> None:
        _, taps = self.uncached(torch.tensor([self.prompt]))
        speculate.reset_draft_cache(self.proposer.draft)
        expected = speculate.draft_block(
            self.proposer.draft,
            self.uncached.model.tok_embeddings,
            self.uncached.model.output,
            self.prompt[-1],
            taps[:, :-1],
        )
        speculate.reset_draft_cache(self.proposer.draft)
        proposal = self.proposer(
            torch.tensor([self.prompt[-1]]), taps[:, :-1], torch.tensor([0])
        )
        self.assertEqual(proposal.tolist(), expected)

    @torch.no_grad()
    def test_proposer_cache_matches_recomputed_drafts(self) -> None:
        # Speculative output equals greedy whatever the drafter proposes, so
        # compare the cached drafter's hidden states in every cycle with the
        # drafter recomputed from scratch on all the context taps so far.
        fresh = copy.deepcopy(self.proposer.draft)
        cached_forward = self.proposer.draft_forward
        context, errors = [], []

        def checking_forward(noise_embedding, new_taps, input_pos):
            hidden = cached_forward(noise_embedding, new_taps, input_pos)
            context.append(new_taps)
            speculate.reset_draft_cache(fresh)
            expected = fresh(noise_embedding, torch.cat(context, 1), torch.tensor([0]))
            errors.append((hidden - expected).abs().max().item())
            return hidden

        self.proposer.draft_forward = checking_forward
        decode.speculative_greedy(
            self.cached, self.proposer, self.prompt, 30, set(), chunk=4
        )
        self.assertGreater(len(errors), 3)
        self.assertLess(max(errors), 1e-4)

    @torch.no_grad()
    def test_full_acceptance_and_eos(self) -> None:
        reference, prompt_len = self.reference, len(self.prompt)

        def oracle(anchor, new_taps, input_pos):
            start = int(input_pos) + new_taps.shape[1] + 1 - prompt_len
            return torch.tensor((reference[start:] + [0] * BLOCK)[: BLOCK - 1])

        out, committed = decode.speculative_greedy(
            self.cached, oracle, self.prompt, 30, set(), chunk=4
        )
        self.assertEqual(out, reference)
        self.assertEqual(committed[:-1], [BLOCK] * (len(committed) - 1))

        eos = {reference[12]}
        expected = speculate.plain_greedy(self.uncached, self.prompt, 30, eos)
        out, _ = decode.speculative_greedy(
            self.cached, oracle, self.prompt, 30, eos, chunk=4
        )
        self.assertEqual(out, expected)
        self.assertEqual(
            decode.plain_greedy(self.cached, self.prompt, 30, eos, chunk=4), expected
        )

    def test_context_check(self) -> None:
        decode.check_context(len(self.prompt), 30, BLOCK, 64)
        with self.assertRaises(ValueError):
            decode.check_context(len(self.prompt), 50, BLOCK, 64)
        with self.assertRaises(ValueError):
            decode.speculative_greedy(
                self.cached, self.proposer, self.prompt, 50, set(), 4, 64, BLOCK
            )
        with self.assertRaises(ValueError):
            decode.prefill(self.cached, [], chunk=4)


class DraftVocabTest(unittest.TestCase):
    """A drafter restricted to some tokens; verification keeps the output exact."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.uncached = tiny_target()
        model = use_rewindable_short_convs(generic_model(max_context_len=64), BLOCK)
        self.cached = TargetWithTaps(model, TAPS)
        self.model, self.draft = model, tiny_draft()
        self.prompt = [3, 14, 15, 92, 65, 35, 89, 79, 32, 38, 46]
        self.reference = speculate.plain_greedy(self.uncached, self.prompt, 30, set())

    def proposer(self, vocab=None) -> DraftProposer:
        head = self.model.output
        if vocab is not None:
            head = reduced_lm_head(self.model.output.weight, vocab)
        return DraftProposer(
            self.draft, self.model.tok_embeddings, head, 64, vocab
        ).eval()

    def propose(self, proposer: DraftProposer) -> list[int]:
        _, taps = self.uncached(torch.tensor([self.prompt]))
        speculate.reset_draft_cache(proposer.draft)
        anchor = torch.tensor([self.prompt[-1]])
        return proposer(anchor, taps[:, :-1], torch.tensor([0])).tolist()

    @torch.no_grad()
    def test_full_vocab_in_any_order_matches_unrestricted(self) -> None:
        shuffled = torch.randperm(VOCAB)
        self.assertEqual(
            self.propose(self.proposer(shuffled)), self.propose(self.proposer())
        )

    @torch.no_grad()
    def test_proposals_stay_in_vocab_and_decoding_stays_exact(self) -> None:
        vocab = torch.arange(0, VOCAB, 3)
        proposer = self.proposer(vocab)
        self.assertTrue(set(self.propose(proposer)) <= set(vocab.tolist()))
        out, _ = decode.speculative_greedy(
            self.cached, proposer, self.prompt, 30, set(), chunk=4
        )
        self.assertEqual(out, self.reference)

    def test_build_draft_vocab_keeps_frequent_then_low_ids(self) -> None:
        vocab = build_draft_vocab([[7, 7, 9, 5], [9, 7, 11]], vocab_size=12, size=6)
        self.assertEqual(vocab, [0, 1, 5, 7, 9, 11])
        self.assertEqual(build_draft_vocab([[7, 7, 9]], 12, 1), [7])

    def test_build_draft_vocab_always_keeps_the_given_tokens(self) -> None:
        vocab = build_draft_vocab([[7, 7, 9, 5]], vocab_size=12, size=3, always=[10, 7])
        self.assertEqual(vocab, [7, 9, 10])


if __name__ == "__main__":
    unittest.main()
