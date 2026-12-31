# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.backends.mlx.llm.source_transformation import (
    replace_et_kv_cache_with_mlx,
    transform_attention_mha_to_mlx,
)
from executorch.examples.models.lfm3.dflash2 import decode, speculate, tree
from executorch.examples.models.lfm3.dflash2.proposer import DraftLattice, DraftProposer
from executorch.examples.models.lfm3.dflash2.target import (
    TargetWithTaps,
    use_rewindable_short_convs,
)
from executorch.examples.models.lfm3.dflash2.test_dflash2 import (
    BLOCK,
    TAPS,
    tiny_draft,
    tiny_target,
)
from executorch.examples.models.lfm3.test_utils import generic_model, VOCAB

NODES = 9
TOP_K = 3


class TreeTest(unittest.TestCase):
    """Tree verification returns the tokens of plain uncached greedy decoding."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.uncached = tiny_target()
        model = generic_model(max_context_len=64)
        embeddings, head = model.tok_embeddings, model.output
        transform_attention_mha_to_mlx(model)
        replace_et_kv_cache_with_mlx(model)
        use_rewindable_short_convs(model, NODES + 1)
        target = TargetWithTaps(model, TAPS)
        width = next(m.L_cache for m in model.modules() if hasattr(m, "L_cache"))
        self.target = tree.TreeCalls(tree.TreeTarget(target).eval(), BLOCK, width)
        self.draft, self.head, self.embeddings = tiny_draft(), head, embeddings
        self.prompt = [3, 14, 15, 92, 65, 35, 89, 79, 32, 38, 46]
        self.reference = speculate.plain_greedy(self.uncached, self.prompt, 30, set())

    def oracle(self, depths: list[int]):
        """A lattice whose correct path has ``depths[cycle]`` tokens and is never
        the likeliest one, so accepted rows are scattered in the cache."""
        calls = []

        def lattice(anchor, new_taps, input_pos):
            start = int(input_pos) + new_taps.shape[1] + 1 - len(self.prompt)
            truth = (self.reference[start:] + [0] * BLOCK)[: BLOCK - 1]
            depth = depths[len(calls) % len(depths)]
            calls.append(depth)
            candidates = torch.tensor(
                [[(t + 1) % VOCAB, t, (t + 2) % VOCAB] for t in truth]
            )
            for step in range(depth, BLOCK - 1):
                candidates[step, 1] = (truth[step] + 3) % VOCAB
            scores = torch.tensor([0.45, 0.4, 0.15]).log()
            return candidates, scores.expand(BLOCK - 1, TOP_K, TOP_K)

        return lattice

    def run_tree(self, lattice, nodes=NODES, eos=frozenset()):
        return tree.speculative_greedy(
            self.target, lattice, nodes, self.prompt, 30, set(eos), 4, 64
        )

    @torch.no_grad()
    def test_plain_decoding_matches_uncached(self) -> None:
        out = decode.plain_greedy(self.target, self.prompt, 30, set(), chunk=4)
        self.assertEqual(out, self.reference)

    @torch.no_grad()
    def test_drafter_lattice_matches_uncached(self) -> None:
        lattice = DraftLattice(self.draft, self.embeddings, self.head, 64).eval()
        out, _ = self.run_tree(lattice)
        self.assertEqual(out, self.reference)

    @torch.no_grad()
    def test_scattered_paths_match_uncached(self) -> None:
        # The tiny model can pick the right token from a wrong cache, so compare
        # the taps of every accepted row too.
        oracle, taps = self.oracle([0, 1, 2]), []

        def lattice(anchor, new_taps, input_pos):
            taps.append(new_taps)
            return oracle(anchor, new_taps, input_pos)

        out, committed = self.run_tree(lattice)
        self.assertEqual(out, self.reference)
        taps = torch.cat(taps, dim=1)
        sequence = (self.prompt + self.reference)[: taps.shape[1]]
        _, expected = self.uncached(torch.tensor([sequence]))
        self.assertLess((taps - expected).abs().max().item(), 1e-4)
        self.assertEqual(set(committed[:-1]), {1, 2, 3})
        # Nothing of the finished generation leaks into the next one.
        out = decode.plain_greedy(self.target, self.prompt, 30, set(), chunk=4)
        self.assertEqual(out, self.reference)

    @torch.no_grad()
    def test_eos_and_context_check(self) -> None:
        eos = {self.reference[12]}
        expected = speculate.plain_greedy(self.uncached, self.prompt, 30, eos)
        self.assertEqual(self.run_tree(self.oracle([2]), eos=eos)[0], expected)
        with self.assertRaises(ValueError):
            tree.speculative_greedy(
                self.target, self.oracle([2]), NODES, self.prompt, 46, set(), 4, 64
            )

    @torch.no_grad()
    def test_likeliest_path_is_the_chain_proposal(self) -> None:
        _, taps = self.uncached(torch.tensor([self.prompt]))
        inputs = (torch.tensor([self.prompt[-1]]), taps[:, :-1], torch.tensor([0]))
        chain = DraftProposer(self.draft, self.embeddings, self.head, 64).eval()
        expected = chain(*inputs).tolist()
        speculate.reset_draft_cache(self.draft)
        lattice = DraftLattice(self.draft, self.embeddings, self.head, 64).eval()
        candidates, log_probs = lattice(*inputs)
        self.assertEqual(tree.build_tree(candidates, log_probs, 1).tokens, expected[:1])
        previous, greedy = 0, []
        for step in range(BLOCK - 1):
            previous = int(log_probs[step, previous].argmax())
            greedy.append(int(candidates[step, previous]))
        self.assertEqual(greedy, expected)


if __name__ == "__main__":
    unittest.main()
