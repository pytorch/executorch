# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import math
import unittest

import torch

from executorch.examples.models.muse_glimmer.model.dflash_token_sampler import (
    DFlashOwnerArgmaxVerifier,
    DFlashOwnerVerifier,
    DFlashTokenSampler,
    sample_tokens,
    sampling_probabilities,
    verify_owners,
    verify_owners_greedy,
)
from executorch.extension.llm.batching.sampler import (
    sampling_probabilities as batch_sampling_probabilities,
)


def _reference_row(
    logits: list[float],
    temperature: float,
    top_k: int,
    top_p: float,
    uniform: float,
) -> tuple[int, list[float]]:
    vocab_size = len(logits)
    if temperature <= 0.0:
        token = max(range(vocab_size), key=lambda index: (logits[index], -index))
        return token, [float(index == token) for index in range(vocab_size)]

    ranked = sorted(range(vocab_size), key=lambda index: (-logits[index], index))
    if 0 < top_k < vocab_size:
        ranked = ranked[:top_k]
    maximum = max(logits[index] for index in ranked)
    weights = [0.0] * vocab_size
    for index in ranked:
        weights[index] = math.exp((logits[index] - maximum) / temperature)
    total = sum(weights)
    if 0.0 < top_p < 1.0:
        nucleus, nucleus_sum = [], 0.0
        for index in ranked:
            if nucleus_sum >= top_p * total:
                break
            nucleus.append(index)
            nucleus_sum += weights[index]
        weights = [w if i in nucleus else 0.0 for i, w in enumerate(weights)]
        total = nucleus_sum

    probabilities = [weight / total for weight in weights]
    cumulative = 0.0
    for index, probability in enumerate(probabilities):
        cumulative += probability
        if cumulative >= uniform:
            return index, probabilities
    return vocab_size - 1, probabilities


def _scalar(value: float | int) -> torch.Tensor:
    dtype = torch.int64 if isinstance(value, int) else torch.float32
    return torch.tensor([value], dtype=dtype)


class DFlashTokenSamplerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.logits = torch.tensor(
            [
                [1.0, 3.0, 2.0, -1.0, 0.0],
                [2.0, 2.0, 0.0, 1.0, -2.0],
                [-1.0, 0.0, 4.0, 2.0, 1.0],
            ]
        )
        self.uniforms = torch.tensor([0.0, 0.5, 0.9])

    def test_matches_cpu_reference(self) -> None:
        for temperature, top_k, top_p in (
            (0.0, 0, 1.0),
            (1.0, 0, 1.0),
            (0.7, 2, 1.0),
            (1.3, 0, 0.6),
            (0.8, 3, 0.75),
        ):
            with self.subTest(temperature=temperature, top_k=top_k, top_p=top_p):
                tokens, probabilities = sample_tokens(
                    self.logits,
                    _scalar(temperature),
                    _scalar(top_k),
                    _scalar(top_p),
                    self.uniforms,
                )
                expected = [
                    _reference_row(row.tolist(), temperature, top_k, top_p, float(u))
                    for row, u in zip(self.logits, self.uniforms)
                ]
                self.assertEqual(tokens.tolist(), [token for token, _ in expected])
                torch.testing.assert_close(
                    probabilities,
                    torch.tensor([row for _, row in expected]),
                    atol=2e-5,
                    rtol=2e-5,
                )

    def test_stable_top_k_prefers_lowest_token_id(self) -> None:
        tokens, probabilities = sample_tokens(
            self.logits[1:2], _scalar(1.0), _scalar(1), _scalar(1.0), self.uniforms[:1]
        )
        self.assertEqual(tokens.tolist(), [0])
        self.assertEqual(probabilities.tolist(), [[1.0, 0.0, 0.0, 0.0, 0.0]])

    def test_inverse_cdf_uses_original_order_and_inclusive_boundary(self) -> None:
        tokens, _ = sample_tokens(
            torch.log(torch.tensor([[0.25, 0.75]])),
            _scalar(1.0),
            _scalar(0),
            _scalar(1.0),
            torch.tensor([0.25]),
        )
        self.assertEqual(tokens.tolist(), [0])

    def test_module_is_exact_argmax_at_zero_temperature(self) -> None:
        tied = torch.tensor([[3.0, 3.0, 1.0], [0.0, 1.0, 1.0]])
        for _ in range(5):
            tokens, _ = DFlashTokenSampler()(
                tied, _scalar(0.0), _scalar(0), _scalar(1.0)
            )
            self.assertEqual(tokens.tolist(), [0, 1])

    def test_strict_export_supports_dynamic_rows(self) -> None:
        rows = torch.export.Dim("rows", min=1, max=3)
        exported = torch.export.export(
            DFlashTokenSampler(),
            (self.logits, _scalar(0.0), _scalar(0), _scalar(1.0)),
            dynamic_shapes=({0: rows}, None, None, None),
            strict=True,
        ).module()
        for count in (1, 3):
            tokens, probabilities = exported(
                self.logits[:count], _scalar(0.0), _scalar(0), _scalar(1.0)
            )
            self.assertEqual(tokens.tolist(), self.logits[:count].argmax(-1).tolist())
            self.assertEqual(probabilities.shape, torch.Size([count, 5]))


if __name__ == "__main__":
    unittest.main()


class DFlashOwnerVerifierTest(unittest.TestCase):
    """Owner verification uses the batching target's sampling distribution."""

    def _reference(self, logits, candidates, params):
        width = candidates.shape[1]
        expected = []
        for owner in range(candidates.shape[0]):
            row = params[owner]
            distributions = [
                _reference_row(
                    values.tolist(),
                    float(row[0]),
                    int(row[1]),
                    float(row[2]),
                    0.5,
                )[1]
                for values in logits[owner]
            ]
            accepted = 0
            for index in range(width - 1):
                proposal = int(candidates[owner, index + 1])
                distribution = distributions[index]
                keep = (
                    float(row[3 + index]) < distribution[proposal]
                    if row[0] > 0
                    else proposal
                    == max(range(len(distribution)), key=distribution.__getitem__)
                )
                if not keep:
                    break
                accepted += 1
            distribution = distributions[accepted].copy()
            if row[0] == 0:
                correction = max(range(len(distribution)), key=distribution.__getitem__)
            else:
                if accepted < width - 1:
                    distribution[int(candidates[owner, accepted + 1])] = 0.0
                    total = sum(distribution)
                    distribution = [value / total for value in distribution]
                cumulative = 0.0
                correction = max(i for i, value in enumerate(distribution) if value > 0)
                for token, value in enumerate(distribution):
                    cumulative += value
                    if cumulative > float(row[-1]):
                        correction = token
                        break
            expected.append([accepted, correction])
        return torch.tensor(expected)

    def _case(self, owners, width, vocab, temperature, top_k, top_p, seed):
        generator = torch.Generator().manual_seed(seed)
        logits = torch.randn(owners, width, vocab, generator=generator) * 3
        greedy = logits.argmax(-1)
        candidates = torch.randint(0, vocab, (owners, width), generator=generator)
        # Owner o's draft agrees with the target for its first o proposals.
        for owner in range(owners):
            agree = min(owner, width - 1)
            candidates[owner, 1 : agree + 1] = greedy[owner, :agree]
        params = torch.cat(
            [
                torch.tensor([[temperature, top_k, top_p]]).expand(owners, 3),
                torch.rand(owners, width, generator=generator),
            ],
            dim=1,
        )
        return logits, candidates, params

    def test_matches_independent_batch_sampling_reference(self) -> None:
        for temperature, top_k, top_p in (
            (0.0, 0, 1.0),
            (0.8, 0, 1.0),
            (1.0, 5, 1.0),
            (0.7, 0, 0.9),
            (1.2, 7, 0.8),
            (0.7, 64, 0.95),
            (1.0, 64, 0.95),
            (1.3, 64, 0.95),
        ):
            for seed in range(6):
                with self.subTest(t=temperature, k=top_k, p=top_p, seed=seed):
                    vocab = 256 if top_k > 32 else 32
                    logits, candidates, params = self._case(
                        4, 16, vocab, temperature, top_k, top_p, seed
                    )
                    torch.testing.assert_close(
                        verify_owners(logits, candidates, params),
                        self._reference(logits, candidates, params),
                    )

    def test_top_p_applies_after_top_k(self) -> None:
        # Top-4 leaves four tokens at 1/4; top_p = 0.1 keeps only token 0.
        logits = torch.full((1, 3, 6), -100.0)
        logits[:, :, :4] = 0.0
        candidates = torch.tensor([[0, 0, 0]])
        params = torch.tensor([[1.0, 4.0, 0.1, 0.5, 0.5, 0.4]])
        self.assertEqual(verify_owners(logits, candidates, params).tolist(), [[2, 0]])

    def test_target_distribution_is_the_batch_samplers(self) -> None:
        # The solo sampling rules (`runtime/engine/sampling.h`, mirrored by
        # `sampling_probabilities`) keep the same distribution as
        # BatchSampler(top_k_then_top_p=True), which `verify_owners` uses.
        generator = torch.Generator().manual_seed(0)
        random = torch.randn(8, 256, generator=generator) * 3
        cases = [
            (random, 0.7, 64, 0.95),
            (random, 1.0, 64, 0.95),
            (random, 1.3, 64, 0.95),
            (random, 0.7, 0, 0.9),
            (random, 1.2, 7, 0.8),
            (random, 0.8, 0, 1.0),
            (random, 1.0, 256, 0.95),
            (random, 1.3, 1000, 0.95),
            (random, 0.7, 1, 0.95),
            (random, 0.0, 64, 0.95),
            # 128 equal logits: the first 32 of the top 64 reach top_p exactly.
            (torch.zeros(1, 128), 1.0, 64, 0.5),
        ]
        for logits, temperature, top_k, top_p in cases:
            with self.subTest(t=temperature, k=top_k, p=top_p, vocab=logits.shape[1]):
                rows = logits.shape[0]
                target, _ = sampling_probabilities(
                    logits,
                    torch.full((rows, 1), temperature),
                    torch.full((rows, 1), top_k),
                    torch.full((rows, 1), top_p),
                )
                batch = batch_sampling_probabilities(
                    logits,
                    torch.tensor([[temperature, top_p, top_k, 0.0]]).expand(rows, 4),
                    top_k_then_top_p=True,
                )
                self.assertTrue(torch.equal(target > 0, batch > 0))
                torch.testing.assert_close(target, batch, atol=1e-6, rtol=0)

    def test_top_p_drops_the_token_after_an_exact_boundary(self) -> None:
        # Tokens 0 and 1 reach top_p = 0.5 exactly, so token 2 has no mass.
        logits = torch.full((1, 3, 6), -100.0)
        logits[:, :, :4] = 0.0
        candidates = torch.tensor([[0, 2, 2]])
        params = torch.tensor([[1.0, 0.0, 0.5, 0.2, 0.2, 0.75]])
        self.assertEqual(verify_owners(logits, candidates, params).tolist(), [[0, 1]])

    def test_bonus_zero_coin_selects_a_supported_token(self) -> None:
        logits = torch.full((1, 3, 6), -100.0)
        logits[:, :, 3] = 0.0
        logits[:, :, 4] = 1.0
        candidates = torch.tensor([[0, 4, 4]])
        params = torch.tensor([[1.0, 2.0, 1.0, 0.0, 0.0, 0.0]])
        self.assertEqual(verify_owners(logits, candidates, params).tolist(), [[2, 3]])

    def test_greedy_fast_path_matches_and_counts_prefix(self) -> None:
        logits, candidates, params = self._case(4, 16, 32, 0.0, 0, 1.0, 3)
        candidates[3, 1:] = logits[3, :-1].argmax(-1)
        result = verify_owners_greedy(logits, candidates)
        torch.testing.assert_close(result, verify_owners(logits, candidates, params))
        self.assertEqual(result[:, 0].tolist(), [0, 1, 2, 15])
        self.assertEqual(int(result[3, 1]), int(logits[3, 15].argmax()))

    def test_strict_export_supports_dynamic_owners_and_width(self) -> None:
        logits, candidates, params = self._case(4, 16, 32, 0.9, 0, 1.0, 1)
        owners = torch.export.Dim("owners", min=1, max=4)
        width = torch.export.Dim("width", min=3, max=16)
        sampled = torch.export.export(
            DFlashOwnerVerifier(),
            (logits, candidates, params),
            dynamic_shapes=(
                {0: owners, 1: width},
                {0: owners, 1: width},
                {0: owners, 1: width + 3},
            ),
            strict=True,
        )
        greedy = torch.export.export(
            DFlashOwnerArgmaxVerifier(),
            (logits, candidates),
            dynamic_shapes=({0: owners, 1: width}, {0: owners, 1: width}),
            strict=True,
        )
        small = (logits[:2, :4], candidates[:2, :4], params[:2, :7])
        torch.testing.assert_close(sampled.module()(*small), verify_owners(*small))
        torch.testing.assert_close(
            greedy.module()(*small[:2]), verify_owners_greedy(*small[:2])
        )
