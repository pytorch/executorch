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
    dflash2_gumbel_scores,
    DFlash2Sampler,
    DFlashOwnerGumbelVerifier,
    DFlashOwnerVerifier,
    DFlashTargetSampler,
    DFlashTokenSampler,
    sample_rows_gumbel,
    sample_tokens,
    sampling_probabilities,
    verify_owners,
    verify_owners_greedy,
    verify_owners_gumbel,
)
from executorch.extension.llm.batching.sampler import (
    _mix32,
    gumbel_noise,
    gumbel_scores,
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


class GumbelVerifierTest(unittest.TestCase):
    def test_noise_is_standard_gumbel_and_keyed(self) -> None:
        tokens = torch.arange(1 << 18)
        noise = gumbel_noise(torch.tensor(-7), torch.tensor(123), tokens)
        self.assertTrue(bool(torch.isfinite(noise).all()))
        self.assertAlmostEqual(float(noise.mean()), 0.5772, delta=0.01)
        self.assertAlmostEqual(float(noise.var()), math.pi**2 / 6, delta=0.03)
        uniforms = torch.exp(-torch.exp(-noise))
        histogram = torch.histc(uniforms, bins=16, min=0.0, max=1.0)
        self.assertLess(float((histogram / tokens.numel() - 1 / 16).abs().max()), 2e-3)
        # Hash bits are a bijection of the token; only float32 rounding of
        # the uniforms can merge values.
        self.assertGreater(int(noise.unique().numel()), 0.99 * tokens.numel())
        for seed, position in ((-7, 124), (-6, 123), (1 << 40, 123), (0, 0)):
            other = gumbel_noise(torch.tensor(seed), torch.tensor(position), tokens)
            self.assertLess(
                abs(float(torch.corrcoef(torch.stack([noise, other]))[0, 1])), 0.01
            )
        # Seeds whose halves fold to one 32-bit key must still differ.
        first = gumbel_noise(torch.tensor(0), torch.tensor(5), tokens)
        second = gumbel_noise(torch.tensor(0x1514E28B7), torch.tensor(5), tokens)
        self.assertLess(int((first == second).sum()), 4)
        # Positions whose low-lane keys differ only in low bits must not
        # XOR-shift each other's noise.
        first = gumbel_noise(torch.tensor(-7), torch.tensor(0), tokens)
        for position, delta in ((26456, 98138), (811, 0)):
            second = gumbel_noise(
                torch.tensor(-7), torch.tensor(position), tokens ^ delta
            )
            self.assertLess(int((first == second).sum()), 4)

        # Nor may seeds sharing their high half, whose low lanes differ by an
        # XOR.
        def low(seed: int) -> torch.Tensor:
            return _mix32(_mix32(torch.tensor(seed)) ^ 5)

        delta = int(low(7) ^ low(9))
        first = gumbel_noise(torch.tensor(7), torch.tensor(5), tokens ^ delta)
        second = gumbel_noise(torch.tensor(9), torch.tensor(5), tokens)
        self.assertLess(int((first == second).sum()), 4)
        # Seed 59001 at position 5 ^ 1892 shares seed 7's low lane at 5.
        self.assertEqual(
            int(low(7)), int(_mix32(_mix32(torch.tensor(59001)) ^ (5 ^ 1892)))
        )
        first = gumbel_noise(torch.tensor(7), torch.tensor(5), tokens)
        second = gumbel_noise(torch.tensor(59001), torch.tensor(5 ^ 1892), tokens)
        self.assertLess(int((first == second).sum()), 4)

    def test_noise_matches_golden_hash_values(self) -> None:
        # The MLX backend's GumbelRow test in sampling_test.cpp, beside this
        # file, pins the same hash values, so both backends draw the same noise.
        golden = (
            (0, 0, 0, 937260802),
            (7, 5, 1, 1564380974),
            (0x9E3779B97F4A7C15 - (1 << 64), 123, 202047, 3029313052),
            (~6, 99999, 77, 923034649),
        )
        for seed, position, token, bits in golden:
            noise = gumbel_noise(
                torch.tensor(seed), torch.tensor(position), torch.tensor(token)
            )
            expected = -math.log(-math.log((bits + 0.5) * 2.0**-32))
            self.assertAlmostEqual(float(noise), expected, delta=1e-5)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_compiled_cuda_noise_matches_eager(self) -> None:
        seed = torch.tensor([[[-(1 << 60) + 3]], [[12345]]])
        position = torch.tensor([[[7], [70000]]])
        tokens = torch.arange(202048).view(1, 1, -1)
        compiled = torch.compile(gumbel_noise, dynamic=False)(
            seed.cuda(), position.cuda(), tokens.cuda()
        )
        eager = gumbel_noise(seed, position, tokens)
        torch.testing.assert_close(compiled.cpu(), eager, rtol=1e-6, atol=1e-6)
        self.assertTrue(torch.equal(compiled.argmax(-1).cpu(), eager.argmax(-1)))

    def test_scores_sample_at_extreme_temperatures(self) -> None:
        seeds = torch.arange(4000).view(-1, 1)
        noise = gumbel_noise(seeds, torch.tensor(9), torch.arange(2))
        tied = torch.full((4000, 2), 100.0)
        # The noise must survive float32 rounding of large tied logits.
        winners = gumbel_scores(tied, torch.tensor([[1e-7]]), noise).argmax(-1)
        self.assertAlmostEqual(float(winners.float().mean()), 0.5, delta=0.03)
        spread = torch.tensor([[0.0, 30.0]]).expand(4000, 2)
        huge = gumbel_scores(spread, torch.tensor([[3e38]]), noise)
        self.assertTrue(bool(torch.isfinite(huge).all()))
        self.assertAlmostEqual(float(huge.argmax(-1).float().mean()), 0.5, delta=0.03)
        torch.testing.assert_close(
            gumbel_scores(spread, torch.tensor([[0.0]]), noise), spread.float()
        )
        # Positive temperatures below 1e-6 count as 1e-6, so scores stay finite.
        tiny = gumbel_scores(spread, torch.tensor([[2e-38]]), noise)
        torch.testing.assert_close(
            tiny, gumbel_scores(spread, torch.tensor([[1e-6]]), noise)
        )
        self.assertTrue(bool(torch.isfinite(tiny).all()))

    def test_zero_temperature_is_greedy(self) -> None:
        generator = torch.Generator().manual_seed(0)
        logits = torch.randn(4, 16, 32, generator=generator)
        candidates = torch.randint(0, 32, (4, 16), generator=generator)
        candidates[2, 1:] = logits[2, :-1].argmax(-1)
        keys = torch.tensor([[3, 10], [-4, 0], [5, 7], [6, 1 << 33]])
        torch.testing.assert_close(
            verify_owners_gumbel(logits, candidates, torch.zeros(4), keys),
            verify_owners_greedy(logits, candidates),
        )
        rows = logits.reshape(-1, 32)
        row_keys = torch.stack([torch.full((64,), 3), torch.arange(64)], 1)
        torch.testing.assert_close(
            sample_rows_gumbel(rows, torch.zeros(64), row_keys), rows.argmax(-1)
        )

    def test_rows_and_verifier_share_each_position_sample(self) -> None:
        generator = torch.Generator().manual_seed(1)
        logits = torch.randn(3, 8, 50, generator=generator) * 2
        temperature = torch.tensor([0.3, 0.7, 1.0])
        keys = torch.tensor([[11, 40], [12, 0], [13, 99]])
        positions = keys[:, 1:] + torch.arange(8)
        row_keys = torch.stack(
            [keys[:, :1].expand(3, 8).reshape(-1), positions.reshape(-1)], 1
        )
        sampled = sample_rows_gumbel(
            logits.reshape(-1, 50), temperature.repeat_interleave(8), row_keys
        ).view(3, 8)
        candidates = torch.cat([torch.zeros(3, 1, dtype=torch.long), sampled[:, :7]], 1)
        result = verify_owners_gumbel(logits, candidates, temperature, keys)
        self.assertEqual(result.tolist(), [[7, int(s)] for s in sampled[:, 7]])

    def test_dflash2_scores_take_each_candidate_noise(self) -> None:
        ids = torch.tensor([[[4, 9, 2], [7, 1, 3]]])
        scores = torch.randn(1, 2, 3, 3)
        keys = torch.tensor([[5, 20]])
        unchanged = dflash2_gumbel_scores(ids, scores, torch.zeros(1), keys)
        torch.testing.assert_close(unchanged, scores)
        perturbed = dflash2_gumbel_scores(ids, scores, torch.tensor([0.5]), keys)
        noise = gumbel_noise(torch.tensor(5), torch.tensor([[20], [21]]), ids[0])
        expected = (scores - scores.amax(-1, keepdim=True)) / 0.5 + noise.view(
            1, 2, 1, 3
        )
        torch.testing.assert_close(perturbed, expected)

    def test_speculative_generation_samples_the_target_exactly(self) -> None:
        # A Markov target and a mismatched draft. Rejections reuse the noise of
        # discarded rows; the generated sequences must still follow the target.
        vocab, proposals, length, sessions, temperature = 4, 3, 3, 40000, 0.8
        generator = torch.Generator().manual_seed(2)
        target = torch.randn(vocab, vocab, generator=generator) * 1.5
        draft = target + torch.randn(vocab, vocab, generator=generator)
        seeds = torch.randint(-(1 << 62), 1 << 62, (sessions,), generator=generator)
        sequences = torch.zeros(sessions, length + proposals + 1, dtype=torch.long)
        produced = torch.zeros(sessions, dtype=torch.long)
        accepted = 0
        while bool((produced < length).any()):
            rows = torch.nonzero(produced < length).squeeze(1)
            start = produced[rows]
            candidates = [sequences[rows, start]]
            for step in range(proposals):
                noise = gumbel_noise(
                    seeds[rows].view(-1, 1),
                    (start + 1 + step).view(-1, 1),
                    torch.arange(vocab).view(1, -1),
                )
                candidates.append(
                    gumbel_scores(
                        draft[candidates[-1]], torch.tensor([[temperature]]), noise
                    ).argmax(-1)
                )
            candidates = torch.stack(candidates, 1)
            result = verify_owners_gumbel(
                target[candidates],
                candidates,
                torch.full((len(rows),), temperature),
                torch.stack([seeds[rows], start + 1], 1),
            )
            count = result[:, 0]
            accepted += int(count.sum())
            emitted = torch.cat([candidates[:, 1:], result[:, 1:]], 1)
            emitted.scatter_(1, count.unsqueeze(1), result[:, 1:])
            for offset in range(proposals + 1):
                take = offset <= count
                sequences[rows[take], start[take] + 1 + offset] = emitted[take, offset]
            produced[rows] = start + count + 1
        self.assertGreater(accepted, sessions)
        outcomes = sequences[:, 1 : length + 1]
        weights = torch.tensor([vocab**2, vocab, 1])
        observed = torch.bincount((outcomes * weights).sum(1), minlength=vocab**3)
        probabilities = torch.softmax(target.double() / temperature, -1)
        expected = torch.ones(vocab**3, dtype=torch.double)
        for code in range(vocab**3):
            first, second, third = code // vocab**2, code // vocab % vocab, code % vocab
            expected[code] = (
                probabilities[0, first]
                * probabilities[first, second]
                * probabilities[second, third]
            )
        expected *= sessions
        chi_square = float(((observed.double() - expected) ** 2 / expected).sum())
        # 63 degrees of freedom; 110 is the upper 1e-4 tail.
        self.assertLess(chi_square, 110.0)

    def test_strict_export_supports_dynamic_owners_and_rows(self) -> None:
        generator = torch.Generator().manual_seed(3)
        logits = torch.randn(4, 16, 32, generator=generator)
        candidates = torch.randint(0, 32, (4, 16), generator=generator)
        temperature = torch.tensor([0.0, 0.5, 1.0, 0.9])
        keys = torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]])
        owners = torch.export.Dim("owners", min=1, max=4)
        width = torch.export.Dim("width", min=3, max=16)
        verifier = torch.export.export(
            DFlashOwnerGumbelVerifier(),
            (logits, candidates, temperature, keys),
            dynamic_shapes=(
                {0: owners, 1: width},
                {0: owners, 1: width},
                {0: owners},
                {0: owners},
            ),
            strict=True,
        )
        rows = {0: torch.export.Dim("rows", min=1, max=64)}
        row_logits = logits.reshape(64, 32)
        row_temperature = temperature.repeat_interleave(16)
        row_keys = torch.stack([torch.arange(64), torch.arange(64) * 3], 1)
        sampler = torch.export.export(
            DFlashTargetSampler(),
            (row_logits, row_temperature, row_keys),
            dynamic_shapes=(rows, rows, rows),
            strict=True,
        )
        small = (logits[:2, :4], candidates[:2, :4], temperature[:2], keys[:2])
        torch.testing.assert_close(
            verifier.module()(*small), verify_owners_gumbel(*small)
        )
        torch.testing.assert_close(
            sampler.module()(row_logits[:5], row_temperature[:5], row_keys[:5]),
            sample_rows_gumbel(row_logits[:5], row_temperature[:5], row_keys[:5]),
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_dflash2_sampler_exports_and_walks_perturbed_scores(self) -> None:
        from executorch.examples.models.muse_glimmer.source_transformations import (  # noqa: F401
            cuda,
        )

        generator = torch.Generator().manual_seed(4)
        ids = torch.stack(
            [torch.randperm(64, generator=generator)[:8] for _ in range(4 * 5)]
        ).view(4, 5, 8)
        scores = torch.randn(4, 5, 8, 8, generator=generator)
        temperature = torch.tensor([0.0, 0.4, 1.0, 0.7])
        keys = torch.tensor([[9, 3], [8, 0], [7, 30], [6, 12]])
        owners = torch.export.Dim("owners", min=1, max=4)
        steps = torch.export.Dim("steps", min=1, max=15)
        shape = {0: owners, 1: steps}
        inputs = tuple(t.cuda() for t in (ids, scores, temperature, keys))
        program = torch.export.export(
            DFlash2Sampler(),
            inputs,
            dynamic_shapes=(shape, shape, {0: owners}, {0: owners}),
            strict=True,
        )
        perturbed = dflash2_gumbel_scores(ids, scores, temperature, keys)
        expected = torch.empty(4, 5, dtype=torch.long)
        for owner in range(4):
            previous = 0
            for step in range(5):
                previous = int(perturbed[owner, step, previous].argmax())
                expected[owner, step] = ids[owner, step, previous]
        self.assertEqual(program.module()(*inputs).cpu().tolist(), expected.tolist())
        partial = tuple(t[:2] for t in inputs)
        self.assertEqual(
            program.module()(*partial).cpu().tolist(), expected[:2].tolist()
        )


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

    def test_greedy_verification_matches_and_counts_prefix(self) -> None:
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
        small = (logits[:2, :4], candidates[:2, :4], params[:2, :7])
        torch.testing.assert_close(sampled.module()(*small), verify_owners(*small))


if __name__ == "__main__":
    unittest.main()
