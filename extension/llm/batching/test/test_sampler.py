# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.extension.llm.batching.sampler import (
    _argmax_tile,
    _cumsum,
    _full_draw,
    _probabilities,
    _sorted_draw,
    _use_cuts,
    BatchArgmax,
    BatchSampler,
    FAST_TOP_K,
    NUM_PARAMS,
    sample_rows,
    sampling_probabilities,
)


def host_sample(logits, temperature, top_p, top_k, coin):
    """extension/llm/sampler/sampler.cpp's Sampler::sample, for one row."""
    vocab = logits.numel()
    logits = logits.double()
    if temperature == 0.0:
        return int(torch.argmax(logits))
    probs = torch.softmax(logits / temperature, dim=-1)
    if 0 < top_k < vocab:
        order = torch.sort(probs, descending=True, stable=True).indices[:top_k]
        r = coin * float(probs[order].sum())
        cdf = 0.0
        for index in order.tolist():
            cdf += float(probs[index])
            if r < cdf:
                return index
        return int(order[-1])
    if top_p <= 0 or top_p >= 1:
        cdf = 0.0
        for index in range(vocab):
            cdf += float(probs[index])
            if coin < cdf:
                return index
        return vocab - 1
    order = torch.sort(probs, descending=True, stable=True).indices
    cumulative = 0.0
    last = len(order) - 1
    for i, index in enumerate(order.tolist()):
        cumulative += float(probs[index])
        if cumulative > top_p:
            last = i
            break
    r = coin * cumulative
    cdf = 0.0
    for index in order[: last + 1].tolist():
        cdf += float(probs[index])
        if r < cdf:
            return index
    return int(order[last])


def top_k_then_top_p_reference(logits, temperature, top_p, top_k):
    """Top-k, then the smallest prefix of the renormalized top-k distribution
    whose mass reaches top_p. Returns the kept token ids, most probable first,
    and the float64 ``[V]`` distribution over them."""
    vocab = logits.numel()
    logits = logits.double()
    order = torch.sort(logits, descending=True, stable=True).indices
    if 0 < top_k < vocab:
        order = order[:top_k]
    weights = torch.exp((logits[order] - logits.max()) / temperature)
    if 0 < top_p < 1:
        kept, mass = 0, 0.0
        while kept < len(order) and mass < top_p * float(weights.sum()):
            mass += float(weights[kept])
            kept += 1
        order, weights = order[:kept], weights[:kept]
    distribution = torch.zeros(vocab, dtype=torch.float64)
    distribution[order] = weights / weights.sum()
    return order.tolist(), distribution


def params_of(rows):
    return torch.tensor(rows, dtype=torch.float32).reshape(-1, NUM_PARAMS)


class SampleRowsTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.logits = torch.randn(6, 50) * 3

    def check(self, temperature, top_p, top_k, coins):
        for coin in coins:
            params = params_of(
                [[temperature, top_p, top_k, coin]] * self.logits.shape[0]
            )
            got = sample_rows(self.logits, params).tolist()
            want = [
                host_sample(row, temperature, top_p, top_k, coin) for row in self.logits
            ]
            self.assertEqual(got, want, (temperature, top_p, top_k, coin))

    def test_temperature_zero_is_argmax(self) -> None:
        self.check(0.0, 0.9, 5, [0.0, 0.5, 0.999])

    def test_full_distribution_samples_in_token_order(self) -> None:
        self.check(0.8, 1.0, 0, [0.0, 0.1, 0.37, 0.5, 0.92, 0.9999])

    def test_top_k(self) -> None:
        self.check(1.2, 1.0, 4, [0.0, 0.2, 0.55, 0.8, 0.9999])

    def test_top_k_takes_precedence_over_top_p(self) -> None:
        self.check(1.0, 0.3, 7, [0.05, 0.6, 0.97])

    def test_top_p(self) -> None:
        self.check(0.7, 0.85, 0, [0.0, 0.25, 0.5, 0.75, 0.9999])
        self.check(1.5, 0.2, 0, [0.0, 0.5, 0.9999])

    def test_each_row_has_its_own_policy(self) -> None:
        rows = [
            [0.0, 1.0, 0, 0.3],
            [0.9, 1.0, 0, 0.3],
            [0.9, 1.0, 3, 0.7],
            [0.6, 0.8, 0, 0.1],
            [0.0, 0.5, 8, 0.9],
            [1.3, 0.95, 0, 0.99],
        ]
        got = sample_rows(self.logits, params_of(rows)).tolist()
        want = [
            host_sample(logits, t, p, int(k), c)
            for logits, (t, p, k, c) in zip(self.logits, rows)
        ]
        self.assertEqual(got, want)

    def test_matches_empirical_distribution(self) -> None:
        logits = torch.tensor([[1.0, 2.0, 0.5, 3.0]])
        coins = torch.rand(4000)
        params = torch.stack([torch.tensor([1.0, 1.0, 0.0, float(c)]) for c in coins])
        tokens = sample_rows(logits.expand(len(coins), -1), params)
        frequencies = torch.bincount(tokens, minlength=4).double() / len(coins)
        expected = torch.softmax(logits[0].double(), dim=-1)
        self.assertLess(float((frequencies - expected).abs().max()), 0.03)

    def test_bfloat16_logits(self) -> None:
        params = params_of([[0.0, 1.0, 0, 0.5]] * 6)
        self.assertEqual(
            sample_rows(self.logits.bfloat16(), params).tolist(),
            torch.argmax(self.logits.bfloat16().float(), dim=-1).tolist(),
        )


def argmax_edge_cases(vocab: int) -> torch.Tensor:
    """Rows whose argmax depends on tie-breaking, NaN, and infinities."""
    tile = _argmax_tile(vocab)
    last = vocab - 1
    rows = torch.randn(9, vocab)
    rows[0, [3, 5]] = 50.0  # tie inside one tile
    rows[1, [tile + 1, 2 * tile + 1, last]] = 50.0  # tie across tiles
    rows[2] = 0.0  # all equal
    rows[3] = float("-inf")  # nothing but -inf
    rows[4, [tile, last]] = float("inf")
    rows[5, [last, tile + 2]] = float("nan")  # NaN wins, first NaN
    rows[6, [1, tile + 3]] = float("inf")
    rows[6, 2 * tile] = float("nan")  # NaN beats +inf
    rows[7, last] = 50.0  # winner in the padded last tile
    rows[8, 0] = 50.0
    return rows


class ArgmaxTest(unittest.TestCase):
    def test_matches_torch_argmax(self) -> None:
        torch.manual_seed(0)
        for vocab in (202048, 5000, 1025, 64):
            logits = torch.cat([argmax_edge_cases(vocab), torch.randn(4, vocab) * 4])
            expected = torch.argmax(logits, dim=-1)
            params = params_of([[0.0, 1.0, 0, 0.5]] * logits.shape[0])
            with self.subTest(vocab=vocab):
                self.assertTrue(torch.equal(BatchArgmax()(logits), expected))
                self.assertTrue(torch.equal(sample_rows(logits, params), expected))
                self.assertTrue(
                    torch.equal(
                        BatchArgmax()(logits.bfloat16()),
                        torch.argmax(logits.bfloat16().float(), dim=-1),
                    )
                )

    def test_compiled_matches_torch_argmax(self) -> None:
        torch.manual_seed(0)
        compiled = torch.compile(BatchArgmax(), fullgraph=True)
        logits = argmax_edge_cases(5000)
        for rows in (logits, logits[5:6]):
            self.assertTrue(torch.equal(compiled(rows), torch.argmax(rows, dim=-1)))


class TopKThenTopPTest(unittest.TestCase):
    """``top_k_then_top_p``: top-p over the renormalized top-k distribution."""

    # Sampling settings typical of a model card, and temperatures around it.
    TEMPERATURE, TOP_P, TOP_K = 1.0, 0.95, 64
    TEMPERATURES = (0.7, 1.0, 1.3)

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.logits = torch.randn(4, 256) * 3

    def uniform_params(self, temperature, top_p, top_k, coin=0.5):
        rows = self.logits.shape[0]
        return params_of([[temperature, top_p, top_k, coin]] * rows)

    def test_model_card_distribution_is_top_k_then_nucleus(self) -> None:
        for temperature in self.TEMPERATURES:
            params = self.uniform_params(temperature, self.TOP_P, self.TOP_K)
            got = sampling_probabilities(self.logits, params, top_k_then_top_p=True)
            for row, logits in enumerate(self.logits):
                kept, want = top_k_then_top_p_reference(
                    logits, temperature, self.TOP_P, self.TOP_K
                )
                self.assertLess(len(kept), self.TOP_K, temperature)
                support = torch.nonzero(got[row]).flatten().tolist()
                self.assertEqual(support, sorted(kept), temperature)
                torch.testing.assert_close(got[row].double(), want, atol=1e-6, rtol=0)
            # The default policy ignores top-p when top-k is set.
            default = sampling_probabilities(self.logits, params)
            self.assertEqual((default > 0).sum(dim=-1).tolist(), [self.TOP_K] * 4)

    def test_model_card_draws_follow_the_distribution(self) -> None:
        # Kept tokens are drawn most probable first: coin c picks the first
        # whose cumulative probability exceeds c.
        for temperature in self.TEMPERATURES:
            for coin in (0.0, 0.1, 0.37, 0.5, 0.83, 0.97, 0.9999):
                params = self.uniform_params(temperature, self.TOP_P, self.TOP_K, coin)
                got = sample_rows(self.logits, params, top_k_then_top_p=True)
                want = []
                for logits in self.logits:
                    kept, distribution = top_k_then_top_p_reference(
                        logits, temperature, self.TOP_P, self.TOP_K
                    )
                    passed = int((torch.cumsum(distribution[kept], 0) <= coin).sum())
                    want.append(kept[min(passed, len(kept) - 1)])
                self.assertEqual(got.tolist(), want, (temperature, coin))

    def test_temperature_applies_before_the_cuts(self) -> None:
        # At temperature 1 the nucleus of [.5, .3, .15, .05] for p = 0.75 is
        # tokens 0 and 1. Temperature 2 flattens the distribution first, so
        # token 2 joins: cutting at temperature 1 would keep only two tokens.
        logits = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05, 0.001]]))
        kept, want = top_k_then_top_p_reference(logits[0], 2.0, 0.75, 4)
        self.assertEqual(kept, [0, 1, 2])
        self.assertEqual(top_k_then_top_p_reference(logits[0], 1.0, 0.75, 4)[0], [0, 1])
        got = sampling_probabilities(
            logits, params_of([[2.0, 0.75, 4, 0.0]]), top_k_then_top_p=True
        )
        torch.testing.assert_close(got[0].double(), want, atol=1e-6, rtol=0)
        tokens = [
            sample_rows(
                logits, params_of([[2.0, 0.75, 4, coin]]), top_k_then_top_p=True
            ).item()
            for coin in (0.1, 0.6, 0.95)
        ]
        self.assertEqual(tokens, [0, 1, 2])

    def test_nucleus_boundary_is_exclusive(self) -> None:
        # 128 equal logits: top-64 leaves 1/64 each, so the first 32 tokens
        # reach top_p = 0.5 exactly and the 33rd is dropped. An inclusive
        # cutoff would keep 33; top-p over the untruncated distribution, 64.
        logits = torch.zeros(1, 128)

        def params(coin):
            return params_of([[self.TEMPERATURE, 0.5, self.TOP_K, coin]])

        want = torch.zeros(1, 128)
        want[0, :32] = 1.0 / 32
        got = sampling_probabilities(logits, params(0.0), top_k_then_top_p=True)
        self.assertTrue(torch.equal(got, want))
        tokens = [
            sample_rows(logits, params(coin), top_k_then_top_p=True).item()
            for coin in (0.0, 0.5, 0.999999)
        ]
        self.assertEqual(tokens, [0, 16, 31])

    def test_top_k_at_least_vocab_is_top_p_only(self) -> None:
        for temperature in self.TEMPERATURES:
            top_p_only = sampling_probabilities(
                self.logits,
                self.uniform_params(temperature, self.TOP_P, 0),
                top_k_then_top_p=True,
            )
            for row, logits in enumerate(self.logits):
                kept, _ = top_k_then_top_p_reference(logits, temperature, self.TOP_P, 0)
                support = torch.nonzero(top_p_only[row]).flatten().tolist()
                self.assertEqual(support, sorted(kept))
            for top_k in (256, 1000):
                got = sampling_probabilities(
                    self.logits,
                    self.uniform_params(temperature, self.TOP_P, top_k),
                    top_k_then_top_p=True,
                )
                self.assertTrue(torch.equal(got, top_p_only), (temperature, top_k))

    def test_top_k_one_is_argmax(self) -> None:
        argmax = torch.argmax(self.logits, dim=-1)
        for temperature in self.TEMPERATURES:
            for coin in (0.0, 0.5, 0.9999):
                params = self.uniform_params(temperature, self.TOP_P, 1, coin)
                self.assertTrue(
                    torch.equal(
                        sample_rows(self.logits, params, top_k_then_top_p=True),
                        argmax,
                    )
                )
            self.assertTrue(
                torch.equal(
                    sampling_probabilities(
                        self.logits,
                        self.uniform_params(temperature, self.TOP_P, 1),
                        top_k_then_top_p=True,
                    ),
                    torch.nn.functional.one_hot(argmax, 256).float(),
                )
            )

    def test_single_cut_rows_sample_as_by_default(self) -> None:
        policies = [[0.9, 1.0, 0], [0.9, 1.0, 3], [0.6, 0.8, 0], [1.3, 0.95, 0]]
        for coin in (0.05, 0.5, 0.95):
            params = params_of([policy + [coin] for policy in policies])
            self.assertEqual(
                sample_rows(self.logits, params, top_k_then_top_p=True).tolist(),
                sample_rows(self.logits, params).tolist(),
            )

    def test_greedy_is_unchanged(self) -> None:
        logits = torch.cat([self.logits, self.logits.bfloat16().float()])
        params = params_of([[0.0, self.TOP_P, self.TOP_K, 0.5]] * logits.shape[0])
        argmax = torch.argmax(logits, dim=-1)
        self.assertTrue(torch.equal(sample_rows(logits, params), argmax))
        self.assertTrue(
            torch.equal(sample_rows(logits, params, top_k_then_top_p=True), argmax)
        )
        self.assertTrue(
            torch.equal(
                sampling_probabilities(logits, params, top_k_then_top_p=True),
                torch.nn.functional.one_hot(argmax, 256).float(),
            )
        )

    def test_exports_with_dynamic_rows(self) -> None:
        rows = torch.export.Dim("rows", min=1, max=64)
        params = self.uniform_params(self.TEMPERATURE, self.TOP_P, self.TOP_K, 0.4)
        sampler = torch.export.export(
            BatchSampler(top_k_then_top_p=True),
            (self.logits, params),
            dynamic_shapes=({0: rows}, {0: rows}),
            strict=True,
        )
        for count in (1, 4):
            self.assertEqual(
                sampler.module()(self.logits[:count], params[:count]).tolist(),
                sample_rows(
                    self.logits[:count], params[:count], top_k_then_top_p=True
                ).tolist(),
            )


def sorted_rows(logits, params, top_k_then_top_p):
    """``sample_rows`` with every truncated row drawn from the sorted vocabulary."""
    logits = logits.float()
    probabilities = _probabilities(logits, params)
    full = _full_draw(probabilities, params[:, 3:4])
    use_top_k, use_top_p = _use_cuts(params, logits.shape[-1], top_k_then_top_p)
    sampled = torch.where(
        (use_top_k | use_top_p).squeeze(-1),
        _sorted_draw(probabilities, params, use_top_k, use_top_p, top_k_then_top_p),
        full,
    )
    return torch.where(params[:, 0] > 0, sampled, torch.argmax(logits, -1))


class SortFreeTest(unittest.TestCase):
    """Top-k rows up to ``FAST_TOP_K`` and uncut rows skip the sort and draw
    what the sorted path draws, ties included."""

    POLICIES = [
        (temperature, top_p, top_k)
        for temperature in (0.7, 1.0, 1.3)
        for top_p in (1.0, 0.95, 0.5)
        for top_k in (1, 5, 50, FAST_TOP_K)
    ]
    COINS = (0.0, 0.03, 0.31, 0.5, 0.77, 0.999)

    def cases(self):
        torch.manual_seed(0)
        random = torch.randn(3, 4096 + 300) * 3
        # Few distinct values: ties inside and across the top-k candidates.
        levels = torch.randint(0, 6, (3, 4096 + 300)).float()
        # 128 equal logits: top-64, then top-p 0.5 lands on a tie exactly.
        flat = torch.full((1, 4096 + 300), float("-inf"))
        flat[:, 100:228] = 0.0
        return torch.cat([random, levels, flat])

    def params(self, rows, policy, coin):
        return params_of([[*policy, coin]] * rows)

    def test_draws_match_the_sorted_path(self) -> None:
        logits = self.cases()
        for top_k_then_top_p in (False, True):
            for policy in self.POLICIES:
                for coin in self.COINS:
                    params = self.params(logits.shape[0], policy, coin)
                    with self.subTest(policy=policy, coin=coin, both=top_k_then_top_p):
                        self.assertEqual(
                            sample_rows(
                                logits, params, top_k_then_top_p=top_k_then_top_p
                            ).tolist(),
                            sorted_rows(logits, params, top_k_then_top_p).tolist(),
                        )

    def test_full_draw_skips_tokens_without_mass(self) -> None:
        # Mass on tokens 300 and 700 only. The tile sums put the first value
        # of the second tile (token 512) one float step below the last value
        # of the first, so a coin between them used to draw token 488.
        logits = torch.full((1, 1024), float("-inf"))
        logits[0, 300] = 0.01
        logits[0, 700] = 0.0
        params = params_of([[1.0, 1.0, 0, 0.0]])
        cumulative = _cumsum(_probabilities(logits, params))
        self.assertLess(cumulative[0, 512], cumulative[0, 511])
        gap = cumulative[0, 512].item()
        for coin in (0.0, gap, 0.6, 0.999999, 1.0):
            params[0, 3] = coin
            for top_k_then_top_p in (False, True):
                token = sample_rows(
                    logits, params, top_k_then_top_p=top_k_then_top_p
                ).item()
                self.assertIn(token, (300, 700), (coin, top_k_then_top_p))
        params[0, 3] = gap
        self.assertEqual(sample_rows(logits, params).item(), 300)

    def test_nan_top_p_is_top_k_only_on_every_route(self) -> None:
        logits = self.cases()[:1]
        for top_k in (5, FAST_TOP_K + 36):
            for coin in self.COINS:
                nan = params_of([[1.0, float("nan"), top_k, coin]])
                top_k_only = params_of([[1.0, 1.0, top_k, coin]])
                for top_k_then_top_p in (False, True):
                    with self.subTest(top_k=top_k, coin=coin, both=top_k_then_top_p):
                        self.assertEqual(
                            sample_rows(
                                logits, nan, top_k_then_top_p=top_k_then_top_p
                            ).tolist(),
                            sample_rows(
                                logits, top_k_only, top_k_then_top_p=top_k_then_top_p
                            ).tolist(),
                        )
                        self.assertTrue(
                            torch.equal(
                                sampling_probabilities(
                                    logits, nan, top_k_then_top_p=top_k_then_top_p
                                ),
                                sampling_probabilities(
                                    logits,
                                    top_k_only,
                                    top_k_then_top_p=top_k_then_top_p,
                                ),
                            )
                        )

    def test_rows_on_every_route_share_a_call(self) -> None:
        # Greedy, top-k candidates, sorted (top-p only and a top-k above
        # FAST_TOP_K) and uncut rows in one call draw as they do alone.
        logits = self.cases()[:4]
        rows = [
            [0.0, 0.9, 40, 0.4],
            [1.0, 0.9, 40, 0.4],
            [0.8, 0.9, 0, 0.6],
            [1.2, 1.0, FAST_TOP_K + 36, 0.3],
        ]
        for top_k_then_top_p in (False, True):
            params = params_of(rows)
            together = sample_rows(logits, params, top_k_then_top_p=top_k_then_top_p)
            alone = [
                sample_rows(
                    logits[i : i + 1],
                    params[i : i + 1],
                    top_k_then_top_p=top_k_then_top_p,
                ).item()
                for i in range(len(rows))
            ]
            self.assertEqual(together.tolist(), alone)
            self.assertEqual(
                together.tolist(),
                sorted_rows(logits, params, top_k_then_top_p).tolist(),
            )


class ExportTest(unittest.TestCase):
    def test_modules_export_with_dynamic_rows(self) -> None:
        rows = torch.export.Dim("rows", min=1, max=64)
        logits = torch.randn(8, 50)
        params = params_of([[0.7, 0.9, 0, 0.4]] * 8)
        sampler = torch.export.export(
            BatchSampler(),
            (logits, params),
            dynamic_shapes=({0: rows}, {0: rows}),
            strict=True,
        )
        argmax = torch.export.export(
            BatchArgmax(), (logits,), dynamic_shapes=({0: rows},), strict=True
        )
        for count in (1, 3, 8):
            self.assertEqual(
                sampler.module()(logits[:count], params[:count]).tolist(),
                sample_rows(logits[:count], params[:count]).tolist(),
            )
            self.assertEqual(
                argmax.module()(logits[:count]).tolist(),
                torch.argmax(logits[:count], dim=-1).tolist(),
            )


if __name__ == "__main__":
    unittest.main()
