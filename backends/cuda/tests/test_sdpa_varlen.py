# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import itertools
import re
import unittest
from unittest import mock

import executorch.backends.cuda.triton.kernels.sdpa_varlen as sdpa_varlen_module

import torch
import torch.nn.functional as F
from executorch.backends.cuda.autotune import launch_params
from executorch.backends.cuda.autotune.launch_params import (
    autotune_launch_params,
    clear_launch_param_cache,
)
from executorch.backends.cuda.tests.triton_test_utils import (
    shared_memory_capped_at_99_kb,
)
from executorch.backends.cuda.triton.kernels.quant_kv import (
    KV_FORMAT_BF16,
    KV_FORMAT_Q4_GS32_ZPF16,
    q4_gs32_zpf16_kv_dequantize_reference,
    q4_gs32_zpf16_kv_quantize_reference,
)
from executorch.backends.cuda.triton.kernels.sdpa_varlen import (
    _DECODE_MAX_QUERY,
    sdpa_varlen,
)
from executorch.examples.models.muse_glimmer.model.dflash_model import (
    build_dflash_swa_mask,
)
from torch._inductor.utils import run_and_get_code
from triton.runtime.errors import OutOfResources


def _info(segments, columns, device):
    """``seq_info`` of the step: each segment widened with the storage's
    physical columns, which sets the K/V row pitch."""
    return torch.tensor(
        [(*segment, columns) for segment in segments],
        dtype=torch.int32,
        device=device,
    )


def _reference(
    q,
    k_store,
    v_store,
    segments,
    scale,
    causal,
    window,
    ring,
    context_window=False,
    rows_available=-1,
    symmetric=False,
):
    """Per-segment attention over logical positions, in float32."""
    _, hq, t_total, d = q.shape
    hkv = k_store.shape[2]
    out = torch.zeros_like(q, dtype=torch.float32)
    for q_start, q_len, col, kv_end in segments:
        if q_len == 0:
            continue
        positions = torch.arange(kv_end, device=q.device)
        rows = positions % ring if ring else positions
        keep = positions > kv_end - 1 - ring if ring else positions >= 0
        if rows_available >= 0:
            keep &= rows < rows_available
        k = k_store[rows, col].float()  # [kv, H, D]
        v = v_store[rows, col].float()
        k = k.repeat_interleave(hq // hkv, dim=1).transpose(0, 1)
        v = v.repeat_interleave(hq // hkv, dim=1).transpose(0, 1)
        qs = q[0, :, q_start : q_start + q_len].float()
        scores = qs @ k.transpose(1, 2) * scale  # [H, q, kv]
        query_pos = torch.arange(kv_end - q_len, kv_end, device=q.device)
        visible = keep[None, :].expand(q_len, -1).clone()
        if causal:
            visible &= positions[None, :] <= query_pos[:, None]
        if context_window:
            visible &= positions[None, :] >= kv_end - q_len - window
        elif window:
            visible &= positions[None, :] > query_pos[:, None] - window
            if symmetric:
                visible &= positions[None, :] < query_pos[:, None] + window
        scores = scores.masked_fill(~visible, float("-inf"))
        out[0, :, q_start : q_start + q_len] = torch.softmax(scores, -1) @ v
    return out


def _dflash_reference(q, k_store, v_store, segments, scale, window, ring):
    """Use the drafter's per-query mask over retained context and draft K/V."""
    out = torch.zeros_like(q, dtype=torch.float32)
    groups = q.shape[1] // k_store.shape[2]
    for start, block, col, end in segments:
        if block == 0:
            continue
        context = end - block
        slots = torch.arange(window, device=q.device)
        context_positions = slots + ((context - 1 - slots) // window) * window
        positions = torch.cat(
            (context_positions, torch.arange(context, end, device=q.device))
        ).clamp_min(0)
        rows = positions % ring if ring else positions
        keys = k_store[rows, col].float().repeat_interleave(groups, dim=1)
        values = v_store[rows, col].float().repeat_interleave(groups, dim=1)
        mask = build_dflash_swa_mask(context, block, window, window).to(q.device)
        out[:, :, start : start + block] = F.scaled_dot_product_attention(
            q[:, :, start : start + block].float(),
            keys.transpose(0, 1)[None],
            values.transpose(0, 1)[None],
            attn_mask=mask,
            scale=scale,
        )
    return out


def _dflash_inputs(
    contexts, block, window, ring, *, hq=8, hkv=2, d=64, visible_values=False
):
    rows = ring or max(contexts) + block
    q = torch.zeros(
        1, hq, len(contexts) * block, d, device="cuda", dtype=torch.bfloat16
    )
    q[..., 0] = 1
    k = torch.zeros(rows, 4, hkv, d, device="cuda", dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    segments = []
    for col, context in enumerate(contexts):
        oldest = max(0, context - window)
        row = oldest % ring if ring else oldest
        # Make dropping even the oldest retained context observable: ordinary
        # per-query windows omit this key from every draft block query.
        k[row, col, :, 0] = 100
        v[row, col] = 1
        if visible_values:
            values = (
                2 * (col + 1)
                + context / window
                + torch.arange(hkv, device=q.device)[:, None]
                + torch.arange(d, device=q.device)[None, :] / d
            )
            # The first key is visible only to query zero; the draft key stays
            # visible to every query. Keep the excluded boundary sentinel above.
            for position, contribution in (
                (context - window + 1, values + 8),
                (context + block - 1, values),
            ):
                row = position % ring if ring else position
                k[row, col, :, 0] = 96
                v[row, col] = contribution
        segments.append((col * block, block, col, context + block))
    padded = segments + [(0, 0, 0, 0)] * (4 - len(segments))
    info = _info(padded, k.shape[1], "cuda")
    return q, k, v, info, segments


# Past _DECODE_MAX_QUERY, so a static step takes the generic kernel.
_GENERIC_T = _DECODE_MAX_QUERY + 16


def _poisoned_storage(segments, rows, cols, ring, rows_available, head_dim=128):
    """BF16 [rows, cols, 2, head_dim] storage holding random keys where the
    step's segments read them and NaN everywhere else, as unwritten pages
    (not zeroed) may: right after each segment's last key."""
    store = torch.full(
        (rows, cols, 2, head_dim), float("nan"), device="cuda", dtype=torch.bfloat16
    )
    for _, q_len, col, kv_end in segments:
        if q_len == 0:
            continue
        positions = torch.arange(max(kv_end - ring, 0) if ring else 0, kv_end)
        written = positions % ring if ring else positions
        if rows_available >= 0:
            written = written[written < rows_available]
        store[written, col] = torch.randn_like(store[written, col])
    return store


_SHORT_DECODES = [(i, 1, i % 4, 40 + 13 * i) for i in range(20)]
# (segments, T, rows, columns, window, ring, causal, rows_available) of steps
# over poisoned storage: per-token decode with a long split row, a verify
# block, generic causal, split and non-causal steps, a windowed ring, and
# partially backed storage on both kernels.
_UNWRITTEN_ROW_STEPS = (
    (_SHORT_DECODES + [(20, 1, 1, 9001)], None, 9100, 4, 0, 0, True, -1),
    ([(0, 16, 0, 333), (16, 1, 1, 77)], None, 512, 2, 0, 0, True, -1),
    ([(0, 70, 0, 999), (70, 1, 1, 333), (71, 9, 2, 65)], 80, 1024, 3, 0, 0, True, -1),
    ([(0, 70, 1, 1100), (70, 1, 0, 40), (71, 5, 2, 5)], 76, 1152, 3, 0, 0, True, -1),
    ([(0, 70, 0, 501), (70, 10, 1, 90)], 80, 600, 2, 0, 0, False, -1),
    ([(0, 70, 0, 75), (70, 1, 1, 50)], 80, 96, 2, 64, 96, True, -1),
    ([(0, 70, 0, 300), (70, 1, 1, 200)], 80, 512, 2, 0, 0, True, 128),
    ([(0, 1, 0, 300), (1, 1, 1, 100)], None, 512, 2, 0, 0, True, 128),
)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class SdpaVarlenTest(unittest.TestCase):
    def _nonzero_dflash_reference(self, q, k, v, segments, scale, window, ring):
        want = _dflash_reference(q, k, v, segments, scale, window, ring)
        positions = _reference(
            q, k, v, segments, scale, False, window, ring, symmetric=True
        )
        torch.testing.assert_close(want, positions, atol=1e-5, rtol=1e-5)
        self.assertTrue(torch.isfinite(want).all())
        self.assertGreater(want.abs().min().item(), 0.5)
        groups = q.shape[1] // k.shape[2]
        for start, block, _, _ in segments:
            self.assertGreater(
                (want[:, :, start] - want[:, :, start + 1]).abs().min().item(), 1
            )
            first_group = want[:, 0, start : start + block]
            next_group = want[:, groups, start : start + block]
            self.assertGreater((first_group - next_group).abs().min().item(), 0.5)
        for previous, current in zip(segments, segments[1:]):
            self.assertGreater(
                (want[:, :, previous[0]] - want[:, :, current[0]]).abs().min().item(),
                0.5,
            )
        return want

    def _run(
        self,
        segments,
        *,
        hq=8,
        hkv=2,
        d=64,
        rows=512,
        cols=5,
        t=None,
        causal=True,
        window=0,
        ring=0,
        rows_available=-1,
        symmetric=False,
        seed=0,
    ):
        torch.manual_seed(seed)
        dev = "cuda"
        t = t or max(s + n for s, n, _, _ in segments)
        q = torch.randn(1, hq, t, d, device=dev, dtype=torch.bfloat16)
        k = torch.randn(rows, cols, hkv, d, device=dev, dtype=torch.bfloat16)
        v = torch.randn(rows, cols, hkv, d, device=dev, dtype=torch.bfloat16)
        info = _info(segments, k.shape[1], dev)
        scale = d**-0.5
        got = sdpa_varlen(
            q,
            k,
            v,
            info,
            scale,
            causal,
            window,
            ring,
            rows_available,
            symmetric_window=symmetric,
        )
        want = _reference(
            q,
            k,
            v,
            segments,
            scale,
            causal,
            window,
            ring,
            rows_available=rows_available,
            symmetric=symmetric,
        )
        torch.testing.assert_close(got.float(), want, atol=2e-2, rtol=2e-2)
        covered = torch.zeros(t, dtype=torch.bool)
        for s, n, _, _ in segments:
            covered[s : s + n] = True
        self.assertTrue((got[0, :, ~covered] == 0).all())

    def test_decode_rows_see_only_their_sequence(self):
        for kv in (1, 63, 64, 200, 511):
            self._run([(0, 1, 3, kv), (1, 1, 0, 37), (2, 1, 1, 512), (3, 1, 4, 5)])

    def test_long_context_decode_splits(self):
        # A batch-1 decode splits its live history over two waves of programs.
        for kv in (1, 700, 9000, 16384):
            self._run([(0, 1, 1, kv), (1, 0, 0, 0)], t=1, rows=16384, cols=2)
        self._run(
            [(0, 1, 1, 16000), (1, 0, 0, 0)],
            t=1,
            rows=600,
            cols=2,
            window=512,
            ring=600,
        )

    def test_long_decodes_in_wide_and_mixed_steps(self):
        # A long decode takes most of the step's splits, beside a prompt
        # (by segment) or beside many short decodes (per token).
        for window, ring in ((0, 0), (512, 600)):
            self._run(
                [(0, 70, 0, 70), (70, 1, 1, 16000), (71, 1, 2, 5)]
                + [(0, 0, 0, 0)] * 125,
                t=72,
                rows=ring or 16384,
                cols=3,
                window=window,
                ring=ring,
            )
        short = [(i, 1, i % 2, 50 + i) for i in range(63)]
        self._run(short + [(63, 1, 2, 16000)], t=64, rows=16384, cols=3)

    def test_rows_past_their_base_splits(self):
        # A row longer than its base splits take is split on the device by
        # its length: a long verify block beside short decodes (per token) and
        # a long decode beside a prompt in a short table (by segment), both
        # with several base splits; then, with one base split as on a GPU of
        # few SMs, two long rows of which only one splits.
        short = [(i, 1, i % 2, 40 + i) for i in range(60)]
        self._run(short + [(60, 4, 2, 9000)], rows=9000, cols=3)
        self._run(
            [(0, 70, 0, 70), (70, 1, 1, 30000), (71, 1, 2, 5)] + [(0, 0, 0, 0)] * 13,
            t=72,
            rows=30000,
            cols=3,
        )
        with mock.patch.object(sdpa_varlen_module, "_sm_count", return_value=4):
            self._run(
                short[:11] + [(11, 1, 2, 2100), (12, 1, 1, 9000)], rows=9000, cols=3
            )
            self._run(
                [(0, 70, 0, 70), (70, 1, 1, 9000), (71, 1, 2, 2100), (72, 1, 2, 5)],
                t=73,
                rows=9000,
                cols=3,
            )

    def test_row_offsets_past_int32(self):
        # Element offsets past 2^31: a 264-column store read at 32k rows,
        # against the same rows in a two-column copy.
        torch.manual_seed(13)
        big = torch.empty(32768, 264, 2, 128, device="cuda", dtype=torch.bfloat16)
        big[:, 262:] = torch.randn_like(big[:, 262:])
        small = big[:, 262:].contiguous()
        q = torch.randn(1, 4, 80, 128, device="cuda", dtype=torch.bfloat16)

        def attend(store, first_col):
            info = _info(
                [(0, 70, first_col, 32768), (70, 1, first_col + 1, 32000)],
                store.shape[1],
                "cuda",
            )
            return sdpa_varlen(q, store, store, info, 128**-0.5)

        torch.testing.assert_close(attend(big, 262), attend(small, 0), atol=0, rtol=0)

    def test_prefill_and_decode_mix(self):
        self._run([(0, 100, 2, 150), (100, 1, 0, 300), (101, 30, 4, 30)])

    def test_padding_segments_and_rows(self):
        for t in (16, _GENERIC_T):
            self._run([(0, 3, 1, 90), (0, 0, 0, 0), (3, 2, 2, 7)], t=t)

    def test_one_owner_split_across_segments(self):
        # The second segment's rows see the first's, written in the same step.
        for t in (None, _GENERIC_T):
            self._run([(0, 4, 2, 44), (4, 3, 1, 10), (7, 5, 2, 49)], t=t)

    def test_sliding_window(self):
        for window in (1, 16, 100):
            self._run([(0, 64, 0, 200), (64, 1, 3, 300)], window=window)

    def test_ring(self):
        ring = 96
        for kv_end, t in itertools.product((40, 96, 97, 300), (None, _GENERIC_T)):
            self._run(
                [(0, 8, 1, kv_end), (8, 1, 2, max(kv_end - 3, 1))],
                t=t,
                window=64,
                ring=ring,
                rows=ring,
            )

    def test_non_causal_draft_block(self):
        for t in (None, _GENERIC_T):
            self._run([(0, 16, 0, 80), (16, 16, 3, 16)], t=t, causal=False)

    def test_dflash_context_window_matches_original_mask(self):
        window = 2048
        for block, ring, visible_values in itertools.product(
            (2, 16), (0, 2175), (False, True)
        ):
            q, k, v, info, segments = _dflash_inputs(
                (3000, 7100), block, window, ring, visible_values=visible_values
            )
            got = sdpa_varlen(
                q, k, v, info, 0.125, False, window, ring, symmetric_window=True
            )
            if visible_values:
                want = self._nonzero_dflash_reference(
                    q, k, v, segments, 0.125, window, ring
                )
            else:
                want = _dflash_reference(q, k, v, segments, 0.125, window, ring)
                self.assertTrue((want == 0).all())
            torch.testing.assert_close(got.float(), want, atol=2e-2, rtol=2e-2)
            ordinary = sdpa_varlen(q, k, v, info, 0.125, False, window, ring)
            ordinary_want = _reference(q, k, v, segments, 0.125, False, window, ring)
            torch.testing.assert_close(
                ordinary.float(), ordinary_want, atol=2e-2, rtol=2e-2
            )
            shared = sdpa_varlen(
                q, k, v, info, 0.125, False, window, ring, context_window=True
            )
            self.assertGreater((shared.float() - got.float()).abs().max().item(), 0.9)

    def test_dflash_context_window_muse_head_geometry(self):
        window = 2048
        for block in (2, 16):
            ring = window + block
            q, k, v, info, segments = _dflash_inputs(
                (3000, 7100),
                block,
                window,
                ring,
                hq=32,
                hkv=8,
                d=128,
                visible_values=True,
            )
            scale = 128**-0.5
            got = sdpa_varlen(
                q, k, v, info, scale, False, window, ring, symmetric_window=True
            )
            want = self._nonzero_dflash_reference(
                q, k, v, segments, scale, window, ring
            )
            torch.testing.assert_close(got.float(), want, atol=2e-2, rtol=2e-2)

    def test_dflash_context_window_graph_replay(self):
        window, ring, block = 2048, 2175, 16
        q, k, v, info, _ = _dflash_inputs(
            (4096, 6000), block, window, ring, visible_values=True
        )
        sdpa_varlen(q, k, v, info, 0.125, False, window, ring, symmetric_window=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = sdpa_varlen(
                q, k, v, info, 0.125, False, window, ring, symmetric_window=True
            )
        previous_want = None
        for contexts in ((4096, 6000), (8192, 2500)):
            _, new_k, new_v, new_info, segments = _dflash_inputs(
                contexts, block, window, ring, visible_values=True
            )
            k.copy_(new_k)
            v.copy_(new_v)
            info.copy_(new_info)
            graph.replay()
            want = self._nonzero_dflash_reference(
                q, k, v, segments, 0.125, window, ring
            )
            if previous_want is not None:
                self.assertGreater((want - previous_want).abs().min().item(), 0.5)
            torch.testing.assert_close(out.float(), want, atol=2e-2, rtol=2e-2)
            previous_want = want.clone()

    def test_dynamic_dflash_context_window(self):
        window, ring, block = 2048, 2175, 16
        compiled = torch.compile(
            lambda q, k, v, info: sdpa_varlen(
                q, k, v, info, 0.125, False, window, ring, symmetric_window=True
            ),
            fullgraph=True,
            dynamic=True,
        )
        torch._dynamo.reset()
        frames = torch._dynamo.utils.counters["stats"]
        before = frames["unique_graphs"]
        for owners in (2, 3, 4):
            q, k, v, info, segments = _dflash_inputs(
                (3000, 5000, 7000, 9000)[:owners],
                block,
                window,
                ring,
                visible_values=True,
            )
            got = compiled(q, k, v, info)
            want = self._nonzero_dflash_reference(
                q, k, v, segments, 0.125, window, ring
            )
            torch.testing.assert_close(got.float(), want, atol=2e-2, rtol=2e-2)
        self.assertEqual(frames["unique_graphs"] - before, 1)

    def test_dflash_symmetric_windows_match_position_and_model_oracles(self):
        for window, block in itertools.product((1, 3, 8), (1, 2, 4, 16)):
            for ring in (0, window + block - 1, 512):
                with self.subTest(window=window, block=block, ring=ring):
                    q, k, v, info, segments = _dflash_inputs(
                        (0, window - 1, window + 1, 3 * window), block, window, ring
                    )
                    k.zero_()
                    slots = torch.arange(k.shape[0], device=q.device)
                    for _, _, col, end in segments:
                        positions = (
                            slots + ring * ((end - 1 - slots) // ring)
                            if ring
                            else slots
                        )
                        v[:, col] = positions[:, None, None] / 16
                    got = sdpa_varlen(
                        q, k, v, info, 0.125, False, window, ring, symmetric_window=True
                    )
                    want = _reference(
                        q, k, v, segments, 0.125, False, window, ring, symmetric=True
                    )
                    model = _dflash_reference(q, k, v, segments, 0.125, window, ring)
                    torch.testing.assert_close(model, want, atol=1e-6, rtol=1e-6)
                    torch.testing.assert_close(got.float(), want, atol=2e-2, rtol=2e-2)

    def test_dflash_strict_right_boundary(self):
        window, block, context = 3, 8, 20
        for ring in (0, window + block - 1):
            q, k, v, info, segments = _dflash_inputs((context,), block, window, ring)
            k.zero_()
            v.zero_()
            row = (context + window) % ring if ring else context + window
            k[row, 0, :, 0] = 100
            v[row, 0] = 1
            got = sdpa_varlen(
                q, k, v, info, 0.125, False, window, ring, symmetric_window=True
            )
            want = _dflash_reference(q, k, v, segments, 0.125, window, ring)
            torch.testing.assert_close(got.float(), want, atol=2e-2, rtol=2e-2)
            self.assertTrue((got[:, :, 0] == 0).all())
            self.assertTrue((got[:, :, 1:6] > 0.9).all())
            self.assertTrue((got[:, :, 6:] == 0).all())
            ordinary = sdpa_varlen(q, k, v, info, 0.125, False, window, ring)
            self.assertTrue((ordinary[:, :, 0] > 0.9).all())

    def test_dflash_zero_window_remains_full_attention(self):
        self._run([(0, 2, 0, 80)], causal=False)
        q, k, v, info, segments = _dflash_inputs((20,), 2, 8, 0)
        got = sdpa_varlen(q, k, v, info, 0.125, False, symmetric_window=True)
        want = _reference(q, k, v, segments, 0.125, False, 0, 0)
        torch.testing.assert_close(got.float(), want, atol=2e-2, rtol=2e-2)

    def test_dflash_graph_replay_reads_new_query_lengths(self):
        window, ring = 3, 512
        q, k, v, info, _ = _dflash_inputs((20,), 16, window, ring)
        k.zero_()
        v[:, 0] = torch.arange(ring, device=q.device)[:, None, None] / 32
        sdpa_varlen(q, k, v, info, 0.125, False, window, ring, symmetric_window=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = sdpa_varlen(
                q, k, v, info, 0.125, False, window, ring, symmetric_window=True
            )
        for length, end in ((1, 1), (2, 513), (8, 1030), (16, 900)):
            segments = [(0, length, 0, end)]
            info.copy_(_info(segments + [(0, 0, 0, 0)] * 3, k.shape[1], q.device))
            graph.replay()
            want = _reference(
                q, k, v, segments, 0.125, False, window, ring, symmetric=True
            )
            model = _dflash_reference(q, k, v, segments, 0.125, window, ring)
            torch.testing.assert_close(model, want, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(out.float(), want, atol=2e-2, rtol=2e-2)
            self.assertTrue((out[:, :, length:] == 0).all())

    def test_head_layouts(self):
        for hq, hkv, d, t in itertools.product(
            (4, 16), (1, 4), (64, 128), (None, _GENERIC_T)
        ):
            self._run([(0, 2, 0, 130), (2, 9, 1, 9)], hq=hq, hkv=hkv, d=d, t=t)

    def test_head_dim_256_generic_fits_device(self):
        # Exercise the default generic tile on both backends. The 99 KiB
        # emulation and oversized-tile check apply to NVIDIA's SM86/SM89.
        segments = [(0, 2, 0, 130), (2, 9, 1, 9), (11, 1, 2, 300)]
        if torch.version.hip is not None:
            self._run(segments, d=256, t=_GENERIC_T)
            return
        with shared_memory_capped_at_99_kb():
            self._run(segments, d=256, t=_GENERIC_T)
            with _pinned_tiles(((64, 64, 4, 2), (64, 4, 2))), self.assertRaises(
                OutOfResources
            ):
                self._run(segments, d=256, t=_GENERIC_T)

    def test_head_dim_256_decode_fits_device(self):
        segments = [(0, 1, 1, 300), (1, 1, 0, 400)]
        if torch.version.hip is not None:
            self._run(segments, d=256)
        else:
            with shared_memory_capped_at_99_kb():
                self._run(segments, d=256)

    def test_graph_replay_reads_new_lengths(self):
        torch.manual_seed(1)
        dev = "cuda"
        q = torch.randn(1, 8, 4, 64, device=dev, dtype=torch.bfloat16)
        k = torch.randn(256, 3, 2, 64, device=dev, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        info = _info([[0, 1, 0, 10], [1, 1, 1, 20], [2, 2, 2, 30]], k.shape[1], dev)
        sdpa_varlen(q, k, v, info, 0.125)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = sdpa_varlen(q, k, v, info, 0.125)
        for segments in (
            [[0, 1, 0, 200], [1, 1, 1, 3], [2, 2, 2, 256]],
            [[0, 4, 1, 100], [0, 0, 0, 0], [0, 0, 0, 0]],
        ):
            info.copy_(_info(segments, k.shape[1], dev))
            graph.replay()
            want = _reference(q, k, v, segments, 0.125, True, 0, 0)
            torch.testing.assert_close(out.float(), want, atol=2e-2, rtol=2e-2)

    def test_small_t_split_path(self):
        production = [(0, 1, 0, 600), (1, 1, 1, 900), (2, 1, 2, 2500), (3, 1, 3, 4096)]
        for window in (0, 2048):
            self._run(
                production,
                hq=32,
                hkv=2,
                d=128,
                rows=4096,
                cols=4,
                t=4,
                window=window,
            )
        self._run(
            [(0, 3, 1, 130), (3, 1, 0, 4096), (0, 0, 2, 0)],
            hq=32,
            hkv=2,
            d=128,
            rows=4096,
            t=4,
            causal=False,
        )
        self._run(
            [(0, 1, 1, 600), (2, 2, 0, 4096), (0, 0, 2, 0)],
            hq=32,
            hkv=2,
            d=128,
            rows=4096,
            t=4,
        )

    def test_batched_decode_of_64_sequences(self):
        # A batch-64 decode step against the 128-row seq_info of max_kv_seqs 64,
        # its sequences out of column order and the table's tail unused.
        torch.manual_seed(7)
        segments = [
            (i, 1, (i * 37) % 64, int(n))
            for i, n in enumerate(torch.randint(1, 700, (64,)))
        ]
        segments += [(0, 0, 0, 0)] * 64
        for window, ring in ((0, 0), (256, 704)):
            self._run(
                segments,
                hq=32,
                hkv=2,
                d=128,
                rows=704,
                cols=65,
                window=window,
                ring=ring,
            )

    def test_batched_steps_of_512_sequences(self):
        # Static steps of max_kv_seqs 512 (a 1024-row seq_info): 512 decodes,
        # and 300 decodes beside a 200-row prompt chunk, padded to 512 rows.
        torch.manual_seed(11)
        decodes = [
            (i, 1, (i * 37) % 512, int(n))
            for i, n in enumerate(torch.randint(1, 700, (512,)))
        ]
        free = min(set(range(512)) - {col for _, _, col, _ in decodes[:300]})
        mixed = decodes[:300] + [(300, 200, free, 650)]
        for segments in (decodes, mixed):
            segments = segments + [(0, 0, 0, 0)] * (1024 - len(segments))
            for window, ring in ((0, 0), (256, 704)):
                self._run(
                    segments,
                    hq=32,
                    hkv=2,
                    d=128,
                    rows=704,
                    cols=513,
                    t=512,
                    window=window,
                    ring=ring,
                )

    def test_decode_and_generic_paths_agree(self):
        # Static steps of up to 64 tokens take the per-token kernel; padding the
        # same step past 64 rows sends it through the generic kernel instead.
        torch.manual_seed(8)
        cases = (
            ([(0, 3, 1, 90), (3, 1, 0, 700), (4, 16, 2, 400)], True, 0, 0, False),
            ([(4, 2, 2, 260), (0, 4, 0, 33), (6, 1, 3, 1)], True, 100, 0, False),
            ([(0, 5, 1, 1000), (5, 2, 3, 70), (7, 9, 0, 610)], True, 64, 96, False),
            ([(0, 16, 0, 80), (16, 16, 3, 16)], False, 0, 0, False),
            ([(0, 16, 0, 700), (16, 16, 2, 300)], False, 128, 144, True),
        )
        k = torch.randn(1024, 4, 2, 128, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        for segments, causal, window, ring, context_window in cases:
            t = max(s + n for s, n, _, _ in segments)
            q = torch.randn(1, 32, 80, 128, device="cuda", dtype=torch.bfloat16)
            info = _info(segments + [(0, 0, 0, 0)] * 3, k.shape[1], "cuda")
            args = (k, v, info, 128**-0.5, causal, window, ring)
            small = sdpa_varlen(q[:, :, :t], *args, context_window=context_window)
            wide = sdpa_varlen(q, *args, context_window=context_window)
            torch.testing.assert_close(small, wide[:, :, :t], atol=1e-2, rtol=1e-2)
            self.assertTrue((wide[:, :, t:] == 0).all())
            want = _reference(
                q, k, v, segments, 128**-0.5, causal, window, ring, context_window
            )
            torch.testing.assert_close(wide.float(), want, atol=2e-2, rtol=2e-2)

    def test_generic_uses_reduced_runtime_pitch_across_kv_tiles(self):
        torch.manual_seed(127)
        rows, declared_columns, physical_columns = 128, 9, 3
        hq, hkv, d = 8, 2, 64
        q = torch.randn(1, hq, _GENERIC_T, d, device="cuda", dtype=torch.bfloat16)
        # A multi-row segment longer than the decode bound goes through the
        # generic kernel, with history that extends past the first 64 KV rows.
        prompt_len = _DECODE_MAX_QUERY + 1
        segments = [(0, prompt_len, 1, 113), (prompt_len, 7, 0, 89)]
        info = _info(segments, physical_columns, q.device)
        declared = [
            torch.full(
                (rows, declared_columns, hkv, d),
                float("nan"),
                device=q.device,
                dtype=q.dtype,
            )
            for _ in range(2)
        ]
        # Keep the exported shape and strides, but pack the live rows at the
        # smaller physical pitch. Using declared strides reads wrong columns
        # and eventually reads NaNs in the unbacked-at-runtime tail.
        live = [
            x.view(-1, hkv, d)[: rows * physical_columns].view(
                rows, physical_columns, hkv, d
            )
            for x in declared
        ]
        for x in live:
            x.normal_()
        scale = d**-0.5
        actual = sdpa_varlen(q, *declared, info, scale)
        expected = _reference(q, *live, segments, scale, True, 0, 0)
        torch.testing.assert_close(actual.float(), expected, atol=2e-2, rtol=2e-2)

    def test_generic_split_and_unsplit_steps(self):
        # A step of few query tiles splits them along the keys; one of more
        # tiles than two waves of any GPU's SMs fill does not.
        torch.manual_seed(10)
        for segments, rows in (
            ([(0, 70, 1, 1100), (70, 1, 0, 40), (71, 5, 2, 5)], 1152),
            ([(0, 1000, 1, 1100), (1000, 24, 0, 30)], 1152),
        ):
            for causal, window, ring in (
                (True, 0, 0),
                (True, 256, 1024),
                (False, 256, 1024),
            ):
                self._run(
                    segments,
                    hq=32,
                    hkv=2,
                    d=128,
                    rows=rows,
                    cols=3,
                    causal=causal,
                    window=window,
                    ring=ring,
                    symmetric=not causal,
                )

    def test_generic_long_spans(self):
        # Long spans sweep mostly unmasked interior key tiles between the
        # masked ones at a window's start and at the causal diagonal.
        for causal, window, ring, symmetric in (
            (True, 0, 0, False),
            (True, 700, 1024, False),
            (False, 700, 1024, False),
            (False, 700, 1024, True),
            (False, 0, 0, False),
        ):
            self._run(
                [(0, 90, 1, 3000), (90, 40, 0, 1500), (0, 0, 0, 0)],
                hq=32,
                hkv=2,
                d=128,
                rows=ring or 3072,
                cols=3,
                causal=causal,
                window=window,
                ring=ring,
                symmetric=symmetric,
            )

    def test_generic_tiles_of_many_segments(self):
        # Wide steps pack tiles from many segments of uneven length.
        torch.manual_seed(9)
        lengths = (1, 5, 17, 100, 3, 1, 64, 30, 1, 2)
        segments, start = [], 0
        for col, n in enumerate(lengths):
            segments.append((start, n, col, n + 37 * col))
            start += n
        segments = segments[::-1] + [(0, 0, 0, 0)] * 22
        for window, ring in ((0, 0), (48, 448)):
            self._run(
                segments,
                hq=32,
                hkv=2,
                d=128,
                rows=448,
                cols=11,
                t=start + 6,
                window=window,
                ring=ring,
            )

    def test_small_t_ring_and_uncovered_rows(self):
        self._run(
            [(0, 1, 1, 300), (0, 0, 0, 0), (2, 2, 2, 97)],
            hq=32,
            hkv=2,
            d=128,
            rows=96,
            t=4,
            window=64,
            ring=96,
        )

    def test_overprovisioned_store_graph_replay(self):
        torch.manual_seed(2)
        dev = "cuda"
        q = torch.randn(1, 8, 4, 64, device=dev, dtype=torch.bfloat16)
        k = torch.randn(8192, 4, 2, 64, device=dev, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        info = _info(
            [[0, 1, 0, 100], [1, 1, 1, 600], [2, 1, 2, 900], [3, 1, 3, 1000]],
            k.shape[1],
            dev,
        )
        sdpa_varlen(q, k, v, info, 0.125)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = sdpa_varlen(q, k, v, info, 0.125)
        scenarios = (
            [[0, 1, 0, 100], [1, 1, 1, 600], [2, 1, 2, 900], [3, 1, 3, 1000]],
            [[0, 1, 3, 4096], [1, 1, 2, 17], [2, 1, 1, 8000], [3, 1, 0, 700]],
        )
        for segments in scenarios:
            info.copy_(_info(segments, k.shape[1], dev))
            graph.replay()
            want = _reference(q, k, v, segments, 0.125, True, 0, 0)
            torch.testing.assert_close(out.float(), want, atol=2e-2, rtol=2e-2)

    def test_rows_available(self):
        torch.manual_seed(3)
        dev = "cuda"
        hq, hkv, d, available = 8, 2, 64, 128
        q = torch.randn(1, hq, 1, d, device=dev, dtype=torch.bfloat16)
        k = torch.randn(512, 3, hkv, d, device=dev, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        info = _info([[0, 1, 2, 300]], k.shape[1], dev)
        got = sdpa_varlen(q, k, v, info, d**-0.5, rows_available=available)

        keys = k[:available, 2].float().repeat_interleave(hq // hkv, dim=1)
        values = v[:available, 2].float().repeat_interleave(hq // hkv, dim=1)
        keys = keys.transpose(0, 1)
        values = values.transpose(0, 1)
        scores = q[0, :, 0].float()[:, None, :] @ keys.transpose(1, 2)
        want = torch.softmax(scores * (d**-0.5), -1) @ values
        torch.testing.assert_close(
            got[0, :, 0].float(), want[:, 0], atol=2e-2, rtol=2e-2
        )

    def test_unwritten_rows_stay_out_of_the_output(self):
        # V is masked per key, so no zero probability meets a NaN row.
        torch.manual_seed(14)
        for (
            segments,
            t,
            rows,
            cols,
            window,
            ring,
            causal,
            available,
        ) in _UNWRITTEN_ROW_STEPS:
            t = t or max(s + n for s, n, _, _ in segments)
            q = torch.randn(1, 32, t, 128, device="cuda", dtype=torch.bfloat16)
            k, v = (
                _poisoned_storage(segments, rows, cols, ring, available)
                for _ in range(2)
            )
            info = _info(segments, cols, "cuda")
            step = (info, 128**-0.5, causal, window, ring, available)
            got = sdpa_varlen(q, k, v, *step)
            want = _reference(
                q,
                k.nan_to_num(),
                v.nan_to_num(),
                segments,
                128**-0.5,
                causal,
                window,
                ring,
                rows_available=available,
            )
            torch.testing.assert_close(got.float(), want, atol=2e-2, rtol=2e-2)

    def test_rows_available_generic(self):
        for segments, window, ring, available in (
            ([(0, 70, 0, 300), (70, 1, 1, 200)], 0, 0, 128),
            ([(0, 20, 1, 300), (20, 1, 2, 250)], 64, 96, 64),
        ):
            self._run(
                segments,
                rows=ring or 512,
                t=_GENERIC_T,
                window=window,
                ring=ring,
                rows_available=available,
            )

    def test_graph_replay_of_wide_static_step(self):
        # Steps wider than _DECODE_MAX_QUERY plan their tiles and key splits
        # on the device, so each replay plans them from the new seq_info.
        torch.manual_seed(12)
        dev = "cuda"
        q = torch.randn(1, 8, _GENERIC_T, 64, device=dev, dtype=torch.bfloat16)
        k = torch.randn(2048, 4, 2, 64, device=dev, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        split = [[0, 70, 1, 1100], [70, 1, 0, 40], [71, 5, 2, 5], [0, 0, 0, 0]]
        unsplit = [[0, 80, 2, 100], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        decodes = [[0, 1, 0, 900], [1, 1, 1, 30], [2, 1, 3, 2000], [0, 0, 0, 0]]
        info = _info(split, k.shape[1], dev)
        sdpa_varlen(q, k, v, info, 0.125)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = sdpa_varlen(q, k, v, info, 0.125)
        for segments in (unsplit, decodes, split):
            info.copy_(_info(segments, k.shape[1], dev))
            graph.replay()
            want = _reference(q, k, v, segments, 0.125, True, 0, 0)
            torch.testing.assert_close(out.float(), want, atol=2e-2, rtol=2e-2)

    def test_runtime_pitch_narrower_than_declared(self):
        # The program is compiled for the declared columns, but the storage
        # the runtime holds is narrower: seq_info's physical columns, not
        # key.stride(0), set the row pitch, so the step reads the rows compact
        # storage of that pitch holds.
        torch.manual_seed(16)
        hq, hkv, d, rows, pitch, cols = 32, 2, 128, 512, 3, 11
        store = torch.randn(rows, cols, hkv, d, device="cuda", dtype=torch.bfloat16)
        compact = store.view(-1)[: rows * pitch * hkv * d].view(rows, pitch, hkv, d)
        segments = [(0, 1, 2, 300), (1, 1, 0, 77), (2, 6, 1, 500)]
        info = _info(segments, pitch, "cuda")
        # The decode kernel alone, then the generic kernel beside it.
        for t in (8, _GENERIC_T):
            with self.subTest(t=t):
                q = torch.randn(1, hq, t, d, device="cuda", dtype=torch.bfloat16)
                got = sdpa_varlen(q, store, store, info, d**-0.5)
                want = sdpa_varlen(q, compact, compact, info, d**-0.5)
                self.assertTrue(torch.equal(got, want))
                torch.testing.assert_close(
                    got.float(),
                    _reference(q, compact, compact, segments, d**-0.5, True, 0, 0),
                    atol=2e-2,
                    rtol=2e-2,
                )

    def test_empty_step_or_segment_table(self):
        dev = "cuda"
        k = torch.randn(64, 2, 2, 64, device=dev, dtype=torch.bfloat16)
        info = _info([[0, 1, 0, 10]], k.shape[1], dev)
        for t, table in ((0, info), (4, info[:0])):
            q = torch.randn(1, 8, t, 64, device=dev, dtype=torch.bfloat16)
            got = sdpa_varlen(q, k, k, table, 0.125)
            self.assertEqual(got.shape, q.shape)
            self.assertTrue((got == 0).all())

    def test_torch_compile(self):
        torch.manual_seed(4)
        dev = "cuda"
        q = torch.randn(1, 8, 4, 64, device=dev, dtype=torch.bfloat16)
        k = torch.randn(512, 2, 2, 64, device=dev, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        segments = [(0, 1, 0, 300), (1, 3, 1, 500)]
        info = _info(segments, k.shape[1], dev)

        def fn(q, k, v, info):
            return sdpa_varlen(q, k, v, info, 0.125, True, 256, 0)

        got = torch.compile(fn, fullgraph=True)(q, k, v, info)
        want = _reference(q, k, v, segments, 0.125, True, 256, 0)
        torch.testing.assert_close(got.float(), want, atol=2e-2, rtol=2e-2)

    def test_torch_compile_generic(self):
        torch.manual_seed(5)
        dev = "cuda"
        q = torch.randn(1, 8, _GENERIC_T, 64, device=dev, dtype=torch.bfloat16)
        k = torch.randn(512, 2, 2, 64, device=dev, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        segments = [(0, 72, 0, 500), (0, 0, 1, 0)]
        info = _info(segments, k.shape[1], dev)

        def fn(q, k, v, info):
            return sdpa_varlen(q, k, v, info, 0.125, True, 256, 0)

        got = torch.compile(fn, fullgraph=True)(q, k, v, info)
        want = _reference(q, k, v, segments, 0.125, True, 256, 0)
        torch.testing.assert_close(got.float(), want, atol=2e-2, rtol=2e-2)

    def test_dynamic_step_writes_query_and_output_once(self):
        # Inductor copies an unmaterialized input per launch, and zero-fills a
        # copy of out for each launch it believes writes it.
        torch.manual_seed(7)
        dev = "cuda"
        k = torch.randn(512, 3, 2, 64, device=dev, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        q = torch.randn(1, 8, 48, 64, device=dev, dtype=torch.bfloat16)
        segments = [(0, 32, 0, 300), (32, 1, 1, 400), (33, 15, 2, 15)]
        info = _info(segments, k.shape[1], dev)

        def fn(q, k, v, info):
            return sdpa_varlen(q * 2, k, v, info, 0.125, True)

        torch._dynamo.mark_dynamic(q, 2)
        got, codes = run_and_get_code(torch.compile(fn, fullgraph=True), q, k, v, info)
        want = _reference(q * 2, k, v, segments, 0.125, True, 0, 0)
        torch.testing.assert_close(got.float(), want, atol=4e-2, rtol=2e-2)
        step_buffers = re.findall(r"empty_strided_cuda\(\(1, 8, s\w+, 64\)", codes[0])
        self.assertEqual(len(step_buffers), 2)

    def test_dynamic_query_length_is_not_specialized(self):
        torch.manual_seed(6)
        dev = "cuda"
        k = torch.randn(512, 3, 2, 64, device=dev, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        compiled = torch.compile(
            lambda q, k, v, info: sdpa_varlen(q, k, v, info, 0.125, False),
            fullgraph=True,
            dynamic=True,
        )
        torch._dynamo.reset()
        frames = torch._dynamo.utils.counters["stats"]
        before = frames["unique_graphs"]
        for owners in (2, 3, 4):
            t = owners * 16
            q = torch.randn(1, 8, t, 64, device=dev, dtype=torch.bfloat16)
            segments = [(16 * i, 16, i % 3, 40 + 16 * i) for i in range(owners)]
            # The segment table is fixed-size in a lowered step; pad it.
            padded = segments + [(0, 0, 0, 0)] * (4 - owners)
            info = _info(padded, k.shape[1], dev)
            got = compiled(q, k, v, info)
            want = _reference(q, k, v, segments, 0.125, False, 0, 0)
            torch.testing.assert_close(got.float(), want, atol=2e-2, rtol=2e-2)
        self.assertEqual(frames["unique_graphs"] - before, 1)

    def test_rejects_unsupported_layouts(self):
        dev = "cuda"
        q = torch.randn(1, 8, 1, 64, device=dev, dtype=torch.bfloat16)
        k = torch.randn(128, 2, 2, 64, device=dev, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        info = torch.zeros((1, 10), device=dev, dtype=torch.int32)[:, ::2]
        with self.assertRaisesRegex(ValueError, "seq_info must be contiguous"):
            sdpa_varlen(q, k, v, info, 0.125)

        narrow = torch.zeros((1, 4), device=dev, dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, r"Int32\[S, 5\]"):
            sdpa_varlen(q, k, v, narrow, 0.125)

        # The row pitch is the physical columns times the column stride, so a
        # storage whose columns or heads are not packed has no such pitch.
        padded = torch.randn(128, 2, 3, 64, device=dev, dtype=torch.bfloat16)[:, :, :2]
        with self.assertRaisesRegex(ValueError, "contiguous column and head lanes"):
            sdpa_varlen(q, padded, padded, _info([[0, 1, 0, 100]], 2, dev), 0.125)

        q = torch.randn(1, 8, 1, 96, device=dev, dtype=torch.bfloat16)
        k = torch.randn(128, 2, 2, 96, device=dev, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        info = _info([[0, 1, 0, 100]], k.shape[1], dev)
        with self.assertRaisesRegex(ValueError, "head dimension must be a power"):
            sdpa_varlen(q, k, v, info, 96**-0.5)

        q = torch.randn(1, 8, 1, 64, device=dev, dtype=torch.bfloat16)
        k = torch.randn(128, 2, 2, 64, device=dev, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        with self.assertRaisesRegex(ValueError, "context_window requires non-causal"):
            sdpa_varlen(q, k, v, info, 0.125, context_window=True)
        with self.assertRaisesRegex(ValueError, "symmetric_window requires"):
            sdpa_varlen(q, k, v, info, 0.125, symmetric_window=True)
        with self.assertRaisesRegex(ValueError, "symmetric_window requires"):
            sdpa_varlen(
                q,
                k,
                v,
                info,
                0.125,
                False,
                context_window=True,
                symmetric_window=True,
            )


def _q4_gs32_zpf16_tiles(head_dim):
    """q4_gs32_zpf16's candidate (generic, decode) tiles at its first decode tile;
    it runs the first outside AOTI compile."""
    decode = sdpa_varlen_module._decode_tiles(KV_FORMAT_Q4_GS32_ZPF16, head_dim)[0]
    return [
        (generic, decode)
        for generic in sdpa_varlen_module._generic_tiles(
            KV_FORMAT_Q4_GS32_ZPF16, head_dim
        )
    ]


def _pinned_tiles(tiles):
    """Every format takes these (generic, decode) tiles."""
    generic, decode = tiles
    return mock.patch.multiple(
        sdpa_varlen_module,
        _generic_tiles=mock.Mock(return_value=(generic,)),
        _decode_tiles=mock.Mock(return_value=(decode,)),
    )


def _bf16_like_q4_gs32_zpf16(q, held, step, segments, rows, tiles=None):
    """sdpa_varlen over BF16 storage ``held`` as it runs q4_gs32_zpf16 storage of it
    outside AOTI compile: at q4_gs32_zpf16's tiles (or ``tiles``), but the scratch's
    BF16 tiles for the segment q4_gs32_zpf16 runs over its BF16 scratch (the first
    with the most rows, if several and its keys fit in the scratch)."""
    _, scale, causal, window, ring, rows_available = step
    d = q.shape[-1]
    generic, decode = tiles or _q4_gs32_zpf16_tiles(d)[0]
    with _pinned_tiles((generic, decode)):
        want = sdpa_varlen(q, *held, *step)
    longest = max(n for _, n, _, _ in segments)
    q_start, q_len, _, kv_end = next(s for s in segments if s[1] == longest)
    available = rows if rows_available < 0 else min(rows, rows_available)
    scratch_rows = sdpa_varlen_module._SCRATCH_BYTES // (4 * held[0].shape[2] * d)
    if window or ring or q_len < 2 or min(kv_end, available) > scratch_rows:
        return want
    if not tiles:
        generic = sdpa_varlen_module._generic_tiles(KV_FORMAT_BF16, d, True)[0]
    with _pinned_tiles((generic, decode)):
        rows_of = slice(q_start, q_start + q_len)
        want[:, :, rows_of] = sdpa_varlen(q, *held, *step)[:, :, rows_of]
    return want


class SdpaVarlenTileRoutingTest(unittest.TestCase):
    def test_q4_generic_tiles(self):
        generic_tiles = sdpa_varlen_module._generic_tiles
        wide, narrow = (256, 32, 8, 1), (64, 64, 4, 2)
        d256 = (64, 32, 4, 2)
        for hip, q4 in ((None, (wide, narrow)), ("7.2", (narrow,))):
            with self.subTest(hip=hip), mock.patch.object(torch.version, "hip", hip):
                for d in (32, 64, 128):
                    self.assertEqual(generic_tiles(KV_FORMAT_Q4_GS32_ZPF16, d), q4)
                self.assertEqual(generic_tiles(KV_FORMAT_Q4_GS32_ZPF16, 256), (d256,))
                self.assertEqual(generic_tiles(KV_FORMAT_BF16, 128), (narrow,))
                self.assertEqual(
                    generic_tiles(KV_FORMAT_BF16, 128, True), (narrow, d256)
                )

    def test_decode_tiles(self):
        decode_tiles = sdpa_varlen_module._decode_tiles
        for hip in (None, "7.2"):
            with self.subTest(hip=hip), mock.patch.object(torch.version, "hip", hip):
                self.assertEqual(decode_tiles(KV_FORMAT_BF16, 128), ((64, 4, 2),))
                self.assertEqual(decode_tiles(KV_FORMAT_BF16, 256), ((64, 4, 2),))
                self.assertEqual(
                    decode_tiles(KV_FORMAT_Q4_GS32_ZPF16, 128),
                    ((32, 4, 3), (64, 4, 3)),
                )
                self.assertEqual(
                    decode_tiles(KV_FORMAT_Q4_GS32_ZPF16, 256), ((32, 4, 3),)
                )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class Q4Gs32Zpf16SdpaVarlenTest(unittest.TestCase):
    """q4_gs32_zpf16 storage decodes each tile to the BF16 values its rows hold and
    then runs the BF16 path's math, so its output is the BF16 path's over
    those values, bit for bit, at the same tiles and plan (but for a static
    step's verify segments, which the group kernel takes)."""

    def _check(
        self,
        segments,
        *,
        rows,
        cols,
        t=None,
        hq=32,
        hkv=2,
        d=128,
        causal=True,
        window=0,
        ring=0,
        rows_available=-1,
        tiles=None,
        seed=0,
        reference=True,
    ):
        torch.manual_seed(seed)
        t = t or max(s + n for s, n, _, _ in segments)
        q = torch.randn(1, hq, t, d, device="cuda", dtype=torch.bfloat16)
        packed = [
            q4_gs32_zpf16_kv_quantize_reference(
                torch.randn(rows, cols, hkv, d, device="cuda", dtype=torch.bfloat16)
            )
            for _ in range(2)
        ]
        held = [q4_gs32_zpf16_kv_dequantize_reference(p) for p in packed]
        info = _info(segments, cols, "cuda")
        step = (info, d**-0.5, causal, window, ring, rows_available)
        with _pinned_tiles(tiles) if tiles else contextlib.nullcontext():
            got = sdpa_varlen(q, *packed, *step, kv_format=KV_FORMAT_Q4_GS32_ZPF16)
        want = _bf16_like_q4_gs32_zpf16(q, held, step, segments, rows, tiles)
        self.assertTrue(torch.equal(got, want), (segments[:4], d, window, ring))
        if reference:
            reference = _reference(
                q,
                *held,
                segments,
                d**-0.5,
                causal,
                window,
                ring,
                rows_available=rows_available,
            )
            torch.testing.assert_close(got.float(), reference, atol=2e-2, rtol=2e-2)

    def test_prompt_chunks_read_the_scratch(self):
        # A one-sequence step (its second segment unused, as a solo export
        # plans it): a prompt chunk at the start and deep into its context,
        # short chunks padded past the decode kernel. The generic kernel reads
        # the chunk's keys from the step's BF16 scratch.
        for chunk, context in itertools.product(
            (17, 100, 512, 2048, 4096), (0, 2048, 32768)
        ):
            end = context + chunk
            self._check(
                [(0, chunk, 0, end), (0, 0, 0, 0)],
                rows=end,
                cols=2,
                t=max(chunk, _GENERIC_T),
                reference=chunk * end <= 1 << 22,
            )

    def test_scratch_segment_beside_others(self):
        # The scratch holds the longest prompt segment (the first of equal
        # ones); other prompt segments decode their tiles, decode rows take
        # the decode kernel.
        self._check(
            [(0, 30, 2, 1000), (30, 1, 0, 300), (31, 40, 4, 700)]
            + [(71, 40, 1, 40), (111, 1, 3, 900), (0, 0, 0, 0)],
            rows=1024,
            cols=5,
            t=128,
        )
        self._check([(0, 40, 0, 600), (40, 40, 1, 900)], rows=1024, cols=2, t=80)

    def test_graph_replay_moves_the_scratch(self):
        # A captured step replays with new seq_info: the scratch segment moves,
        # outgrows the (256-row) scratch, or no segment takes it.
        torch.manual_seed(35)
        q = torch.randn(1, 32, 96, 128, device="cuda", dtype=torch.bfloat16)
        packed = [
            q4_gs32_zpf16_kv_quantize_reference(
                torch.randn(1024, 3, 2, 128, device="cuda", dtype=torch.bfloat16)
            )
            for _ in range(2)
        ]
        held = [q4_gs32_zpf16_kv_dequantize_reference(p) for p in packed]
        steps = (
            [[0, 40, 1, 200], [40, 1, 0, 300], [41, 30, 2, 90]],
            [[0, 20, 1, 700], [20, 50, 2, 250], [70, 1, 0, 30]],
            [[0, 60, 0, 900], [60, 30, 2, 100], [0, 0, 0, 0]],
            [[0, 1, 0, 900], [1, 1, 1, 30], [2, 1, 2, 1000]],
        )
        info = _info(steps[0], packed[0].shape[1], "cuda")
        step = (info, 128**-0.5, True, 0, 0, -1)
        rows_256 = 256 * 4 * 2 * 128
        with mock.patch.object(sdpa_varlen_module, "_SCRATCH_BYTES", rows_256):
            sdpa_varlen(q, *packed, *step, kv_format=KV_FORMAT_Q4_GS32_ZPF16)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = sdpa_varlen(q, *packed, *step, kv_format=KV_FORMAT_Q4_GS32_ZPF16)
            for segments in steps[1:] + steps[:1]:
                info.copy_(_info(segments, packed[0].shape[1], "cuda"))
                graph.replay()
                want = _bf16_like_q4_gs32_zpf16(q, held, step, segments, 1024)
                self.assertTrue(torch.equal(out, want), segments)

    def test_keys_past_the_scratch(self):
        # A 256-row scratch: the longest segment runs over it only if its
        # keys (bounded by the rows backed) fit, at the edge and past it,
        # whole or split along the keys; a shorter segment past it decodes in
        # its tiles beside one that fits.
        rows_256 = 256 * 4 * 2 * 128
        with mock.patch.object(sdpa_varlen_module, "_SCRATCH_BYTES", rows_256):
            for segments, rows_available in (
                ([(0, 100, 0, 256)], -1),
                ([(0, 100, 0, 257)], -1),
                ([(0, 17, 0, 1000), (0, 0, 0, 0)], -1),
                ([(0, 64, 1, 200), (64, 20, 2, 2000), (84, 1, 0, 500)], -1),
                ([(0, 64, 1, 2000), (64, 1, 0, 500), (65, 20, 2, 240)], -1),
                ([(0, 40, 1, 700), (40, 1, 2, 300)], 256),
            ):
                t = max(max(s + n for s, n, _, _ in segments), _GENERIC_T)
                self._check(
                    segments,
                    rows=2048,
                    cols=3,
                    t=t,
                    rows_available=rows_available,
                )

    def test_batched_decode(self):
        # Per-token steps of 1, 7 and 64 sequences, out of column order, some
        # at their first token; then 512 decodes, by segment.
        torch.manual_seed(30)
        lengths = torch.randint(1, 700, (512,)).tolist()
        lengths[:4] = [1, 2, 699, 64]
        for n in (1, 7, 64):
            decodes = [(i, 1, (i * 37) % n, lengths[i]) for i in range(n)]
            self._check(decodes + [(0, 0, 0, 0)] * n, rows=704, cols=n + 1)
        decodes = [(i, 1, (i * 37) % 512, n) for i, n in enumerate(lengths)]
        self._check(decodes + [(0, 0, 0, 0)] * 512, rows=704, cols=513, t=512)

    def test_long_context_decode(self):
        # A batch-1 decode over 32k keys splits across the GPU; a long row
        # beside short decodes (per token) and beside a prompt (by segment).
        self._check([(0, 1, 1, 32768)], rows=32768, cols=2)
        short = [(i, 1, i % 2, 40 + i) for i in range(60)]
        self._check(short + [(60, 1, 2, 30000)], rows=30000, cols=3)
        self._check(
            [(0, 70, 0, 70), (70, 1, 1, 30000), (71, 1, 2, 5)] + [(0, 0, 0, 0)] * 5,
            rows=30000,
            cols=3,
        )

    def test_million_row_storage(self):
        # Storage declared at 2**20 rows, live up to 128k positions: a decode,
        # and prompt chunks ending inside the 128k-row scratch and past it.
        torch.manual_seed(34)
        rows, live, block, d = 1 << 20, (1 << 17) + (1 << 14), 1 << 14, 128
        packed = [
            torch.zeros(rows, 2, 2, 80, device="cuda", dtype=torch.uint8)
            for _ in range(2)
        ]
        held = [
            torch.zeros(rows, 2, 2, d, device="cuda", dtype=torch.bfloat16)
            for _ in range(2)
        ]
        for p, h in zip(packed, held):
            for r in range(0, live, block):
                p[r : r + block] = q4_gs32_zpf16_kv_quantize_reference(
                    torch.randn(block, 2, 2, d, device="cuda", dtype=torch.bfloat16)
                )
                h[r : r + block] = q4_gs32_zpf16_kv_dequantize_reference(
                    p[r : r + block]
                )
        context = 127 * 1024
        steps = [(1, live), (4096, 1 << 17), (4096, live), (17, context + 17)]
        steps += [(n, context + n) for n in (100, 512, 2048, 4096)]
        for t, end in steps:
            q = torch.randn(
                1, 32, max(t, _GENERIC_T) if t > 1 else t, d, device="cuda"
            ).bfloat16()
            segments = [(0, t, 0, end), (0, 0, 0, 0)]
            info = _info(segments, packed[0].shape[1], "cuda")
            step = (info, d**-0.5, True, 0, 0, -1)
            got = sdpa_varlen(q, *packed, *step, kv_format=KV_FORMAT_Q4_GS32_ZPF16)
            want = _bf16_like_q4_gs32_zpf16(q, held, step, segments, rows)
            self.assertTrue(torch.equal(got, want), (t, end))
            self.assertTrue(torch.isfinite(got).all())

    def test_mixed_prefill_and_decode(self):
        # Prompt segments (one of them its sequence's first) beside decode rows,
        # on the decode kernel's per-token path and padded onto the generic one.
        segments = [(0, 30, 2, 150), (30, 1, 0, 300), (31, 30, 4, 30)]
        for causal, t in itertools.product((True, False), (None, _GENERIC_T)):
            self._check(segments, rows=512, cols=5, t=t, causal=causal)
        decodes = [(i, 1, i, 50 + 2 * i) for i in range(300)]
        self._check(
            decodes + [(300, 200, 300, 650)] + [(0, 0, 0, 0)] * 211,
            rows=704,
            cols=301,
            t=512,
        )
        self._check([(0, 1000, 0, 1000)], rows=1024, cols=1)

    def test_window_and_ring(self):
        for t in (None, _GENERIC_T):
            self._check(
                [(0, 8, 1, 300), (8, 1, 2, 297), (9, 1, 0, 40)],
                rows=96,
                cols=3,
                t=t,
                window=64,
                ring=96,
            )
            self._check(
                [(0, 16, 0, 200), (16, 1, 1, 500)], rows=512, cols=2, t=t, window=100
            )

    def test_head_dims_and_groups(self):
        segments = [(0, 1, 0, 300), (1, 1, 1, 90), (2, 5, 2, 260)]
        for d, (hq, hkv), t in (
            (64, (32, 2), None),
            (256, (32, 2), _GENERIC_T),
            (128, (8, 2), None),
            (128, (4, 4), _GENERIC_T),
        ):
            self._check(segments, rows=320, cols=3, t=t, hq=hq, hkv=hkv, d=d)

    def test_rows_available(self):
        # Storage backed by fewer rows than declared, on both kernels.
        for segments, t, window, ring in (
            ([(0, 1, 0, 300), (1, 1, 1, 100)], None, 0, 0),
            ([(0, 20, 1, 300), (20, 1, 2, 250)], _GENERIC_T, 0, 0),
            ([(0, 20, 1, 300), (20, 1, 2, 250)], _GENERIC_T, 64, 96),
        ):
            self._check(
                segments,
                rows=ring or 512,
                cols=3,
                t=t,
                window=window,
                ring=ring,
                rows_available=64,
            )

    def test_every_candidate_tile(self):
        # Each generic and decode tile AOTI compile can pick for q4_gs32_zpf16
        # storage or its BF16 scratch, run on this GPU within 99 KB of shared
        # memory per block: the BF16 path at the same tiles gives the same
        # output.
        segments = [(0, 1, 0, 300), (1, 1, 1, 90), (2, 5, 2, 260)]
        with shared_memory_capped_at_99_kb():
            for d, t in itertools.product((64, 128, 256), (None, _GENERIC_T)):
                generic = {
                    *sdpa_varlen_module._generic_tiles(KV_FORMAT_Q4_GS32_ZPF16, d),
                    *sdpa_varlen_module._generic_tiles(KV_FORMAT_BF16, d, True),
                }
                for tile, decode in itertools.product(
                    sorted(generic),
                    sdpa_varlen_module._decode_tiles(KV_FORMAT_Q4_GS32_ZPF16, d),
                ):
                    self._check(
                        segments, rows=320, cols=3, t=t, d=d, tiles=(tile, decode)
                    )

    def test_head_dim_256_fits_99_kb(self):
        # At D = 256 q4_gs32_zpf16 and its BF16 twin take 32-key generic tiles, which
        # fit in 99 KB of shared memory per block.
        with shared_memory_capped_at_99_kb():
            self._check(
                [(0, 1, 0, 300), (1, 1, 1, 90), (2, 5, 2, 260)],
                rows=320,
                cols=3,
                t=_GENERIC_T,
                d=256,
                hq=4,
            )

    def test_compile_times_the_candidate_tiles(self):
        # In a prompt step each pass with two candidates is timed on one
        # segment over the first _TIMING_KEYS storage rows, then runs the
        # faster tile. The output here always comes from the scratch.
        torch.manual_seed(36)
        rows, d = 2 * sdpa_varlen_module._TIMING_KEYS, 128
        packed = [
            q4_gs32_zpf16_kv_quantize_reference(
                torch.randn(rows, 1, 2, d, device="cuda", dtype=torch.bfloat16)
            )
            for _ in range(2)
        ]
        held = [q4_gs32_zpf16_kv_dequantize_reference(p) for p in packed]
        q = torch.randn(1, 32, 300, d, device="cuda", dtype=torch.bfloat16)
        step = (_info([(0, 300, 0, 1000)], packed[0].shape[1], "cuda"), d**-0.5)
        clear_launch_param_cache()
        with mock.patch.object(
            sdpa_varlen_module,
            "_random_like",
            wraps=sdpa_varlen_module._random_like,
        ) as timing_storage, autotune_launch_params() as stats:
            got = sdpa_varlen(q, *packed, *step, kv_format=KV_FORMAT_Q4_GS32_ZPF16)
        scratch, *storage = stats.picks
        self.assertEqual(set(scratch.times_us), {0, 1})
        keys = sdpa_varlen_module._TIMING_KEYS
        timing_shapes = [(keys, 1, 2, d)] * 2
        packed_tiles = sdpa_varlen_module._generic_tiles(KV_FORMAT_Q4_GS32_ZPF16, d)
        if len(packed_tiles) > 1:
            (packed_pick,) = storage
            self.assertEqual(set(packed_pick.times_us), set(range(len(packed_tiles))))
            timing_shapes += [(keys, 1, 2, 80)] * len(packed_tiles)
        else:
            self.assertEqual(storage, [])
        self.assertEqual(
            [tuple(c.args[1]) for c in timing_storage.call_args_list], timing_shapes
        )
        tiles = sdpa_varlen_module._generic_tiles(KV_FORMAT_BF16, d, True)
        decode = sdpa_varlen_module._decode_tiles(KV_FORMAT_Q4_GS32_ZPF16, d)[0]
        with _pinned_tiles((tiles[scratch.choice], decode)):
            want = sdpa_varlen(q, *held, *step)
        self.assertTrue(torch.equal(got, want))

    def test_timing_reads_only_the_rows_it_holds(self):
        # A step of more tokens than its storage has rows (several sequences'
        # prompts or decodes) is timed on one segment ending past those rows,
        # over storage of just those rows. Here that storage is a view into a
        # larger buffer of NaN rows: a read past it would carry NaN into the
        # output.
        torch.manual_seed(38)
        hq, hkv, d = 8, 2, 128
        mask = (True, False, False, 0, 0)
        for launch, t, rows in (
            (sdpa_varlen_module._launch_generic, 4096, 1024),
            (sdpa_varlen_module._launch_decode, _DECODE_MAX_QUERY, 16),
        ):
            for fmt in (KV_FORMAT_BF16, KV_FORMAT_Q4_GS32_ZPF16):
                if launch is sdpa_varlen_module._launch_generic:
                    scratch = 2 if fmt == KV_FORMAT_Q4_GS32_ZPF16 else 0
                    mode = (scratch, 0, sdpa_varlen_module._generic_tiles(fmt, d))
                else:
                    mode = (False, sdpa_varlen_module._decode_tiles(fmt, d))
                values = [
                    torch.randn(rows, 4, hkv, d, device="cuda", dtype=torch.bfloat16)
                    for _ in range(2)
                ]
                if fmt == KV_FORMAT_Q4_GS32_ZPF16:
                    storage = [q4_gs32_zpf16_kv_quantize_reference(x) for x in values]
                    values = [q4_gs32_zpf16_kv_dequantize_reference(x) for x in storage]
                else:
                    storage = values
                q = torch.randn(1, hq, t, d, device="cuda", dtype=torch.bfloat16)
                info = torch.zeros(4, 5, device="cuda", dtype=torch.int32)
                args, _ = launch_params._timing_arguments(
                    launch,
                    (q, *storage, q.clone(), info, d**-0.5, rows, *mask, fmt, *mode),
                    {},
                    sdpa_varlen_module._timing_step,
                )
                q, key, _, out, info, scale, available = args[:7]
                self.assertEqual(
                    (key.shape[0], available, info[0, 3].item()), (rows,) * 2 + (t,)
                )
                sentinel = 255 if fmt == KV_FORMAT_Q4_GS32_ZPF16 else float("nan")
                padded = []
                for x in storage:
                    buffer = torch.full(
                        (2 * rows, *x.shape[1:]), sentinel, device="cuda", dtype=x.dtype
                    )
                    buffer[:rows] = x
                    padded.append(buffer[:rows])
                # The reference indexes every position up to the segment's end.
                tail = (t - rows, 4, hkv, d)
                want = _reference(
                    q,
                    *(torch.cat([x, x.new_zeros(tail)]) for x in values),
                    info[:1, :4].tolist(),
                    scale,
                    True,
                    0,
                    0,
                    rows_available=rows,
                )
                for choice in range(len(mode[-1])):
                    got = []
                    for kv in (storage, padded):
                        out.zero_()
                        launch.__wrapped__(*args[:1], *kv, *args[3:], choice=choice)
                        got.append(out.clone())
                    self.assertTrue(torch.isfinite(got[1]).all(), (launch, fmt, choice))
                    self.assertTrue(torch.equal(got[1], got[0]), (launch, fmt, choice))
                    torch.testing.assert_close(
                        got[1].float(), want, atol=2e-2, rtol=2e-2
                    )

    def test_compile_times_the_decode_tiles(self):
        # A step of decode rows times the decode kernel's candidate tiles the
        # same way (a decode at _TIMING_KEYS keys), then runs the faster.
        torch.manual_seed(37)
        rows, d = 2 * sdpa_varlen_module._TIMING_KEYS, 128
        packed = [
            q4_gs32_zpf16_kv_quantize_reference(
                torch.randn(rows, 1, 2, d, device="cuda", dtype=torch.bfloat16)
            )
            for _ in range(2)
        ]
        held = [q4_gs32_zpf16_kv_dequantize_reference(p) for p in packed]
        q = torch.randn(1, 32, 1, d, device="cuda", dtype=torch.bfloat16)
        step = (_info([(0, 1, 0, 1000)], packed[0].shape[1], "cuda"), d**-0.5)
        clear_launch_param_cache()
        with mock.patch.object(
            sdpa_varlen_module,
            "_random_like",
            wraps=sdpa_varlen_module._random_like,
        ) as timing_storage, autotune_launch_params() as stats:
            got = sdpa_varlen(q, *packed, *step, kv_format=KV_FORMAT_Q4_GS32_ZPF16)
        (pick,) = stats.picks
        self.assertEqual(set(pick.times_us), {0, 1})
        self.assertEqual(
            [tuple(c.args[1]) for c in timing_storage.call_args_list],
            [(sdpa_varlen_module._TIMING_KEYS, 1, 2, 80)] * 2,
        )
        decode = sdpa_varlen_module._decode_tiles(KV_FORMAT_Q4_GS32_ZPF16, d)[
            pick.choice
        ]
        with _pinned_tiles((_q4_gs32_zpf16_tiles(d)[0][0], decode)):
            want = sdpa_varlen(q, *held, *step)
        self.assertTrue(torch.equal(got, want))

    def test_unwritten_rows_stay_out_of_the_output(self):
        # Unwritten rows decode to NaN (their scale bytes are a NaN fp16).
        torch.manual_seed(15)
        for (
            segments,
            t,
            rows,
            cols,
            window,
            ring,
            causal,
            available,
        ) in _UNWRITTEN_ROW_STEPS:
            t = t or max(s + n for s, n, _, _ in segments)
            q = torch.randn(1, 32, t, 128, device="cuda", dtype=torch.bfloat16)
            packed = [
                q4_gs32_zpf16_kv_quantize_reference(
                    _poisoned_storage(segments, rows, cols, ring, available)
                )
                for _ in range(2)
            ]
            held = [q4_gs32_zpf16_kv_dequantize_reference(p) for p in packed]
            info = _info(segments, cols, "cuda")
            step = (info, 128**-0.5, causal, window, ring, available)
            got = sdpa_varlen(q, *packed, *step, kv_format=KV_FORMAT_Q4_GS32_ZPF16)
            want = _reference(
                q,
                *(h.nan_to_num() for h in held),
                segments,
                128**-0.5,
                causal,
                window,
                ring,
                rows_available=available,
            )
            torch.testing.assert_close(got.float(), want, atol=2e-2, rtol=2e-2)

    def _verify_step(self, segments, *, t, rows, cols, hq, hkv, d, causal, available):
        """A static step over q4_gs32_zpf16 storage, with the group kernel and
        with every row decoded on its own: within the reference's tolerance,
        and close to each other. The group kernel lists exactly the rows of
        the segments that reach _GROUP_MIN_WORK for the reduce. Returns
        whether it split any of them along the keys."""
        q = torch.randn(1, hq, t, d, device="cuda", dtype=torch.bfloat16)
        packed = [
            q4_gs32_zpf16_kv_quantize_reference(
                torch.randn(rows, cols, hkv, d, device="cuda", dtype=torch.bfloat16)
            )
            for _ in range(2)
        ]
        held = [q4_gs32_zpf16_kv_dequantize_reference(p) for p in packed]
        info = _info(segments, cols, "cuda")
        step = (info, d**-0.5, causal, 0, 0, available)
        listed = []
        launch = sdpa_varlen_module._launch_group

        def record(*args, **kwargs):
            listed.append(args[10])
            return launch(*args, **kwargs)

        with mock.patch.object(sdpa_varlen_module, "_launch_group", record):
            got = sdpa_varlen(q, *packed, *step, kv_format=KV_FORMAT_Q4_GS32_ZPF16)
        (entries,) = listed
        entries = entries[1:].view(t, 3).tolist()
        split = False
        for q_start, q_len, _, kv_end in segments:
            grouped = q_len > 1 and q_len * kv_end >= sdpa_varlen_module._GROUP_MIN_WORK
            for row in range(q_start, q_start + q_len):
                token, _, splits = entries[row]
                self.assertEqual(splits < 0, grouped, (segments, row, entries))
                if grouped:
                    self.assertEqual(token, -1 if splits == -1 else row)
                    split |= splits < -1
        with mock.patch.object(sdpa_varlen_module, "_GROUP_MIN_WORK", 1 << 30):
            by_row = sdpa_varlen(q, *packed, *step, kv_format=KV_FORMAT_Q4_GS32_ZPF16)
        want = _reference(
            q, *held, segments, d**-0.5, causal, 0, 0, rows_available=available
        )
        torch.testing.assert_close(got.float(), want, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(got, by_row, atol=4e-3, rtol=0)
        return split

    def test_verify_rows_share_tile_decodes(self):
        # A static step's segments of several rows (verify blocks) whose rows
        # times keys reach _GROUP_MIN_WORK decode each key tile once for all
        # their rows and query heads (the group kernel), beside decode rows
        # and shorter segments.
        torch.manual_seed(42)
        with mock.patch.object(
            sdpa_varlen_module, "_GROUP_MIN_WORK", 1 << 13
        ), mock.patch.object(
            sdpa_varlen_module, "_launch_group", wraps=sdpa_varlen_module._launch_group
        ) as launched:
            for segments, t, causal, available in (
                ([(0, 8, 1, 5000)], 8, True, -1),
                ([(0, 16, 0, 4500), (16, 1, 2, 6000), (17, 4, 3, 300)], 21, True, -1),
                ([(1, 6, 1, 5000), (9, 1, 2, 4100)], 12, True, 4800),
                ([(0, 5, 2, 4200), (5, 1, 1, 50)], 6, False, -1),
                ([(0, 3, 0, 1000), (3, 9, 1, 6000)], 12, True, -1),
            ):
                self._verify_step(
                    segments,
                    t=t,
                    rows=6144,
                    cols=4,
                    hq=32,
                    hkv=2,
                    d=128,
                    causal=causal,
                    available=available,
                )
        self.assertTrue(launched.called)

    def test_every_group_tile(self):
        # Each group tile AOTI compile can pick, within 99 KB of shared memory
        # per block, with the keys split across programs or not; query heads
        # per KV head that are not a power of two, and D = 256.
        torch.manual_seed(43)
        steps = (
            ([(0, 8, 2, 1500)], 8),
            ([(0, 16, 0, 2000), (16, 1, 3, 900)], 17),
            ([(1, 6, 1, 1000), (7, 5, 3, 300), (12, 1, 2, 1900)], 16),
            ([(0, 40, 1, 1800)], 64),
            ([(0, 2, 3, 512)], 2),
        )
        case = {"rows": 2048, "cols": 4, "causal": True, "available": -1}
        with mock.patch.object(
            sdpa_varlen_module, "_GROUP_MIN_WORK", 512
        ), shared_memory_capped_at_99_kb():
            for tile in sdpa_varlen_module._group_tiles(KV_FORMAT_Q4_GS32_ZPF16, 128):
                for min_keys in (64, 1 << 20):
                    with mock.patch.multiple(
                        sdpa_varlen_module,
                        _group_tiles=mock.Mock(return_value=(tile,)),
                        _GROUP_MIN_KEYS=min_keys,
                    ):
                        split = [
                            self._verify_step(
                                segments, t=t, hq=32, hkv=2, d=128, **case
                            )
                            for segments, t in steps
                        ]
                    self.assertEqual(any(split), min_keys == 64)
            with mock.patch.object(sdpa_varlen_module, "_SPLITK_MAX_SPLITS", 2):
                self._verify_step([(0, 8, 2, 1900)], t=8, hq=32, hkv=2, d=128, **case)
            segments = [(0, 7, 0, 900), (7, 1, 1, 600)]
            self._verify_step(segments, t=9, hq=12, hkv=2, d=64, **case)
            segments = [(0, 6, 0, 700), (6, 1, 1, 300)]
            self._verify_step(segments, t=7, hq=4, hkv=2, d=256, **case)

    def test_group_kernel_takes_full_history_static_q4_steps_only(self):
        # BF16 storage, windowed and ring layers, single-token and dynamic
        # (by-segment) steps, and steps of more rows than the decode kernel
        # has programs (no base splits to list them at) keep the decode and
        # generic kernels alone.
        torch.manual_seed(46)
        segments = [(0, 8, 1, 300), (8, 1, 0, 200)]
        cases = (
            (KV_FORMAT_BF16, 9, 0, 0, None),
            (KV_FORMAT_Q4_GS32_ZPF16, 9, 64, 0, None),
            (KV_FORMAT_Q4_GS32_ZPF16, 9, 64, 384, None),
            (KV_FORMAT_Q4_GS32_ZPF16, 1, 0, 0, None),
            (KV_FORMAT_Q4_GS32_ZPF16, _DECODE_MAX_QUERY + 1, 0, 0, None),
            (KV_FORMAT_Q4_GS32_ZPF16, 9, 0, 0, 4),
        )
        for fmt, t, window, ring, sms in cases:
            step_segments = segments if t > 1 else [(0, 1, 0, 300)]
            q = torch.randn(1, 32, t, 128, device="cuda", dtype=torch.bfloat16)
            held = [
                torch.randn(ring or 512, 2, 2, 128, device="cuda", dtype=torch.bfloat16)
                for _ in range(2)
            ]
            kv = held
            if fmt == KV_FORMAT_Q4_GS32_ZPF16:
                kv = [q4_gs32_zpf16_kv_quantize_reference(x) for x in held]
                held = [q4_gs32_zpf16_kv_dequantize_reference(x) for x in kv]
            info = _info(step_segments, kv[0].shape[1], "cuda")
            step = (info, 128**-0.5, True, window, ring, -1)
            with mock.patch.object(
                sdpa_varlen_module, "_GROUP_MIN_WORK", 2
            ), mock.patch.object(
                sdpa_varlen_module,
                "_launch_group",
                wraps=sdpa_varlen_module._launch_group,
            ) as launched, mock.patch.object(
                sdpa_varlen_module,
                "_sm_count",
                mock.Mock(return_value=sms) if sms else sdpa_varlen_module._sm_count,
            ):
                got = sdpa_varlen(q, *kv, *step, kv_format=fmt)
            launched.assert_not_called()
            want = _reference(q, *held, step_segments, 128**-0.5, True, window, ring)
            torch.testing.assert_close(got.float(), want, atol=2e-2, rtol=2e-2)

    def test_graph_replay_moves_verify_rows(self):
        # A captured static step replays with new seq_info: its verify block
        # takes the group kernel or not, beside decode rows, or the step is
        # all decode rows.
        torch.manual_seed(44)
        q = torch.randn(1, 32, 13, 128, device="cuda", dtype=torch.bfloat16)
        packed = [
            q4_gs32_zpf16_kv_quantize_reference(
                torch.randn(2048, 3, 2, 128, device="cuda", dtype=torch.bfloat16)
            )
            for _ in range(2)
        ]
        steps = (
            [(0, 12, 1, 1800), (12, 1, 0, 300), (0, 0, 0, 0)],
            [(0, 1, 1, 700), (1, 6, 2, 300), (7, 6, 0, 1200)],
            [(0, 1, 0, 900), (1, 1, 1, 30), (2, 1, 2, 1000)],
            [(0, 13, 2, 1000), (0, 0, 0, 0), (0, 0, 0, 0)],
        )
        info = _info(steps[0], packed[0].shape[1], "cuda")

        def run():
            return sdpa_varlen(
                q, *packed, info, 128**-0.5, kv_format=KV_FORMAT_Q4_GS32_ZPF16
            )

        with mock.patch.object(sdpa_varlen_module, "_GROUP_MIN_WORK", 4000):
            run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = run()
            for segments in steps[1:] + steps[:1]:
                info.copy_(_info(segments, packed[0].shape[1], "cuda"))
                graph.replay()
                self.assertTrue(torch.equal(out, run()), segments)

    def test_compiled_verify_step_times_its_tiles(self):
        # Traced (as export and AOTI compile trace) with launch-parameter
        # timing, a verify block that takes the group kernel times the group
        # and decode tiles on real tensors, the decode tiles without the
        # traced group partials, and computes what eager does.
        torch.manual_seed(45)
        q = torch.randn(1, 32, 16, 128, device="cuda", dtype=torch.bfloat16)
        packed = [
            q4_gs32_zpf16_kv_quantize_reference(
                torch.randn(8192, 1, 2, 128, device="cuda", dtype=torch.bfloat16)
            )
            for _ in range(2)
        ]
        info = _info([(0, 16, 0, 6000)], packed[0].shape[1], "cuda")

        def fn(q, k, v, info):
            return sdpa_varlen(
                q, k, v, info, 128**-0.5, kv_format=KV_FORMAT_Q4_GS32_ZPF16
            )

        want = fn(q, *packed, info)
        clear_launch_param_cache()
        with autotune_launch_params() as stats:
            got = torch.compile(fn, fullgraph=True)(q, *packed, info)
        timed = {p.function.split(".")[-1] for p in stats.picks if p.times_us}
        self.assertTrue({"_launch_group", "_launch_decode"} <= timed, timed)
        torch.testing.assert_close(got.float(), want.float(), atol=1e-2, rtol=1e-2)

    def test_compiled_dynamic_step(self):
        # The generic kernel of a step whose length is symbolic, over storage
        # viewed as the lowered step does. sdpa_varlen only reads its inputs,
        # so Inductor copies neither the storage nor the query; q4_gs32_zpf16 adds
        # only its BF16 scratch.
        torch.manual_seed(31)
        tiles = _q4_gs32_zpf16_tiles(128)[0]
        k, v = (
            torch.randn(1, 512 * 3, 2, 128, device="cuda", dtype=torch.bfloat16)
            for _ in range(2)
        )
        packed = [q4_gs32_zpf16_kv_quantize_reference(x) for x in (k, v)]
        held = [q4_gs32_zpf16_kv_dequantize_reference(p) for p in packed]
        q = torch.randn(1, 32, 48, 128, device="cuda", dtype=torch.bfloat16)
        segments = [(0, 32, 0, 300), (32, 1, 1, 400), (33, 15, 2, 15)]
        # The lowered step views the storage as three columns of 512 rows.
        info = _info(segments, 3, "cuda")
        torch._dynamo.mark_dynamic(q, 2)

        def fn(q, k, v, info, kv_format):
            k, v = (s.view(512, 3, 2, s.shape[-1]) for s in (k, v))
            return sdpa_varlen(q, k, v, info, 128**-0.5, kv_format=kv_format)

        outs, buffers = [], []
        for kv, kv_format in (
            (packed, KV_FORMAT_Q4_GS32_ZPF16),
            (held, KV_FORMAT_BF16),
        ):
            torch._dynamo.reset()
            with _pinned_tiles(tiles):
                out, codes = run_and_get_code(
                    torch.compile(fn, fullgraph=True), q, *kv, info, kv_format
                )
            outs.append(out)
            buffers.append(re.findall(r"empty_strided_cuda\((\([^)]*\))", codes[0]))
        self.assertTrue(torch.equal(*outs))
        # A copy of the storage or of the query would add buffers.
        self.assertEqual(buffers[0], ["(512, 2, 128)"] * 2 + buffers[1])

    def test_runtime_pitch_narrower_than_declared(self):
        # Packed rows take the row pitch from seq_info too: a storage declared
        # wider than it holds reads the rows compact storage of that pitch
        # holds, on every path: decode rows, a long row split on the device
        # and merged by the reduce, a verify block the group kernel takes, and
        # the generic kernel over many key and query tiles, through the BF16
        # scratch and past it.
        torch.manual_seed(33)
        rows, pitch, cols, hkv, d = 32768, 5, 11, 2, 128
        packed = q4_gs32_zpf16_kv_quantize_reference(
            torch.randn(rows, cols, hkv, d, device="cuda", dtype=torch.bfloat16)
        )
        width = packed.shape[-1]
        compact = packed.view(-1)[: rows * pitch * hkv * width].view(
            rows, pitch, hkv, width
        )
        held = q4_gs32_zpf16_kv_dequantize_reference(compact)
        scratch_256 = 256 * 4 * hkv * d
        for name, segments, t, scratch_bytes in (
            ("decode", [(0, 1, 2, 300), (1, 1, 0, 77), (2, 6, 1, 500)], 8, None),
            ("split decode", [(0, 1, 2, 30000), (1, 1, 4, 77)], 2, None),
            ("verify block", [(0, 16, 1, 6000), (16, 1, 3, 300)], 17, None),
            (
                "generic and scratch",
                [(0, 64, 1, 2000), (64, 9, 3, 700), (73, 1, 0, 500)],
                _GENERIC_T,
                None,
            ),
            (
                "generic past the scratch",
                [(0, 64, 1, 2000), (64, 9, 3, 700), (73, 1, 0, 30000)],
                _GENERIC_T,
                scratch_256,
            ),
        ):
            step = (_info(segments, pitch, "cuda"), d**-0.5, True, 0, 0, -1)
            q = torch.randn(1, 32, t, d, device="cuda", dtype=torch.bfloat16)
            with self.subTest(name), (
                mock.patch.object(sdpa_varlen_module, "_SCRATCH_BYTES", scratch_bytes)
                if scratch_bytes
                else contextlib.nullcontext()
            ):
                got = sdpa_varlen(
                    q, packed, packed, *step, kv_format=KV_FORMAT_Q4_GS32_ZPF16
                )
                want = sdpa_varlen(
                    q, compact, compact, *step, kv_format=KV_FORMAT_Q4_GS32_ZPF16
                )
                self.assertTrue(torch.equal(got, want))
                torch.testing.assert_close(
                    got.float(),
                    _reference(q, held, held, segments, d**-0.5, True, 0, 0),
                    atol=2e-2,
                    rtol=2e-2,
                )

    def test_rejects_storage_not_matching_the_format(self):
        q = torch.zeros(1, 8, 1, 128, device="cuda", dtype=torch.bfloat16)
        rows = torch.zeros(8, 2, 2, 80, device="cuda", dtype=torch.uint8)
        bf16 = torch.zeros(8, 2, 2, 128, device="cuda", dtype=torch.bfloat16)
        flat = torch.zeros(8 * 2 * 2 * 80 + 2, device="cuda", dtype=torch.uint8)
        shifted = flat[2:].view(8, 2, 2, 80)
        wide = torch.zeros(8, 2, 4, 80, device="cuda", dtype=torch.uint8)[:, :, ::2]
        info = _info([(0, 1, 0, 1)], 2, "cuda")
        cases = (
            (rows[..., :72], KV_FORMAT_Q4_GS32_ZPF16, "hold 80 elements per head"),
            (bf16, KV_FORMAT_Q4_GS32_ZPF16, "hold 80 elements per head"),
            (
                rows.view(torch.int8),
                KV_FORMAT_Q4_GS32_ZPF16,
                "torch.uint8 for q4_gs32_zpf16",
            ),
            (rows, KV_FORMAT_BF16, "hold 128 elements per head"),
            (shifted, KV_FORMAT_Q4_GS32_ZPF16, "4-byte aligned"),
            (wide, KV_FORMAT_Q4_GS32_ZPF16, "contiguous past the column dim"),
            (rows, 2, "unknown KV format 2"),
        )
        for storage, kv_format, message in cases:
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                sdpa_varlen(q, storage, storage, info, 0.125, kv_format=kv_format)
        q32 = torch.zeros(1, 8, 1, 16, device="cuda", dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, r"power of two in \[32, 256\]"):
            sdpa_varlen(
                q32,
                rows[..., :10],
                rows[..., :10],
                info,
                0.25,
                kv_format=KV_FORMAT_Q4_GS32_ZPF16,
            )

    def test_every_head_dim_mask_and_tile(self):
        # Every head dim and mask at every candidate tile, over one and two
        # decodes, a prompt beside decodes on the per-token and on the generic
        # path, and a prompt that wraps the ring.
        torch.manual_seed(32)
        lengths = torch.randint(1, 600, (2,)).tolist()
        steps = []
        for n in (1, 2):
            decodes = [(i, 1, (i * 37) % n, lengths[i]) for i in range(n)]
            steps.append((decodes, n + 1, None))
        steps.append(([(0, 40, 1, 40), (40, 1, 0, 600), (41, 9, 2, 300)], 3, None))
        steps.append(([(0, 40, 1, 40), (40, 1, 0, 600), (41, 9, 2, 300)], 3, 80))
        # With an unused third segment and column, as many as in the step
        # above, so that both compile the same kernels.
        steps.append(([(0, 300, 0, 600), (300, 1, 1, 5), (0, 0, 0, 0)], 3, None))
        masks = ((True, 0, 0), (False, 0, 0), (True, 64, 0), (True, 64, 384))
        for d in (32, 64, 128, 256):
            for tiles, (segments, cols, t), (causal, window, ring) in itertools.product(
                _q4_gs32_zpf16_tiles(d), steps, masks
            ):
                self._check(
                    segments,
                    rows=ring or 608,
                    cols=cols,
                    t=t,
                    d=d,
                    causal=causal,
                    window=window,
                    ring=ring,
                    tiles=tiles,
                )
        for d, (hq, hkv), t in itertools.product(
            (64, 128, 256), ((32, 2), (8, 2), (4, 4)), (None, _GENERIC_T)
        ):
            self._check(
                [(0, 1, 0, 300), (1, 1, 1, 90), (2, 5, 2, 260)],
                rows=320,
                cols=3,
                t=t,
                hq=hq,
                hkv=hkv,
                d=d,
            )


if __name__ == "__main__":
    unittest.main()
