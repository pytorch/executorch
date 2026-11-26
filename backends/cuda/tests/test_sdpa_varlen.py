# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import itertools
import unittest

import torch
import torch.nn.functional as F
from executorch.backends.cuda.triton.kernels import sdpa_varlen as sv
from executorch.backends.cuda.triton.kernels.sdpa_varlen import (
    _attn_smem_bytes,
    _decode_num_stages,
    _device_smem,
    _generic_num_stages,
    _num_splits,
    sdpa_varlen,
)
from executorch.examples.models.muse_glimmer.model.dflash_model import (
    build_dflash_swa_mask,
)


def _info(segments, columns, device):
    return torch.tensor(
        [(*segment, columns) for segment in segments],
        dtype=torch.int32,
        device=device,
    )


def _reference(
    q, k_store, v_store, segments, scale, causal, window, ring, symmetric=False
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
        if window:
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
        got = sdpa_varlen(q, k, v, info, scale, causal, window, ring)
        want = _reference(q, k, v, segments, scale, causal, window, ring)
        torch.testing.assert_close(got.float(), want, atol=2e-2, rtol=2e-2)
        covered = torch.zeros(t, dtype=torch.bool)
        for s, n, _, _ in segments:
            covered[s : s + n] = True
        self.assertTrue((got[0, :, ~covered] == 0).all())

    def test_decode_rows_see_only_their_sequence(self):
        for kv in (1, 63, 64, 200, 511):
            self._run([(0, 1, 3, kv), (1, 1, 0, 37), (2, 1, 1, 512), (3, 1, 4, 5)])

    def test_prefill_and_decode_mix(self):
        self._run([(0, 100, 2, 150), (100, 1, 0, 300), (101, 30, 4, 30)])

    def test_padding_segments_and_rows(self):
        self._run([(0, 3, 1, 90), (0, 0, 0, 0), (3, 2, 2, 7)], t=16)

    def test_one_owner_split_across_segments(self):
        # The second segment's rows see the first's, written in the same step.
        self._run([(0, 4, 2, 44), (4, 3, 1, 10), (7, 5, 2, 49)])

    def test_sliding_window(self):
        for window in (1, 16, 100):
            self._run([(0, 64, 0, 200), (64, 1, 3, 300)], window=window)

    def test_ring(self):
        ring = 96
        for kv_end in (40, 96, 97, 300):
            self._run(
                [(0, 8, 1, kv_end), (8, 1, 2, max(kv_end - 3, 1))],
                window=64,
                ring=ring,
                rows=ring,
            )

    def test_non_causal_draft_block(self):
        self._run([(0, 16, 0, 80), (16, 16, 3, 16)], causal=False)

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
        for hq, hkv, d in itertools.product((4, 16), (1, 4), (64, 128)):
            if hq % hkv:
                continue
            self._run([(0, 2, 0, 130), (2, 9, 1, 9)], hq=hq, hkv=hkv, d=d)

    def test_graph_replay_reads_new_lengths(self):
        torch.manual_seed(1)
        dev = "cuda"
        q = torch.randn(1, 8, 4, 64, device=dev, dtype=torch.bfloat16)
        k = torch.randn(256, 3, 2, 64, device=dev, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        info = torch.tensor(
            [[0, 1, 0, 10, 3], [1, 1, 1, 20, 3], [2, 2, 2, 30, 3]],
            dtype=torch.int32,
            device=dev,
        )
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

    def test_small_steps_split_their_keys(self):
        # One or two decode rows split up to 128 programs; four keep 16.
        self.assertEqual(_num_splits(1, 1 << 17, 2), 64)
        self.assertEqual(_num_splits(2, 1 << 17, 2), 32)
        self.assertEqual(_num_splits(4, 1 << 17, 2), 16)
        self.assertEqual(_num_splits(1, 1 << 17), 16)
        self.assertEqual(_num_splits(1, 1000, 2), 4)
        # Generic-kernel steps of up to 64 rows split too.
        self.assertEqual(_num_splits(8, 1 << 17, 2), 8)
        self.assertEqual(_num_splits(32, 1 << 17, 2), 2)
        self.assertEqual(_num_splits(65, 1 << 17, 2), 1)
        # Eight decoding sequences and a chunk, rows past the step uncovered.
        self._run(
            [(0, 1, 0, 3000), (1, 1, 1, 8000), (2, 5, 2, 700), (7, 1, 3, 1)],
            hq=32,
            hkv=2,
            d=128,
            rows=8192,
            t=12,
        )
        self._run(
            [(0, 8, 1, 4000), (0, 0, 0, 0)],
            hq=32,
            hkv=2,
            d=128,
            rows=8192,
            cols=3,
            window=2048,
        )
        # One long sequence over many splits, owned by a segment row other
        # than its token's index (the scan, not the own-row lookup).
        self._run(
            [(0, 0, 0, 0), (0, 1, 2, 8000)],
            hq=32,
            hkv=2,
            d=128,
            rows=8192,
            cols=3,
            t=2,
        )
        self._run(
            [(0, 1, 2, 8000), (1, 1, 0, 3000)],
            hq=32,
            hkv=2,
            d=128,
            rows=8192,
            cols=3,
            window=2048,
        )

    def test_decode_stage_count_fits_shared_memory(self):
        sm90, sm80, sm86 = 232448, 166912, 101376  # opt-in bytes per block
        # A split launch of at most 128 programs pipelines three deep; more
        # programs, or one split, keep two.
        self.assertEqual(_decode_num_stages(128, 64, 128, 16, sm90, 9), 3)
        self.assertEqual(_decode_num_stages(128, 16, 128, 16, sm90, 9), 3)
        self.assertEqual(_decode_num_stages(512, 16, 128, 16, sm90, 9), 2)
        self.assertEqual(_decode_num_stages(2, 1, 128, 16, sm90, 9), 2)
        # Shared memory caps the depth: D=128 keeps two on 99 KiB parts
        # (sm86/sm89/sm120), also with a 64-row group tile; D=256 runs two on
        # sm80/sm90 (also with a 32-row group tile on sm80) and one on them.
        self.assertEqual(_decode_num_stages(128, 64, 128, 16, sm86, 8), 2)
        self.assertEqual(_decode_num_stages(128, 64, 128, 16, sm86, 12), 2)
        self.assertEqual(_decode_num_stages(128, 64, 128, 64, sm86, 8), 2)
        self.assertEqual(_decode_num_stages(128, 128, 256, 16, sm90, 9), 2)
        self.assertEqual(_decode_num_stages(128, 128, 256, 16, sm80, 8), 2)
        self.assertEqual(_decode_num_stages(128, 128, 256, 32, sm80, 8), 2)
        self.assertEqual(_decode_num_stages(128, 128, 256, 16, sm86, 8), 1)
        # A 64-row group tile takes wgmma/tcgen05 from sm90 on (sm110 too,
        # but not sm12x), which buffers K and V at every stage.
        for major in (9, 10, 11):
            self.assertEqual(_decode_num_stages(512, 16, 256, 64, sm90, major), 1)
            self.assertEqual(_decode_num_stages(128, 64, 128, 64, sm90, major), 3)
        # When even one stage does not fit, tracing fails with a clear error.
        with self.assertRaisesRegex(ValueError, "shared memory"):
            _decode_num_stages(128, 64, 256, 64, sm86, 8)
        # The generic kernel's depth is capped the same way.
        self.assertEqual(_generic_num_stages(True, 128, 64, sm86, 8), 3)
        self.assertEqual(_generic_num_stages(True, 256, 16, sm80, 8), 3)
        self.assertEqual(_generic_num_stages(True, 256, 64, sm80, 8), 2)
        self.assertEqual(_generic_num_stages(True, 256, 16, sm86, 12), 2)
        self.assertEqual(_generic_num_stages(False, 256, 64, sm86, 8), 1)

    def _compile_shared(self, target, fn, consts, stages):
        """Triton's shared memory for ``fn`` compiled at ``stages`` for this
        GPU."""
        import triton
        from triton.compiler import ASTSource

        # Constexpr parameters the launch leaves at their defaults.
        consts = dict(consts)
        for param in fn.params:
            if param.is_constexpr and param.has_default:
                consts.setdefault(param.name, param.default)
        sig = {}
        for name in fn.arg_names:
            if name in consts:
                sig[name] = "constexpr"
            elif name in ("O_part_ptr", "M_part_ptr", "L_part_ptr"):
                sig[name] = "*fp32"
            elif name == "Info_ptr":
                sig[name] = "*i32"
            elif name.endswith("_ptr"):
                sig[name] = "*bf16"
            elif name == "sm_scale":
                sig[name] = "fp32"
            else:
                sig[name] = "i32"
        src = ASTSource(
            fn=fn,
            signature=sig,
            constexprs={(fn.arg_names.index(k),): v for k, v in consts.items()},
        )
        kernel = triton.compile(
            src, target=target, options={"num_warps": 4, "num_stages": stages}
        )
        return kernel.metadata.shared

    def _check_decode_stage_counts(self, target, limit, major):
        """Compiles the decode kernel at its chosen depth, or checks that a
        geometry is refused; returns how many compiled and were refused."""
        compiled = refused = 0
        for g, d, (programs, splits) in itertools.product(
            (16, 32, 64, 128), (128, 256), ((128, 64), (512, 16))
        ):
            try:
                stages = _decode_num_stages(programs, splits, d, g, limit, major)
            except ValueError:
                self.assertGreater(
                    _attn_smem_bytes(1, d, g, sv._DECODE_BLOCK_N, major), limit
                )
                refused += 1
                continue
            consts = {
                "NUM_SEGMENTS": 64,
                "NUM_SPLITS": splits,
                "IS_CAUSAL": True,
                "CONTEXT_WINDOW": False,
                "SYMMETRIC_WINDOW": False,
                "WINDOW": 0,
                "RING": 0,
                "BLOCK_N": sv._DECODE_BLOCK_N,
                "HEAD_DIM": d,
                "NUM_GROUPS": g,
                "BLOCK_G": g,
                "SEG_BLOCK": 64,
            }
            shared = self._compile_shared(
                target, sv._sdpa_varlen_decode_kernel, consts, stages
            )
            with self.subTest(kernel="decode", g=g, d=d, stages=stages):
                self.assertLessEqual(shared, limit)
                self.assertLessEqual(
                    shared, _attn_smem_bytes(stages, d, g, sv._DECODE_BLOCK_N, major)
                )
            compiled += 1
        return compiled, refused

    def _check_generic_stage_counts(self, target, limit, major):
        """Compiles the generic kernel at its chosen depth; returns how many
        configs compiled."""
        compiled = 0
        for block_m, d, small in itertools.product((16, 64), (128, 256), (True, False)):
            stages = _generic_num_stages(small, d, block_m, limit, major)
            consts = {
                "NUM_SPLITS": 8 if small else 1,
                "IS_CAUSAL": True,
                "CONTEXT_WINDOW": False,
                "SYMMETRIC_WINDOW": False,
                "WINDOW": 0,
                "RING": 0,
                "BLOCK_M": block_m,
                "BLOCK_N": sv._GENERIC_BLOCK_N,
                "HEAD_DIM": d,
                "NUM_GROUPS": 4,
            }
            shared = self._compile_shared(
                target, sv._sdpa_varlen_kernel, consts, stages
            )
            with self.subTest(kernel="generic", block_m=block_m, d=d, stages=stages):
                self.assertLessEqual(shared, limit)
                self.assertLessEqual(
                    shared,
                    _attn_smem_bytes(stages, d, block_m, sv._GENERIC_BLOCK_N, major),
                )
            compiled += 1
        return compiled

    def test_selected_stage_counts_compile_within_shared_memory(self):
        # Compile the decode and generic kernels at the depth sdpa_varlen
        # picks on this GPU for a range of geometries and check what Triton
        # allocates against the opt-in limit and the estimate.
        from triton.backends.compiler import GPUTarget

        dev = torch.device("cuda")
        limit, major = _device_smem(dev)
        cc = torch.cuda.get_device_capability(dev)
        target = GPUTarget("cuda", cc[0] * 10 + cc[1], 32)
        compiled, refused = self._check_decode_stage_counts(target, limit, major)
        compiled += self._check_generic_stage_counts(target, limit, major)
        # Every config was compiled or refused (a 99 KiB part refuses the 64-
        # and 128-row group tiles at D=256 even at one stage); most compile.
        self.assertEqual(compiled + refused, 24)
        self.assertGreaterEqual(compiled, 16)

    def test_decode_splits_across_head_geometries(self):
        # One KV head: 128 splits at T=1 (D=256 runs two stages on H100,
        # since three would not fit), 32 at T=4.
        self.assertEqual(_num_splits(1, 32768, 1), 128)
        self.assertEqual(_num_splits(4, 32768, 1), 32)
        for d in (128, 256):
            self._run([(0, 1, 1, 30000)], hq=16, hkv=1, d=d, rows=32768, cols=2)
        self._run(
            [(0, 1, 0, 20000), (1, 3, 1, 700)],
            hq=16,
            hkv=1,
            d=256,
            rows=32768,
            cols=2,
            t=4,
        )
        self._run(
            [(0, 1, 0, 9000), (1, 1, 1, 3000)],
            hq=16,
            hkv=1,
            d=256,
            rows=12288,
            cols=2,
            window=2048,
        )
        # Eight KV heads: 16 splits, three stages at T=1 (128 programs) and two
        # at T=4 (512).
        self.assertEqual(_num_splits(1, 16384, 8), 16)
        self._run([(0, 1, 2, 16000)], hq=64, hkv=8, d=128, rows=16384, cols=3)
        self._run(
            [(0, 1, 0, 9000), (1, 1, 1, 4000), (2, 1, 2, 100), (3, 1, 3, 1)],
            hq=64,
            hkv=8,
            d=128,
            rows=16384,
            cols=4,
        )

    def test_graph_replay_switches_between_own_row_and_scan(self):
        # One captured decode graph (T=2, 32 splits, three stages) replayed
        # over steps where each token finds its segment at its own row, by the
        # scan, or not at all.
        torch.manual_seed(3)
        dev = "cuda"
        q = torch.randn(1, 32, 2, 128, device=dev, dtype=torch.bfloat16)
        k = torch.randn(8192, 4, 2, 128, device=dev, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        idle = [0, 0, 0, 0]
        info = _info([[0, 1, 0, 3000], [1, 1, 1, 100], idle, idle], 4, dev)
        sdpa_varlen(q, k, v, info, 0.125)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = sdpa_varlen(q, k, v, info, 0.125)
        scenarios = (
            # Both tokens at their own rows.
            [[0, 1, 0, 3000], [1, 1, 1, 8000], idle, idle],
            # Both by the scan: their segments sit at rows 2 and 3.
            [idle, idle, [0, 1, 2, 5000], [1, 1, 3, 7000]],
            # Token 0 at its own row, token 1 by the scan.
            [[0, 1, 1, 6000], idle, idle, [1, 1, 0, 2000]],
            # One segment of two rows: token 1 scans back to row 0.
            [[0, 2, 2, 4000], idle, idle, idle],
            # Token 1 uncovered: its output is zero.
            [[0, 1, 3, 500], idle, idle, idle],
            [[0, 1, 0, 3000], [1, 1, 1, 8000], idle, idle],
        )
        for segments in scenarios:
            info.copy_(_info(segments, k.shape[1], dev))
            graph.replay()
            want = _reference(q, k, v, segments, 0.125, True, 0, 0)
            torch.testing.assert_close(out.float(), want, atol=2e-2, rtol=2e-2)
            covered = torch.zeros(2, dtype=torch.bool)
            for s, n, _, _ in segments:
                covered[s : s + n] = True
            self.assertTrue((out[0, :, ~covered] == 0).all())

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
        info = torch.tensor(
            [
                [0, 1, 0, 100, 4],
                [1, 1, 1, 600, 4],
                [2, 1, 2, 900, 4],
                [3, 1, 3, 1000, 4],
            ],
            dtype=torch.int32,
            device=dev,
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
        info = torch.tensor([[0, 1, 2, 300, 3]], dtype=torch.int32, device=dev)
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
        q = torch.randn(1, 8, 16, 64, device=dev, dtype=torch.bfloat16)
        k = torch.randn(512, 2, 2, 64, device=dev, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        segments = [(0, 16, 0, 500), (0, 0, 1, 0)]
        info = _info(segments, k.shape[1], dev)

        def fn(q, k, v, info):
            return sdpa_varlen(q, k, v, info, 0.125, True, 256, 0)

        got = torch.compile(fn, fullgraph=True)(q, k, v, info)
        want = _reference(q, k, v, segments, 0.125, True, 256, 0)
        torch.testing.assert_close(got.float(), want, atol=2e-2, rtol=2e-2)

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

    def test_offsets_past_int32(self):
        # A window over the last rows of a storage with more than 2**31
        # elements: every K/V offset read exceeds int32. K and V share the
        # storage, and only the rows the window reads are initialized.
        hq, hkv, d, cols, window = 8, 1, 128, 2, 48
        rows = 2**31 // (cols * hkv * d) + 1024
        need = rows * cols * hkv * d * 2
        free, _ = torch.cuda.mem_get_info()
        if free < need + 2**30:
            self.skipTest(
                f"needs {need / 2**30:.1f} GiB of free device memory for a "
                f"storage past 2**31 elements; {free / 2**30:.1f} GiB free"
            )
        store = torch.empty(rows, cols, hkv, d, device="cuda", dtype=torch.bfloat16)
        try:
            torch.manual_seed(0)
            tail = window + 16
            store[-tail:].normal_()
            # The same window over the tail alone, at shifted positions. A copy,
            # so no view keeps the large storage alive once the test is done.
            small = store[-tail:].clone()
            # t=1 takes the decode kernel, t=8 the generic one.
            for t in (1, 8):
                with self.subTest(t=t):
                    q = torch.randn(1, hq, t, d, device="cuda", dtype=torch.bfloat16)
                    info = _info([(0, t, 1, rows)], cols, "cuda")
                    got = sdpa_varlen(q, store, store, info, d**-0.5, True, window)
                    want = _reference(
                        q, small, small, [(0, t, 1, tail)], d**-0.5, True, window, 0
                    )
                    torch.testing.assert_close(got.float(), want, atol=2e-2, rtol=2e-2)
        finally:
            del store
            torch.cuda.empty_cache()

    def test_long_scan_past_int32(self):
        # A causal scan from row 0 across a storage of more than 2**31
        # elements: the generic kernel (t=8) walks every 64-row tile, and the
        # third tile starts 2**31 elements past the scan's start. Only the
        # last rows hold keys; scaled up, they take all the attention.
        hq, hkv, d, t = 8, 2, 128, 8
        # The narrowest pitch at which two 64-row tiles span 2**31 elements.
        cols = 2**31 // (128 * hkv * d)
        rows, tail = 160, 32
        need = rows * cols * hkv * d * 2
        free, _ = torch.cuda.mem_get_info()
        if free < need + 2**30:
            self.skipTest(
                f"needs {need / 2**30:.1f} GiB of free device memory for a "
                f"storage past 2**31 elements; {free / 2**30:.1f} GiB free"
            )
        store = torch.zeros(rows, cols, hkv, d, device="cuda", dtype=torch.bfloat16)
        try:
            torch.manual_seed(0)
            store[-tail:, 1].normal_(std=30.0)
            small = store[-tail:, 1:2].clone()
            q = torch.randn(1, hq, t, d, device="cuda", dtype=torch.bfloat16)
            info = _info([(0, t, 1, rows)], cols, "cuda")
            got = sdpa_varlen(q, store, store, info, d**-0.5, True)
            want = _reference(q, small, small, [(0, t, 0, tail)], d**-0.5, True, 0, 0)
            torch.testing.assert_close(got.float(), want, atol=2e-2, rtol=2e-2)
        finally:
            del store
            torch.cuda.empty_cache()

    def test_rejects_unsupported_layouts(self):
        dev = "cuda"
        q = torch.randn(1, 8, 1, 64, device=dev, dtype=torch.bfloat16)
        k = torch.randn(128, 2, 2, 64, device=dev, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        info = torch.zeros((1, 10), device=dev, dtype=torch.int32)[:, ::2]
        with self.assertRaisesRegex(ValueError, "seq_info must be contiguous"):
            sdpa_varlen(q, k, v, info, 0.125)

        for shape in ((1, 4), (0, 5)):
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(ValueError, r"Int32\[S, 5\]"):
                    sdpa_varlen(
                        q,
                        k,
                        v,
                        torch.zeros(shape, device=dev, dtype=torch.int32),
                        0.125,
                    )

        q = torch.randn(1, 8, 1, 96, device=dev, dtype=torch.bfloat16)
        k = torch.randn(128, 2, 2, 96, device=dev, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        info = torch.tensor([[0, 1, 0, 100, 2]], dtype=torch.int32, device=dev)
        with self.assertRaisesRegex(ValueError, "head dimension must be a power"):
            sdpa_varlen(q, k, v, info, 96**-0.5)

        # A decode tile of 128 rows at the declared width must fit int32
        # offsets; only the column and head strides matter, so one row will do.
        q = torch.randn(1, 2, 1, 128, device=dev, dtype=torch.bfloat16)
        columns = 2**31 // (128 * 2 * 128)
        wide = torch.zeros(1, columns, 2, 128, device=dev, dtype=torch.bfloat16)
        info = torch.tensor([[0, 1, 0, 1, 2]], dtype=torch.int32, device=dev)
        with self.assertRaisesRegex(ValueError, r"< 2\*\*31 for its int32 tile"):
            sdpa_varlen(q, wide, wide, info, 0.125)
        del wide

        # The generic kernel's 64-row tiles bound twice the width: the first
        # width that overflows is rejected, one column narrower runs.
        q = torch.randn(1, 2, 8, 128, device=dev, dtype=torch.bfloat16)
        columns = 2**31 // (64 * 2 * 128)
        for width, fits in ((columns, False), (columns - 1, True)):
            with self.subTest(width=width):
                wide = torch.zeros(1, width, 2, 128, device=dev, dtype=torch.bfloat16)
                info = torch.tensor(
                    [[0, 8, 0, 1, width]], dtype=torch.int32, device=dev
                )
                if fits:
                    out = sdpa_varlen(q, wide, wide, info, 0.125, False)
                    self.assertEqual(out.shape, q.shape)
                else:
                    with self.assertRaisesRegex(
                        ValueError, r"< 2\*\*31 for its int32 tile"
                    ):
                        sdpa_varlen(q, wide, wide, info, 0.125, False)
                del wide

        q = torch.randn(1, 8, 1, 64, device=dev, dtype=torch.bfloat16)
        k = torch.randn(128, 2, 2, 64, device=dev, dtype=torch.bfloat16)
        v = torch.randn_like(k)
        info = torch.tensor([[0, 1, 0, 100, 2]], dtype=torch.int32, device=dev)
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


if __name__ == "__main__":
    unittest.main()
