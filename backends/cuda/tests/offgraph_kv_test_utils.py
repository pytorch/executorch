# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Shared inputs of the off-graph KV tests: the step plans the
batched-sequence tests feed the lowered steps, and the RMS norm the graph of a
lowered program computes."""

import contextlib
from unittest import mock

import torch
import torch.nn.functional as F
from packaging.version import Version
from torch._inductor import config as inductor_config
from torch._inductor.runtime import triton_heuristics

# (seq, start position, tokens) per step: two sequences prefilling in one
# step, decoding together, then one decoding beside the other's chunk, then a
# third joining late.
BATCHED_SEQUENCE_STEPS = (
    ((0, 0, 5), (1, 0, 3)),
    ((0, 5, 1), (1, 3, 1)),
    ((1, 4, 4), (0, 6, 1)),
    ((2, 0, 6), (0, 7, 1), (1, 8, 1)),
    ((0, 8, 1), (2, 6, 1)),
)


ROCM_OFFGRAPH_AUTOTUNE_SKIP_REASON = (
    "ROCm off-graph KV compile needs the Inductor autotune storage API in PyTorch 2.15"
)


def rocm_torch_before(hip: str | None, torch_version: str, minimum: str) -> bool:
    return hip is not None and Version(torch_version) < Version(minimum)


def batched_sequence_plan(seq_ids, position, width, max_segments, scratch):
    """The runtime's step buffers, sequence s in column s: each token's column
    and one (q_start, q_len, col, kv_end, physical_columns) row per run of one
    sequence. The physical pitch is the scratch column plus one."""
    seq_cols = seq_ids + [scratch] * (width - len(seq_ids))
    segments, start, positions = [], 0, position.tolist()
    pitch = scratch + 1
    while start < len(seq_ids):
        end = start
        while end < len(seq_ids) and seq_ids[end] == seq_ids[start]:
            end += 1
        segments.append(
            (start, end - start, seq_ids[start], positions[end - 1] + 1, pitch)
        )
        start = end
    info = segments + [(0, 0, 0, 0, pitch)] * (max_segments - len(segments))
    return (
        torch.tensor(seq_cols, dtype=torch.long, device="cuda"),
        torch.tensor(info, dtype=torch.int32, device="cuda"),
    )


# Two copies, one per tile choice: Dynamo caches compiled code per function.
def fused_k_norm_is_exact() -> bool:
    """Whether the q4_gs32_zpf16 store's fused K norm sums in the order of Inductor's
    multi-row tiles on this GPU, verified on SM80 (SM8x share its layout).
    Elsewhere a few rows may round differently (``fused_k_norm_row_budget``)."""
    return torch.cuda.get_device_capability()[0] == 8


def fused_k_norm_row_budget(n: int) -> float:
    """Rows of ``n`` the fused K norm may round differently from Inductor's
    multi-row tiles: 2e-5 of them on SM8x (exact on SM80, but 2 of 2^20 rows
    have differed where Inductor tunes another tile), 1e-3 on SM120 (measured
    up to about 1e-4 at D = 256), 1e-4 elsewhere."""
    if fused_k_norm_is_exact():
        return max(1, 2e-5 * n)
    return (1e-3 if torch.cuda.get_device_capability()[0] >= 12 else 1e-4) * n


def _rms_norm(x, eps):
    return F.rms_norm(x, (x.shape[-1],), None, eps)


def _one_row_rms_norm(x, eps):
    return F.rms_norm(x, (x.shape[-1],), None, eps)


@contextlib.contextmanager
def inductor_rms_norms(one_row=False):
    """Yields ``norm(x, eps)``: ``F.rms_norm`` of BF16 ``x`` over its last dim
    as Inductor compiles it, with the multi-row tiles its persistent reduction
    autotunes among for prefill-sized steps or, with ``one_row``, the one-row
    tile, its only choice for at most 4 rows (a decode step), and the CUDA
    backend's Inductor settings. Each tile choice compiles its own function, so
    Dynamo never reuses the other's kernels (and is never reset, which would
    drop the Triton kernels traced programs refer to)."""
    configs = triton_heuristics._persistent_reduction_configs

    def pinned(size_hints, *args, **kwargs):
        every = configs({**size_hints, "x": 4096}, *args, **kwargs)
        return [c for c in every if (c.kwargs["XBLOCK"] == 1) == one_row]

    with mock.patch.object(
        triton_heuristics, "_persistent_reduction_configs", pinned
    ), inductor_config.patch(
        # As CudaBackend compiles (no fp fusion).
        emulate_precision_casts=True,
        max_autotune=True,
        force_disable_caches=True,
        compile_threads=1,
    ), torch._dynamo.config.patch(
        recompile_limit=64, fail_on_recompile_limit_hit=True
    ):
        yield torch.compile(
            _one_row_rms_norm if one_row else _rms_norm, fullgraph=True, dynamic=False
        )
